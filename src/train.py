# src/train.py

import os
import csv
import time
import torch
import logging
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler, SequentialSampler, random_split
from tqdm import tqdm
from typing import Optional, Tuple
import math
from .config import TrainConfig, ExperimentCase
from .dataset import BraTSDataset
from .distribute import (
    barrier,
    get_rank,
    get_world_size,
    is_main_process,
    EntropyDistributedSampler,
    StaticRatioDistributedSampler,
)
from .metrics import DiceCELoss, dice_from_logits
from .model import AttentionUNet3D


logger = logging.getLogger(__name__)


def init_epoch_metrics_csv(csv_path: str) -> None:
    # Create the CSV file that will store per-epoch metrics.
    # Always overwrites to ensure a fresh log for each run.
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "train_dice",
                "avg_idle_time_per_batch",
                "val_loss",
                "val_dice",
                "epoch_time_seconds",
            ]
        )


def append_epoch_metrics_csv(
    csv_path: str,
    epoch: int,
    train_loss: float,
    train_dice: float,
    avg_idle_time_per_batch: float,
    val_loss: float,
    val_dice: float,
    epoch_time: float,
) -> None:
    # Append a single row of metrics for the provided epoch.
    with open(csv_path, "a", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                epoch,
                train_loss,
                train_dice,
                avg_idle_time_per_batch,
                val_loss,
                val_dice,
                epoch_time,
            ]
        )


def create_dataloaders(cfg: TrainConfig):
    dataset = BraTSDataset(
        root_dir=cfg.data_root,
        normalize_per_channel=cfg.normalize_per_channel,
        patch_size=cfg.patch_size,
    )

    n_total = len(dataset)
    n_train = int(n_total * cfg.train_split)
    n_val = n_total - n_train

    if n_train == 0 or n_val == 0:
        raise RuntimeError(
            f"Train/val split too small: train={n_train}, val={n_val}, total={n_total}"
        )

    generator = torch.Generator().manual_seed(cfg.seed)
    train_dataset, val_dataset = random_split(
        dataset, [n_train, n_val], generator=generator
    )

    train_entropies = [dataset.complexities[i] for i in train_dataset.indices]

    # Determine per-rank batch sizes (case D allows asymmetric per-rank batches).
    per_rank_batch_sizes: Optional[Tuple[int, int]] = None
    local_batch_size = cfg.batch_size
    if cfg.distributed and cfg.case == ExperimentCase.D:
        if get_world_size() != 2:
            raise RuntimeError(
                f"Case D expects exactly 2 GPUs, got world_size={get_world_size()}"
            )
        if not (0.0 < cfg.static_ratio < 1.0):
            raise RuntimeError(
                f"static_ratio must be in (0,1), got {cfg.static_ratio}"
            )
        bs_rank0 = max(1, math.ceil(cfg.batch_size * cfg.static_ratio))
        bs_rank1 = max(1, cfg.batch_size - bs_rank0)
        per_rank_batch_sizes = (bs_rank0, bs_rank1)
        local_batch_size = per_rank_batch_sizes[cfg.local_rank]

    if cfg.distributed:
        if cfg.case == ExperimentCase.C:
            # Entropy-balanced sampler for training
            train_sampler = EntropyDistributedSampler(
                entropies=train_entropies,
                num_replicas=get_world_size(),
                rank=get_rank(),
                shuffle=True,
                seed=cfg.seed,
                drop_last=False,
            )
        elif cfg.case == ExperimentCase.D:
            # Static ratio split between GPU0 and GPU1 with per-rank batch sizes
            if per_rank_batch_sizes is None:
                raise RuntimeError("per_rank_batch_sizes must be set for case D")
            train_sampler = StaticRatioDistributedSampler(
                dataset_size=len(train_dataset),
                gpu0_ratio=cfg.static_ratio,
                batch_sizes_per_rank=per_rank_batch_sizes,  # type: ignore[arg-type]
                num_replicas=get_world_size(),
                rank=get_rank(),
                shuffle=True,
                seed=cfg.seed,
            )
        else:
            # Standard equal split for training
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=get_world_size(),
                rank=get_rank(),
                shuffle=True,
                drop_last=False,
            )

        # Validation uses standard distributed sampler (no shuffling)
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=get_world_size(),
            rank=get_rank(),
            shuffle=False,
            drop_last=False,
        )
        shuffle_train = False
        shuffle_val = False
    else:
        # Single GPU / CPU
        train_sampler = RandomSampler(train_dataset)
        val_sampler = SequentialSampler(val_dataset)
        shuffle_train = False
        shuffle_val = False  # sampler sets order

    train_loader = DataLoader(
        train_dataset,
        batch_size=local_batch_size,
        sampler=train_sampler,
        shuffle=shuffle_train,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        sampler=val_sampler,
        shuffle=shuffle_val,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
    )

    return train_loader, val_loader, train_sampler, val_sampler


def train_one_epoch(
    cfg: TrainConfig,
    model: torch.nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    epoch: int,
) -> Tuple[float, float, float, float]:
    """
    Train for one epoch.

    Returns:
        avg_loss, avg_dice, epoch_time_seconds, avg_idle_time_per_batch
    """
    model.train()
    start_time = time.perf_counter()

    running_loss = 0.0
    running_dice = 0.0
    total_samples = 0
    idle_time_sum = 0.0
    idle_time_count = 0

    # Create progress bar only on main process
    pbar = tqdm(
        train_loader,
        desc=f"Epoch {epoch} [Train]",
        disable=not is_main_process(),
        leave=True,
    )

    for batch_idx, batch in enumerate(pbar):
        batch_start = time.perf_counter()
        images = batch["image"].to(device, non_blocking=True)  # (B, C, D, H, W)
        labels = batch["label"].to(device, non_blocking=True)  # (B, D, H, W)
        batch_size = images.size(0)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast('cuda', enabled=cfg.use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            dice = dice_from_logits(
                logits=logits,
                targets=labels,
                num_classes=cfg.num_classes,
                include_background=False,
            )

        running_loss += loss.item() * batch_size
        running_dice += dice * batch_size
        total_samples += batch_size

        # Measure per-batch idle time (waiting time when one GPU finishes faster than others)
        if cfg.distributed:
            batch_duration = time.perf_counter() - batch_start
            duration_tensor = torch.tensor([batch_duration], dtype=torch.float32, device=device)
            dist.all_reduce(duration_tensor, op=dist.ReduceOp.MAX)
            max_duration = duration_tensor.item()
            idle_delta = max(0.0, max_duration - batch_duration)
            idle_time_sum += idle_delta
            idle_time_count += 1

        current_loss = loss.item()
        current_dice = dice
        pbar.set_postfix({"loss": f"{current_loss:.4f}", "dice": f"{current_dice:.4f}"})

    # Aggregate across processes
    loss_tensor = torch.tensor(
        [running_loss, running_dice, total_samples],
        dtype=torch.float32,
        device=device,
    )

    if cfg.distributed:
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)

    running_loss, running_dice, total_samples = loss_tensor.tolist()
    avg_loss = running_loss / max(total_samples, 1.0)
    avg_dice = running_dice / max(total_samples, 1.0)

    epoch_time = time.perf_counter() - start_time

    # Calculate average idle time per batch
    avg_idle_time = idle_time_sum / max(idle_time_count, 1.0) if idle_time_count > 0 else 0.0

    return avg_loss, avg_dice, epoch_time, avg_idle_time


def validate_one_epoch(
    cfg: TrainConfig,
    model: torch.nn.Module,
    val_loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    epoch: int,
) -> Tuple[float, float]:
    """
    Run validation over the validation set.

    Returns:
        avg_loss, avg_dice
    """
    model.eval()

    running_loss = 0.0
    running_dice = 0.0
    total_samples = 0

    # Create progress bar only on main process
    pbar = tqdm(
        val_loader,
        desc=f"Epoch {epoch} [Val]",
        disable=not is_main_process(),
        leave=True,
    )

    with torch.no_grad():
        for batch in pbar:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            batch_size = images.size(0)

            logits = model(images)
            loss = criterion(logits, labels)

            dice = dice_from_logits(
                logits=logits,
                targets=labels,
                num_classes=cfg.num_classes,
                include_background=False,
            )

            running_loss += loss.item() * batch_size
            running_dice += dice * batch_size
            total_samples += batch_size

            # Update progress bar with current loss
            current_loss = loss.item()
            current_dice = dice
            pbar.set_postfix({"loss": f"{current_loss:.4f}", "dice": f"{current_dice:.4f}"})

    loss_tensor = torch.tensor(
        [running_loss, running_dice, total_samples],
        dtype=torch.float32,
        device=device,
    )
    if cfg.distributed:
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)

    running_loss, running_dice, total_samples = loss_tensor.tolist()
    avg_loss = running_loss / max(total_samples, 1.0)
    avg_dice = running_dice / max(total_samples, 1.0)

    return avg_loss, avg_dice


def save_top_k_checkpoint(
    cfg: TrainConfig,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_dice: float,
    top_k_state: dict,
) -> None:
    # Keep top-3 checkpoints based on validation Dice.
    if not is_main_process():
        return

    os.makedirs(cfg.output_dir, exist_ok=True)

    # Model state (unwrap DDP if needed)
    model_state_dict = (
        model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
    )

    ckpt_name = f"epoch_{epoch:03d}_dice_{val_dice:.4f}.pth"
    ckpt_path = os.path.join(cfg.output_dir, ckpt_name)

    payload = {
        "epoch": epoch,
        "model_state_dict": model_state_dict,
        "optimizer_state_dict": optimizer.state_dict(),
        "val_dice": val_dice,
        "config": vars(cfg),
    }
    torch.save(payload, ckpt_path)

    checkpoints = top_k_state.setdefault("checkpoints", [])
    checkpoints.append((val_dice, ckpt_path))
    checkpoints.sort(key=lambda x: x[0], reverse=True)

    # Keep only top 3
    while len(checkpoints) > 3:
        _, path_to_remove = checkpoints.pop()
        if os.path.exists(path_to_remove):
            os.remove(path_to_remove)
            logger.info(f"Removed older checkpoint: {path_to_remove}")

    # Log current top-k
    logger.info("Top checkpoints:")
    for score, path in checkpoints:
        logger.info(f"\tDice={score:.4f}  -> {path}")


def run_training(cfg: TrainConfig) -> None:
    """
    Full training pipeline: model creation, loaders, training loop.
    """
    metrics_csv_path = os.path.join(cfg.output_dir, "epoch_metrics.csv")

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{cfg.local_rank}")
    else:
        device = torch.device("cpu")

    if is_main_process():
        os.makedirs(cfg.output_dir, exist_ok=True)
        init_epoch_metrics_csv(metrics_csv_path)
        logger.info("===== Training configuration =====")
        for k, v in vars(cfg).items():
            logger.info(f"{k}: {v}")
        logger.info("==================================")

    # Dataloaders
    train_loader, val_loader, train_sampler, val_sampler = create_dataloaders(cfg)

    if cfg.distributed and cfg.case == ExperimentCase.D:
        # Sanity check: ensure all ranks see the same number of training batches.
        local_batches = torch.tensor([len(train_loader)], device=device, dtype=torch.int64)
        dist.all_reduce(local_batches, op=dist.ReduceOp.MIN)
        min_batches = local_batches.item()
        dist.all_reduce(local_batches, op=dist.ReduceOp.MAX)
        max_batches = local_batches.item()
        if min_batches != max_batches:
            raise RuntimeError(
                f"Static ratio sampler produced mismatched num_batches across ranks: "
                f"min={min_batches}, max={max_batches}"
            )

    # Model / optimizer / loss
    model = AttentionUNet3D(
        in_channels=cfg.in_channels,
        num_classes=cfg.num_classes,
        base_channels=cfg.base_channels,
    ).to(device)

    if cfg.distributed:
        model = DDP(
            model,
            device_ids=[cfg.local_rank],
            output_device=cfg.local_rank,
            find_unused_parameters=False,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    criterion = DiceCELoss(
        num_classes=cfg.num_classes,
        ce_weight=0.5,
        dice_weight=0.5,
        include_background=False,
    )

    scaler = torch.amp.GradScaler('cuda', enabled=cfg.use_amp)

    top_k_state = {"checkpoints": []}

    training_start_time = time.perf_counter()

    # Make sure all ranks start together
    barrier()

    # Track end time of previous epoch for inter-epoch time calculation
    prev_epoch_end_time = None

    for epoch in range(1, cfg.num_epochs + 1):
        if cfg.distributed:
            # Ensure sampler shuffling is synchronized across ranks
            if hasattr(train_sampler, "set_epoch"):
                train_sampler.set_epoch(epoch)
            if hasattr(val_sampler, "set_epoch"):
                val_sampler.set_epoch(epoch)

        # Measure inter-epoch time (time between end of previous epoch and start of this epoch)
        # This is measured right before train_one_epoch() starts
        inter_epoch_time = None
        if prev_epoch_end_time is not None:
            epoch_start_time = time.perf_counter()
            inter_epoch_time = epoch_start_time - prev_epoch_end_time

        train_loss, train_dice, train_time, avg_idle_time = train_one_epoch(
            cfg=cfg,
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
            epoch=epoch,
        )

        # Aggregate per-batch idle time across ranks (mean) for logging
        mean_idle_time = avg_idle_time
        if cfg.distributed:
            idle_tensor = torch.tensor([avg_idle_time], device=device, dtype=torch.float32)
            dist.all_reduce(idle_tensor, op=dist.ReduceOp.SUM)
            idle_tensor /= get_world_size()
            mean_idle_time = float(idle_tensor.item())

        # Persist per-rank per-batch idle time to separate TSV files
        # This measures when one GPU waits for another GPU during batch processing
        idle_time_tsv_path = os.path.join(cfg.output_dir, f"idle_time_rank{cfg.rank}.tsv")
        if epoch == 1:
            with open(idle_time_tsv_path, "w", newline="") as f:
                writer = csv.writer(f, delimiter='\t')
                writer.writerow(["epoch", "avg_idle_time_per_batch_seconds"])
        with open(idle_time_tsv_path, "a", newline="") as f:
            writer = csv.writer(f, delimiter='\t')
            writer.writerow([epoch, avg_idle_time])

        val_loss, val_dice = validate_one_epoch(
            cfg=cfg,
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
        )

        if is_main_process():
            logger.info(
                f"[Epoch {epoch:03d}/{cfg.num_epochs}] "
                f"Train loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}, "
                f"Val loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}, "
                f"Epoch time: {train_time:.2f}s"
            )
            if cfg.distributed:
                logger.info(
                    f"\tAvg idle time per batch (mean over ranks): {mean_idle_time:.4f}s"
                )
            logger.info(f"\tDice Score: {val_dice:.4f}")
            append_epoch_metrics_csv(
                csv_path=metrics_csv_path,
                epoch=epoch,
                train_loss=train_loss,
                train_dice=train_dice,
                avg_idle_time_per_batch=mean_idle_time,
                val_loss=val_loss,
                val_dice=val_dice,
                epoch_time=train_time,
            )

            # Save top-3 checkpoints based on validation Dice
            save_top_k_checkpoint(
                cfg=cfg,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_dice=val_dice,
                top_k_state=top_k_state,
            )

        barrier()

    # Calculate and log total training time and final Dice score
    training_end_time = time.perf_counter()
    total_training_time = training_end_time - training_start_time

    if is_main_process():
        # Get final validation metrics (from last epoch)
        logger.info("\n" + "=" * 50)
        logger.info("Training completed!")
        logger.info("=" * 50)
        logger.info(f"Total training time: {total_training_time:.2f} seconds ({total_training_time / 60:.2f} minutes)")
        logger.info(f"Final validation Dice score: {val_dice:.4f}")
        logger.info("=" * 50)
        
        # Save training summary to text file
        summary_path = os.path.join(cfg.output_dir, "training_summary.txt")
        with open(summary_path, "w") as f:
            f.write("Training Summary\n")
            f.write("=" * 50 + "\n")
            f.write(f"Total training time: {total_training_time:.2f} seconds ({total_training_time / 60:.2f} minutes)\n")
            f.write(f"Final validation Dice score: {val_dice:.4f}\n")
            f.write("=" * 50 + "\n")
        logger.info(f"\nTraining summary saved to: {summary_path}")
        logger.info(f"Epoch metrics saved to: {metrics_csv_path}")
