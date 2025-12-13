# src/distribute.py

import os
import math
import datetime
import torch
import numpy as np
import torch.distributed as dist
from typing import List, Optional, Tuple
from torch.utils.data import Sampler


def init_distributed_mode(cfg) -> None:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        cfg.rank = int(os.environ["RANK"])
        cfg.world_size = int(os.environ["WORLD_SIZE"])
        cfg.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        cfg.distributed = cfg.world_size > 1
    else:
        # No distributed environment detected — run single-process, single-GPU/CPU
        cfg.rank = 0
        cfg.world_size = 1
        cfg.local_rank = 0
        cfg.distributed = False
        return

    if not cfg.distributed:
        return

    # Proactively enable NCCL async error handling to avoid silent hangs.
    os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")

    torch.cuda.set_device(cfg.local_rank)
    # Explicitly pin each rank to its CUDA device to avoid NCCL guessing,
    # which can hang if rank-to-device mapping is mismatched.
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        device_id=cfg.local_rank,
        timeout=datetime.timedelta(minutes=1),
    )
    dist.barrier()


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def get_world_size() -> int:
    if not dist.is_available() or not dist.is_initialized():
        return 1
    return dist.get_world_size()


def get_rank() -> int:
    if not dist.is_available() or not dist.is_initialized():
        return 0
    return dist.get_rank()


def is_main_process() -> bool:
    return get_rank() == 0


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def reduce_tensor(tensor: torch.Tensor, average: bool = True) -> torch.Tensor:
    """
    All-reduce a tensor across processes.
    """
    if not dist.is_available() or not dist.is_initialized():
        return tensor
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    if average:
        rt /= get_world_size()
    return rt


class StaticRatioDistributedSampler(Sampler[int]):
    """
    Deterministic sampler for 2 GPUs that assigns a fixed percentage of samples
    to rank 0 (GPU0) and pads so both ranks run the same number of steps even
    when batch sizes differ.
    """

    def __init__(
        self,
        dataset_size: int,
        gpu0_ratio: float,
        batch_sizes_per_rank: Tuple[int, int],
        *,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0,
    ) -> None:
        if num_replicas is None:
            num_replicas = get_world_size()
        if rank is None:
            rank = get_rank()

        if num_replicas != 2:
            raise ValueError(
                f"StaticRatioDistributedSampler supports exactly 2 replicas, got {num_replicas}"
            )
        if not 0.0 < gpu0_ratio < 1.0:
            raise ValueError(f"gpu0_ratio must be in (0,1), got {gpu0_ratio}")
        if dataset_size <= 0:
            raise ValueError("dataset_size must be positive")
        if len(batch_sizes_per_rank) != 2:
            raise ValueError("batch_sizes_per_rank must have length 2")

        self.dataset_size = int(dataset_size)
        self.gpu0_ratio = float(gpu0_ratio)
        self.batch_sizes_per_rank = batch_sizes_per_rank
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed

        # Split counts
        split_rank0 = int(round(self.dataset_size * self.gpu0_ratio))
        split_rank0 = max(0, min(split_rank0, self.dataset_size))
        shard_lengths = (split_rank0, self.dataset_size - split_rank0)

        # Compute shared step count so both ranks take the same number of iterations.
        steps_rank0 = math.ceil(shard_lengths[0] / max(1, batch_sizes_per_rank[0]))
        steps_rank1 = math.ceil(shard_lengths[1] / max(1, batch_sizes_per_rank[1]))
        self.steps = max(steps_rank0, steps_rank1)

        # Per-rank padded sample counts to align steps.
        self.num_samples_rank = (
            self.steps * batch_sizes_per_rank[0],
            self.steps * batch_sizes_per_rank[1],
        )
        self.epoch = 0

    def __iter__(self):
        indices = list(range(self.dataset_size))

        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(self.dataset_size, generator=g).tolist()

        split_rank0 = int(round(self.dataset_size * self.gpu0_ratio))
        split_rank0 = max(0, min(split_rank0, self.dataset_size))
        shards = (indices[:split_rank0], indices[split_rank0:])
        shard_indices = shards[self.rank]

        target_len = self.num_samples_rank[self.rank]
        if len(shard_indices) >= target_len:
            shard_indices = shard_indices[:target_len]
        else:
            needed = target_len - len(shard_indices)
            if not shard_indices:
                shard_indices = (indices * ((needed // len(indices)) + 1))[:target_len]
            else:
                shard_indices = shard_indices + (shard_indices * ((needed // len(shard_indices)) + 1))[:needed]

        return iter(shard_indices)

    def __len__(self) -> int:
        return self.num_samples_rank[self.rank]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


class EntropyDistributedSampler(Sampler[int]):
    """
    A DistributedSampler variant that tries to balance total entropy of samples
    across all ranks while keeping the number of samples per rank equal.
    """

    def __init__(
        self,
        entropies: List[float],
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        if num_replicas is None:
            num_replicas = get_world_size()
        if rank is None:
            rank = get_rank()

        self.entropies = np.asarray(entropies, dtype=np.float32)
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last

        self.num_samples = self._calculate_num_samples(len(self.entropies))
        self.total_size = self.num_samples * self.num_replicas
        self.epoch = 0

        # Precompute assignment of indices to ranks based on entropy
        self._build_assignments()

    def _calculate_num_samples(self, dataset_len: int) -> int:
        if self.drop_last:
            return dataset_len // self.num_replicas
        return int(math.ceil(dataset_len * 1.0 / self.num_replicas))

    def _build_assignments(self) -> None:
        dataset_len = len(self.entropies)
        indices = list(range(dataset_len))

        # Pad indices to total_size, duplicating from start if needed
        if self.total_size > dataset_len:
            needed = self.total_size - dataset_len
            indices += indices[:needed]

        # Extended entropies aligned with indices
        ext_entropies = [float(self.entropies[i]) for i in indices]

        # Sort extended indices by entropy descending
        sorted_positions = sorted(
            range(self.total_size),
            key=lambda i: ext_entropies[i],
            reverse=True,
        )

        # Greedy assignment with capacity constraint (num_samples per rank)
        shard_indices: List[List[int]] = [[] for _ in range(self.num_replicas)]
        shard_entropy = [0.0 for _ in range(self.num_replicas)]
        shard_capacity = [self.num_samples for _ in range(self.num_replicas)]

        for pos in sorted_positions:
            # candidate ranks that still have capacity
            candidates = [r for r in range(self.num_replicas) if shard_capacity[r] > 0]
            # choose candidate with minimum accumulated entropy
            best_rank = min(candidates, key=lambda r: shard_entropy[r])

            shard_indices[best_rank].append(indices[pos])
            shard_entropy[best_rank] += ext_entropies[pos]
            shard_capacity[best_rank] -= 1

        for r in range(self.num_replicas):
            assert len(shard_indices[r]) == self.num_samples, (
                f"Rank {r} has {len(shard_indices[r])} samples, "
                f"expected {self.num_samples}"
            )

        self._shard_indices = shard_indices

    def __iter__(self):
        indices = self._shard_indices[self.rank]

        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            perm = torch.randperm(len(indices), generator=g).tolist()
            indices = [indices[i] for i in perm]

        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
