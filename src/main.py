# src/main.py

import os
import torch
import random
import argparse
import numpy as np
from .train import run_training
from .config import TrainConfig, ExperimentCase
from .distribute import cleanup_distributed, init_distributed_mode, is_main_process


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BraTS2020 3D Attention U-Net"
    )

    parser.add_argument(
        "--data_root",
        type=str,
        default=".data/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData",
        required=True,
        help="Root directory containing BraTS20_Training_xxx folders.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs/",
        help="Directory to save logs and checkpoints.",
    )
    parser.add_argument(
        "--case",
        type=str,
        default="A",
        choices=["A", "B", "C", "D"],
        help=(
            "Case A: single GPU; "
            "Case B: 2 GPU equal split; "
            "Case C: 2 GPU entropy-balanced; "
            "Case D: 2 GPU static ratio split (gpu0_ratio vs gpu1_ratio)."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (overrides config).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Per-GPU batch size (overrides config).",
    )
    parser.add_argument(
        "--base_channels",
        type=int,
        default=None,
        help="Base number of channels in UNet (overrides config).",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        nargs=3,
        metavar=("D", "H", "W"),
        default=None,
        help="Optional patch size for center crop/pad (D H W).",
    )
    parser.add_argument(
        "--static_ratio",
        type=float,
        default=None,
        help="Fraction of per-batch samples for GPU1 when using case D (0 < r < 1).",
    )
    parser.add_argument(
        "--no_amp",
        action="store_true",
        help="Disable mixed precision (AMP).",
    )

    return parser.parse_args()


def set_random_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()

    cfg = TrainConfig()
    cfg.data_root = args.data_root
    cfg.output_dir = args.output_dir
    cfg.case = ExperimentCase[args.case.upper()]

    if args.epochs is not None:
        cfg.num_epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.base_channels is not None:
        cfg.base_channels = args.base_channels
    if args.patch_size is not None:
        cfg.patch_size = tuple(args.patch_size)
    if args.no_amp:
        cfg.use_amp = False
    if args.static_ratio is not None:
        cfg.static_ratio = args.static_ratio

    # Enable cuDNN autotuner for faster convs when input sizes are stable
    torch.backends.cudnn.benchmark = True

    # Initialize DDP (populates cfg.distributed, cfg.rank, cfg.world_size, cfg.local_rank)
    init_distributed_mode(cfg)

    # Case A: force non-distributed (single GPU)
    if cfg.case == ExperimentCase.A:
        cfg.distributed = False
        cfg.world_size = 1
        cfg.rank = 0
        cfg.local_rank = 0

    # Set seeds (optionally add rank offset)
    set_random_seeds(cfg.seed + cfg.rank)

    if is_main_process():
        os.makedirs(cfg.output_dir, exist_ok=True)

    try:
        run_training(cfg)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
