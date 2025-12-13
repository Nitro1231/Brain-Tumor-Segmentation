# src/config.py

from enum import Enum
from dataclasses import dataclass
from typing import Optional, Tuple


class ExperimentCase(Enum):
    A = 'A'  # single GPU
    B = 'B'  # 2-GPU, naive equal split (standard DistributedSampler)
    C = 'C'  # 2-GPU, entropy-balanced split
    D = 'D'  # 2-GPU, static ratio split (gpu0_ratio vs gpu1_ratio)


@dataclass
class TrainConfig:
    data_root: str = '.data/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData'
    output_dir: str = './outputs/'

    # Training hyperparameters
    num_epochs: int = 64
    train_split: float = 0.8
    seed: int = 42

    # Model
    in_channels: int = 4        # flair, t1ce, t1, t2
    num_classes: int = 4        # {0: background, 1: NCR/NET, 2: ED, 3: ET (label 4 remapped to 3)}
    base_channels: int = 32

    # Optimization
    batch_size: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    num_workers: int = 4
    use_amp: bool = True        # mixed-precision training

    # Experiment case selection
    case: ExperimentCase = ExperimentCase.A
    # For case D: fraction of per-batch workload assigned to rank 0 (GPU0)
    static_ratio: float = 0.5

    # Preprocessing
    normalize_per_channel: bool = True

    # Patch size (D, H, W) for center crop/pad.
    patch_size: Optional[Tuple[int, int, int]] = (128, 128, 128)

    # Distributed runtime (populated at runtime)
    world_size: int = 1
    rank: int = 0
    local_rank: int = 0
    distributed: bool = False
