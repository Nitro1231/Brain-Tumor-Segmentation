# src/distribute.py

import os
import math
import torch
import numpy as np
import torch.distributed as dist
from typing import List, Optional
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

    torch.cuda.set_device(cfg.local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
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
