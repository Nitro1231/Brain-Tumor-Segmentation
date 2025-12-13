# Brain-Tumor-Segmentation
Brain Tumor Segmentation using Attention U-Net

Supports:
- Case A: single GPU (no DDP)
- Case B: 2 GPUs with equal data split (DistributedSampler)
- Case C: 2 GPUs with entropy-balanced data split (EntropyDistributedSampler)
- Case D: 2 GPUs with static ratio data split and asymmetric per-rank batch sizes (ratio applies to GPU1).

Usage examples (from project root):

Case A (single GPU, no DDP):
```
CUDA_VISIBLE_DEVICES=0 python -m src.main \
    --data_root .data/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData \
    --output_dir ./outputs/caseA \
    --case A \
    --epochs 64 \
    --batch_size 6
```

Case B (2 GPUs, equal split):
```
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
    -m src.main \
    --data_root .data/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData \
    --output_dir ./outputs/caseB \
    --case B \
    --epochs 64 \
    --batch_size 6
```

Case C (2 GPUs, entropy-balanced split):
```
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
    -m src.main \
    --data_root .data/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData \
    --output_dir ./outputs/caseC \
    --case C \
    --epochs 64 \
    --batch_size 6
```

Case D (2 GPUs, static ratio split — ratio applies to GPU0 per-batch share):
```
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
    -m src.main \
    --data_root .data/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData \
    --output_dir ./outputs/caseD \
    --case D \
    --static_ratio 0.2 \
    --epochs 64 \
    --batch_size 6
```
# GPU0 gets ~30% of each batch, GPU1 ~70%

Per-batch idle time (time that one GPU waits for another GPU during batch processing) is automatically measured and saved to per-rank TSV files (`idle_time_rank0.tsv`, `idle_time_rank1.tsv`, etc.) in the output directory. This is particularly useful for Case D where workloads are imbalanced (e.g., GPU0 gets 30% and GPU1 gets 70% of each batch).


NCCL_DEBUG=INFO TORCH_DISTRIBUTED_DEBUG=DETAIL CUDA_LAUNCH_BLOCKING=1 \
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
    -m src.main \
    --data_root .data/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData \
    --output_dir ./outputs/caseD \
    --case D \
    --static_ratio 0.3 \
    --epochs 4 \
    --batch_size 6