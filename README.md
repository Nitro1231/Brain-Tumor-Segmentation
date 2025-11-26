# Brain-Tumor-Segmentation
Brain Tumor Segmentation using Attention U-Net

Supports:
- Case A: single GPU (no DDP)
- Case B: 2 GPUs with equal data split (DistributedSampler)
- Case C: 2 GPUs with entropy-balanced data split (EntropyDistributedSampler)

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