#!/bin/bash

# bash run_all_cases.sh
# nohup bash run_all_cases.sh > run_all_cases.log 2>&1 &
# disown
# exit

set -e  # Exit on error

# Configuration variables
DATA_ROOT=".data/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData"
EPOCHS=64
BATCH_SIZE=6

echo "=========================================="
echo "Running all three cases sequentially"
echo "=========================================="
echo ""

# Case B: 2 GPUs with equal data split
echo "=========================================="
echo "Starting Case B (2 GPUs, equal split)"
echo "=========================================="
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
    -m src.main \
    --data_root "$DATA_ROOT" \
    --output_dir ./outputs/caseB \
    --case B \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE"

echo ""
echo "Case B completed successfully!"
echo ""

# Case C: 2 GPUs with entropy-balanced split
echo "=========================================="
echo "Starting Case C (2 GPUs, entropy-balanced split)"
echo "=========================================="
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
    -m src.main \
    --data_root "$DATA_ROOT" \
    --output_dir ./outputs/caseC \
    --case C \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE"

echo ""
echo "Case C completed successfully!"
echo ""

# Case A: single GPU, no DDP
echo "=========================================="
echo "Starting Case A (single GPU, no DDP)"
echo "=========================================="
CUDA_VISIBLE_DEVICES=0 python -m src.main \
    --data_root "$DATA_ROOT" \
    --output_dir ./outputs/caseA \
    --case A \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE"

echo ""
echo "Case A completed successfully!"
echo ""

echo "=========================================="
echo "All cases completed successfully!"
echo "=========================================="

