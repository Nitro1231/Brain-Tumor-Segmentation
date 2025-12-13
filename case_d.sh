# nohup bash case_d.sh > case_d.log 2>&1 &
# disown
# exit

CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
    -m src.main \
    --data_root .data/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData \
    --output_dir ./outputs/caseD \
    --case D \
    --static_ratio 0.1 \
    --epochs 64 \
    --batch_size 6
