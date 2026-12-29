#!/usr/bin/env bash
python train_stage1.py \
  --dataset-config configs/stage1/dataset_config.json \
  --output-dir work_dirs/stage1_ib \
  --tinysam-ckpt /path/to/tinysam_42.3.pth \
  --resume /path/to/stage1_ia/checkpoint_latest.pth \
  --reset-optim \
  --epochs 20 \
  --batch-size 16 \
  --lr 3e-4 \
  --sam-train-layers 2 3 \
  --train-mask-decoder \
  --weight-decay 0.01 \
  --warmup-ratio 0.05 \
  --l1-weight 10 \
  --use-contrastive \
  --intermediate-weight 0.1 \
  --coral-weight 0 \
  --lambda-m 1 \
  --val-every 2
