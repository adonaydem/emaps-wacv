#!/usr/bin/env bash
python train_stage2.py \
  --dataset-config configs/stage2/dataset_config.json \
  --output-dir work_dirs/stage2 \
  --tinysam-ckpt /path/to/tinysam_42.3.pth \
  --stage1-ckpt /path/to/stage1_ib/checkpoint_best.pth \
  --mpg-tokens 2 \
  --epochs 20 \
  --batch-size 1 \
  --grad-accum-steps 2 \
  --warmup-ratio 0.05 \
  --w-occ 10 \
  --w-iou 1 \
  --auto-resume
