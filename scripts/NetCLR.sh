#!/bin/bash
set -e

python -u exp/pretrain.py --dataset NCDrift_sup --device cpu --train_epochs 100 \
  --batch_size 256 --learning_rate 3e-4 --optimizer Adam --save_name pretrain

python -u exp/train.py --dataset NCDrift_inf --model NetCLR --device cpu \
  --feature DIR --seq_len 5000 --train_epochs 30 --batch_size 256 \
  --learning_rate 3e-4 --optimizer Adam \
  --load_file checkpoints/NCDrift_sup/NetCLR/pretrain.pth \
  --eval_metrics Accuracy F1-score --save_metric Accuracy --save_name max_f1
