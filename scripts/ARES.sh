#!/bin/bash
set -e
dataset=${1:-Closed_2tab}

for split in train valid test; do
  python -u exp/dataset_process/gen_mtaf.py --dataset ${dataset} --seq_len 10000 --in_file ${split}
done
python -u exp/train.py --dataset ${dataset} --model ARES --device cpu \
  --feature MTAF --seq_len 8000 --train_file mtaf_train --valid_file mtaf_valid \
  --train_epochs 30 --batch_size 512 --learning_rate 2e-3 --optimizer AdamW --lradj StepLR \
  --eval_metrics Accuracy Precision Recall F1-score --save_metric F1-score --save_name max_f1
