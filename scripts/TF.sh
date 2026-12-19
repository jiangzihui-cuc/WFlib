#!/bin/bash
set -e
dataset=${1:-CW}

python -u exp/train.py --dataset ${dataset} --model TF --device cpu \
  --feature DIR --seq_len 5000 --train_epochs 30 --batch_size 512 \
  --learning_rate 1e-4 --optimizer Adam --loss TripletMarginLoss \
  --eval_metrics Accuracy F1-score --save_metric F1-score --save_name max_f1
python -u exp/test.py --dataset ${dataset} --model TF --device cpu \
  --feature DIR --seq_len 5000 --batch_size 256 --eval_method kNN \
  --eval_metrics Accuracy F1-score --load_name max_f1
