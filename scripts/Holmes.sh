#!/bin/bash
# The 9-step Holmes pipeline (upstream scripts/Holmes.sh equivalent).
set -e
dataset=${1:-CW}

python -u exp/data_analysis/temporal_extractor.py --dataset ${dataset} --seq_len 10000 --in_file train
python -u exp/data_analysis/temporal_extractor.py --dataset ${dataset} --seq_len 10000 --in_file valid

python -u exp/train.py --dataset ${dataset} --model RF --device cpu \
  --feature TAM --seq_len 1000 --train_file temporal_train --valid_file temporal_valid \
  --train_epochs 30 --batch_size 200 --learning_rate 5e-4 --optimizer Adam \
  --eval_metrics Accuracy F1-score --save_metric F1-score --save_name temporal

python -u exp/data_analysis/feature_attr.py --dataset ${dataset} --model RF --device cpu \
  --attr_method DeepLiftShap --in_file temporal_valid --feature TAM --seq_len 1000 --save_name temporal

python -u exp/dataset_process/data_augmentation.py --dataset ${dataset} --model RF --in_file train
python -u exp/dataset_process/data_augmentation.py --dataset ${dataset} --model RF --in_file valid

for f in aug_train aug_valid test; do
  python -u exp/dataset_process/gen_taf.py --dataset ${dataset} --seq_len 10000 --in_file ${f}
done

python -u exp/train.py --dataset ${dataset} --model Holmes --device cpu \
  --feature TAF --seq_len 2000 --train_file taf_aug_train --valid_file taf_aug_valid \
  --train_epochs 30 --batch_size 256 --learning_rate 5e-4 --optimizer AdamW --loss SupConLoss \
  --eval_metrics Accuracy F1-score --save_metric F1-score --save_name max_f1

python -u exp/data_analysis/spatial_analysis.py --dataset ${dataset} --model Holmes --device cpu \
  --feature TAF --seq_len 2000 --valid_file taf_aug_valid --save_name max_f1

python -u exp/dataset_process/gen_early_traffic.py --dataset ${dataset}
for percent in 20 30 40 50 60 70 80 90 100; do
  python -u exp/dataset_process/gen_taf.py --dataset ${dataset} --seq_len 10000 --in_file test_p${percent}
  python -u exp/test.py --dataset ${dataset} --model Holmes --device cpu \
    --feature TAF --seq_len 2000 --valid_file taf_aug_valid --test_file taf_test_p${percent} \
    --eval_method Holmes --scenario Closed-world --batch_size 256 \
    --eval_metrics Accuracy F1-score --load_name max_f1 --result_file test_p${percent}
done
