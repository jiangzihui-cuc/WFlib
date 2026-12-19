"""End-to-end smoke runner for the WFlib reproduction.

Stages:
  prepare : synthesize datasets + 81/9/10 split
  df      : DF        (DIR, 5000, 8 epoch)
  awf     : AWF       (DIR, 3000, 4 epoch)
  rf      : RF        (TAM, 1800, 16 epoch)  + gen_tam
  netclr  : NetCLR    (pretrain + finetune)
  holmes  : the 9-step Holmes pipeline + early-traffic curve (p=20..100)
  all     : prepare + df + awf + rf + netclr + holmes + summary
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
T0 = time.time()


def run(cmd):
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("OMP_NUM_THREADS", "6")
    print("\n$ " + " ".join(cmd), flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, text=True)
    print(f"  [exit={proc.returncode} {time.time() - t0:.1f}s]", flush=True)
    if proc.returncode != 0:
        raise SystemExit(f"stage failed: {' '.join(cmd)}")


def rm(*paths):
    for p in paths:
        p = os.path.join(ROOT, p)
        if os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
        elif os.path.exists(p):
            os.remove(p)


def prepare_one(name, classes, per_class):
    if not os.path.exists(os.path.join(ROOT, "datasets", f"{name}.npz")):
        run([PY, "exp/dataset_process/make_synthetic.py", "--name", name,
             "--classes", str(classes), "--per_class", str(per_class)])
    if not os.path.exists(os.path.join(ROOT, "datasets", name, "train.npz")):
        run([PY, "exp/dataset_process/dataset_split.py", "--dataset", name])


def prepare(args):
    prepare_one(args.dataset, args.classes, args.per_class)
    prepare_one(args.holmes_dataset, args.holmes_classes, args.holmes_per_class)


def df_stage(args):
    ds = args.dataset
    shutil.rmtree(os.path.join(ROOT, "checkpoints", ds, "DF"), ignore_errors=True)
    run([PY, "exp/train.py", "--dataset", ds, "--model", "DF", "--device", "cpu",
         "--feature", "DIR", "--seq_len", "5000",
         "--train_epochs", str(args.epochs), "--batch_size", "128",
         "--learning_rate", "2e-3", "--optimizer", "Adamax",
         "--eval_metrics", "Accuracy", "Precision", "Recall", "F1-score",
         "--save_metric", "F1-score", "--save_name", "max_f1"])
    run([PY, "exp/test.py", "--dataset", ds, "--model", "DF", "--device", "cpu",
         "--feature", "DIR", "--seq_len", "5000", "--batch_size", "256",
         "--eval_metrics", "Accuracy", "Precision", "Recall", "F1-score",
         "--load_name", "max_f1", "--result_file", "df_result"])


def awf_stage(args):
    ds = args.dataset
    shutil.rmtree(os.path.join(ROOT, "checkpoints", ds, "AWF"), ignore_errors=True)
    run([PY, "exp/train.py", "--dataset", ds, "--model", "AWF", "--device", "cpu",
         "--feature", "DIR", "--seq_len", "3000",
         "--train_epochs", str(args.small_epochs), "--batch_size", "256",
         "--learning_rate", "8e-4", "--optimizer", "RMSprop",
         "--eval_metrics", "Accuracy", "F1-score", "--save_metric", "F1-score",
         "--save_name", "max_f1"])
    run([PY, "exp/test.py", "--dataset", ds, "--model", "AWF", "--device", "cpu",
         "--feature", "DIR", "--seq_len", "3000", "--batch_size", "256",
         "--eval_metrics", "Accuracy", "F1-score", "--load_name", "max_f1",
         "--result_file", "awf_result"])


def rf_stage(args):
    ds = args.dataset
    shutil.rmtree(os.path.join(ROOT, "checkpoints", ds, "RF"), ignore_errors=True)
    for split in ("train", "valid", "test"):
        run([PY, "exp/dataset_process/gen_tam.py", "--dataset", ds, "--seq_len", "5000",
             "--in_file", split])
    run([PY, "exp/train.py", "--dataset", ds, "--model", "RF", "--device", "cpu",
         "--feature", "TAM", "--seq_len", "1800",
         "--train_file", "tam_train", "--valid_file", "tam_valid",
         "--train_epochs", str(args.long_epochs), "--batch_size", "200",
         "--learning_rate", "5e-4", "--optimizer", "Adam",
         "--eval_metrics", "Accuracy", "F1-score", "--save_metric", "F1-score",
         "--save_name", "max_f1"])
    run([PY, "exp/test.py", "--dataset", ds, "--model", "RF", "--device", "cpu",
         "--feature", "TAM", "--seq_len", "1800", "--test_file", "tam_test",
         "--batch_size", "256", "--eval_metrics", "Accuracy", "F1-score",
         "--load_name", "max_f1", "--result_file", "rf_result"])


def netclr_stage(args):
    ds = args.dataset
    shutil.rmtree(os.path.join(ROOT, "checkpoints", ds, "NetCLR"), ignore_errors=True)
    run([PY, "exp/pretrain.py", "--dataset", ds, "--device", "cpu",
         "--train_epochs", str(args.pretrain_epochs), "--batch_size", "64",
         "--learning_rate", "3e-4", "--save_name", "pretrain"])
    run([PY, "exp/train.py", "--dataset", ds, "--model", "NetCLR", "--device", "cpu",
         "--feature", "DIR", "--seq_len", "5000",
         "--train_epochs", str(args.small_epochs), "--batch_size", "64",
         "--learning_rate", "3e-4", "--optimizer", "Adam",
         "--load_file", os.path.join("checkpoints", ds, "NetCLR", "pretrain.pth"),
         "--eval_metrics", "Accuracy", "F1-score", "--save_metric", "Accuracy",
         "--save_name", "max_f1"])
    run([PY, "exp/test.py", "--dataset", ds, "--model", "NetCLR", "--device", "cpu",
         "--feature", "DIR", "--seq_len", "5000",
         "--eval_metrics", "Accuracy", "F1-score", "--load_name", "max_f1",
         "--result_file", "netclr_result"])


def holmes_stage(args):
    ds = args.holmes_dataset
    ckp = os.path.join(ROOT, "checkpoints", ds)
    for name in ("RF", "Holmes"):
        shutil.rmtree(os.path.join(ckp, name), ignore_errors=True)
    for f in ("temporal_train", "temporal_valid", "taf_aug_train", "taf_aug_valid", "taf_test",
              "aug_train", "aug_valid"):
        rm(os.path.join("datasets", ds, f + ".npz"))

    run([PY, "exp/data_analysis/temporal_extractor.py", "--dataset", ds, "--seq_len", "10000",
         "--in_file", "train"])
    run([PY, "exp/data_analysis/temporal_extractor.py", "--dataset", ds, "--seq_len", "10000",
         "--in_file", "valid"])
    run([PY, "exp/train.py", "--dataset", ds, "--model", "RF", "--device", "cpu",
         "--feature", "TAM", "--seq_len", "1000",
         "--train_file", "temporal_train", "--valid_file", "temporal_valid",
         "--train_epochs", "4", "--batch_size", "64",
         "--learning_rate", "5e-4", "--optimizer", "Adam",
         "--eval_metrics", "Accuracy", "F1-score", "--save_metric", "F1-score",
         "--save_name", "temporal"])
    run([PY, "exp/data_analysis/feature_attr.py", "--dataset", ds, "--model", "RF",
         "--device", "cpu", "--attr_method", "DeepLiftShap", "--in_file", "temporal_train",
         "--feature", "TAM", "--seq_len", "1000", "--save_name", "temporal"])
    run([PY, "exp/dataset_process/data_augmentation.py", "--dataset", ds, "--model", "RF",
         "--in_file", "train", "--attr_method", "DeepLiftShap"])
    run([PY, "exp/dataset_process/data_augmentation.py", "--dataset", ds, "--model", "RF",
         "--in_file", "valid", "--attr_method", "DeepLiftShap"])
    for f in ("aug_train", "aug_valid", "test"):
        run([PY, "exp/dataset_process/gen_taf.py", "--dataset", ds, "--seq_len", "10000",
             "--in_file", f])
    run([PY, "exp/train.py", "--dataset", ds, "--model", "Holmes", "--device", "cpu",
         "--feature", "TAF", "--seq_len", "2000",
         "--train_file", "taf_aug_train", "--valid_file", "taf_aug_valid",
         "--train_epochs", str(args.epochs), "--batch_size", "32",
         "--learning_rate", "5e-4", "--optimizer", "AdamW", "--loss", "SupConLoss",
         "--eval_metrics", "Accuracy", "F1-score", "--save_metric", "F1-score",
         "--save_name", "max_f1"])
    run([PY, "exp/data_analysis/spatial_analysis.py", "--dataset", ds, "--model", "Holmes",
         "--device", "cpu", "--feature", "TAF", "--seq_len", "2000",
         "--valid_file", "taf_aug_valid", "--save_name", "max_f1"])
    run([PY, "exp/test.py", "--dataset", ds, "--model", "Holmes", "--device", "cpu",
         "--feature", "TAF", "--seq_len", "2000", "--valid_file", "taf_aug_valid",
         "--test_file", "taf_test", "--eval_method", "Holmes", "--scenario", "Closed-world",
         "--eval_metrics", "Accuracy", "F1-score", "--load_name", "max_f1",
         "--result_file", "holmes_p100"])

    run([PY, "exp/dataset_process/gen_early_traffic.py", "--dataset", ds])
    for p in range(20, 101, 10):
        run([PY, "exp/dataset_process/gen_taf.py", "--dataset", ds, "--seq_len", "10000",
             "--in_file", f"test_p{p}"])
        run([PY, "exp/test.py", "--dataset", ds, "--model", "Holmes", "--device", "cpu",
             "--feature", "TAF", "--seq_len", "2000", "--valid_file", "taf_aug_valid",
             "--test_file", f"taf_test_p{p}", "--eval_method", "Holmes",
             "--scenario", "Closed-world", "--eval_metrics", "Accuracy", "F1-score",
             "--load_name", "max_f1", "--result_file", f"holmes_p{p}"])


def summary():
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "logs", "*", "*", "*.json"))):
        rel = os.path.relpath(path, os.path.join(ROOT, "logs")).split(os.sep)
        dataset, model, fname = rel[0], rel[1], os.path.splitext(rel[2])[0]
        with open(path) as fp:
            rows.append({"dataset": dataset, "model": model, "result": fname,
                         "metrics": json.load(fp)})

    lines = ["", "=" * 78, "SUMMARY (all metrics read back from logs/*/*/*.json)", "=" * 78]
    lines.append(f"{'dataset':16s} {'model':10s} {'result':12s} metrics")
    lines.append("-" * 78)
    for r in rows:
        met = "  ".join(f"{k}={v}" for k, v in r["metrics"].items())
        lines.append(f"{r['dataset']:16s} {r['model']:10s} {r['result']:12s} {met}")
    text = "\n".join(lines)
    print(text, flush=True)

    with open(os.path.join(ROOT, "logs", "results_summary.json"), "w") as fp:
        json.dump(rows, fp, indent=2)
    with open(os.path.join(ROOT, "logs", "results_summary.md"), "w", encoding="utf-8") as fp:
        fp.write("# WFlib reproduction - run summary\n\n")
        fp.write(f"total wall time: {time.time() - T0:.0f}s\n\n")
        fp.write("| dataset | model | result | metrics |\n|---|---|---|---|\n")
        for r in rows:
            met = ", ".join(f"{k}={v}" for k, v in r["metrics"].items())
            fp.write(f"| {r['dataset']} | {r['model']} | {r['result']} | {met} |\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all",
                        choices=["prepare", "df", "awf", "rf", "netclr", "holmes", "all"])
    parser.add_argument("--dataset", default="synthetic")
    parser.add_argument("--classes", type=int, default=10)
    parser.add_argument("--per_class", type=int, default=180)
    parser.add_argument("--holmes_dataset", default="synthetic_small")
    parser.add_argument("--holmes_classes", type=int, default=6)
    parser.add_argument("--holmes_per_class", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--small_epochs", type=int, default=4)
    parser.add_argument("--long_epochs", type=int, default=16)
    parser.add_argument("--pretrain_epochs", type=int, default=2)
    args = parser.parse_args()

    if args.stage in ("prepare", "df", "awf", "rf", "netclr", "all"):
        prepare_one(args.dataset, args.classes, args.per_class)
    if args.stage in ("holmes", "all"):
        prepare_one(args.holmes_dataset, args.holmes_classes, args.holmes_per_class)

    if args.stage in ("df", "all"):
        df_stage(args)
    if args.stage in ("awf", "all"):
        awf_stage(args)
    if args.stage in ("rf", "all"):
        rf_stage(args)
    if args.stage in ("netclr", "all"):
        netclr_stage(args)
    if args.stage in ("holmes", "all"):
        holmes_stage(args)

    if args.stage == "all":
        summary()
    print(f"\n[done in {time.time() - T0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
