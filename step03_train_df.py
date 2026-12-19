"""STEP 03 — DF 训练（DIR, 5000, 8 epoch，约 3.5 分钟）"""
import os

from _vscode_step import ROOT, run

demo_ckpt = os.path.join(ROOT, "checkpoints", "synthetic", "DF", "demo.pth")
if os.path.exists(demo_ckpt):
    os.remove(demo_ckpt)

run("exp", "train.py", args=[
    "--dataset", "synthetic", "--model", "DF", "--device", "cpu",
    "--feature", "DIR", "--seq_len", "5000", "--train_epochs", "8",
    "--batch_size", "128", "--learning_rate", "2e-3", "--optimizer", "Adamax",
    "--eval_metrics", "Accuracy", "Precision", "Recall", "F1-score",
    "--save_metric", "F1-score", "--save_name", "demo",
])
