"""STEP 04 — DF 测试（期望 Accuracy 0.8444，约 6 秒）"""
from _vscode_step import run

run("exp", "test.py", args=[
    "--dataset", "synthetic", "--model", "DF", "--device", "cpu",
    "--feature", "DIR", "--seq_len", "5000", "--batch_size", "256",
    "--eval_metrics", "Accuracy", "Precision", "Recall", "F1-score",
    "--load_name", "demo",
])
