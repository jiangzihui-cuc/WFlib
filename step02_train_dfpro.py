"""STEP 02 — DFPro 训练（合成数据 10 类，约 3 分钟）"""
from _vscode_step import run

run("exp", "train.py", args=[
    "--dataset", "synthetic", "--model", "DFPro", "--epochs", "8",
    "--batch_size", "128", "--lr", "2e-3", "--trunc_prob", "0.5", "--ema", "0.999",
])
