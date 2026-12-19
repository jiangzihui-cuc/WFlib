"""STEP 06 — HolmesPro 训练（开世界，约 5 分钟）"""
from _vscode_step import run

run("exp", "train.py", args=[
    "--dataset", "holmes_demo", "--model", "HolmesPro",
    "--epochs", "6", "--batch_size", "32", "--lr", "5e-4",
])
