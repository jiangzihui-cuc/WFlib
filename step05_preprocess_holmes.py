"""STEP 05 — 生成 TAF 特征（约 15 秒）"""
from _vscode_step import run

run("exp", "preprocess.py", args=[
    "--dataset", "holmes_demo", "--splits", "train", "valid", "test",
])
