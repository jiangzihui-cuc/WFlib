"""STEP 01 — 生成合成数据 + 81/9/10 划分（约 5 秒）"""
from _vscode_step import run

run("exp", "dataset_process", "make_synthetic.py", args=[
    "--name", "synthetic", "--classes", "10", "--per_class", "180",
])
run("exp", "dataset_process", "dataset_split.py", args=["--dataset", "synthetic"])
