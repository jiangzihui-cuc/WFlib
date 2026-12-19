"""STEP 04 — 生成开世界数据 holmes_demo（10 类 + 1 open，约 2 秒）"""
from _vscode_step import run

run("exp", "make_synthetic.py", args=[
    "--name", "holmes_demo", "--classes", "10", "--per-class", "60",
    "--open-world", "--open-per-class", "6",
])
