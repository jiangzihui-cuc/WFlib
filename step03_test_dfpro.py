"""STEP 03 — DFPro 测试（closed-world + TTA，约 10 秒）"""
import os

from _vscode_step import ROOT, run

run("exp", "test.py", args=[
    "--checkpoint", os.path.join(ROOT, "runs", "synthetic", "DFPro", "pro.pt"),
    "--scenario", "closed", "--tta", "2",
])
