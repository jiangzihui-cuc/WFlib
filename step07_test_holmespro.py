"""STEP 07 — HolmesPro 开世界测试 + 标定（约 15 秒）"""
import os

from _vscode_step import ROOT, run

run("exp", "test.py", args=[
    "--checkpoint", os.path.join(ROOT, "runs", "holmes_demo", "HolmesPro", "pro.pt"),
    "--scenario", "open", "--calibrate",
])
