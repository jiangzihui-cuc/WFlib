"""STEP 08 — 早期决策（anytime）曲线（约 40 秒）"""
import os

from _vscode_step import ROOT, run

run("exp", "eval_anytime.py", args=[
    "--checkpoint", os.path.join(ROOT, "runs", "holmes_demo", "HolmesPro", "pro.pt"),
    "--scenario", "open",
])
