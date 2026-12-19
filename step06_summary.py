"""STEP 06 — 打印已有完整基准的文字汇总（约 1 秒）"""
import os

from _vscode_step import ROOT

print("=" * 70)
print("STEP 06 | 之前完整基准的汇总（logs/results_summary.md）")
print("=" * 70)
with open(os.path.join(ROOT, "logs", "results_summary.md"), encoding="utf-8") as fp:
    print(fp.read())
