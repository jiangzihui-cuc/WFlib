"""STEP 09 — 汇总 runs/ 下所有训练/测试/anytime 结果（约 1 秒）"""
import json
import os

from _vscode_step import ROOT

print("=" * 70)
print("STEP 09 | 结果汇总")
print("=" * 70)

for dirpath, _, filenames in sorted(os.walk(os.path.join(ROOT, "runs"))):
    for name in sorted(filenames):
        if not name.endswith(".json"):
            continue
        path = os.path.join(dirpath, name)
        rel = os.path.relpath(path, ROOT)
        try:
            with open(path, encoding="utf-8") as fp:
                data = json.load(fp)
        except Exception as exc:  # noqa: BLE001
            print(f"[skip ] {rel} ({exc})")
            continue
        if "history" in data:
            print(f"[train ] {rel}  best={data.get('best')}  best_epoch={data.get('best_epoch')}  "
                  f"time={data.get('total_time_s')}s")
        elif "policy" in data:
            p = data["policy"]
            print(f"[anytime] {rel}  accuracy={p['accuracy']}  "
                  f"mean_observed={p['mean_observed_ratio']}  early_exit={p['early_exit_rate']}")
        elif "accuracy" in data:
            keys = ["accuracy", "f1_macro", "precision_macro", "recall_macro", "p_min",
                    "ece", "ece_calibrated", "temperature", "r_precision",
                    "tpr_at_fpr", "open_threshold"]
            line = "  ".join(f"{k}={data[k]}" for k in keys if data.get(k) is not None)
            print(f"[test  ] {rel}  {line}")

print("=" * 70)
