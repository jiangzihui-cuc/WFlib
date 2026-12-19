"""Render the run summary (logs/results_summary.json) into a PNG figure."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    with open(os.path.join(ROOT, "logs", "results_summary.json")) as fp:
        rows = json.load(fp)

    model_rows = [r for r in rows if r["model"] != "Holmes" and "Accuracy" in r["metrics"]]
    holmes = {int(r["result"].split("_p")[1]): r["metrics"] for r in rows
              if r["model"] == "Holmes" and "_p" in r["result"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1, 1.1]})

    names = [r["model"] for r in model_rows]
    acc = [r["metrics"]["Accuracy"] for r in model_rows]
    f1 = [r["metrics"].get("F1-score", 0) for r in model_rows]
    x = range(len(names))
    w = 0.38
    b1 = ax1.bar([i - w / 2 for i in x], acc, w, label="Accuracy", color="#3b6ea5")
    b2 = ax1.bar([i + w / 2 for i in x], f1, w, label="F1-score", color="#d98b3a")
    for bars in (b1, b2):
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                     f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    ax1.axhline(0.1, ls="--", lw=1, color="grey", label="随机猜测 0.10")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(names)
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("测试集指标")
    ax1.set_title("单标签模型（合成数据，10 类）", fontsize=11)
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    ps = sorted(holmes)
    acc_h = [holmes[p]["Accuracy"] for p in ps]
    f1_h = [holmes[p]["F1-score"] for p in ps]
    ax2.plot(ps, acc_h, "o-", color="#3b6ea5", label="Accuracy")
    ax2.plot(ps, f1_h, "s--", color="#d98b3a", label="F1-score")
    for p, a in zip(ps, acc_h):
        ax2.annotate(f"{a:.2f}", (p, a), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=7)
    ax2.axhline(1 / 6, ls="--", lw=1, color="grey", label="随机猜测 0.167")
    ax2.set_xticks(ps)
    ax2.set_ylim(0, 1.0)
    ax2.set_xlabel("页面加载比例 p (%)")
    ax2.set_ylabel("测试集指标")
    ax2.set_title("Holmes 早期流量曲线（6 类，TAF + SupCon）", fontsize=11)
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(alpha=0.25)

    fig.suptitle("WFlib 复现运行结果（CPU，合成数据）", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_dir = os.path.join(ROOT, "logs", "figures")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "summary.png")
    fig.savefig(out, dpi=150)
    print("saved", out)
    try:
        os.startfile(out)  # Windows：生成后自动弹出图片
    except Exception as exc:  # noqa: BLE001
        print("auto-open failed:", exc)


if __name__ == "__main__":
    main()
