"""Create report and plots from the completed synthetic benchmark."""
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


data = json.loads(Path("synthetic_results.json").read_text(encoding="utf8"))
ps = data["ps"]
names = ["HolmesBase", "HolmesPro", "NoAttention", "NoMask", "LinearHead", "DFBase", "DFPro"]
groups = {n: sorted([r for r in data["rows"] if r["name"] == n], key=lambda r: r["seed"])
          for n in names}
for rows in groups.values():
    assert [r["seed"] for r in rows] == [2024, 2025, 2026]
    for r in rows:
        assert len(r["curve"]) == len(ps) == 9
        assert [a for a, f in r["curve"]] == r["policy"]["per_p_accuracy"]
        assert r["epoch"] == r["valid"].index(max(r["valid"])) + 1
        assert all(0 <= v <= 1 for pair in r["curve"] for v in pair)


def avg(rows, index, metric=0):
    return mean(r["curve"][index][metric] for r in rows) * 100


def spread(values):
    return f"{mean(values)*100:.2f} ± {stdev(values)*100:.2f}"


lines = [
    "# 合成数据验证：基线、消融与计算开销", "",
    "6 类闭集，测试集 240 条，每类 40 条。数字为三个训练种子的均值，± 表示样本标准差。"
    "三次使用同一测试集，波动只反映训练随机性。准确率和宏 F1 均按百分数列出。",
    "", "![分段准确率和宏 F1](synthetic_curves.png)", "",
    "## 完整输入与计算成本", "",
    "| 模型 | 准确率 | 宏 F1 | 参数量 | 训练含验证（秒） | 批推理（毫秒/条） |",
    "|---|---:|---:|---:|---:|---:|",
]
for name, rows in groups.items():
    acc, f1 = [spread([r["curve"][-1][i] for r in rows]) for i in (0, 1)]
    lines.append(f"| {name} | {acc} | {f1} | {rows[0]['params']:,} | "
                 f"{mean(r['train_s'] for r in rows):.2f} | {mean(r['ms'] for r in rows):.4f} |")

lines += ["", "## 配对差值（前者减后者，百分点）", "",
          "| 对比 | 20% 准确率 | 50% 准确率 | 100% 准确率 | 100% 宏 F1 |",
          "|---|---:|---:|---:|---:|"]
for left, right in [("HolmesPro", n) for n in ("HolmesBase", *names[2:5])] + [("DFPro", "DFBase")]:
    pairs = list(zip(groups[left], groups[right]))
    delta = [spread([a["curve"][i][j] - b["curve"][i][j] for a, b in pairs])
             for i, j in ((0, 0), (3, 0), (-1, 0), (-1, 1))]
    lines.append(f"| {left} − {right} | " + " | ".join(delta) + " |")

fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True, layout="constrained")
for j, label in enumerate(["Accuracy", "Macro F1"]):
    lines += ["", f"## {label}（%）", "", "| 模型 | " + " | ".join(f"{p}%" for p in ps) + " |",
              "|---|" + "---:|" * len(ps)]
    for name, rows in groups.items():
        ys = [avg(rows, i, j) for i in range(len(ps))]
        lines.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in ys) + " |")
        for col, subset in enumerate(([names[0], names[1], *names[5:]], names[1:5])):
            if name in subset:
                ax = axes[j, col]
                ax.plot(ps, ys, marker="o", markersize=4, label=name)
                ax.set(xticks=ps, ylim=(0, 101), ylabel=label + " (%)")
                ax.grid(alpha=.2)
                ax.legend(fontsize=8)
                if j:
                    ax.set_xlabel("Elapsed fraction of synthetic trace (%)")
axes[0, 0].set_title("Baselines and full models")
axes[0, 1].set_title("HolmesPro ablations")
fig.savefig("synthetic_curves.png", dpi=175)

lines += ["", "## 离线早停模拟（%）", "",
          "按时间从早到晚，首次最大概率达到 0.9 时选取预测，否则使用完整输入。"
          "各模型分数未经统一校准，观测比例不代表实测延迟。", "",
          "| 模型 | 准确率 | 平均观测比例 | 提前退出比例 |", "|---|---:|---:|---:|"]
for name, rows in groups.items():
    values = [mean(r["policy"][k] for r in rows) * 100
              for k in ("accuracy", "mean_observed_ratio", "early_exit_rate")]
    lines.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in values) + " |")

lines += ["", "## 方法与边界", "",
          "- 数据由 `exp/make_synthetic.py` 的 `gen_monitored` 生成，固定数据种子 2024，"
          "训练/验证/测试为 600/120/240 条，检查原始序列无重复。训练种子为 2024、2025、2026。",
          "- 依 `repro` 中 `gen_early_traffic.py` 的时间定义，保留绝对时间戳不超过末包时间乘观测比例的部分，"
          "再分别计算 DIR 和 TAF。实际总时长在离线评估中已知。训练统一用完整样本，未验证截断增强。",
          "- 每次训练 10 轮，每批 40 条，按验证准确率首次最高选取权重。AdamW，Holmes 系列学习率 0.0005，"
          "DF 系列 0.002。HolmesBase 使用监督对比损失和训练集余弦最近类中心；HolmesPro 及消融使用交叉熵与 0.5 倍监督对比损失。"
          "DF 系列使用交叉熵。基线来自 optimized 分支，未重跑原论文全流程。",
          "- NoAttention 用掩码均值替换注意力；NoMask 将掩码全置一；LinearHead 用普通线性层替换整个原型分类头。"
          "各项仅在 HolmesPro 上单独改动。完整模型与基线之间同时改变了多个因素。",
          f"- 环境：{data['device']}，PyTorch {data['torch']}，NumPy {data['numpy']}。"
          "训练计时含验证和最佳权重复制，不含预处理。推理使用已在设备上的完整测试集，"
          "每次分 6 批，预热后取 10 次中位数并除以样本数；不含特征提取。固定运行顺序，耗时受缓存和设备负载影响。",
          "- 本实验不含真实站点或未知类别，无法推断真实场景的收益、开集误报率或跨数据集泛化。",
          "", "## 独立检查", "",
          "`selftest.py` 的 7 项检查均通过。其中 mask 检查只证明改变掩码会影响输出，不能证明任意填充下输出不变。",
          "以 `repro` 的 `0a393e5` 为参照，按顺序复制相同权重和缓冲区（DF 62 个张量，Holmes 96 个）。"
          "在 CPU 评估模式下，每个模型测试 4 条输入，覆盖全零、部分填充和随机输入，最大绝对误差均为 0。"
          "检查仅涉及前向计算。Holmes 的部分残差投影初始化与复现版不同。",
          "", "## 复现", "", "在仓库根目录安装 `requirements.txt` 和 `matplotlib` 后执行。"
          "第二项检查需要本地 Git 历史包含 `repro` 的 `0a393e5`。", "",
          "```bash", "python selftest.py", "python check_baselines.py",
          "python validate_synthetic.py", "python summarize_synthetic.py", "```", "",
          "逐次验证曲线、选中轮次、测试指标及耗时见 [原始记录](synthetic_results.json)。GPU 运算和耗时可能有波动。"]
Path("VALIDATION.md").write_text("\n".join(lines) + "\n", encoding="utf8")
