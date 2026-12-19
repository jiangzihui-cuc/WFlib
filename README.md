# WFlib-Pro：可执行的改进版

> 分支：`optimized`（优化代码）。复现代码位于 `repro` 分支。

本分支以 `repro` 为基线，包含 DF、Holmes 两组模型及其改进实现。
目标不是“再复现一次”，而是解决复现过程中确认的四个问题，并把 Holmes 的“早期 + 开集”思路做成可用的工程形态。

> 课程实验见 [合成数据验证报告](VALIDATION.md)。`python selftest.py` 检查基本功能；
> `python check_baselines.py` 使用本地 Git 历史中的复现代码，检查同权重时的前向输出。

### 本次验证结论

6 类合成闭集，固定 240 条测试样本，7 组模型各训练 3 次。以下是这次实验的均值：

- **DFPro** 参数量减少 56.5%，完整输入准确率从 93.47% 升至 94.86%。批推理耗时从 0.3113 增至 0.6629 毫秒/条。模型更小，但本机推理更慢。
- **HolmesPro** 在 50%、60%、70% 观测时的准确率分别高出基线 4.72、6.11、3.61 个百分点。完整输入时为 80.00%，低于基线的 80.97%。20% 时接近随机猜测。
- **消融**：完整输入时，去掉时间注意力后平均准确率下降 3.61 个百分点；掩码与原型头的收益在三次训练之间波动较大。
- **早停失败**：固定阈值 0.9 时，HolmesPro 提前退出比例为 99.86%，准确率只有 16.81%。本次实验不支持可靠早停的结论。

这些数据只覆盖本次合成闭集实验。下文的开集标定和在线截断功能未纳入本次对照。

---

## 1. 改了什么

### A. 正确性（复现时踩到的坑）

| 问题 | 原实现 | 本版修复 | 位置 |
|---|---|---|---|
| **DT2 双通道错位一个包** | `dir[i]=sign(x[i])` 而 `time[i]=|x[i+1]|-|x[i]|` | `time[0]=|x[0]|, time[i]=|x[i]|-|x[i-1]|` | `wflib_pro/data.py::to_feature` |
| **测试集推 num_classes** | `test.py` 用 `len(unique(test_y))`，缺类即崩 | checkpoint 自带 `num_classes/feature/seq_len/model` 元数据 | `wflib_pro/engine.py::save_checkpoint` |
| **填充 0 被当成真实包** | 所有卷积直接吃补零 | 全程传递 validity mask，池化/SE 只统计有效位置 | `wflib_pro/modules.py` |
| **输入契约靠人记** | 每个模型 `seq_len` 不同且不校验 | `MODEL_DEFAULTS` 声明特征与长度，`train.py` 自动采用 | `wflib_pro/models/__init__.py` |

### B. 算法改进（创新点）

1. **Mask-aware 建模**：DFPro 的每个 block 都让 mask 跟着 4× 下采样走，末尾用 **masked mean+max** 池化代替 flatten。
   目标是减少尾部填充对聚合特征的影响。卷积和批归一化仍会处理填充位置。
2. **在线截断**（`--trunc_prob 0.5`）：训练时随机把 trace 截到 20%–100%，**按需生成**，
   替代 Holmes 的“离线 3× 增广”（原实现要把数据集放大三倍写盘）。
3. **原型头（CosFace）**：把 Holmes 的“每类球心 + MAD 半径”从**后处理**变成**可学习参数**，
   embedding 直接为类间可分性优化；当前 `engine.predict` 对 HolmesPro 使用最大 softmax 概率作为分数。
4. **随时决策（Anytime）**：按 20%→100% 逐档观察，置信度超过阈值就停，输出
   **平均观测比例 / 早停率 / 准确率**——这才是“早期 WF”实际部署的形态，而不是只报满流量准确率。
5. **标定**：温度缩放（ECE 可见）+ 开集阈值在验证集上按目标 FPR 搜索，替代写死的 `1e-2`。

### C. 工程优化

| 优化 | 说明 |
|---|---|
| 数据集读取 | 读取 `.npz` 时 `z["X"]` 会解包整个数组，需预留相应内存 |
| AMP（bf16 autocast）、梯度裁剪、warmup+cosine、EMA、early stop、梯度累积 | `wflib_pro/engine.py` |
| 评测扩展 | per-class P/R/F1、混淆矩阵、ECE、r-Precision、TPR@FPR、anytime 曲线 |
| 可复现 | 固定种子 + 确定性数据顺序 + checkpoint 记录完整配置 |

---

## 2. 安装与自检

```bash
# 当前位于 optimized 分支根目录
pip install -r requirements.txt

python selftest.py
```

预期输出：

```
PASS  DFBase forward               (2, 10)
PASS  DFPro forward+backward       logits=(4, 10) emb=(4, 512)
PASS  HolmesBase forward           (2, 128)
PASS  HolmesPro forward+backward   logits=(4, 10) emb=(4, 128)
PASS  mask invariance              max|diff|=... (expected > 0 when mask is ignored)
PASS  dataset roundtrip            batch x=(4, 1, 5000) mask=(4, 1, 5000) y=(4,)
PASS  truncation                   nonzero 400 -> 200
all self-tests passed
```

---

## 3. 一键对比（推荐）

```bash
python run_compare.py --quick    # 2 epoch，约 4–6 分钟（只验证流水线）
python run_compare.py            # DF 10 epoch + Holmes 8 epoch，约 20 分钟（CPU）
```

> `--quick` 只用来验证流水线能跑通（2 个 epoch 大概率还在 BN 预热期，指标接近随机）；
> 要看趋势请用默认的 10/8 epoch，或把 `--epochs-df/--epochs-holmes` 调到 20–30（真实数据上原库用 30）。

它会依次：生成数据 → 生成 TAF → 训练/测试 `DFBase` vs `DFPro`（闭世界）→
训练/测试 `HolmesBase` vs `HolmesPro`（开世界 + 标定）→ 跑 HolmesPro 的 anytime 曲线 → 打印汇总表：

```
run                        acc      f1   r-Prec     ECE  time(s)
DFBase (closed)         0.8xxx  0.8xxx        -  0.0xxx     xx.x
DFPro  (closed)         0.8xxx  0.8xxx        -  0.0xxx     xx.x
HolmesBase (open)       0.7xxx  0.7xxx   0.7xxx  0.0xxx     xx.x
HolmesPro  (open)       0.7xxx  0.7xxx   0.7xxx  0.0xxx     xx.x
```

所有中间结果在 `runs/<dataset>/<model>/`（`.pt` 权重、`.json` 训练日志/测试报告）。

---

## 4. 单项命令

```bash
# 1) 数据（闭世界 + 开世界）
python exp/make_synthetic.py --name synthetic      --classes 10 --per-class 120
python exp/make_synthetic.py --name synthetic_open --classes 10 --per-class 120 \
       --open-world --open-per-class 12

# 2) TAF 特征（Holmes 用）
python exp/preprocess.py --dataset synthetic_open --splits train valid test

# 3) 训练
python exp/train.py --dataset synthetic --model DFPro --epochs 8 --batch_size 128 \
       --lr 2e-3 --trunc_prob 0.5 --ema 0.999 --early_stop 5

python exp/train.py --dataset synthetic_open --model HolmesPro --feature TAF --seq_len 2000 \
       --epochs 8 --batch_size 32 --lr 5e-4 --aux_weight 0.5 --trunc_prob 0.5

# 4) 测试（开世界 + 标定）
python exp/test.py --checkpoint runs/synthetic_open/HolmesPro/pro.pt \
       --scenario open --calibrate

# 5) 早期决策曲线
python exp/eval_anytime.py --checkpoint runs/synthetic_open/HolmesPro/pro.pt --scenario open
```

常用开关：`--amp`（bf16）、`--ema 0.999`、`--tta 2`（测试时 ±2 平移平均）、
`--trunc_prob 0|0.5`、`--aux_weight 0|0.5`、`--grad_accum N`。

---

## 5. 怎么读结果

1. **DFBase vs DFPro**：同超参下看 `accuracy`。Pro 参数更少（去掉了 4608-d flatten 后的 2.4M 参数），
   如果 Pro 持平或更高，说明 mask + 课程没有损失容量、还省了显存。
2. **HolmesBase vs HolmesPro**：重点看 `r_precision`（开集）与 `ece`（标定后）。
   原型头 + 阈值搜索的目标就是把 r-Precision 拉高、把 ECE 压低。
3. **anytime 输出**：`mean_observed_ratio` 越低、`accuracy` 越接近满流量准确率，
   说明“早停策略”越实用。默认阈值 0.9，可用 `--threshold` 调。

> 合成数据的类别差异是人工构造的，**绝对值只用于验证实现**；真正的收益要在 CW/OW 上测。
> 预期趋势：Pro 在低加载比例（20%–40%）上的提升最明显，因为 mask 让“截断”不再等于“输入变短”。

---

## 6. 目录

```
wflib-pro/
├── selftest.py                # 先跑这个
├── run_compare.py             # 一键对比
├── wflib_pro/
│   ├── data.py                # mmap 数据集 / 特征 / 在线截断 / mask
│   ├── features.py            # TAF 抽取
│   ├── modules.py             # masked pooling / SE / attention pool / 原型头 / EMA / 调度
│   ├── losses.py              # CE + SupCon 组合
│   ├── metrics.py             # P/R/F1、ECE、r-Precision、TPR@FPR、anytime、温度标定
│   ├── engine.py              # 训练/推理引擎（AMP、EMA、early stop、元数据）
│   └── models/
│       ├── df.py              # DFBase（原版）/ DFPro（mask + SE + 双池化）
│       └── holmes.py          # HolmesBase（原版 embedding）/ HolmesPro（attention pool + 原型头）
└── exp/
    ├── make_synthetic.py      # 闭/开世界合成数据
    ├── preprocess.py          # TAF 预处理
    ├── train.py test.py       # 训练/评测
    └── eval_anytime.py        # 早期决策曲线
```

---

## 7. 与原库的差异 / 已知限制

- **只保留 DF / Holmes 两条主线**：其余 9 个模型（AWF、VarCNN、RF、BAPM、TMWF、ARES、TF、NetCLR、MultiTabRF）
  的价值主要是“横向对比”，改进点（mask/课程/原型/anytime）与它们无关，故未移植。
- **TAF 预处理是单进程**：CW 规模（8 万条）会慢，建议沿用原库的多进程版本生成 `taf_*.npz`，
  本包只负责读（`build_dataset` 会自动找 `taf_<split>.npz`）。
- **未在真实数据与多 tab 数据上验证**：接口按“单标签、`.npz{X,y}`”设计，多标签需要另加 head。
- **EMA 在每个 epoch 末才应用一次**用于最终评估，训练中验证用的是原始权重（省时间）。
- **合成数据的 open-world 类是随机参数生成的**，只用于打通 r-Precision/阈值流程，不代表真实开集难度。

---

## 8. 建议的下一步实验

1. `--trunc_prob 0` vs `0.5` 的消融（证明在线课程有效）。
2. `DFBase` vs `DFPro` 在 p=20/40/60 上的准确率（用 `eval_anytime.py` 对 DFPro 跑一遍即可对照）。
3. `HolmesBase`（kNN/质心）vs `HolmesPro`（原型）的 r-Precision、ECE。
4. 把 `wflib-repro` 生成的合成数据直接复用：两边都读 `datasets/<name>/{train,valid,test}.npz`，可直接横向比。
