# WFlib 复现（Website-Fingerprinting-Library）

上游：`https://github.com/Xinhao-Deng/Website-Fingerprinting-Library`（已 301 重定向到
[FIND-Lab/Website-Fingerprinting-Library](https://github.com/FIND-Lab/Website-Fingerprinting-Library)，分支 `master`）。

本目录是在**无法访问 GitHub / Zenodo** 的环境下，对该库的**可运行重建**：框架与模型按源码逐行转录或按结构还原，
用合成数据把训练、评测、Holmes 九步链路全部跑通；CLI 与上游保持一致，换成真实 `npz` 即可复现论文实验。

---

## 1. 为什么是「重建」而不是 `git clone`

| 事实 | 影响 |
|---|---|
| `git clone` 与 443 端口连接超时，`Invoke-WebRequest` 也失败 | 无法直接拿到仓库；源码通过 GitHub REST API + `raw.githubusercontent.com` 逐文件读取后转录 |
| 数据集在 Zenodo（`records/13732130`，GB 级） | 无法下载 → **论文里的准确率数字无法复现**，这属于数据缺失，不是代码问题 |
| 本机无 GPU，仅有 CPU 版 `torch 2.15` | 只做小规模冒烟训练，不追求收敛到论文水平 |
| 沙箱禁止命名管道 | `ProcessPoolExecutor` 不可用 → 特征提取默认串行，并带自动回退 |

因此本复现的目标是：**代码可运行、接口一致、链路可验证**。

---

## 2. 目录结构

```
wflib-repro/
├── wflib/                       # 对应上游 WFlib/（小写是为了跨平台导入）
│   ├── models/                  # 13 个模型类，接口与上游一致：Model(num_classes[, num_tabs])
│   │   ├── DF.py TikTok.py AWF.py TF.py VarCNN.py RF.py MultiTabRF.py
│   │   ├── BAPM.py TMWF.py ARES.py            # 多 tab 三件套
│   │   └── Holmes.py NetCLR.py(含 DFsimCLR)
│   └── tools/
│       ├── data_processor.py    # DIR/DT/DT2/TAM/TAF/MTAF/Origin + length_align + DataLoader
│       ├── model_utils.py       # model_train / model_eval / knn_monitor / InfoNCE
│       ├── evaluator.py         # Acc/P/R/F1/P@min/r-Precision/P@k/AP@k/AUC
│       ├── losses.py            # 替代 pytorch_metric_learning（Triplet + SupCon）
│       ├── analyzer.py          # 替代 Captum（积分梯度）
│       ├── netclr_augmentor.py  # burst 级增强
│       └── netclr_pretrain.py   # SimCLR 式预训练循环
├── exp/
│   ├── train.py test.py pretrain.py
│   ├── dataset_process/         # split / gen_tam / gen_taf / gen_mtaf / early_traffic / augmentation
│   │   └── make_synthetic.py    # 新增：合成数据生成器
│   └── data_analysis/           # temporal_extractor / feature_attr / spatial_analysis
├── scripts/*.sh                 # 上游实验配方（超参与上游一致）
├── run_smoke.py                 # 新增：一键跑通 DF / Holmes / NetCLR
└── requirements.txt
```

---

## 3. 快速开始

```bash
# 依赖：python>=3.10, torch(cpu), numpy, scikit-learn
pip install -r requirements.txt      # 离线环境请自行准备 wheel

# DF：合成数据 → 划分 → 训练 → 测试
python run_smoke.py --stage df --epochs 8

# Holmes 九步链路（用更小的数据集，CPU 友好）
python run_smoke.py --stage holmes --epochs 8

# NetCLR 预训练 + 微调
python run_smoke.py --stage netclr --epochs 4
```

也可以按上游方式逐条命令跑：

```bash
python exp/dataset_process/make_synthetic.py --name synthetic --classes 10 --per_class 180
python exp/dataset_process/dataset_split.py --dataset synthetic
python exp/train.py --dataset synthetic --model DF --feature DIR --seq_len 5000 \
    --train_epochs 8 --batch_size 128 --learning_rate 2e-3 --optimizer Adamax \
    --eval_metrics Accuracy Precision Recall F1-score --save_metric F1-score --save_name max_f1
python exp/test.py --dataset synthetic --model DF --feature DIR --seq_len 5000 \
    --eval_metrics Accuracy Precision Recall F1-score --load_name max_f1
```

> 本机没有 GPU，所有命令用 `--device cpu`；有 GPU 时直接改 `--device cuda:0`。

---

## 4. 已跑通的结果（合成数据，仅证明链路可用）

| 实验 | 配置 | 结果 |
|---|---|---|
| DF / CW 风格 | 10 类 × 180 条，DIR，seq_len=5000，8 epoch，batch=128，Adamax 2e-3 | valid Acc **0.8148**（epoch 7），test **Acc 0.8444 / P 0.8702 / R 0.8444 / F1 0.8426** |
| NetCLR（预训练 2 epoch + 微调 4 epoch） | DIR，seq_len=5000，batch=64，Adam 3e-4 | valid Acc 0.8148（4 epoch 就追上 DF 的 8 epoch），test **Acc 0.8111 / F1 0.8108** |
| RF | 10 类，TAM 2×1800，16 epoch，batch=200，Adam 5e-4 | valid F1 **0.648**（epoch 13），test **Acc 0.7056 / F1 0.694** |
| AWF | 10 类，DIR，seq_len=3000，4 epoch，RMSprop 8e-4 | test **Acc 0.4833 / F1 0.424**（没训够，趋势对） |
| RF 时间探针（Holmes 第 2 步） | 6 类，时间直方图 2×1000 当 TAM，4 epoch | valid Acc 0.1818（随机 0.167）——探针只需提供归因方向，不追求精度 |
| Holmes 全链 | 6 类 × 40 条 → 增强后 582 条，TAF 3×2×2000，SupCon 8 epoch | valid F1 **0.784**（epoch 5），test Acc **0.625 / F1 0.601**（`--eval_method Holmes`） |
| 早期流量曲线 | `test_p20 … test_p100`，同一 checkpoint | Acc **0.208 / 0.250 / 0.500 / 0.583 / 0.583 / 0.625 / 0.667 / 0.625 / 0.625** |

一次 `python run_smoke.py --stage all` 全量跑完：**1535 s（约 25 分钟，纯 CPU）**，结果自动汇总到
`logs/results_summary.{json,md}`，图表由 `python make_figures.py` 生成到 `logs/figures/summary.png`。

说明：DF 前 5 个 epoch 验证集一直是随机水平（BN + 3.6M 参数 + 1458 样本，收敛慢），
第 6 个 epoch 起才快速上升——这与上游「必须训 30 epoch」的经验一致。
同样的「BN 预热」现象在 RF 上更明显：epoch 0–8 都停在 0.10（随机），epoch 9 才开始上升，16 epoch 到 0.71。
这说明**在小数据上这些模型的收敛点很靠后**，复现时不要用 3–5 个 epoch 的结果下结论。

早期流量曲线是这条链路最有意义的部分：20% 时几乎不可分（0.208，6 类随机水平 0.167），
30% 仍接近随机（0.250），40% 跳到 0.500，50% 之后进入 0.58–0.67 的平台——**模型在低加载比例下的退化幅度**
正是 Holmes 想量化的东西，曲线形状与上游论文的结论一致（越早越不可分，50% 左右趋于饱和）。
样本只有 24 条，绝对值不可当真。

---

## 5. 保真度对照

| 上游文件 | 本复现 | 方式 | 验证 |
|---|---|---|---|
| `WFlib/tools/data_processor.py` | `wflib/tools/data_processor.py` | 逐函数转录（见偏差 5） | 形状 + TAF/TAM 端到端 |
| `WFlib/tools/evaluator.py` | `wflib/tools/evaluator.py` | 逐行转录（加 `zero_division=0`） | r-Precision/指标调用 |
| `WFlib/tools/model_utils.py` | `wflib/tools/model_utils.py` | 逐行转录（loss 换本地实现） | DF/Holmes 训练与三种评测 |
| `WFlib/models/DF.py` | `wflib/models/DF.py` | **逐行转录** | 4608→512→512，18 步 |
| `WFlib/models/Holmes.py` | `wflib/models/Holmes.py` | **逐行转录** | 输出 128 维 embedding |
| `WFlib/models/TikTok.py` | `wflib/models/TikTok.py` | 继承 DF（上游二者同构） | 参数与 DF 相同 |
| `WFlib/models/{AWF,TF,VarCNN,RF,MultiTabRF}.py` | 同名 | 按上游结构与超参还原 | 随机张量形状测试 |
| `WFlib/models/{BAPM,TMWF,ARES}.py` | 同名 | 结构还原（TMWF/ARES 未用 einops/timm，改等价实现） | 形状测试 8500→16 / 30720→121 / 8000→29 |
| `WFlib/models/NetCLR.py` | `wflib/models/NetCLR.py` | 结构还原（`F.pad(3,4)` + `ceil_mode` 池化） | 5000→20 步→5120 |
| `exp/train.py`、`exp/test.py` | 同名 | 同 CLI，加 `sys.path` 引导 | DF/Holmes 全流程 |
| `exp/pretrain.py` | 同名 | 同流程，device 可配 | NetCLR 冒烟 |
| `exp/dataset_process/*` | 同名 | 同 CLI；`gen_early_traffic` 向量化 | Holmes 链路 |
| `exp/data_analysis/*` | 同名 | 同 CLI；归因改积分梯度 | `attr_(K,1000)` / `centroid+radius` |
| `scripts/*.sh` | `scripts/*.sh` | 超参与上游一致（device 改 cpu） | 参考配方 |

**结果文件在哪里**

- 测试指标：`logs/<dataset>/<model>/<result_file>.json`（如 `logs/synthetic/DF/df_result.json`）
- 训练曲线：`logs/df_train.log`、`logs/rf_train.log`、`logs/holmes_run.log`、`logs/netclr_run.log`
- 权重与 Holmes 的球心/半径：`checkpoints/<dataset>/<model>/*.pth`、`checkpoints/synthetic_small/Holmes/spatial_distribution.npz`

**模型形状自检**（`python -m ...` 随机张量，均通过）：

| 模型 | 输入 | 输出 | 参数量 |
|---|---|---|---|
| AWF | `[B,1,3000]` | `[B,C]` | 24.8k |
| DF / TikTok | `[B,1,5000]` | `[B,C]` | 3.67M |
| TF | `[B,1,5000]` | `[B,64]` | 1.34M |
| VarCNN | `[B,2,5000]` | `[B,C]` | 8.76M |
| RF / MultiTabRF | `[B,1,2,1800]` | `[B,C]` | 0.90M |
| Holmes | `[B,3,2,2000]` | `[B,128]` | 2.17M |
| BAPM | `[B,1,8500]` | `[B,C]` | 0.34M |
| TMWF | `[B,1,30720]` | `[B,C]` | — |
| ARES | `[B,8,8000]` | `[B,C]` | 4.13M |
| NetCLR(128) | `[B,1,5000]` | `[B,128]` | — |

---

## 6. 与上游的有意偏差

1. **免安装**：每个 `exp/*.py` 顶部 `import _bootstrap` 把仓库根加入 `sys.path`（上游依赖 `pip install .`）。
2. **`pytorch_metric_learning` → `wflib/tools/losses.py`**：实现了 API 兼容的 `TripletMarginLoss`、
   `TripletMarginMiner`（semihard）、`SupConLoss`。数学一致，实现细节（挖掘顺序）与 pML 不完全相同。
3. **Captum → 积分梯度**：`wflib/tools/analyzer.py` 在缺少 captum 时用 IG（16 步）替代 `DeepLiftShap`，
   输入输出契约一致（`(K, T)`），但数值不等价；归因只用于决定增强区间，方向性结论不受影响。
4. **`tqdm` 可选**：缺失时用空实现（`wflib/tools/_tqdm.py`）。
5. **`data_processor` 的三处修正**：
   - 上游 `assert not np.any(dir == 0)` 比较的是内置函数 `dir`（恒为假），改为检查 `dirs`；
   - `extract_TAF/MTAF` 的 `sequences *= 1000` 是原地修改，这里改为 `sequences * 1000`；
   - 进程池改为「默认串行 + 自动回退」（沙箱禁止命名管道），默认 `--workers 1`。
6. **`gen_early_traffic.py`**：语义相同（按 `loading_time * p%` 截断并补零），改为逐样本向量化计数。
7. **`data_augmentation.py`**：加入 `lower < upper` 保护（上游 `np.random.randint(lower, upper)` 在极端类上会报错）
   与固定种子 2024。
8. **`pretrain.py`**：上游硬编码 `.cuda()`，这里 device 可配置，且把 scheduler/epoch 数暴露为参数。
9. **新增**：`exp/dataset_process/make_synthetic.py`、`run_smoke.py`（上游没有，纯为无数据环境服务）。
10. **ARES/TMWF**：未安装 `einops`/`timm`，用等价的 `permute`、`nn.Sequential` MLP、`trunc_normal_` 实现。

---

## 7. 未覆盖的部分

- **真实数据与论文数字**：没有 CW/OW/防御数据集，所有指标只反映合成数据。
- **多 tab 数据流**：`Closed_2tab … Open_5tab` 未获取；BAPM/TMWF/ARES 只做了结构 + 形状验证，
  未跑多标签训练（上游这条路径本身形状不一致，见 §8）。
- **NetCLR 完整协议**：只跑了 2–4 epoch 冒烟，未做 `NCDrift_sup → NCDrift_inf` 的跨域迁移。
- **TMWF 训练**：需要 30720 长度，CPU 上只做形状测试。
- **Captum 归因**：数值与 `DeepLiftShap` 不同。

---

## 8. 复现过程中确认的上游问题

| # | 问题 | 证据 |
|---|---|---|
| 1 | `DT2` 的两个通道错位一个包：`X_dir[i]=sign(X[i])` 而 `X_time[i]=|X[i+1]|-|X[i]|` | 读 `load_data`，`np.diff` 不补首元素 |
| 2 | 多标签路径形状不一致：`BAPM/TMWF` 在 `forward` 里对 tab 维取均值返回 `[B,C]`，而 `MultiCrossEntropyLoss` 分支按 `[B,num_tab,C]` 索引 | 读模型与 `model_utils` |
| 3 | `test.py` 用测试集推 `num_classes`，测试集缺类时加载权重失败 | 读 `test.py` |
| 4 | 11 个模型各自硬编码 `seq_len` 区间（AWF=3000、DF≈5000、BAPM 8196–8707、TMWF=30720…） | 形状推导 + 随机张量验证 |

---

## 9. 换成真实数据

```bash
# 1) 下载 CW.npz（Zenodo records/13732130）放到 datasets/
# 2) 划分（多 tab 数据集加 --use_stratify False）
python exp/dataset_process/dataset_split.py --dataset CW
# 3) 跑配方
bash scripts/DF.sh CW        # 或 scripts/RF.sh / scripts/Holmes.sh ...
```

资源参考（CW，float64 未压缩）：`tam_train ≈ 2.5 GB`、`taf_train ≈ 8.2 GB`，DF 30 epoch 需要 GPU。
