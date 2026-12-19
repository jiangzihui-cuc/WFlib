# WFlib

本仓库用不同分支分别存放 WFlib 复现代码与优化代码：

| 分支 | 内容 | 说明 |
|---|---|---|
| `repro` | 复现代码 | 对 Website-Fingerprinting-Library 的可运行重建，包含 `wflib/`、`exp/`、`scripts/` 及合成数据冒烟链路 |
| `optimized` | 优化代码 | 改进实现 WFlib-Pro，包含 `wflib_pro/`、`exp/`、对比训练与评测脚本 |
| `main` | 仓库说明 | 仅保留分支导航与仓库级忽略规则 |

## 分支切换

```bash
git switch repro       # 查看复现代码
git switch optimized   # 查看优化代码
```

两个代码分支的文件均直接位于仓库根目录，各自带有 `README.md`、`requirements.txt` 与对应的 `step*.py` 分步脚本。

## 忽略的生成物

训练与运行产物不纳入版本管理：`datasets/`、`checkpoints/`、`logs/`、`runs/`、缓存文件、模型权重、`.npz` 数据以及演示视频 `*.mp4`。各代码分支保留了自己的 `.gitignore`。
