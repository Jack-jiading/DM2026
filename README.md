# 数据挖掘导论 2026 课程大作业

四个必做任务（图像无监督聚类、图像异常检测、时间序列预测、无监督疾病判断）与拓展一（跨模态异常检测）的完整代码、实验与报告。作者：贾丁（北京航空航天大学 计算机学院，学号 24182624），独立完成。

> Data Mining 2026 course project (BUAA): image clustering (DINOv2+KMeans, ACC 1.000), image anomaly detection (15 detectors, AUROC 1.000), CO2 forecasting (LightGBM, R2 0.980), one-class thyroid detection (AUROC 0.980), and a unified cross-modal anomaly detection framework (shared-trunk UniSVDD + conformal layer). Code, results, 32-page report.

- 代码仓库链接：https://github.com/Jack-jiading/DM2026
- 报告 PDF：`report/数据挖掘导论2026课程大作业_报告.pdf`（HTML 源：`report/report.html`，由 `report/build_report.py` 生成）
- 分工说明 PDF：`report/数据挖掘导论2026课程大作业_分工说明.pdf`（由 `report/make_division_pdf.py` 依据 `report/members.json` 生成）
- 全部实验仅用 **CPU** 完成（Intel i9-14900HX，32 GB RAM，Windows 11，Python 3.13）

---

## 1. 任务与主要结果

| 任务 | 数据 | 方法概要 | 主要结果（测试集/评测集） |
|---|---|---|---|
| 任务一 图像无监督聚类 | Cluster：600 张图，6 类×100 | 7 种图像表示（像素 / LBP 手工 / ResNet50 / 多尺度 ResNet / ConvNeXt-T / DINOv2-S / 融合）× 4 种后处理 × 5 种聚类算法 | DINOv2-S (center_l2) + KMeans：**ACC = NMI = ARI = 1.000**，Silhouette 0.730，CH 1278.8；簇数 6 由内部指标独立选出 |
| 任务二 图像异常检测 | hazelnut / zipper 各 250 训练（200 正常 + 50 异常）+ 55 / 47 测试 | 无监督（kNN、Mahalanobis、PaDiM）、有监督（线性探针、ResNet18 微调 5 折）、分数融合 | 微调 ResNet18：**AUROC = AUPRC = F1 = 1.000**（两类 30 个异常全检出、0 误报）；无监督最优 kNN[ConvNeXt-Tiny] AUROC 0.955；分数融合权重由 CV 选为 α = 1.0（等价于微调模型） |
| 任务三 时间序列预测 | `weather.csv`：26 200 行×22 列，10 min 采样；滑窗 26 196 个（过去 12 步 21 维指标 → CO₂ 下一时刻） | 数据审计与清洗；"残差锚定"目标（预测相对持久性基线的变化量）；Ridge / LightGBM（284 维）/ MLP / 1D-CNN / LSTM / Transformer 与 CV 加权集成 | 最优单模 LightGBM：RMSE **3.2026**、MAE **1.7549**、R² **0.9799**，相对持久性基线 RMSE 3.3840 降低 5.36%；集成 RMSE 3.2099，90% 区间覆盖率 92.2% |
| 任务四 无监督疾病判断 | thyroid：训练 1 839 例正常（无标签），测试 1 933 例（阳性 94，4.86%） | 12 种单类检测器 + 2 种分数级集成（z-score 平均、rank 平均） | 最优单模 Isolation Forest：AUROC **0.9797**、AUPRC **0.7959**、TPR@FPR5% **0.9362**、F1 0.601；集成 Ens(z)：F1 **0.635**、ACC 0.948、MCC 0.650 |
| 拓展一 跨模态异常检测 | 任务二图像嵌入 + 任务四表格特征 | 统一框架：模态适配 → 共享正常性编码（UniSVDD）→ 共形决策层 | Shared-SVDD（共享主干）宏平均 AUROC **0.877**（图像）/ **0.817**（表格）≥ Separate-SVDD 0.863 / 0.759；统一共形层 α = 0.05 下多数检测器实际 FPR 0.044–0.060 |

> 报告中对每个任务都给出了完整的实验设置、消融/稳健性/阈值敏感性分析与错误分析，数值与 `results/*/metrics.json` 一一对应。

## 2. 目录结构

```
DM2026/
├── README.md                    本文件
├── requirements.txt             依赖与已验证版本
├── data/                        原始数据（不随 git 提交，见第 4 节）
│   ├── Cluster/                 600 张图像 + cluster_labels.json
│   ├── Image_Anomaly_Detection/ hazelnut/ zipper/ + image_anomaly_labels.json
│   ├── thyroid/                 train-set.csv, test-set.csv
│   └── weather.csv
├── src/dm2026/
│   ├── common.py                公共工具（路径、种子、指标、作图风格）
│   ├── task1_cluster.py         任务一
│   ├── task2_anomaly.py         任务二
│   ├── task3_forecast.py        任务三
│   ├── task4_thyroid.py         任务四
│   └── extension_unified.py     拓展一（依赖任务二、四的中间结果）
├── scripts/
│   ├── extra_figs_task1.py      任务一补充图（特征对比、算法对比）
│   ├── extra_figs_task2.py      任务二补充图重绘（纯 numpy）
│   ├── fig_framework.py         拓展一框架示意图
│   └── _scratch/                开发过程中的一次性核对脚本（非必需）
├── results/
│   ├── task1/ task2/ task3/ task4/ extension/   指标 metrics.json、分数 *.npz、特征缓存
│   ├── figures/task1 ... extension/             全部插图 PNG
│   └── taskN_run.log                            各任务完整运行日志
└── report/
    ├── build_report.py          用 Playwright + 本机 Chrome 将 HTML 打印为 PDF
    ├── report.css               双栏学术版式
    ├── parts/sec0..sec9*.html   各章节正文
    └── 数据挖掘导论2026课程大作业_报告.pdf
```

## 3. 环境配置

- 系统：Windows 11（Linux/macOS 命令相同，仅环境变量写法不同）
- Python：3.13（3.10+ 均可）
- 不需要 GPU；不需要 LaTeX（报告由 HTML + Chrome 打印）

```powershell
# 在仓库根目录 DM2026/ 下
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` 列出直接依赖；若下载慢可加国内镜像 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。

**预训练权重**（首次运行任务一、二、拓展一时自动下载并缓存到 `~/.cache/torch/hub/checkpoints/` 与 `~/.cache/huggingface/`）：

| 权重 | 用于 | 大小 |
|---|---|---|
| ResNet50 (IMAGENET1K_V2)、ResNet18 (IMAGENET1K_V1)、ConvNeXt-Tiny (IMAGENET1K_V1) | 任务一/二 嵌入 | 98 / 45 / 110 MB |
| DINOv2 ViT-S/14 (`timm: vit_small_patch14_dinov2.lvd142m`) | 任务一 | ~85 MB |

国内网络可先设置 `$env:HF_ENDPOINT="https://hf-mirror.com"`（HuggingFace 镜像）；若 torchvision 权重下载失败可重试或手动放到 `~/.cache/torch/hub/checkpoints/`。

## 4. 数据放置

默认读取 `DM2026/data/`，也可用环境变量 `DM2026_DATA` 指向任意数据目录（结构与 `data/` 相同）。`DM2026_RESULTS` 同理可改写输出目录。

```
data/
├── Cluster/
│   ├── dataset/*.png            （或 1024*.png / 800*.png，脚本会自动识别）
│   └── cluster_labels.json
├── Image_Anomaly_Detection/
│   ├── hazelnut/{train/good, train/bad, test}/*.png
│   ├── zipper/{train/good, train/bad, test}/*.png
│   └── image_anomaly_labels.json
├── thyroid/{train-set.csv, test-set.csv}
└── weather.csv
```

## 5. 运行方法

在仓库根目录 `DM2026/` 下，先设置 `PYTHONPATH` 指向 `src`：

```powershell
$env:PYTHONPATH = "$PWD\src"
# 可选：避免 OpenMP 重复初始化告警（Windows + conda 环境常见）
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
```

| 命令 | 内容 | CPU 耗时 | 主要输出 |
|---|---|---|---|
| `python -m dm2026.task1_cluster` | 任务一全部实验（ExpA 特征×后处理、ExpB 算法、ExpB2 网格、ExpC 选 K、ExpD 稳定性/噪声/边界样本） | ~10 min | `results/task1/metrics.json`、`results/figures/task1/*.png` |
| `python -m dm2026.task2_anomaly` | 任务二全部实验（特征提取、无监督、线性探针、ResNet18 5 折微调、融合、可视化） | ~30 min | `results/task2/metrics.json`、`scores.npz`、`finetune_resnet18.npz`、`results/figures/task2/*.png` |
| `python -m dm2026.task3_forecast` | 任务三全部实验（清洗、EDA、5 类模型 + 集成 + 区间 + 消融 + 误差分析） | ~3 min | `results/task3/metrics.json`、`test_predictions.npz`、`lgb_gain_importance.csv`、`results/figures/task3/*.png` |
| `python -m dm2026.task4_thyroid` | 任务四全部实验（12 检测器 + 2 集成 + 阈值/消融/错误分析） | ~1 min | `results/task4/metrics.json`、`scores.npz`、`results/figures/task4/*.png` |
| `python -m dm2026.extension_unified` | 拓展一（UniSVDD 共享/分离主干 3 seeds、统一共形决策层） | ~1 min | `results/extension/metrics.json`、`results/figures/extension/*.png` |
| `python scripts/extra_figs_task1.py` | 重绘任务一的两张对比图 | <10 s | 覆盖 `results/figures/task1/fig_feature_comparison.png`、`fig_algorithm_comparison.png` |
| `python scripts/extra_figs_task2.py` | 仅用 numpy 重绘任务二的方法对比、ROC/PR 与分数分布图 | <10 s | 覆盖 `results/figures/task2/fig_method_comparison.png`、`fig_roc_pr.png`、`fig_score_distribution.png` |
| `python scripts/fig_framework.py` | 绘制拓展一的三层框架示意图 | <10 s | `results/figures/extension/fig_framework.png` |
| `python report/build_report.py` | 重新生成报告 HTML 与 PDF（需本机安装 Chrome） | ~15 s | `report/report.html`、`report/数据挖掘导论2026课程大作业_报告.pdf` |
| `python report/make_division_pdf.py` | 生成单独的分工说明 PDF | ~10 s | `report/数据挖掘导论2026课程大作业_分工说明.pdf` |

常用可选参数：

- 任务二：`--skip-finetune` 复用已缓存的微调结果（快速重跑其余部分）；`--epochs N`（默认 12）。
- 任务二会把特征缓存到 `results/task2/features/*.npz`，重复运行直接复用。
- 保留完整日志：`python -u -m dm2026.task2_anomaly *> results\task2_run.log`。

拓展一依赖任务二的 `results/task2/features/` 与 `results/task2/scores.npz`，以及任务四的 `results/task4/scores.npz`（或由脚本自动读取 `data/thyroid` 重新计算）；请先运行任务二、四。

## 6. 结果文件说明

- `metrics.json`：每个任务所有实验的指标字典（表格数值的直接来源）。
- `scores.npz`：样本级异常分数（任务二/四）或预测（任务三 `test_predictions.npz`），可用于复核 AUROC/F1 等指标。
- `results/figures/<task>/`：报告插图（PNG，300 dpi）。
- `results/<task>_run.log`：脚本标准输出，含每折验证分数与最终测试汇总表。

## 7. 复现性

- 固定随机种子 `RANDOM_SEED = 42`（`src/dm2026/common.py`）；涉及多处随机性的实验（任务一 ExpD 的 10 个随机种子、拓展一的 3 个种子）重复多次并报告均值 ± 标准差。
- 任务一、二的特征提取结果缓存为 `.npz`，所有模型在同一份特征上比较。
- 数据划分：任务一为无监督（全量 600 张用于聚类，标签只用于事后评估）；任务二为训练集内 5 折分层交叉验证（模型选择），测试集仅评估一次；任务三为严格时间顺序 70/10/20；任务四为 5 折 OOF（训练集内）用于校准/阈值选择，测试集评价。
- 重复运行结果一致（浮点末位可能有 1e-4 量级差异）。