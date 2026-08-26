# Weather Image Classification Project

> 4 类天气图像分类 (cloudy / rainy / snowy / sunny)
> **平台最佳 F1 macro: 0.9137** (F1 + ResNet50 ensemble, 0.7/0.3)

---

## 快速导航

### 比赛提交
- `main.py` — 比赛方调用入口 (含 `predict(X)` 函数)
- `results/model_sample.pth` — EffNet-B0 (F1) 权重 (15.6 MB)
- `results/model_sample_resnet50.pth` — ResNet50 权重 (94.3 MB)
- `config.py` — 全局配置 (IMAGE_SIZE, 模型, 训练超参)

### 核心代码
- 根目录仅保留 5 个核心 .py：`main.py / train.py / config.py / dataset.py / model.py`
- `scripts/` — 22 个实验/分析脚本（2026-06-27 已从根目录迁入；通过 sys.path 注入引用核心模块，运行方式见 `scripts/README.md`）

### 沉淀资料 (本项目最有长期价值的内容)
- `experiments/experiment_database.md` — **所有实验的 Local / Platform F1 一览表 (已校准)**
- `experiments/evidence_map.md` — **每个方法的方向 (+/-) 和证据等级 (★~★★★★★) (已校准)**
- `experiments/evidence_ledger.md` — **证据台账**（认识状态标签 FACT/OBSERVED/HYPOTHESIS/INFERENCE/UNKNOWN × 一手源对照 × 冲突与血缘断点登记）
- `experiments/negative_results/` — 7 个失败实验的详细档案（**单一事实源**；`negative_science/` 提供失败模式分类 + 停止信号）
- `research_log.md` — **8 个"原来以为 → 实验 → 现在知道"的认知变化（已校准；原版遗失，2026-08-26 重建）**
- `paper/paper.md` — 论文骨架 (8 节, 已校准)
- `analysis/confusion_patterns.md` — 完整混淆矩阵 + Oracle 视角
- `analysis/per_class_f1.md` — 各类 F1 拆解
- `research/research_map.md` — **最终研究地图**（三条研究主线 + error floor + 三层结构）
- `research/retrospective.md` — 全生命周期复盘（workflow 还原 + 训练/沉淀双重复盘 + 行动项）

### 历史资产
- `error_analysis/` — F1 模型的 11 个 class pair 错误率文件 + summary
- `Hard Cases/` — 8 个高置信错误样本 + summary
- `Cloudy Audit/` — Cloudy 类专项审计 (1425 样本)
- `analysis/` — 深度分析（confusion/per_class 事实源在 `analysis/`；旧空占位子目录已于 2026-08-26 删除）
- `reports/` — 项目早期文档 (开发/需求/收益预估/优化方案)
- `logs/` — 14 个训练日志 + 2 个 stage 日志
- `models/` — 训练产物权重 (best_*.pth)

---

## 项目成绩曲线 (Platform F1)

```
0.9137 ★ ENS1  (F1 + ResNet50, 0.7/0.3)   ← 平台冠军 (FINAL)
0.9077 ★ F1    (EffNet Noise OFF)          ← 唯一上平台且最佳的 noise 实验
0.8956 ✗ ENS3  (F1 + ResNet18, 0.7/0.3)   ← 架构换错了
0.8907 ★ E01   (ResNet50 baseline)
0.8891 ✗ F2    (EffNet @ 256)              ← Local↑ Plat↓ 灾难
```

---

## 一句话方法论

> 平台可用性 > 单模型性能；Local 提升必须 Plat 验证；集成伙伴靠架构多样性，不是训练效果。
> **未沉淀的细节 = 半年后遗忘 + 幻觉** — 必须有迹可循。

详见 `paper/paper.md` 第 6 节 (Lessons) 和 `research_log.md`。

---

## 目录结构 (整理后)

```
WeatherClassification/
├── main.py, config.py, dataset.py, model.py     ← 比赛入口 + 核心
├── train.py                                     ← 训练入口
├── README.md, research_log.md                   ← 项目导航 + 认知日志
├── scripts/                                     ← 22 个实验/分析脚本 (自根迁入)
├── train/, models/, results/                    ← 数据 + 权重
│
├── experiments/                                 ← 实验数据库 (最有价值)
│   ├── experiment_database.md
│   ├── evidence_map.md
│   └── negative_results/ (7 .md)                ← 失败档案单一事实源
│
├── negative_science/                            ← 失败模式分类 A-F + 停止信号
│
├── research/                                    ← timeline / conclusions / lessons /
│   │                                               future_work / retrospective(复盘)
├── knowledge/                                   ← 按主题的跨项目经验 (8 文件)
│
├── paper/                                       ← 论文素材
│   └── paper.md
│
├── analysis/                                    ← 深度分析 (confusion_patterns 为事实源)
│   ├── confusion_patterns.md
│   └── per_class_f1.md
│
├── dataset_analysis/                            ← 数据侧分析 (distribution/label_noise/
│                                                   cloudy_boundary；confusion/per_class
│                                                   已并入 analysis/, 仅留跳转桩)
│
├── configs/                                     ← 各实验 YAML (E01..F2, N1..N5, ensemble)
├── reproducibility/                             ← environment/seed/hardware/runtime
│
├── reports/                                     ← 项目早期文档
├── logs/                                        ← 训练日志
├── error_analysis/  Hard Cases/  Cloudy Audit/  ← 历史分析产物
│
└── main.ipynb                                   ← 演示笔记本（train/train/ 数据在库，原 train.zip 已不存在）
```
