# CONTEXT.md（领域模型 · 架构决策摘要）

> 本文件为 bootstrap 阶段种子版（非 `/grill-with-docs` 产出，因本次为治理脚手架任务、无特征澄清）。
> 后续若启动功能开发，建议用 Matt Pocock `/grill-with-docs` 实时沉淀并更新本文件 + `docs/adr/`。

## 项目定位
比赛级**天气图像多分类**：输入天气图，输出 4 类之一（sunny / cloudy / rainy / snowy）。平台评测 F1 = 0.9137（高水位）。

## 核心流水线
```
dataset.py   数据加载 / 增强 / 划分
model.py     模型定义
train.py     训练入口
config.py    全局配置
configs/*.yaml   各实验/噪声配置（E01..E03, F1/F2, N1..N5 噪声变体, ensemble）
```

## 关键目录（既有沉淀，bootstrap 不触碰）
- `experiments/` — 实验数据库与证据地图（`experiment_database.md` / `evidence_map.md` / `negative_results/`）
- `analysis/` / `dataset_analysis/` / `error_analysis/` — 混淆矩阵、per-class F1、难例、标签噪声分析
- `docs/superpowers/{plans,specs}` — 既有 spec/plan 工作流
- `Cloudy Audit/` / `Hard Cases/` — 多云类专项审计与难例集

## 已知痛点（来自分析文档）
- 多云类（cloudy）与 sunny/rainy/snowy 互错是主要误差来源（见 `analysis/confusion_patterns.md`）。
