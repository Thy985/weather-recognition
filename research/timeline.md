# Project Timeline (项目时间线)

> 按时间顺序记录关键实验、平台提交、决策事件。
> 所有日期为相对会话开始 (~2026-06-15) 的偏移，部分为估算。

---

## Phase 0: 项目初始化 (~Day 1-3)

| 日期 (相对) | 事件 | 备注 |
| ----------- | ---- | ---- |
| Day 0 | 收到 `train.zip` (~4993 张) | 4 类: cloudy/rainy/snowy/sunny |
| Day 0 | 创建 `train/train/{class}/*.jpg` 结构 | 比赛方约定 |
| Day 1 | 建立 `dataset.py` + `model.py` 框架 | torchvision + EfficientNet-B0 |
| Day 1 | 划分 SEED=42, 90/10 (4494 train / 499 val) | 固定随机种子 |
| Day 2 | 第一次提交 ResNet50 baseline -> Plat 0.8907 | 起点确认 |

## Phase 1: Baseline 与早期消融 (~Day 4-7)

| 日期 (相对) | 实验 ID | 改动 | Local F1 | Plat F1 |
| ----------- | ------- | ---- | -------- | ------- |
| Day 4 | E01 | ResNet50 ABL0 配方 (Stage1.5) | 0.9017 | **0.8907** |
| Day 5 | E02 | EffNet-B0 2-stage (freeze->unfreeze) | 0.9004 | (未测) |
| Day 5 | E03 | EffNet-B0 Full FT 单阶段 | 0.9059 | (未测) |
| Day 6 | E04_FAILED | EffNet-B0 含 Mixup/CutMix | (失败) | (回滚) |

## Phase 2: F1 配方的诞生 (~Day 8-9)

| 日期 (相对) | 实验 ID | 改动 | Local F1 | Plat F1 |
| ----------- | ------- | ---- | -------- | ------- |
| Day 8 | F1 | EffNet-B0 + Full FT + **Noise OFF** + EMA + LS=0.1 | **0.9329** | **0.9077** |
| Day 8 | (决策) | 锁定 F1 为单模型冠军 | - | - |

> **重大突破**：F1 比 E03 Local +0.027, Plat +0.0170。
> 关键变量：关掉所有 noise augmentation。

## Phase 3: 噪声消融 (~Day 9-11)

| 日期 (相对) | 实验 ID | Noise 类型 | Local F1 | Plat F1 |
| ----------- | ------- | ---------- | -------- | ------- |
| Day 9 | N1 | jpeg | 0.9307 | (未测) |
| Day 9 | N2 | motion_blur | 0.9316 | (未测) |
| Day 9 | N3 | blur (gaussian) | 0.9292 | (未测) |
| Day 9 | N4 | gaussian | **0.9350** | (未测) |
| Day 9 | N5 | salt_pepper | 0.9339 | (未测) |

> **校准说明**：N1-N5 全部**未上平台**。Local 差异在 ±0.004 范围内。
> 之前记录的 "N4 Motion Blur Plat 0.8806" = 命名错位的幻觉。

## Phase 4: CLIP 探索 (~Day 10-11)

| 日期 (相对) | 实验 ID | 改动 | Local F1 | Plat F1 |
| ----------- | ------- | ---- | -------- | ------- |
| Day 10 | CLIP_ZERO | ViT-B/16 zero-shot | ~0.85 | (未测) |
| Day 10 | CLIP_FT | ViT-B/16 Full Fine-tune | 0.9321 | (无 open_clip) |
| Day 10 | CLIP_LP | ViT-B/16 Linear Probe | 0.9296 | (无 open_clip) |
| Day 11 | ORA | 5-model Oracle Ensemble | **0.988** | (CLIP 拖累) |

> **教训**：平台约束 > 模型性能。Local 0.988 = 平台 0 分。

## Phase 5: 分辨率实验 (~Day 12)

| 日期 (相对) | 实验 ID | IMAGE_SIZE | Local F1 | Plat F1 |
| ----------- | ------- | ---------- | -------- | ------- |
| Day 12 | F2 | **256** | 0.9366 | **0.8891** |

> **Local ↑ Plat ↓ 灾难**。Local 验证集分辨率有限，看不出过拟合。

## Phase 6: 集成探索 (~Day 13)

| 日期 (相对) | 实验 ID | 配置 | Local F1 | Plat F1 |
| ----------- | ------- | ---- | -------- | ------- |
| Day 13 | ENS1 | F1 + RN50 (0.7/0.3) | 0.9341 | **0.9137** |
| Day 13 | ENS2 | F1 + RN50 (0.75/0.25) | 0.9341 | 0.9126 |
| Day 13 | ENS3 | F1 + RN18 (0.7/0.3) | 0.9341 | 0.8956 |
| Day 13 | ENS4 | F1 + RN50 + RN18 (0.7/0.2/0.1) | - | (回滚) |

> **ENS1 锁定为最终提交 (0.9137 Plat 冠军)**。

## Phase 7: 知识沉淀 (~Day 13-14)

| 日期 (相对) | 步骤 | 产物 |
| ----------- | ---- | ---- |
| Day 13 | 步骤 1-6 | experiments/{database, evidence_map, negative_results}, research_log.md, paper/paper.md |
| Day 14 | 价值提取 | analysis/{confusion_patterns, per_class_f1} |
| Day 14 | 噪声校准 | 4 个文件 N1-N5 命名修正 |
| Day 14 | 目录整理 | logs/, reports/, README 更新 |
| Day 14 | 归档重构 | timeline.md + knowledge/ (5 文件) + paper/{appendix, references} |

---

## 平台提交历史 (按时间)

| # | 实验 ID | 描述 | Plat F1 | 状态 |
| - | ------- | ---- | ------- | ---- |
| 1 | E01 | ResNet50 baseline | 0.8907 | archived |
| 2 | F1 | EffNet Noise OFF | 0.9077 | archived |
| 3 | F2 | EffNet @ 256 | 0.8891 | FAILED |
| 4 | ENS1 | F1+RN50 0.7/0.3 | **0.9137** | **CHAMPION** |
| 5 | ENS2 | F1+RN50 0.75/0.25 | 0.9126 | FAILED |
| 6 | ENS3 | F1+RN18 0.7/0.3 | 0.8956 | FAILED |
| 7 | ENS4 | F1+RN50+RN18 0.7/0.2/0.1 | - | ROLLED BACK |

## 决策日志

| 日期 | 决策 | 原因 |
| ---- | ---- | ---- |
| Day 8 | 锁定 F1 单模型 | Plat 0.9077，Local 0.9329 |
| Day 11 | 关闭 CLIP 路线 | 平台无 open_clip |
| Day 12 | 关闭 F2 (256) 路线 | Plat -0.0186 |
| Day 13 | 锁定 ENS1 (0.7/0.3) | Plat 0.9137 |
| Day 13 | 关闭 3-model 路线 | ENS4 OOM + RN18 拖累 |
| Day 14 | 停止新实验 | 沉淀 6 步方法论已完成 |