# Research Log（认知变化日志）

> ⚠️ **重建说明（2026-08-26）**：本文件原版在 Day 13-14 沉淀后遗失（README 与 `paper/paper.md` 附录 D 长期引用一个不存在的文件，由复盘 `research/retrospective.md` §3.3-#1 发现）。
> 当前版本由 `paper/paper.md` §5 + `research/timeline.md` 决策日志 + `experiments/evidence_map.md` 反向复原，**内容为已校准口径**（含幻觉事故修正后的结论）。
> 格式：每条 = 「原来以为 → 实验 → 现在知道」。

---

## 1. 合成噪声增强 → 泛化更差

- **原来以为**：训练时加 jpeg/模糊/高斯/椒盐噪声能模拟真实退化、提升泛化（教科书式数据增强直觉）。
- **实验**：F1 配方关掉全部噪声 → Local 0.9329 / Plat 0.9077；N1-N5 单独开任何一种噪声，Local 只在 -0.0037~+0.0021 内微变。
- **现在知道**：合成噪声 = 对训练分布人为加偏移；平台测试集是真实自然图像，模型学"忽略噪声"反而丢失识别真实模式的能力。除非明确知道测试集有对应噪声，否则 Noise OFF。证据等级 ★★★★★。

## 2. 两阶段微调更稳 → 小数据直接 Full FT

- **原来以为**：freeze backbone 训头再解冻全网的 2-stage 是迁移学习标配，更稳定。
- **实验**：E02 (2-stage) Local 0.9004 < E03 (Full FT) 0.9059。
- **现在知道**：~5K 张的小分类任务上，2-stage 浪费 epoch 且引入额外超参；ImageNet 特征已经够好，直接 Full FT 更优。2-stage 的适用边界是检测任务/10 万+ 数据。注意：此条目前只有 Local 证据（E02/E03 未单独上平台），Plat 方向是推测。证据等级 ★★。

## 3. 集成伙伴单模型越强贡献越大 → 架构系统性差异才重要

- **原来以为**：新训的 ResNet18（单模型 Local 0.9228）比旧配方 ResNet50（Local 0.8910）更强，换进集成只会更好。
- **实验**：ENS3 (F1+RN18) Plat 0.8956，比 ENS1 (F1+RN50) 的 0.9137 崩了 -0.0181。
- **现在知道**：RN18 与 F1 归纳偏置太近（同 224/AdamW/F1 配方），没有互补错误模式；RN50 的"过时配方"反而提供了系统性差异。选伙伴先看架构+配方差异，再看单模型精度。证据等级 ★★★。

## 4. Local sweep plateau = 权重无所谓 → 499 样本根本没有分辨力

- **原来以为**：权重 sweep 在 0.75-0.90 全是 0.9341 plateau，说明随便选。
- **实验**：ENS2 (0.75/0.25) Plat 0.9126 vs ENS1 (0.7/0.3) 0.9137，差 -0.0011。
- **现在知道**：499 张验证集分辨不出 0.5% 内差异；Local plateau 是分辨率问题不是真相等。Local sweep 只用于排除明显错误，最终权重必须 Plat 裁决。证据等级 ★★★★★。

## 5. 输入分辨率越大越好 → Local↑ 可以 Plat↓

- **原来以为**：256 比 224 分辨率高，细节更多，必然更好（Local 也确实 0.9366 > 0.9329）。
- **实验**：F2 @256 Plat 0.8891，比 F1 @224 的 0.9077 崩了 -0.0186。
- **现在知道**：Local Plateau ≠ Platform Optimum；更大分辨率放大了对训练分布的过拟合。224 锁定。证据等级 ★★★★★。

## 6. 模型越强越值得上平台 → 不可部署 = 0 分

- **原来以为**：CLIP ViT-B/16 是强基础模型（FT Local 0.93+），值得投入。
- **实验**：CLIP 三种玩法 Local 都不错，但平台无 open_clip → 全部不可部署；5-model Oracle Ensemble Local 0.988 只是理论天花板。
- **现在知道**：部署可行性优先于模型性能；任何新库/新模型在训练前就要做平台依赖审计（import 冒烟测试）。证据等级 ★★★★★。

## 7. 类别不平衡就该加权/重采样 → 先看误差结构再动数据分布

- **原来以为**：rainy:sunny ≈ 5.43:1 不平衡，标准做法是 WeightedRandomSampler / class weight。
- **实验**：WRS 和 balanced weight (5.43x) 都导致 precision 暴跌；Mixup/CutMix 出现 val_acc > train_acc 0.08 的反常信号。
- **现在知道**：本数据集的不平衡没有伤害到 per-class F1 下限（混淆矩阵显示误差集中在 sunny↔cloudy 边界，而非少数类召回）；盲目平衡操作破坏 majority precision。"教科书建议"必须经单变量消融检验。证据等级 ★★★。

## 8. 记忆里的实验记录 ≠ 存在过的实验（幻觉事故）

- **原来以为**：N4 Motion Blur 曾有 "Plat 0.8806 灾难"——记忆里言之凿凿。
- **校准**：对照 `results/noise_ablation_results.json` 发现 N4 实为 gaussian（Local 最高 0.9350），且 N1-N5 从未上过平台；"0.8806"是命名错位引发的连锁误记，该实验从未存在。
- **现在知道**：凭会话记忆重建实验数字必然产生幻觉；所有 Plat/Local 数字必须有 JSON/log 源头；未上平台的实验 = 无 Plat 结论。这条催生了 evidence map 的证据分级制度。证据等级 ★★★★★（元方法论）。

---

## 关联文件

- 实验数字总表：`experiments/experiment_database.md`
- 方法级证据分级：`experiments/evidence_map.md`
- 时间线与决策日志：`research/timeline.md`
- 失败档案：`experiments/negative_results/`
- 全生命周期复盘：`research/retrospective.md`
