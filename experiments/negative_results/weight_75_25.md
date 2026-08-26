# Ensemble Weight 0.75/0.25 (ENS2) — Negative Evidence Archive

> **Negative Evidence Card**
> - **Question**: Does the Local-sweep-optimal blend weight transfer to the platform?
> - **Hypothesis**: 0.75/0.25 sits in the Local plateau (0.9341 for w≥0.75) → safe, likely equal-or-better.
> - **Setup**: same checkpoints as ENS1, weights changed only. Primary source: `results/weight_sweep.log`.
> - **Result**: Platform −0.0011 (**0.9126** vs 0.9137).
> - **Why it looked promising**: flat Local plateau suggests insensitivity.
> - **Why it failed / what it really revealed**: post-freeze audit sharpened this case — the sweep shows **0.70/0.30 is actually Local-suboptimal (0.9301) yet Platform-best**, so the plateau didn't just fail to identify the optimum; the optimum lay *outside* it. Small-validation-set rankings actively mislead here ([ledger §C1](../evidence_ledger.md); conflict between 0.9301 and doc-lore 0.9341 disclosed there).
> - **Evidence strength**: ★★★★ (platform-verified; sweep primary source)
> - **What we learned**: never spend a platform submission on a Local-plateau tie-break.
> - **Revisit?**: No.

## 为什么做
F1+RN50 (0.7/0.3) 平台 0.9137。Local weight sweep 显示 0.75-0.90 plateau。
期望 0.75/0.25 在 Plat 上也有提升。

## 实验设计
- W_F1 = 0.75, W_RN50 = 0.25，其他不变

## 观察
- **Platform F1: 0.9126** (vs 0.9137，下降 -0.0011)

## 最终结论
**回滚到 0.7/0.3**。教训：Local 选权重 = 赌博；Plat 验证 = 唯一标准。
