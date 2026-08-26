# ResNet18 Replacing ResNet50 in Ensemble (ENS3) — Negative Evidence Archive

> **Negative Evidence Card**
> - **Question**: Should ensemble partners be chosen by standalone accuracy?
> - **Hypothesis**: A freshly-trained RN18 with the F1 recipe (Local 0.9228 > old RN50's 0.8910) would complement EffNet better.
> - **Setup**: RN18 trained via F1 recipe (best val_f1 0.92284 @epoch 9 — `models/training_history_resnet18.json`); ENS3 = F1+RN18 (0.7/0.3) submitted to platform.
> - **Result**: Ensemble platform F1 crashed to **0.8956** (−0.0121 vs champion 0.9137).
> - **Why it looked promising**: partner was individually much stronger than the incumbent RN50.
> - **Why it failed**: [HYPOTHESIS] RN18 shares EffNet's induction biases (same 224px/AdamW/recipe family) → correlated errors; old RN50's *different recipe* provided systematic difference that actually decorrelated errors. Later quantified on archived pairs: same-recipe models reach Yule Q=0.956 error correlation ([analysis](../../analysis/ensemble/ensemble_complementarity.md)). Caveat: RN18's own agreement row was never recorded (data debt, ledger §D).
> - **Evidence strength**: ★★ (two platform points, mechanism unproven)
> - **What we learned**: single-model F1 ≠ ensemble contribution; selection order = deployment safety → diversity → accuracy.
> - **Revisit?**: Conditional — only under a diversity-first candidate protocol with prediction dumps.

## 为什么做
F1+RN50 (0.7/0.3) 平台 0.9137。RN50 是早期 ABL0 配方产物，Local F1 仅 0.8910。
期望：训练一个新的 ResNet18 (ImageNet pretrained, F1 配方) → 错误模式与 F1 更互补。

## 实验设计
- train_resnet18.py: F1 配方 (18 ep, lr=3e-4, EMA, label_smoothing)
- Best F1: 0.9228 (ep 9)，比 RN50 旧 0.8910 高 +0.0318
- ENS3: F1+RN18 (0.7/0.3) 替换 F1+RN50

## 观察
- **Platform F1: 0.8956** (vs 旧 ENS1 0.9137，下降 -0.0181)

## 最终结论
**回滚到 F1+RN50 0.7/0.3**。架构选择 > 单模型 Local F1。
