# IMAGE_SIZE=256 (F2) — Negative Evidence Archive

> **Negative Evidence Card**
> - **Question**: Does higher input resolution improve fine-grained weather discrimination?
> - **Hypothesis**: More pixels → more texture evidence → higher F1 on both Local and Platform.
> - **Setup**: F2 run — IMAGE_SIZE=256 end-to-end, otherwise F1 recipe; inference Resize(288)+CenterCrop(256). Primary source: `models/train_F2_256.log` (best_val_f1=0.9366).
> - **Result**: Local ↑ +0.0037 (0.9366), Platform ↓↓ −0.0186 (**0.8891**). Cleanest reversal in the project.
> - **Why it looked promising**: monotone-resolution intuition + a genuine Local gain.
> - **Why it failed**: [HYPOTHESIS] larger inputs amplify fit to the *training* distribution; BN statistics and learned patterns shift away from whatever the hidden set contains. Local's 499 samples could not warn us.
> - **Evidence strength**: ★★★★★ (both numbers platform/single-source verified; strongest Local↑Plat↓ case)
> - **What we learned**: 224 frozen thereafter; Local Plateau ≠ Platform Optimum became a named law in this repo.
> - **Revisit?**: No for training resolution; inference-time multi-scale TTA remains open ([future_work F3](../../research/future_work.md)).

## 为什么做
F1 (224) Local F1=0.9329，期望更大输入分辨率提升细粒度识别能力。

## 实验设计
- F2 训练: IMAGE_SIZE=256, 其他保持 F1 配方
- 推理: IMAGE_SIZE=256, Resize(288)+CC(256)

## 观察
- **Local F1: 0.9366** (比 224 高 +0.0037)
- **Platform F1: 0.8891** (比 224 低 -0.0186)
- 完全反方向

## 最终结论
**回滚到 224**。这是 Local Plateau ≠ Platform Optimum 的最强证据。
