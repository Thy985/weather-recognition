# Mixup / CutMix — Negative Evidence Archive

> **Negative Evidence Card**
> - **Question**: Does sample-interpolation augmentation improve generalization on a small, imbalanced 4-class set?
> - **Hypothesis**: Mixing images+labels acts as a regularizer and lifts macro-F1.
> - **Setup**: F1 recipe otherwise unchanged; alpha ∈ {0.2, 0.5, 1.0}; mix prob 0.5 with CutMix switching.
> - **Result**: Training completed (best_val_f1 = 0.9009, log: `logs/training_E04.log`) but showed the paradoxical **val_acc > train_acc ≈ 0.08** signal; recipe rejected.
> - **Why it looked promising**: near-universal regularization prior in the literature.
> - **Why it failed**: interpolated samples leave the data manifold; the train/val gap inversion is a metric artifact that makes attribution impossible. Not a training crash — a rejection on signal quality (see ledger §C2: checkpoint-selection metric may itself be suspect).
> - **Evidence strength**: ★★★ (single run + anomalous signature)
> - **What we learned**: paradoxical Local behavior is a *stop signal*, stronger than a positive delta.
> - **Revisit?**: Conditional — only after checkpoint-selection is fixed and per-sample prediction dumps exist.

## 为什么做
训练集 ~4993 张，4 类不均衡（rainy 偏多），期望 Mixup 通过样本插值提升泛化。

## 实验设计
- alpha = 0.2, 0.5, 1.0 三档
- 概率 prob = 0.5
- Mixup + CutMix 切换概率 0.5
- 其他保持 F1 配方

## 观察
- 训练 loss 下降正常
- **val_acc 比 train_acc 高 0.08** —— 反常

## 失败原因（推测）
- 验证指标 = Macro F1，但 train metric = 普通 loss
- Mixup 引入的样本不在真实分布上，模型学到了"插值能力"但对真实分布的判别力被稀释

## 最终结论
**关闭 Mixup 与 CutMix**。理由：val_acc > train_acc 0.08 是反常信号，比正向 Plat 提升更值得警惕。
