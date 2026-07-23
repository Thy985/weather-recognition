# WeightedRandomSampler 实验 — 失败档案

## 为什么做
rainy 类样本数量远多于 sunny（比例约 5.43:1），期望通过 sampler 让每 batch 类比例均衡。

## 实验设计
- sampler weights = 1 / class_count
- 其他保持 F1 配方

## 观察
- Local F1 下降
- **Rainy 类的 precision 暴跌**（被过采样后模型倾向于"看到 rainy 就猜 rainy"）

## 失败原因
- WRS 改变了 batch 分布，让验证指标和训练指标分布不一致
- 平台测试集分布未知，过采样 rainy 可能与平台分布错位

## 最终结论
**关闭 WRS**。改用 Class Weight（更可控）测试，但 Class Weight balanced 同样破坏 precision → 一并关闭。
最终依赖 loss 自然收敛 + Noise OFF 配方。
