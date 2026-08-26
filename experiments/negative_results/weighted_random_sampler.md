# WeightedRandomSampler — Negative Evidence Archive

> **Negative Evidence Card**
> - **Question**: Should batch class balance be forced when classes are imbalanced 5.43:1?
> - **Hypothesis**: Rebalancing batches lifts minority-class recall and macro-F1.
> - **Setup**: sampler weights = 1/class_count, rest = F1 recipe. Follow-up variant: balanced class weights (same 5.43× ratio).
> - **Result**: Local F1 dropped; **rainy precision collapsed** (oversampled model over-predicts rainy). Class-weight variant reproduced the failure.
> - **Why it looked promising**: textbook prescription for imbalance.
> - **Why it failed**: error analysis showed minorities were *not* recall-limited — errors concentrated in sunny↔cloudy boundaries; forcing balance destroyed majority precision to buy recall nobody needed.
> - **Evidence strength**: ★★★ (two independent mechanisms, same failure mode)
> - **What we learned**: diagnose the confusion structure before rebalancing; imbalance ≠ automatically harmful.
> - **Revisit?**: No.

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
**关闭 WRS**。Class Weight balanced 同样破坏 precision → 一并关闭。
最终依赖 loss 自然收敛 + Noise OFF 配方。
