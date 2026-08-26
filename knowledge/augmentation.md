# Augmentation 知识

> 主题:训练时的几何/颜色增强、Mixup/CutMix、标签平滑、随机采样。

## 推荐 (F1 recipe 已采纳)

| 增强              | 强度        | 理由                                   |
| ----------------- | ----------- | -------------------------------------- |
| RandomResizedCrop | scale=(0.7, 1.0) | 标准 ImageNet recipe |
| Horizontal Flip   | p=0.5       | 天气无左右语义,免费收益                |
| Rotation          | ±15°        | 摄像头角度抖动模拟,Local +0.003        |
| ColorJitter       | 0.2/0.2/0.2 | 模拟不同曝光,Local +0.002              |
| Label Smoothing   | 0.1         | 零风险默认,Local +0.003,无副作用       |

## 拒绝

| 技术         | 状态     | 证据                                    |
| ------------ | -------- | --------------------------------------- |
| Mixup        | OFF      | val_acc > train_acc 0.08 异常,混合标签破坏验证 |
| CutMix       | OFF      | 同 Mixup                                |
| WeightedRandomSampler | OFF | 5.43x 权重 → precision 暴跌       |
| Class Weight | OFF      | LS=0.1 已足够,显式权重在不平衡时反而伤害 majority |

详细档案: [experiments/negative_results/mixup.md](../experiments/negative_results/mixup.md), [experiments/negative_results/weighted_random_sampler.md](../experiments/negative_results/weighted_random_sampler.md)

## 失败模式

- **val_acc > train_acc 反常**: Mixup/CutMix 让训练目标不一致,验证时模型"突然"见到硬标签反而更高。这不是 overfit,是 metric artifact。
- **WRS precision 暴跌**: 强行让 sunny (少数类) 多采样,但模型学到"高频见到 sunny=噪声",对真实 sunny 反而 precision ↓。

## 通用规则

1. **先试 baseline (RRC + h-flip + ColorJitter)**,再决定加什么
2. **Mixup/CutMix 在小数据 + 类别少 (4 类) 时收益可疑**
3. **类不平衡用 LS=0.1 软化标签,不用 WRS**
4. **加任何增强先跑 Local,再 Plat 验证**