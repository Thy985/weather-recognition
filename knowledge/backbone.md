# Backbone 知识

> 主题:主干网络选择 (EfficientNet / ResNet / ConvNeXt 等)。

## 选型对比

| Backbone      | Params  | ImageNet Top1 | Local F1 | Plat F1 |
| ------------- | ------- | ------------- | -------- | ------- |
| ResNet50 (旧 ABL0) | 25M   | 76.1%         | 0.891    | 0.8907  |
| EfficientNet-B0 | 5.3M  | 77.1%         | **0.9329** | **0.9077** |
| ResNet18 (新) | 11M     | 69.8%         | 0.9228   | 0.8956  |

详细配置: [configs/E01.yaml](../configs/E01.yaml), [configs/F1.yaml](../configs/F1.yaml)

## 关键决策

### 选 EfficientNet-B0 作 F1 主干
- **参数效率最高**:5.3M vs RN50 25M (4.7x 紧凑)
- **5K 数据下不易过拟合**:小模型 + ImageNet 预训练 = 强 baseline
- **MBConv 归纳偏置**:对图像纹理敏感,适合天气分类 (云/雨/雪纹理差异)

### ResNet50 留作集成伙伴
- **架构差异大**:EfficientNet (MBConv) vs ResNet (Bottleneck)
- **ImageNet 1K 上同档 (76.1% vs 77.1%)** 但归纳偏置不同
- **旧配方反而好**:ABL0 (旧) 比 RN18 (新配方) 在集成中更互补
  - 机制:不同 recipe → 不同局部最优 → 集成 diversity 大

### 拒绝 RN18 作伙伴
- RN18 Local 0.9228 比 RN50 0.8910 **单模型强**
- 但 RN18 + F1 Plat 0.8956 vs RN50 + F1 Plat **0.9137**
- 原因:RN18 与 EffNet-B0 架构差异不够 (都是浅层 CNN),集成多样性不足

## 未尝试 (但可考虑)

- **ConvNeXt-Tiny**:架构差异大,可作集成伙伴 (未跑)
- **Swin-Tiny**:Transformer family,与 CNN 互补 (未跑)
- **MaxViT / MobileViT**:混合架构 (未跑)
- **EfficientNet-B3/B4**:更大 EffNet,可能过拟合 5K (未跑)

## Backbone 选择原则

1. **先选 ImageNet 强 + 小模型** (EfficientNet-B0 / MobileNetV3)
2. **集成伙伴选架构差异大 + 同档精度**
3. **拒绝用 ImageNet 弱模型** (RN18 69.8% 即使集成也无多样性)
4. **未跑就先做 Local 评估,再 Plat 验证**

详细档案: [experiments/negative_results/rn18_replacement.md](../experiments/negative_results/rn18_replacement.md)