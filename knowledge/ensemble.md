# Ensemble 知识

> 主题:模型集成策略、权重选择、伙伴选择。

## Champion (Plat 0.9137)

```yaml
ensemble:
  models:
    - name: F1
      weight: 0.7
      type: efficientnet_b0
    - name: RN50
      weight: 0.3
      type: resnet50 (旧 ABL0 配方)
  fusion: weighted_logit_average
  tta: horizontal_flip
```

详细: [configs/ensemble.yaml](../configs/ensemble.yaml)

## 集成原则

### 1. 架构差异 > 单模型强度
- **RN50 (旧, Local 0.891) + F1 (Local 0.933)** → Plat **0.9137** ✅
- **RN18 (新, Local 0.923) + F1** → Plat 0.8956 ❌
- 机制:集成要的是"系统性差异" (architecture diversity),不是"训练差异"
- EffNet + ResNet 互补,EffNet + ResNet 同代不互补

### 2. 权重选择:必须 Plat 验证
- Local weight sweep 在 0.75-0.90 是 plateau (都 0.9341)
- Plat 验证:0.7/0.3 = 0.9137 vs 0.75/0.25 = 0.9126 (-0.0011)
- **499 样本分辨不出 0.5% 内差异,Local plateau 是分辨率问题**
- 默认 0.7/0.3 起步,改 1 步必须 Plat 验证

### 3. TTA × Ensemble 叠加
- 单模型 TTA h-flip: Local +0.005-0.010
- 集成后再 TTA:Plat 总 +0.018-0.024
- TTA 不要超过 4 路 (回报递减)

## 拒绝

| 配置                | Plat     | 原因                                  |
| ------------------- | -------- | ------------------------------------- |
| F1 + RN18 (0.7/0.3) | 0.8956   | 架构太近,无系统性差异                 |
| F1 + RN50 (0.75/0.25) | 0.9126 | Local plateau 误导                   |
| CLIP Oracle 5-model | ❌ 未部署 | open_clip 在平台不可用               |
| 3-model (F1+RN50+ConvNeXt) | 未测 | 增加复杂度但 Plat 收益未验证 |

详细档案: [experiments/negative_results/rn18_replacement.md](../experiments/negative_results/rn18_replacement.md), [experiments/negative_results/weight_75_25.md](../experiments/negative_results/weight_75_25.md)

## 集成伙伴的 4 个必要条件

1. **Plat 可部署** (CLIP 等不可)
2. **架构差异大** (CNN depth / family)
3. **独立训练** (不同 recipe / 数据)
4. **Local F1 ≥ 0.85** (太弱拖累)