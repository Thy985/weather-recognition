# TTA 知识

> 主题:Test-Time Augmentation (推理时数据增强)。

## F1 配置 (默认开启)

```yaml
tta:
  methods:
    - horizontal_flip  # 原图 + 翻转 → 平均 logits
  # 其他 (未开): multi_scale, color_jitter, rotation
```

## 效果

| 指标     | 无 TTA | 有 TTA (h-flip) | 提升     |
| -------- | ------ | --------------- | -------- |
| Local F1 | 0.924  | 0.933           | +0.009   |
| Plat F1  | (未测) | 0.9077          | 单模型最高 |

## 机制

- **h-flip 是"免费"增强**:天气无左右语义,翻转不改变标签
- **logit 平均**比 **vote** 强 (保留概率信息)
- **2 路 h-flip** 是性价比最高 (回报/计算)

## 拒绝 / 谨慎

| TTA 形式        | 状态     | 原因                                 |
| --------------- | -------- | ------------------------------------ |
| Horizontal Flip | ✅ 开启  | 免费                                 |
| Vertical Flip   | ❌ 关闭  | 颠倒天空/地面,语义改变               |
| Multi-Scale     | ❌ 关闭  | 224 训练,用 256/288 推理 = 分布偏移 |
| Rotation        | ❌ 关闭  | 同 Vertical,语义改变                  |
| ColorJitter     | ❌ 关闭  | 推理时颜色改变可能伤害 sunny (蓝空) |

## 多模型 TTA 叠加

集成时每个模型独立 TTA:
```
logits_ens = 0.7 * TTA(F1) + 0.3 * TTA(RN50)
```

详细: [configs/ensemble.yaml](../configs/ensemble.yaml) (tta: horizontal_flip)

## TTA 原则

1. **优先 h-flip** (几乎无成本,通用)
2. **multi_scale 仅当训练 multi_scale** (否则分布偏移)
3. **不要做语义改变的 TTA** (vflip / 强 rotation)
4. **TTA 路数 ≤ 4** (再增加回报递减,推理时间 × N)
5. **logit 平均 > vote** (保留不确定性)