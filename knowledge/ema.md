# EMA 知识

> 主题:Exponential Moving Average of model weights。

## 采纳配置

```yaml
ema:
  decay: 0.999
  warmup: false  # 全程恒定
  use_for_eval: true
```

## 效果

| 指标       | 无 EMA | 有 EMA | 提升     |
| ---------- | ------ | ------ | -------- |
| Local F1   | 0.929  | 0.933  | +0.004   |
| Plat F1    | (未测) | 0.9077 | 单模型最高 |

## 机制

EMA 在训练中维护 `shadow = decay * shadow + (1-decay) * model`,eval 用 shadow 而非 model。

- **decay=0.999**:5K 数据 / 32 batch = 156 step/epoch,0.999 等效"看 ~1000 步前"
- **平滑后期震荡**:训练后期 loss 抖动大,EMA 抑制这些"最后一公里"噪声
- **零成本**:只需额外 1 份权重拷贝

## 何时不用

- **decay 太大 (0.9999)**:在 5K 数据下 shadow 跟不上 model (有效 step 太短)
- **decay 太小 (0.9)**:等价于几乎无 EMA
- **超大数据 (>100K)**:model 本身已稳定,EMA 收益递减

## 实现

`torch.optim.swa_utils.AveragedModel` 或手写:
```python
shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}
for k in shadow:
    shadow[k] = decay * shadow[k] + (1 - decay) * model.state_dict()[k]
```

详细: [configs/F1.yaml](../configs/F1.yaml) (ema_decay=0.999)