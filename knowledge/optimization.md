# Optimization 知识

> 主题:Optimizer、Learning Rate、Scheduler、Weight Decay、Epoch。

## F1 Final Recipe

| 超参          | 值         |
| ------------- | ---------- |
| Optimizer     | AdamW      |
| Learning Rate | 3e-4       |
| Weight Decay  | 1e-4       |
| Epochs        | 18         |
| LR Scheduler  | StepLR(step=7, gamma=0.1) |
| Batch Size    | 32         |
| Image Size    | 224        |

## 关键决策

### AdamW vs SGD
- AdamW:收敛快、weight decay 解耦、5K 数据默认首选
- SGD:本任务未尝试,ImageNet 预训练 + AdamW 已足够

### LR 3e-4
- ImageNet 预训练模型标准 LR (vs from-scratch 1e-3)
- 5K 数据 + 18 epoch:StepLR(7, 0.1) 在 epoch 7/14 各降一档
- CosineAnnealing 备选,但本任务未测

### Weight Decay 1e-4
- 避免 1e-2 (过强,模型塌缩) 和 1e-5 (无正则化)
- 1e-4 是 ImageNet finetune 标准

### Epochs 18
- 5K 数据 / 32 batch = 156 step/epoch × 18 = ~2800 step
- 18 epoch 后 train loss 平稳,val F1 不再涨
- 没用 EarlyStopping (经验值更稳)

## 验证

- F1: Local 0.9329 / Plat 0.9077 (18 epoch)
- 10 epoch: Local 0.92 (明显 underfit)
- 25 epoch: Local 0.93 (无提升,过拟合风险上升)

详细配置: [configs/F1.yaml](../configs/F1.yaml)