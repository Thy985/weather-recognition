# Runtime Commands (复现命令)

> 端到端复现 F1+RN50 (0.9137 Plat) 的命令序列。

## 1. 数据准备

数据集不在 repo 内 (`.gitignore` 排除)。需自行准备:

```
train/
  train/
    cloudy/*.jpg
    rainy/*.jpg
    snowy/*.jpg
    sunny/*.jpg
```

## 2. 训练 EffNet-B0 (F1 配方)

```bash
# 默认配置就是 F1:Noise OFF, EMA, LS=0.1
python train.py
# 产出: models/best_efficientnet_b0_weather_F1.pth
```

**F1 配方 (config.py 当前值)**:
- IMAGE_SIZE=224 (默认,若为 256 则 F2 失败配方)
- Full Fine-tune 单阶段 (NUM_EPOCHS_PHASE1=0)
- 18 epochs, lr=3e-4, AdamW
- StepLR(7, 0.1)
- EMA decay=0.999
- Label Smoothing=0.1
- Noise OFF (NOISE_AUGMENTATION.enable=False)
- Random Resized Crop + h-flip + Rotation(15) + ColorJitter(轻)

## 3. 训练 ResNet50 (ABL0 配方,集成伙伴)

```bash
python train_resnet18.py  # 注:文件名是 resnet18 但内容是 RN50 (历史命名)
# 产出: models/best_resnet50_weather.pth
```

> ResNet50 用的是更早的 ABL0 配方,**与 F1 故意不同**(架构多样性是 ENS1 有效的关键)。

## 4. 集成权重

main.py 内置:
```python
ENS_WEIGHTS = {"F1": 0.7, "RN50": 0.3}
```

无需额外步骤,`python main.py` 自动加载两个模型。

## 5. 平台提交

```bash
# 1. 复制权重到 results/
cp models/best_efficientnet_b0_weather_F1.pth results/model_sample.pth
cp models/best_resnet50_weather.pth results/model_sample_resnet50.pth

# 2. 平台调用 python main.py (或对应接口)
#    main.py 的 predict() 接受 numpy/PIL/path,返回 label
```

## 6. 验证复现

```bash
# 端到端冒烟测试
python scripts/smoke_test.py

# Local 评估 (499 val, 不上平台)
python scripts/eval_tta.py

# Hard Cases 复现
python scripts/dump_hard_cases.py
```

## 时间线 (单次完整复现)

| 步骤 | 时间 (估) |
| ---- | --------- |
| 数据准备 | 10 min (下载/解压) |
| EffNet 训练 | 12 min |
| RN50 训练 | 15 min |
| 集成评估 | 1 min |
| 冒烟测试 | 30 sec |
| **总计** | **~40 min** |

## 已知非确定性

- 训练-验证划分固定 (SEED=42),可复现
- 但 GPU 算法选择未强制 deterministic → 训练结果有 ±0.001 抖动
- 平台测试集不可控,Plat F1 可能有 ±0.001 抖动

## 复现失败的常见原因

| 现象 | 排查 |
| ---- | ---- |
| 模型 F1 ~0.85 (低) | 检查 IMAGE_SIZE=224 (非 256) |
| val_acc > train_acc | 关闭 Mixup/CutMix |
| 集成 Plat 下降 | 检查 ENS_WEIGHTS = (0.7, 0.3) |
| predict() 报 KeyError | state_dict 前缀 (main.py 已兼容) |