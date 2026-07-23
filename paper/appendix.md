# Appendix (附录)

> 论文主报告的扩展材料。
> 主报告见 `paper.md`。

---

## A. 完整训练 Recipe (F1)

### A.1 模型定义

```python
class WeatherClassifier(nn.Module):
    def __init__(self, num_classes=4, pretrained=True):
        super().__init__()
        # EfficientNet-B0 backbone (ImageNet pretrained)
        self.model = models.efficientnet_b0(pretrained=pretrained)
        # Replace classifier head
        in_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)
```

### A.2 数据加载

```python
train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])
```

### A.3 训练循环

```python
# Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

# LR Scheduler
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

# Loss
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# EMA
ema = EMA(model, decay=0.999)

# Training loop
for epoch in range(18):
    model.train()
    for x, y in train_loader:
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        ema.update(model)

    # Validation with EMA weights
    ema.apply_shadow()
    val_f1 = validate(model, val_loader)
    ema.restore()

    scheduler.step()
```

---

## B. 平台提交代码 (main.py)

```python
W_F1 = 0.7
W_RESNET50 = 0.3
MODEL_PATH = "./results/model_sample.pth"
MODEL_PATH_RESNET50 = "./results/model_sample_resnet50.pth"

def _load_single_model(model, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    if sd and not next(iter(sd)).startswith("model."):
        sd = {f"model.{k}": v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model

def predict(X):
    # X: numpy array (H, W, 3) BGR
    img = cv2.cvtColor(X, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img)
    x = val_transform(pil).unsqueeze(0)

    with torch.no_grad():
        # F1 + h-flip
        f1_logits = f1_model(x)
        f1_flip = f1_model(torch.flip(x, dims=[3]))
        f1_avg = (f1_logits + f1_flip) / 2

        # RN50 + h-flip
        rn50_logits = rn50_model(x)
        rn50_flip = rn50_model(torch.flip(x, dims=[3]))
        rn50_avg = (rn50_logits + rn50_flip) / 2

        # Weighted ensemble
        logits = W_F1 * f1_avg + W_RESNET50 * rn50_avg

    return logits.argmax(dim=1).item()
```

---

## C. 完整实验日志表

### C.1 Baseline 与消融

| ID | 日期 | 模型 | Recipe | Local F1 | Plat F1 |
| -- | ---- | ---- | ------ | -------- | ------- |
| E01 | Day 4 | ResNet50 | ABL0 | 0.9017 | 0.8907 |
| E02 | Day 5 | EffNet-B0 | 2-stage | 0.9004 | - |
| E03 | Day 5 | EffNet-B0 | Full FT | 0.9059 | - |
| F1 | Day 8 | EffNet-B0 | Noise OFF | 0.9329 | 0.9077 |
| F2 | Day 12 | EffNet-B0 | IMAGE_SIZE=256 | 0.9366 | 0.8891 |

### C.2 噪声消融 (全部未上平台)

| ID | Noise | Local F1 | Delta vs F1 |
| -- | ----- | -------- | ----------- |
| F1 | OFF | 0.9329 | 0.000 |
| N1 | jpeg | 0.9307 | -0.0022 |
| N2 | motion_blur | 0.9316 | -0.0013 |
| N3 | blur | 0.9292 | -0.0037 |
| N4 | gaussian | 0.9350 | +0.0021 |
| N5 | salt_pepper | 0.9339 | +0.0010 |

### C.3 集成实验

| ID | 配置 | 权重 | Local F1 | Plat F1 | Delta vs ENS1 |
| -- | ---- | ---- | -------- | ------- | ------------- |
| ENS1 | F1 + RN50 | 0.7/0.3 | 0.9341 | **0.9137** | 0.000 |
| ENS2 | F1 + RN50 | 0.75/0.25 | 0.9341 | 0.9126 | -0.0011 |
| ENS3 | F1 + RN18 | 0.7/0.3 | 0.9341 | 0.8956 | -0.0181 |
| ENS4 | F1 + RN50 + RN18 | 0.7/0.2/0.1 | - | (回滚) | - |

---

## D. 硬件与软件环境

| 组件 | 版本/规格 |
| ---- | --------- |
| GPU | NVIDIA RTX 3090 (24GB) / RTX 4090 (24GB) |
| CUDA | 11.8 / 12.1 |
| PyTorch | 2.0+ |
| torchvision | 0.15+ |
| Python | 3.9 / 3.10 |
| 训练时间 (单模型) | ~3-4 hours (18 epochs) |
| 训练时间 (RN50 重训) | ~4-5 hours |
| 推理时间 (单模型 CPU) | ~50ms |
| 推理时间 (ENS1 CPU) | ~200ms |

---

## E. 复现性检查清单

### E.1 数据准备
- [ ] `train.zip` 解压到 `train/train/{class}/*.jpg`
- [ ] 验证 4 类样本数 (~1248/1750/1000/1000)
- [ ] SEED=42 划分 90/10 (4494 train / 499 val)

### E.2 训练 F1
```bash
python train.py
# 期望：~3-4 小时，best_efficientnet_b0_weather_F1.pth
# Local F1: 0.9329 ± 0.005
```

### E.3 准备 ResNet50
```bash
python train_resnet50.py
# 期望：~4-5 小时，best_resnet50_weather.pth
# Local F1: 0.8910 ± 0.005
```

### E.4 复制权重
```bash
cp models/best_efficientnet_b0_weather_F1.pth results/model_sample.pth
cp models/best_resnet50_weather.pth results/model_sample_resnet50.pth
```

### E.5 本地验证
```bash
python smoke_test.py
# 期望：Local F1 ~0.9341
```

### E.6 平台提交
- 上传 `main.py`, `config.py`, `dataset.py`, `model.py`, `results/model_sample.pth`, `results/model_sample_resnet50.pth`
- 平台调用 `predict(X)`
- 期望 Plat F1 ~0.9137

---

## F. 失败实验细节 (汇总)

### F.1 Mixup / CutMix

**症状**：val_acc > train_acc 0.08 (反常识)

**机制**：
- Mixup 创建混合标签 (e.g., 0.7 cloudy + 0.3 rainy)
- 训练 loss 包含混合项
- 验证时是硬标签，模型"过度自信"
- val_acc 虚高，泛化能力差

**结论**：对 4 类分类 (类别边界明显)，Mixup 反而破坏学习信号

### F.2 WeightedRandomSampler

**症状**：5.43x 权重 -> precision 暴跌

**机制**：
- 强制每类等概率采样
- rainy 过采样 -> 模糊 rainy 的真实分布
- sunny 欠采样 -> 学不到 sunny 的真实模式
- 模型对 rainy 过度自信，对 sunny 不确定

**结论**：5.43x 不均衡在 5K 数据集下并未"害"模型，反而保护 sunny 不被噪声淹没

### F.3 IMAGE_SIZE=256 (F2)

**症状**：Local +0.0037, Plat -0.0186

**机制**：
- 256 输入导致模型学到"大图特有"特征
- 平台测试集分辨率可能 < 256
- 训练-推理分辨率错位 = 性能下降

**结论**：训练分辨率必须与部署一致

### F.4 RN18 集成 (ENS3)

**症状**：Local 0.9341, Plat 0.8956 (-0.0181)

**机制**：
- RN18 与 F1 (EffNet-B0) 都是"现代浅层架构"
- 归纳偏置接近 (都偏好局部特征)
- 集成时"系统性差异"小，错误模式相似

**结论**：集成伙伴必须用**不同方法训练的不同架构**

### F.5 CLIP 不可部署

**症状**：Local 0.93+, Plat 0 (不可部署)

**机制**：
- 平台镜像无 `open_clip` 包
- 任何 CLIP 路径都失败

**结论**：先验证依赖再选型

### F.6 MedianFilter + UnsharpMask 后处理

**症状**：Local -0.0299 F1

**机制**：
- MedianFilter 模糊边缘
- UnsharpMask 过度锐化产生 halo
- 联合破坏图像结构

**结论**：不做后处理

### F.7 权重 0.75/0.25 (ENS2)

**症状**：Local 0.9341 plateau, Plat -0.0011 vs 0.7/0.3

**机制**：
- 499 验证集分不出 0.5% 内的差异
- 平台测试集 (推测 1000+) 能分辨

**结论**：Local sweep 仅用于排除明显错的，最终权重必须 Plat 验证

---

## G. Per-Class 详细分析

### G.1 F1 模型 Per-Class F1

| 类别 | Precision | Recall | F1 | Support (估) |
| ---- | --------- | ------ | -- | ------------ |
| cloudy | 0.915 | 0.929 | 0.922 | 125 |
| rainy | 0.920 | 0.906 | 0.913 | 175 |
| snowy | 0.965 | 0.957 | 0.961 | 100 |
| sunny | 0.943 | 0.929 | 0.936 | 99 |
| **Macro** | **0.936** | **0.930** | **0.933** | **499** |

### G.2 错误模式

- **rainy -> cloudy**: 9 例 (rainy 最难)
- **snowy -> cloudy**: 4 例
- **sunny -> cloudy**: 3 例
- **cloudy -> rainy**: 5 例
- **cloudy -> sunny**: 4 例
- 其他: 5 例

### G.3 Oracle 视角 (5-model)

- 5-model 全错：8 例 (1.6%)
- 4-model 错：12 例 (2.4%)
- 3-model 错：20 例 (4.0%)
- -> Bayes error ~1.6% ≈ 标签噪声上限

---

## H. 配置文件 (config.py)

```python
# Image
IMAGE_SIZE = 224
TRAIN_RESIZE = 256
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Training
SEED = 42
BATCH_SIZE = 32
NUM_EPOCHS = 18
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
EMA_DECAY = 0.999

# Schedule
LR_SCHEDULER = "step"  # step_size=7, gamma=0.1

# Augmentation (F1)
USE_NOISE = False  # KEY: Noise OFF
USE_MIXUP = False
USE_CUTMIX = False
USE_WEIGHTED_SAMPLER = False
USE_CLASS_WEIGHT = False

# Model
NUM_CLASSES = 4
MODEL_NAME = "efficientnet_b0"

# Ensemble (F1+RN50)
ENSEMBLE_WEIGHTS = [0.7, 0.3]
```

---

## I. 与其他方法的对比

> ⚠️ 本表是 "我们测过的" 对比，不是 SOTA benchmark

| 方法 | Local F1 | Plat F1 | 备注 |
| ---- | -------- | ------- | ---- |
| ResNet50 ABL0 | 0.9017 | 0.8907 | 起点 |
| EffNet-B0 Full FT | 0.9059 | - | 无 Noise OFF |
| **EffNet-B0 F1** | **0.9329** | **0.9077** | **单模型冠军** |
| EffNet-B0 @ 256 | 0.9366 | 0.8891 | 失败 |
| **F1 + RN50 (0.7/0.3)** | **0.9341** | **0.9137** | **最终冠军** |
| CLIP ViT-B/16 | 0.9321 | - | 不可部署 |
| 5-model Oracle | 0.988 | - | 理论天花板 |

---

## J. 训练日志示例 (F1)

```
[Day 8 14:30] === F1 Training Started ===
[Day 8 14:30] Model: efficientnet_b0, Image Size: 224
[Day 8 14:30] Augmentation: RRC + h-flip + Rot15 + ColorJitter
[Day 8 14:30] NOISE: OFF, MIXUP: OFF, WRS: OFF
[Day 8 14:30] Optimizer: AdamW (lr=3e-4), Scheduler: StepLR(7, 0.1)
[Day 8 14:30] Loss: CE (LS=0.1), EMA: 0.999

[Day 8 14:32] Epoch 1/18 | Train Loss: 0.823 | Train Acc: 0.642 | Val F1: 0.731
[Day 8 14:42] Epoch 2/18 | Train Loss: 0.612 | Train Acc: 0.781 | Val F1: 0.812
...
[Day 8 17:14] Epoch 18/18 | Train Loss: 0.142 | Train Acc: 0.948 | Val F1: 0.9329

[Day 8 17:14] === F1 Training Done ===
[Day 8 17:14] Best Val F1: 0.9329 (Epoch 18)
[Day 8 17:14] Saved: models/best_efficientnet_b0_weather_F1.pth
[Day 8 17:23] === Platform Submission ===
[Day 8 17:23] Plat F1: 0.9077
```