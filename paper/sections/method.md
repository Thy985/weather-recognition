# 3. Method

> 节选自 `paper/paper.md` 第 3 节

## 3.1 基础模型
- **EfficientNet-B0** (5.3M params, ImageNet pretrained)
- 选择理由:参数效率高、ImageNet 1K 上准确率强

## 3.2 训练 Recipe (F1)

| 超参              | 值         |
| ----------------- | ---------- |
| Image Size        | 224        |
| Batch Size        | 32         |
| Optimizer         | AdamW      |
| Learning Rate     | 3e-4       |
| Weight Decay      | 1e-4       |
| Label Smoothing   | 0.1        |
| Epochs            | 18         |
| LR Scheduler      | StepLR(7, 0.1) |
| EMA Decay         | 0.999      |
| Noise             | **OFF**    |
| Augmentation      | RRC + h-flip + Rot(15) + ColorJitter |
| Mixup/CutMix      | OFF        |
| Class Weight      | OFF        |

完整 YAML 见 `configs/F1.yaml`。

## 3.3 集成策略 (ENS1)

```
logits = 0.7 * F1_logit + 0.3 * RN50_logit
其中: logits 含 h-flip TTA (平均)
```

- 集成伙伴:**ResNet50** (旧 ABL0 配方训练)
- 集成方式:**加权 logit average**
- TTA:水平翻转 × 2 模型

完整 YAML 见 `configs/ensemble.yaml`。

## 3.4 推理 Pipeline

```
Input Image (cv2 BGR)
  → BGR→RGB
  → PIL.Image
  → Resize(256) + CenterCrop(224)
  → Normalize(ImageNet mean/std)
  → Tensor [1, 3, 224, 224]
  → Model 1 (F1) → logits
  → Model 1 (F1 + h-flip) → logits
  → (avg)
  → Model 2 (RN50) → logits + h-flip avg
  → 0.7 * F1_logits + 0.3 * RN50_logits
  → argmax
  → Label
```

详见 `main.py` 的 `predict()` 实现。

---

详见 `paper/sections/experiment.md` (下一节)