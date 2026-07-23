# Conclusions (已确认结论)

> 只记录**有实验证据**的结论
> 没有验证的不写在这里
> 这是论文 Results 的直接素材

---

## 黄金配方

- **EffNet-B0 + Full FT + Noise OFF + EMA + TTA + h-flip ensemble (0.7/0.3)**
- **平台 F1: 0.9137** (7 次提交中最佳)

---

## 单点确认

✓ **Full Fine-tune > 2-stage** (Local 0.9059 vs 0.9004,小数据集)

✓ **EMA 提供稳定 +0.003-0.005/epoch** (decay=0.999)

✓ **TTA (h-flip) 提供 +0.005-0.010** (单推理几乎零成本)

✓ **Ensemble F1+ResNet50 (0.7/0.3) > 单模型** (+0.0060 Plat)

✓ **Ensemble F1+ResNet18 (0.7/0.3) < 单模型** (-0.0121 Plat,架构不互补)

✓ **Noise OFF 是 Plat 最佳** (F1 0.9077,N1-N5 全部未上 Plat)

✓ **Local 提升 ≠ Plat 提升** (多次 Gap 0.01-0.02)

✓ **IMAGE_SIZE 224 > 256 在 Plat 上** (Local 反转)

---

## 已否定

✗ "合成 Noise 提升泛化"——在 Plat 上未验证,可能是有害的

✗ "Ensemble 无脑加模型"——架构不互补反而拖累

✗ "2-stage FT 更稳定"——本数据集小,直接 Full FT 更好

✗ "Local sweep 决定权重"——499 样本分辨力不够

---

## 仍未知

- 5 种 Noise 同时开启 (Combo):从未实验
- CLIP 与 EffNet 的 Plat Ensemble:未实验(平台缺 open_clip)
- ConvNeXt-Tiny 基线:已规划未跑
