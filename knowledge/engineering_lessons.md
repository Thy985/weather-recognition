# Engineering Lessons (工程经验)

> 从 7 次平台提交、22 个脚本、~30 个训练实验中提炼的工程经验。
> 不涉及具体模型性能，只涉及"如何高效做出好的模型"。

---

## 1. 训练 Pipeline 经验

### 1.1 单阶段 vs 两阶段

| 场景 | 推荐 | 原因 |
| ---- | ---- | ---- |
| 小数据集 (1K-10K) 分类 | **Full FT 单阶段** | ImageNet 特征已足够好，2-stage 浪费 epoch |
| 大数据集 (10万+) | 2-stage (freeze->unfreeze) | 稳定收敛 |
| 目标检测 | 几乎都 2-stage | Fast/Mask R-CNN 风格 |
| 自监督预训练 | 全 FT | 大模型对齐下游 |

### 1.2 学习率与调度

| 选择 | 适用 | 备注 |
| ---- | ---- | ---- |
| AdamW (lr=3e-4) | 全 FT 默认 | 收敛快、稳定 |
| StepLR(step=7, gamma=0.1) | 小数据集 | 比 CosineWarm 略优 |
| ReduceLROnPlateau | 大数据集 | 自适应 |
| Warmup 5 epoch | 大 batch / 大模型 | 避免早期不稳定 |

### 1.3 Batch Size

| 限制 | 选择 |
| ---- | ---- |
| 32GB GPU | BS=32 全 FT EffNet 够用 |
| 显存 < 8GB | 梯度累积或冻结 backbone |
| 平台部署 | BS 不影响推理，但影响训练稳定性 |

### 1.4 Epoch 数量

- **18 epochs** 对 5K 数据集 (4494 train) 足够
- StepLR(step=7) 让 LR 在 epoch 7, 14 各降 10x
- 训练时间 ~10 min/epoch on RTX 3090

## 2. 正则化与增强

### 2.1 默认开启 (零风险)

| 增强 | 增益 | 备注 |
| ---- | ---- | ---- |
| Random Resized Crop | +0.003 | 标配 |
| Horizontal Flip | +0.002 | TTA 复用 |
| Rotation (±15°) | ~0 | 防过拟合 |
| Color Jitter (轻) | +0.002 | 不破坏主色 |
| **EMA (decay=0.999)** | **+0.003-0.005** | **每 epoch 稳定提升** |
| **TTA (h-flip)** | **+0.005-0.010** | **几乎零成本** |
| **Label Smoothing 0.1** | **+0.003** | **抗标签噪声** |

### 2.2 默认关闭 (高风险)

| 方法 | 风险 | 失败案例 |
| ---- | ---- | -------- |
| Noise Composite (5 种全开) | 分布偏移 | NoiseCombo Plat 严重下降 |
| Mixup | 标签破坏 | val_acc > train_acc 0.08 异常 |
| CutMix | 同 Mixup | 同 |
| WeightedRandomSampler | precision 暴跌 | 5.43x 权重 -> 极端 |
| Class Weight (balanced) | 同 WRS | 同 |
| MedianFilter + Sharpen | 损失低频 | Local -0.0299 |
| CosineWarm LR | 略低 StepLR | E02 测试 |
| Larger IMAGE_SIZE | 训练分布偏移 | F2 Plat -0.0186 |

## 3. 模型选择

### 3.1 主流 backbone 对比

| 模型 | 参数量 | ImageNet Top-1 | 备注 |
| ---- | ------ | -------------- | ---- |
| ResNet18 | 11.7M | 69.8% | 太浅，集成立马拖后腿 |
| ResNet50 | 25.6M | 76.1% | 老 baseline，集成有效 |
| EfficientNet-B0 | 5.3M | 77.1% | **单模型冠军** |
| ViT-B/16 (CLIP) | 86M | 80+ | 平台不可部署 |

### 3.2 集成伙伴选择

**好的伙伴 (Plat +)**：
- 与主模型架构差异大 (CNN vs ResNet)
- 用不同训练配方 (新 vs 旧)
- 不同超参 (lr, epochs)

**坏的伙伴 (Plat -)**：
- 同架构 (EffNet + EffNetV2)
- 同配方 (F1 + F1_StochasticDepth)
- 同 IMAGE_SIZE

### 3.3 集成权重

| Local 选择 | Plat 实际 | 教训 |
| ---------- | --------- | ---- |
| 0.7 / 0.3 (F1/RN50) | 0.9137 ✓ | 默认起点 |
| 0.75 / 0.25 | 0.9126 | Local plateau 误导 |
| 0.80 / 0.20 | (未测) | 推测也类似 |
| 0.5 / 0.5 | (未测) | 推测更低 |

> 起点固定 0.7/0.3，改权重必须 Plat 验证。

## 4. 推理 Pipeline

### 4.1 推荐

```
Input (cv2 BGR)
  -> BGR->RGB
  -> PIL.Image
  -> Resize(256) + CenterCrop(224)
  -> Normalize(ImageNet mean/std)
  -> Tensor [1, 3, 224, 224]
  -> Model + h-flip avg
  -> Weighted logit average
  -> argmax
```

### 4.2 推理增强 (TTA)

- **Horizontal Flip**: 几乎免费 (+0.5-1%)
- **Multi-scale**: 224+256+288 可能 +0.3% 但慢 3x
- **Color Jitter**: 不建议 (颜色是天气主信号)

### 4.3 推理后处理 (默认关闭)

- ❌ MedianFilter (模糊边缘)
- ❌ UnsharpMask (过度锐化)
- ❌ 颜色直方图均衡 (破坏自然色彩)

## 5. 状态字典处理

### 5.1 常见问题

训练时 `model = WeatherClassifier(...)`，state_dict key 带 `model.` 前缀。
但有些脚本保存时不带前缀 (如 `torch.save(model.state_dict())` 直接保存)。

### 5.2 通用修复 (main.py 已实现)

```python
def _load_single_model(model, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    if sd and not next(iter(sd)).startswith("model."):
        sd = {f"model.{k}": v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model
```

## 6. 平台部署

### 6.1 部署前必检清单

- [ ] 权重文件 ≤ 平台限制
- [ ] 推理时间 ≤ 平台限制
- [ ] 所有依赖包都在平台镜像 (注意 `open_clip`, `transformers` 等)
- [ ] predict(X) 函数签名匹配平台约定
- [ ] 输入是 numpy array / PIL.Image / path
- [ ] 输出是 label (int/str) 或概率分布

### 6.2 推理性能

| 设备 | EffNet 单模型 | ENS1 (2 模型 TTA) |
| ---- | ------------- | ----------------- |
| CPU | ~50ms | ~200ms |
| GPU (3090) | ~5ms | ~20ms |
| 平台限制 (估) | ~1000ms | 可能紧 |

> 平台可能限 CPU，所以推理时间是隐患。当前实现未优化 batch。

## 7. 文件组织

### 7.1 推荐结构

```
project/
├── main.py              # 比赛入口
├── config.py            # 全局配置
├── train.py             # 主训练
├── {model}.py           # 模型定义
├── dataset.py           # 数据加载
├── train/, test/        # 数据
├── models/              # 训练产物
│   ├── competition/     # 最终提交
│   ├── ablation/        # 消融实验
│   ├── noise/           # 噪声消融
│   └── clip/            # CLIP 实验
├── experiments/         # 实验记录
│   ├── experiment_database.md
│   ├── evidence_map.md
│   └── negative_results/
├── knowledge/           # 知识沉淀
├── paper/               # 论文素材
├── analysis/            # 深度分析
├── logs/                # 训练日志
├── reports/             # 项目文档
└── timeline.md          # 时间线
```

### 7.2 命名约定

| 类型 | 格式 | 示例 |
| ---- | ---- | ---- |
| 实验权重 | `best_{model}_{recipe}.pth` | `best_efficientnet_b0_weather_F1.pth` |
| 备份 | `{name}_backup.pth` | `best_efficientnet_b0_weather_F1_backup.pth` |
| 失败 | `{name}_FAILED.pth` | `best_efficientnet_b0_weather_E04_FAILED.pth` |
| 训练日志 | `train_{recipe}.log` | `train_F1.log` |
| 历史 JSON | `training_history_{recipe}.json` | `training_history_F1.json` |

## 8. 调试技巧

### 8.1 训练时不收敛

| 症状 | 排查 |
| ---- | ---- |
| Loss = NaN | 学习率过大 / 数据有 NaN |
| val_acc < train_acc 巨大 | 数据泄漏 / Mixup 异常 |
| Loss 不下降 | LR 过小 / 模型冻结 |
| 突然上升 | 梯度爆炸 / 数据 shuffle 错 |

### 8.2 推理时出错

| 症状 | 排查 |
| ---- | ---- |
| KeyError: model.X | state_dict 前缀不匹配 |
| RuntimeError: size mismatch | num_classes 不匹配 (4 vs 1000) |
| IndexError: list index out | 标签映射错 |
| 所有预测同一类 | 权重没加载 / 类别不平衡严重 |

### 8.3 性能差但训练看起来正常

- 检查 **Local-Platform gap**
- 检查 **推理 pipeline** (TTA 是否应用、Normalize 是否对)
- 检查 **state_dict** 是否真的加载了 (打印 param sum)

## 9. 实验管理

### 9.1 单变量消融

**永远只改一个变量**：

✅ 对：`EMA ON vs EMA OFF` (其余完全一致)
❌ 错：`EMA ON + LS=0.1 + LR=2e-4` (3 个变量)

### 9.2 失败记录

每个失败的实验**必须记录**：
- 改了什么
- Local F1
- Plat F1 (如果跑了)
- 推测的失败机制
- 教训

> 详见 `experiments/negative_results/` (7 个详细档案)

### 9.3 Evidence Map

为每个方法/技巧标注方向 (+/-) 和证据等级 (★~★★★★★)，避免半年后遗忘或幻觉。

详见 `experiments/evidence_map.md`。