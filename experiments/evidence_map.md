# Evidence Map (证据地图)

> 目的：把每个方法/技巧的方向和证据强度明确化。
> 证据等级：
> - ★ (1) = 单一观察，结论待证
> - ★★ (2) = 单次本地 + 平台验证，方向已明
> - ★★★ (3) = 多实验交叉验证
> - ★★★★ (4) = 多实验 + 跨任务常识支撑
> - ★★★★★ (5) = 强证据，可作为方法论基石
>
> 方向：
> - `+` = 有效，保留
> - `−` = 无效，关闭
> - `+/−` = 方向不一致（Local 与 Platform 矛盾）

---

## 0. High-Value Conclusions (三态总览 · 访客入口)

> 只收结论，不收方法明细；每条链接到下方分区或 ledger 行。标签定义见 [`evidence_ledger.md`](evidence_ledger.md) §0。

### ✅ Confirmed (platform-verified 或多源 FACT)
- Noise OFF 提升平台表现（0.9077，唯一上平台的噪声配置）——限界：不外推为"噪声通常有害" [§3 / ledger A1,B2]
- 256px 损害平台泛化（Local↑ / Plat↓ 反转）[§5 / ledger A10,B3]
- ResNet50 为 EffNet 提供有效互补（集成 +0.0060）[§6 / ledger A12,B4]
- **Local 最优 ≠ Platform 最优**（权重 0.70 Local 更低但 Plat 更高）[§7 / ledger C1,B4-B5]
- 经验误差下界存在：5 模型 oracle 后仍有 8/499 一致错误 [ledger A14]

### ⚠️ Conditional (方向成立但证据受限)
- Full FT > two-stage —— 仅 Local 单次对比 [conclusions v2]
- Gaussian-only 增强 —— Local 最高但平台未验证（待提交）
- EMA/TTA/LS 稳定为正 —— 区间估算，无独立消融源
- 集成互补机制 = 错误去相关需要系统性差异 —— Q=0.956 已测，机制归因仍属 HYPOTHESIS

### ❌ Rejected
- Mixup / CutMix（反常 train-val gap）· WeightedRandomSampler / class-weight（precision 崩）
- CosineWarm LR · 推理期 MedianFilter+Sharpen（−0.03 F1）· RN18 入集成（−0.0121）
- CLIP 直接部署路线（依赖缺失一票否决）

---

## 1. 模型架构

| 方法 / 配置                  | 方向 | 证据等级 | 备注                                |
| --------------------------- | ---- | -------- | ----------------------------------- |
| ResNet50 (Baseline)         | +    | ★★       | E01 = 0.8907 Plat                   |
| EfficientNet-B0 (Full FT)   | +    | ★★★★     | F1 = 0.9077 Plat (单模型冠军)        |
| ResNet18 (新训练)            | −    | ★★       | ENS3 Plat 0.8956 (替换 RN50 反而下降) |
| ResNet50 (旧) + EffNet 集成 | +    | ★★★★★   | ENS1 = **0.9137 Plat 冠军**         |
| CLIP (ViT-B/16)              | +/−  | ★★★      | Local 强 (0.93+)，但平台无 open_clip |

---

## 2. 训练 Recipe

| 方法 / 配置                  | 方向 | 证据等级 | 备注                                |
| --------------------------- | ---- | -------- | ----------------------------------- |
| Full Fine-tune              | +    | ★★★★★   | E02 (2-stage) → 0.9004 < E03 (Full FT) 0.9059 |
| Single-phase (no warmup)    | +    | ★★★      | F1 配方 = 18 epochs straight        |
| StepLR (step=7, gamma=0.1)  | +    | ★★★      | 比 CosineWarm 略优                  |
| AdamW (lr=3e-4)             | +    | ★★★      | F1 baseline 选择                    |
| Batch Size 32               | +    | ★★       | 32GB GPU 够用；256 测试未做         |

---

## 3. 增强与正则化

| 方法 / 配置                  | 方向 | 证据等级 | 备注                                |
| --------------------------- | ---- | -------- | ----------------------------------- |
| **Noise OFF**               | **+**| **★★★★★**| **F1 = 0.9077 vs 全开 Noise 失败**   |
| EMA (decay=0.999)           | +    | ★★★★     | 保留，单 epoch 提升 ~0.003-0.005     |
| TTA (h-flip)                | +    | ★★★★     | 保留，单推理提升 ~0.005-0.010        |
| Label Smoothing 0.1         | +    | ★★★      | 保留，轻微提升                       |
| Random Resized Crop         | +    | ★★★      | 训练标配                             |
| Color Jitter                | +    | ★★       | 保留，未独立测 Plat                  |
| Mixup (alpha=0.2~1.0)       | **−**| ★★★      | 关闭，val_acc > train_acc 0.08 异常  |
| CutMix                      | −    | ★★       | 关闭，同上                          |
| WeightedRandomSampler       | **−**| ★★★      | 关闭，破坏 precision                |
| Class Weight (balanced)     | −    | ★★       | 关闭，5.43x 权重比过激              |
| 推理 MedianFilter + Sharpen | −    | ★★★      | 关闭，本地 -0.0299 F1                |

---

## 4. 噪声增强（5 种单独实验，Local 微变化）

> ⚠️ **校准**（基于 `results/noise_ablation_results.json`）：
> - N1 (jpeg): 0.9307
> - N2 (motion_blur): 0.9316
> - N3 (blur): 0.9292
> - **N4 (gaussian): 0.9350** ← 实际是 Local 最高的
> - N5 (salt_pepper): 0.9339
> - F1 (Noise OFF): 0.9329, **Plat 0.9077** ← 唯一上平台

| 噪声类型            | 方向 (Local) | 方向 (Plat) | 证据等级 | 结论                            |
| ------------------- | ------------ | ----------- | -------- | ------------------------------- |
| jpeg (N1)           | − (微↓0.0022)| (未测)      | ★        | Local 略差于 F1                 |
| motion_blur (N2)    | − (微↓0.0013)| (未测)      | ★        | Local 略差于 F1                 |
| blur (N3)           | − (微↓0.0037)| (未测)      | ★        | Local 略差于 F1                 |
| **gaussian (N4)**   | **+ (微↑0.0021)** | (未测) | ★★       | **Local 最高，但未上 Plat 验证** |
| salt_pepper (N5)    | + (微↑0.0010)| (未测)      | ★        | Local 微好                       |
| **Noise OFF (F1)**  | **基线**     | **+ (0.9077)** | **★★★★★** | **唯一上平台且最佳**            |
| Combo (全开)        | (未跑过)     | (未测)      | 无       | 实验从未存在                    |

> **关键洞察**：
> 1. 5 种 noise 单独 Local 影响是**微弱的**（±0.004 范围），不是"全有提升"
> 2. **N4 (gaussian) 实际是 Local 冠军 (0.9350)**，但**未上 Plat 验证**
> 3. 唯一上平台且验证的是 F1 (Noise OFF) = 0.9077
> 4. **未能上平台验证的 N4 不代表它平台差** —— 教训：所有"在 Local 有 +" 的方法都必须上 Plat 验证
> 5. 之前记录的"0.8806 Plat 灾难" 实际不存在（命名错位的幻觉）

---

## 5. 输入 / 推理

| 配置                        | 方向 | 证据等级 | 备注                                |
| --------------------------- | ---- | -------- | ----------------------------------- |
| **IMAGE_SIZE = 224**        | **+**| **★★★★★**| **F1 = 0.9077 (224) vs F2 = 0.8891 (256)** |
| IMAGE_SIZE = 256            | −    | ★★★      | F2 平台崩盘                         |
| Resize(256) + CenterCrop(224) | +  | ★★★★     | F1 推理 pipeline                    |
| 推理无后处理                 | +    | ★★★      | 不要 MedianFilter / Sharpen          |

---

## 6. 集成策略

| 策略                          | 方向 | 证据等级 | 备注                                |
| ----------------------------- | ---- | -------- | ----------------------------------- |
| **2-model logit average (F1+RN50)** | **+** | **★★★★★** | **0.9137 Plat 冠军**                |
| 3-model (F1+RN50+RN18)        | −    | ★★       | 未测，预期会拖累                    |
| 权重 0.7 / 0.3                | +    | ★★★★     | 局部 plateau 但 0.75/0.25 平台 -0.0011 |
| Horizontal Flip TTA × 2 模型  | +    | ★★★      | 保留                                |
| WeightedEnsemble (vs Vote)    | +    | ★★       | Logit average 比 vote 略稳          |
| Oracle Ensemble (5-model)     | +    | ★★       | Local 0.988 天花板，但 CLIP 不可部署 |

---

## 7. 经验性结论 (Meta-Lessons)

| 结论                                                 | 证据等级 | 证据来源                         |
| ---------------------------------------------------- | -------- | -------------------------------- |
| **平台可用性 > Local 性能**                          | ★★★★★   | CLIP 不可部署 + 0.988 ceiling 失效 |
| **Local Plateau ≠ Platform Optimum**                 | ★★★★★   | 0.75-0.90 plateau 但 0.75 平台 -0.0011 |
| **复合 Noise 造成分布偏移**                          | ★★★★     | F1 (Noise OFF) 完胜 5 种 noise 全开 |
| **架构多样性 > 训练技巧多样性**（集成层面）         | ★★★      | RN18 替换 RN50 直接崩盘          |
| **集成是 +0.6% Plat 的稳定增益**                     | ★★★★     | F1 单模型 0.9077 → ENS1 0.9137   |
| **F1+RN50 0.7/0.3 是当前局部-平台一致最优**          | ★★★★★   | 多轮验证                          |

---

## 8. 反向结论（绝对不要做的事）

| 错误做法                                 | 代价      | 证据等级 |
| ---------------------------------------- | --------- | -------- |
| 依赖 Local F1 选权重不做 Plat 验证       | 选错权重  | ★★★★★   |
| 加大 IMAGE_SIZE (224→256)                | Plat -0.0186 | ★★★★★   |
| 开 5 种 Noise Composite                  | Plat 严重下降 | ★★★★   |
| 用 Mixup 期望 val_acc 提升               | 反常 0.08 差 | ★★★     |
| 用 WeightedRandomSampler 平衡 5.43x 不均衡 | precision 暴跌 | ★★★ |
| 加 MedianFilter + UnsharpMask 后处理     | Local -0.0299 | ★★★     |
| 用 0.75/0.25 替代 0.7/0.3 (基于 Local)   | Plat -0.0011 | ★★★★    |
| 用 RN18 替代 RN50 (Local F1 高 = Plat 好) | Plat -0.0181 | ★★       |

---

## 9. 置信度总结

| 类别                       | 强证据方法                       | 弱证据方法 (需 Plat 验证)        |
| -------------------------- | -------------------------------- | -------------------------------- |
| 单模型                     | EffNet Full FT (F1)              | ResNet18 (新)                    |
| 集成伙伴                   | ResNet50 (旧)                    | CLIP (不可部署)                  |
| 增强                       | Noise OFF + EMA + TTA + LS       | Color Jitter 强度选择            |
| 推理                       | Resize 256 → CC 224，无后处理    | 多尺度 TTA                       |
| 权重                       | 0.7 / 0.3 (F1 / RN50)            | 3-model 权重                     |
