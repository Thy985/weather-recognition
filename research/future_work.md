# Future Work (未来工作)

> 具体的、可执行的未来实验/改进。
> 与 `research_questions.md` (开放问题) 互补——这里是 "What to do"，那里是 "What we don't know"。

---

## P0. 立即可做 (高 ROI)

### F1. ResNet50 用 F1 配方重训

**目标**：单模型 RN50 Local 0.92+ (vs 当前 0.8910)

**步骤**：
1. 复制 `train.py` -> `train_resnet50_F1.py`
2. 改 `MODEL_NAME = "resnet50"`
3. 用 F1 配方：18 epochs, lr=3e-4, AdamW, Noise OFF, EMA, LS=0.1
4. 训练 ~30 min on RTX 3090
5. 验证 Local F1 >= 0.92
6. 集成测试：F1 + RN50_F1 (0.7/0.3)
7. Plat 提交 (期望 >= 0.92)

**风险**：
- 新 RN50 可能与 F1 归纳偏置太近，反而拖累集成
- 如果 Plat < 0.9137，回滚到原 RN50

**预期收益**：+0.005 ~ +0.015 Plat

---

### F2. N4 (gaussian noise) 上平台验证

> **状态（2026-08-26）**：⏳ 待人工执行 —— 平台提交需要账号登录，Agent 无法代办。准备工作已就绪：
> - 权重在位：`models/best_efficientnet_b0_weather_N4_gaussian.pth`（备份：`results/model_sample_N4_gaussian_backup.pth`）
> - 配置在位：`configs/N4_gaussian.yaml`（Local 0.9350，Plat 未测）
>
> **操作要点（务必恢复现场，勿覆盖冠军权重）**：
> 1. 备份 `results/model_sample.pth` → `model_sample_F1_champion.pth.bak`
> 2. `cp models/best_efficientnet_b0_weather_N4_gaussian.pth results/model_sample.pth`
> 3. 临时改 `main.py`：`W_F1, W_RESNET50 = 1.0, 0.0`（单模型口径，对齐 F1 单模型 0.9077 的可比基线）
> 4. 本地 smoke test 通过后提交平台，记录 Plat F1 到 `experiments/experiment_database.md`
> 5. 无论结果如何：恢复 `model_sample.pth` 原文件 + 恢复 `main.py` 权重参数

**目标**：修正 "noise 都不行" 的错误结论

**步骤**：
1. 加载 `models/best_efficientnet_b0_weather_N4_gaussian.pth`
2. 提交到平台 (F1 推理代码不变)
3. 对比 F1 (Noise OFF) = 0.9077

**风险**：
- 之前 N1-N5 都未上平台，如果 N4 Plat < 0.9077 也不奇怪
- 但如果是 >= 0.91 则说明 gaussian 例外

**预期收益**：方法论修正 (~0.000 Plat 收益)

---

### F3. Multi-scale TTA (推理)

**目标**：用现有 F1 模型，推理时融合 224+256+288

**步骤**：
1. 修改 `main.py` `predict()` 函数
2. 同一图像 resize 到 224/256/288 三个尺寸
3. 每个尺寸跑 h-flip TTA
4. 6 个 logit average
5. Local 验证 + Plat 提交

**风险**：
- 推理时间增加 3x
- Plat 收益不确定 (Local 可能 +0.003)

**预期收益**：+0.002 ~ +0.005 Plat

---

## P1. 数据改进 (中 ROI)

### F4. 数据清洗 - 处理 8 个 high-conf 错误

**目标**：清洗疑似标签错误，提升 precision

**步骤**：
1. 加载 `Hard Cases/` 8 个样本
2. 人工审查 (与原始来源对比)
3. 如果确认标签错，更新训练集
4. 重训 F1，对比 Plat

**风险**：
- 主观判断风险 (清洗错反而恶化)
- 8 个样本影响小 (4494 train 中)

**预期收益**：+0.001 ~ +0.003 Plat

---

### F5. CLIP pseudo-labeling (本地，不部署)

**目标**：用 CLIP 生成额外训练样本

**步骤**：
1. 爬取 1000-2000 张天气图像 (4 类，从 Google/Bing)
2. CLIP zero-shot 标注 (假设精度 0.93)
3. 筛选 confidence > 0.95
4. 加入训练集 (总 ~6000-6500)
5. 重训 F1

**风险**：
- CLIP 标签噪声传播
- 类别不匹配风险

**预期收益**：+0.003 ~ +0.010 Plat (如果做对)

---

### F6. Hard Case 重训练

**目标**：针对 F1 错分的 67 个 val 样本强化

**步骤**：
1. 提取 F1 模型所有错分 val 样本 (含正确标签)
2. **过采样** 加入训练 (e.g., 每个 x3)
3. 重训 F1 配方
4. Local + Plat 验证

**风险**：
- 过拟合到 67 个样本
- 可能损失其他类的精度

**预期收益**：+0.002 ~ +0.005 Plat

---

## P2. 模型升级 (中 ROI, 高工作量)

### F7. ConvNeXt-Tiny 集成

**目标**：增加第 3 个集成伙伴

**步骤**：
1. 训练 ConvNeXt-Tiny 用 F1 配方
2. 单模型 Plat 验证
3. 3-model (F1 + RN50 + ConvNeXt) sweep 权重
4. 候选权重：(0.5, 0.3, 0.2) 或 (0.4, 0.3, 0.3)

**风险**：
- ConvNeXt 可能与 EffNet 偏置太近
- 增加权重 (95MB) 和推理时间

**预期收益**：+0.003 ~ +0.008 Plat

---

### F8. EffNet-B3 单模型

**目标**：更大模型提升单模型能力

**步骤**：
1. `MODEL_NAME = "efficientnet_b3"`
2. F1 配方训练 (lr 略降到 2e-4)
3. 验证 Local + Plat
4. 集成测试

**风险**：
- 参数量 x2.3 (5.3M -> 12M)
- 推理时间增加

**预期收益**：+0.003 ~ +0.005 Plat

---

### F9. SWA (Stochastic Weight Averaging)

**目标**：替代 EMA，更稳定的权重平均

**步骤**：
1. 修改 `train.py` 加 SWA (从 epoch 10 开始)
2. 更新 BN 统计量
3. Local + Plat 验证

**风险**：
- SWA vs EMA 效果因任务而异
- 可能不影响或略降

**预期收益**：+0.001 ~ +0.003 Plat

---

## P3. 部署优化 (低 ROI, 工程价值)

### F10. ONNX 导出

**目标**：减少推理时间和依赖

**步骤**：
1. F1 模型导出 ONNX
2. RN50 模型导出 ONNX
3. 集成代码用 ONNX Runtime
4. 验证推理一致性

**预期收益**：推理时间 -50%，无 Plat 收益

---

### F11. 模型蒸馏

**目标**：单模型达到 ENS1 性能

**步骤**：
1. 用 ENS1 (F1+RN50) 作为 teacher
2. 训练 single EffNet-B0 student (KL divergence loss)
3. Plat 验证 (期望 0.91+, 单模型)

**预期收益**：单模型 0.91+ (vs 当前 0.9077)

---

### F12. TTA 加速 (batch 处理)

**目标**：TTA 不增加推理时间

**步骤**：
1. 把原图和 h-flip 拼成 batch=2
2. 单次 forward 替代两次
3. 推理时间 -40%

**预期收益**：工程优化

---

## P4. 长期研究 (低 ROI, 高研究价值)

### F13. 与 SOTA 模型对比 (paper only)

- ConvNeXtV2-B (22K pretrain)
- EVA-02-B
- SwinV2-T
- DeiT-III

**目标**：写论文时报告 "本方法 vs SOTA"

---

### F14. 在更大数据集验证

- WeatherNet (~10K)
- Multi-class Weather Dataset (~30K)
- 验证本项目方法的可扩展性

---

### F15. 自训练 (Self-training)

**目标**：用平台反馈错误 -> 强化

**步骤**：
1. 收集所有 Plat 错误 (如果有)
2. 加入训练
3. 重训
4. 验证

**风险**：反馈循环偏差

---

## 时间估算

| 优先级 | 任务 | 估计时间 |
| ------ | ---- | -------- |
| P0 | F1 (RN50 重训) | 1-2 hour |
| P0 | F2 (N4 上平台) | 30 min (无需训练) |
| P0 | F3 (Multi-scale TTA) | 1-2 hour |
| P1 | F4 (数据清洗) | 1-2 hour |
| P1 | F5 (CLIP pseudo-label) | 半天 |
| P1 | F6 (Hard case) | 2-3 hour |
| P2 | F7 (ConvNeXt) | 半天 |
| P2 | F8 (EffNet-B3) | 1-2 hour |
| P2 | F9 (SWA) | 1-2 hour |
| P3 | F10 (ONNX) | 1-2 hour |
| P3 | F11 (蒸馏) | 半天 |
| P3 | F12 (TTA batch) | 1 hour |

## 决策矩阵

| 任务 | 预期 Plat 增益 | 实现成本 | 风险 | 推荐度 |
| ---- | -------------- | -------- | ---- | ------ |
| F1 RN50 重训 | +0.005 ~ +0.015 | 低 | 中 | ⭐⭐⭐⭐⭐ |
| F2 N4 上平台 | ~0 | 极低 | 低 | ⭐⭐⭐⭐ |
| F3 Multi-scale TTA | +0.002 ~ +0.005 | 低 | 低 | ⭐⭐⭐⭐ |
| F4 数据清洗 | +0.001 ~ +0.003 | 低 | 低 | ⭐⭐⭐ |
| F5 CLIP pseudo-label | +0.003 ~ +0.010 | 中 | 中 | ⭐⭐⭐ |
| F6 Hard case | +0.002 ~ +0.005 | 低 | 中 | ⭐⭐⭐ |
| F7 ConvNeXt | +0.003 ~ +0.008 | 中 | 中 | ⭐⭐⭐ |
| F8 EffNet-B3 | +0.003 ~ +0.005 | 低 | 低 | ⭐⭐⭐ |
| F9 SWA | +0.001 ~ +0.003 | 低 | 低 | ⭐⭐ |
| F10-F12 工程 | 0 | 中 | 低 | ⭐⭐ (工程价值) |
| F13-F15 研究 | N/A | 高 | N/A | ⭐ (paper only) |

> **如果只能做一个**：F1 (ResNet50 F1 配方重训)。