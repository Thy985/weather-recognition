# Research Questions (开放问题)

> 本项目遗留的、值得未来研究的问题。
> 不是"未来实验清单"，而是"我们不知道什么"。

---

## Q1. 为什么 N4 (gaussian noise) Local 0.9350 但未上平台？

**已知**：
- N4 是 5 种 noise 单独实验 Local 最高的 (+0.0021 vs F1 Noise OFF)
- N4 (及 N1-N5) **从未上平台**

**未解**：
- 如果 N4 上平台，会比 F1 (0.9077) 更好吗？
- 还是 Local 的 +0.0021 会被 Plat 抵消 (类似 F2 故事)？
- Gaussian noise 是否真的比 jpeg/blur/motion 更"无害"？

**实验设计**：
- 重新跑 N4 (gaussian noise only)
- 上平台验证 Plat F1
- 与 F1 (Noise OFF) 对比

**研究价值**：
- 验证 "5 种 noise 都不行" vs "gaussian 是例外"
- 修正之前的错误结论

---

## Q2. ResNet50 用 F1 配方重训，是否能提升集成？

**已知**：
- 当前 RN50 用 ABL0 配方 (旧)，Local F1 仅 0.8910
- 集成时贡献"架构多样性"，但单模型弱
- 如果 RN50 也能达 Local 0.93+，集成 Plat 可能突破 0.92

**未解**：
- RN50 + F1 配方 (Noise OFF + EMA + LS=0.1) 单模型 Plat F1 是多少？
- 集成后 Plat F1 是 0.92+ 还是 0.91-？

**实验设计**：
1. 用 F1 配方重训 RN50 (18 epochs, lr=3e-4, AdamW)
2. Local 验证 -> Plat 提交
3. 与原 RN50 集成对比 (ENS1 vs ENS5)

**风险**：
- 新 RN50 可能与 F1 归纳偏置太近 (同样 F1 配方)
- 可能损失架构多样性，反而拖累

---

## Q3. ConvNeXt-Tiny 加入集成能否提升？

**已知**：
- ENS1 (F1+RN50) 已达 0.9137
- 增加第 3 个模型可能贡献 (但也可能拖累)
- 架构多样性是关键 (RN18 反例)

**未解**：
- ConvNeXt 与 EffNet 的"架构距离"如何？
- 3-model (F1+RN50+ConvNeXt) 是否比 2-model 更优？
- 权重如何选 (3 维 sweep)？

**实验设计**：
1. 训练 ConvNeXt-Tiny 用 F1 配方
2. 单模型 Plat 验证
3. 集成 0.5/0.3/0.2 sweep
4. 与 ENS1 对比

---

## Q4. 平台测试集的真实分布

**已知**：
- 推测 1000-2000 张，分布类似训练集
- 无人工噪声 (Noise OFF 优于 Noise ON 推论)
- 有标签噪声 (1.6% 估计)

**未解**：
- 平台测试集分辨率？
- 平台测试集与训练集的图片源是否相同？
- 平台测试集标签是否一致？

**意义**：
- 决定 IMAGE_SIZE 选择 (224 vs 256)
- 决定是否需要外部数据
- 决定 TTA 策略

**实验方法**：
- 平台提交时附带样本 hash，让比赛方反馈相似度
- 用 Plat F1 反推 (但信息有限)

---

## Q5. 1.6% Bayes error 是真实上限还是数据问题？

**已知**：
- 8/499 (1.6%) 样本 5-model Oracle 全错
- 6/8 疑似标签错误 (sunny<->cloudy)
- 1.6% ≈ Macro F1 0.984 (理论上限)

**未解**：
- 这 1.6% 是否能通过数据清洗解决？
- 清洗后 Plat F1 能提升多少？
- "标签噪声"与"模型盲区"如何区分？

**实验设计**：
1. 人工审查 8 个 high-conf 错误
2. 如果确认标签错，更新训练集
3. 重训 F1，看 Local 和 Plat 变化

---

## Q6. Multi-scale TTA 能否提升 Plat F1？

**已知**：
- 当前 TTA 仅 h-flip (+0.5-1%)
- F2 (256) 训练崩溃 Plat -0.0186
- 但 224+256+288 **推理**时融合可能有效

**未解**：
- Multi-scale inference 是否有 Plat 收益？
- 推理时间增加 3x 是否可接受？
- 是否需要先在 Local 验证有效？

**实验设计**：
1. 用 F1 (224) 训练的模型，在 224/256/288 三种输入上推理
2. Logit average (vs single scale)
3. Local + Plat 对比

---

## Q7. Pseudo-labeling with CLIP 是否能提升？

**已知**：
- CLIP Local 0.93+ (但不可部署)
- CLIP 可用于**生成 pseudo-label**（不部署）
- 训练集扩增可能提升 1-2%

**未解**：
- CLIP pseudo-label 的精度？(假设 0.93)
- 加 20-50% 训练数据，Plat F1 能 +0.005?
- 噪声传播风险？

**实验设计**：
1. 用 CLIP (本地) 对未标注图像生成 pseudo-label
2. 筛选 confidence > 0.95 的加入训练
3. 重训 F1，对比 Plat F1

---

## Q8. EffNet-B0 与 EffNet-B3/B5 对比

**已知**：
- 当前 EffNet-B0 (5.3M params) 单模型 0.9077
- EffNet-B3 (12M) / B5 (30M) 可能更强
- 但推理时间和权重都大

**未解**：
- EffNet-B3 单模型 Plat F1？
- 集成时是否有 +0.005 收益？
- 权重 ≤ 平台限制？

---

## Q9. Class Weight (mild) 是否能帮助 rainy？

**已知**：
- 当前 rainy F1=0.913 (最差)，尽管样本最多
- 之前 Class Weight (5.43x balanced) precision 暴跌
- 但 "mild weight" (e.g., 1.5x) 未测试

**未解**：
- 1.5x weighted cross entropy 是否能提升 rainy F1？
- 不破坏其他类的 precision？
- 集成后 Plat F1？

**实验设计**：
1. Class Weight = [1.0, 1.5, 1.2, 1.0] (cloudy/rainy/snowy/sunny)
2. 重训 F1 配方
3. Local + Plat 对比

---

## Q10. 数据集本身的"内在上限"

**已知**：
- 训练集 ~4993 张
- ImageNet 预训练 + Full FT 在 5K 数据上收敛快
- 可能已经接近 Bayes optimal

**未解**：
- 4 类天气分类的"理论上限"是多少？
- 5K 数据集是否足以学到本质特征？
- 需要多少数据才能 +5%？

**意义**：
- 决定"还要不要继续投入"
- 如果已经接近上限，应该停止追 Plat F1
- 转而关注推理速度、部署、泛化

---

## Q11. 与现代 SOTA 对比

**已知**：
- 当前最佳 0.9137 (F1+RN50)
- 没用 SwinV2 / ConvNeXtV2 / EVA-02 等

**未解**：
- 跑一遍 ImageNet 22K->1K 预训练的 ConvNeXtV2-B，能到多少？
- 在 5K 数据集上是否明显优于 ImageNet-1K 预训练？
- 集成后能否突破 0.92？

**实际意义**：
- 仅对论文/比赛有意义
- 对比赛本身 (平台 F1=0.9137 已足够) 边际收益小

---

## Q12. EffNet 224 训练崩溃的具体机制

**已知**：
- F1 (224): Local 0.9329, Plat 0.9077, gap 0.025
- F2 (256): Local 0.9366, Plat 0.8891, gap 0.048
- gap 放大 = 过拟合 Local

**未解**：
- 256 输入为什么导致 Local-Platform gap 翻倍？
- 是 BN 统计量偏移？
- 还是模型学到"大图特有"特征？
- 还是验证集刚好是 224？

**实验设计**：
1. F2 模型在 224 输入上推理 (推理时减小)
2. F2 模型在 256 输入上推理
3. 对比 Local F1 差异

---

## 优先级排序

| 优先级 | 问题 | 理由 |
| ------ | ---- | ---- |
| 🔴 高 | Q2 (RN50 重训) | 可能突破 0.92 |
| 🔴 高 | Q1 (N4 上平台) | 修正之前错误结论 |
| 🟡 中 | Q5 (数据清洗) | 1-2% 潜在收益 |
| 🟡 中 | Q6 (Multi-scale TTA) | 几乎免费 |
| 🟢 低 | Q3, Q7, Q8, Q11 | 工程优化，非核心 |
| 🟢 低 | Q4, Q10, Q12 | 难以验证 |