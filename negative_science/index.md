# Negative Results (负向结果索引)

> 所有失败/无效实验的索引页。详细内容见各子文件。
> 失败定义边界——同样重要。

---

## 失败实验索引

| 实验 ID | 类型 | 失败模式 | Plat 代价 | 详细档案 |
| ------- | ---- | -------- | --------- | -------- |
| F2 | 分辨率 | IMAGE_SIZE=256 | **-0.0186** vs F1 | [image_size_256.md](../experiments/negative_results/image_size_256.md) |
| ENS2 | 集成权重 | 0.75/0.25 | -0.0011 vs ENS1 | [weight_75_25.md](../experiments/negative_results/weight_75_25.md) |
| ENS3 | 集成伙伴 | F1+RN18 | **-0.0181** vs ENS1 | [rn18_replacement.md](../experiments/negative_results/rn18_replacement.md) |
| CLIP | 部署 | open_clip 不可用 | 全部 0 分 | [clip_undeployable.md](../experiments/negative_results/clip_undeployable.md) |
| Mixup | 训练 | val_acc > train_acc 0.08 异常 | (未上 Plat) | [mixup.md](../experiments/negative_results/mixup.md) |
| WRS | 采样 | precision 暴跌 | (未上 Plat) | [weighted_random_sampler.md](../experiments/negative_results/weighted_random_sampler.md) |
| NoiseCombo | 增强 | 5 种 noise 全开分布偏移 | 严重下降 | [noise_composite.md](../experiments/negative_results/noise_composite.md) |

## 失败模式分类

### A. 平台过拟合类
- **F2 (IMAGE_SIZE=256)**: Local +0.0037, Plat -0.0186
- **NoiseCombo (5 种全开)**: Plat 严重下降 (未量化)
- **机制**：训练分布偏移 -> 平台 (真实分布) 失配

### B. 集成伙伴选择类
- **ENS3 (RN18)**: Local 单模型 F1=0.9228 比 RN50 0.8910 强，但集成 Plat -0.0181
- **机制**：RN18 与 F1 归纳偏置太近，没有"系统性差异"

### C. 平台约束类
- **CLIP**: Local 0.93+, 平台无 open_clip -> 0 分
- **机制**：Local 性能 != 平台性能，必须先验证依赖

### D. 数据/类别操作类
- **Mixup/CutMix**: val_acc > train_acc 0.08 异常 (混合标签破坏)
- **WeightedRandomSampler**: 5.43x 权重 -> precision 暴跌
- **机制**：强行平衡/混合 -> 破坏数据真实分布

### E. 后处理类
- **MedianFilter + UnsharpMask**: Local -0.0299 F1
- **机制**：过度锐化损失低频信息，Median 模糊边缘

### F. 权重搜索类
- **ENS2 (0.75/0.25)**: Local 0.9341 plateau, Plat -0.0011 vs 0.7/0.3
- **机制**：Local plateau 误导，Plat 实际有差异

## 反向结论 (绝对不要做的事)

| 错误做法 | 代价 | 证据等级 |
| -------- | ---- | -------- |
| 加大 IMAGE_SIZE (224->256) | Plat -0.0186 | ★★★★★ |
| 开 5 种 Noise Composite | Plat 严重下降 | ★★★★ |
| 用 Mixup 期望 val_acc 提升 | 反常 0.08 差 | ★★★ |
| 用 WeightedRandomSampler 平衡 5.43x | precision 暴跌 | ★★★ |
| 加 MedianFilter + UnsharpMask 后处理 | Local -0.0299 | ★★★ |
| 用 0.75/0.25 替代 0.7/0.3 (基于 Local) | Plat -0.0011 | ★★★★ |
| 用 RN18 替代 RN50 (Local F1 高 = Plat 好) | Plat -0.0181 | ★★ |
| 依赖 Local F1 选权重不做 Plat 验证 | 选错权重 | ★★★★★ |
| 用 CLIP (不可部署) 浪费训练时间 | 0 Plat 收益 | ★★★★★ |

## 失败实验的共同模式

1. **"看起来对" != "Plat 对"**：所有失败都有某种 Local 看起来合理的理由
2. **直觉反常识**：加大尺寸、多加噪声、平衡类别——都是"教科书建议"
3. **平台是唯一裁判**：Local F1 即使 +5%，Plat 可能 -2%
4. **失败定义边界**：知道"不能做什么" = 节省未来时间

## 何时停止追逐一个方法？

判断信号（任一满足就停）：
- ⚠️ Local 表现"反常识"（如 val_acc > train_acc）
- ⚠️ Local-Platform gap > 0.03
- ⚠️ 依赖在平台不可用
- ⚠️ 训练-推理 pipeline 不兼容
- ⚠️ 2 次 Plat 提交都低于当前最佳

## 与成功实验的对比

| 维度 | 成功 (F1+RN50) | 失败 (F2, ENS3, CLIP) |
| ---- | -------------- | --------------------- |
| 训练分布 | 接近平台真实分布 | 偏移平台 |
| 推理 pipeline | 简单 (Resize+CC) | 复杂 (256 多后处理) |
| 集成伙伴 | 架构差异大 (EffNet vs RN50) | 架构差异小 (EffNet vs RN18) |
| 平台依赖 | 全 PyTorch 标准 | open_clip (无) |
| Local-Plat gap | 0.020 | 0.025-0.048 |

> 详见 `experiments/evidence_map.md` 第 8 节