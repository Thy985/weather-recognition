# 1. Introduction

> 节选自 `paper/paper.md` 第 1 节

## 1.1 任务
- 4 类天气图像分类:cloudy / rainy / snowy / sunny
- 平台隐藏测试集,无监督信息
- 评分:Macro F1

## 1.2 动机
- 比赛场景下常见 "Local 调优" vs "平台真实性能" 的鸿沟
- 现有 baseline 在小数据集 (4993 张) 上能否被有效提升
- 集成 (Ensemble) 在分类任务中的真实价值

## 1.3 主要贡献
1. **方法论层面**:提出"Local → Platform 验证两阶段决策流"
2. **实验层面**:在天气分类任务上系统比较 5 种 noise × 3 种 architecture × 6 种集成策略
3. **洞察层面**:发现 3 个反直觉结论 (Noise OFF 优于 Noise ON; Full FT 优于 2-stage; Local plateau ≠ Platform optimum)

---

## 2. Dataset (摘要)

> 完整版见 `dataset_analysis/distribution.md`

### 2.1 数据规模与分布

| 类别   | 数量 (估) | 占比     |
| ------ | --------- | -------- |
| cloudy | ~1248     | 25%      |
| rainy  | ~1750     | 35%      |
| snowy  | ~1000     | 20%      |
| sunny  | ~1000     | 20%      |
| **总计** | **~4993** | **100%** |

不均衡比约 5.43:1 (rainy vs sunny)。

### 2.2 数据划分
- 训练/验证比:90% / 10%
- SEED=42 固定
- 验证集:499 张
- 平台测试集:未知大小 (推测 1000-2000 张)

### 2.3 Hard Cases
- Rainy vs Cloudy: 雨云难分
- Snowy vs Cloudy: 雪云难分
- Sunny: 较易识别 (蓝空是强信号)

---

详见 `paper/sections/method.md` (下一节)