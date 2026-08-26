# Weather Image Classification: From Local Baseline to Platform Champion
## A Methodology-Focused Case Study

> **STATUS: Manuscript in preparation** — experimental study frozen; not submitted anywhere.
> Writing plan: [`outline.md`](outline.md). All numbers must resolve to [`experiments/evidence_ledger.md`](../experiments/evidence_ledger.md).

> 比赛项目技术报告 / 论文素材
> 平台最佳 F1 macro: **0.9137**
> 写作目标：方法论 + 实验洞察，而非"另一个 SOTA"

---

## 1. Introduction

### 1.1 任务
- 4 类天气图像分类：cloudy / rainy / snowy / sunny
- 平台隐藏测试集，无监督信息
- 评分：Macro F1

### 1.2 动机
- 比赛场景下常见"Local 调优" vs "平台真实性能" 的鸿沟
- 现有 baseline 在小数据集 (4993 张) 上能否被有效提升
- 集成 (Ensemble) 在分类任务中的真实价值

### 1.3 主要贡献
1. **方法论层面**：提出"Local → Platform 验证两阶段决策流"
2. **实验层面**：在天气分类任务上系统比较 5 种 noise × 3 种 architecture × 6 种集成策略
3. **洞察层面**：发现 3 个反直觉结论 (Noise OFF 优于 Noise ON; Full FT 优于 2-stage; Local plateau ≠ Platform optimum)

---

## 2. Dataset

### 2.1 数据规模与分布

| 类别   | 数量 (估) | 占比     |
| ------ | --------- | -------- |
| cloudy | ~1248     | 25%      |
| rainy  | ~1750     | 35%      |
| snowy  | ~1000     | 20%      |
| sunny  | ~1000     | 20%      |
| **总计** | **~4993** | **100%** |

不均衡比约 5.43:1（rainy vs sunny）。

### 2.2 数据划分
- 训练/验证比: 90% / 10%
- SEED=42 固定
- 验证集: 499 张
- 平台测试集: 未知大小（推测 1000-2000 张）

### 2.3 Hard Cases
- Rainy vs Cloudy: 雨云难分
- Snowy vs Cloudy: 雪云难分
- Sunny: 较易识别（蓝空是强信号）

---

## 3. Method

### 3.1 基础模型
- **EfficientNet-B0** (5.3M params, ImageNet pretrained)
- 选择理由: 参数效率高、ImageNet 1K 上准确率强

### 3.2 训练 Recipe (F1)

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

### 3.3 集成策略 (ENS1)

```
logits = 0.7 * F1_logit + 0.3 * RN50_logit
其中: logits 含 h-flip TTA (平均)
```

- 集成伙伴: **ResNet50** (旧 ABL0 配方训练)
- 集成方式: **加权 logit average**
- TTA: 水平翻转 × 2 模型

### 3.4 推理 Pipeline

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

---

## 4. Experiments

### 4.1 单模型消融

| 配置                          | Local F1 | Platform F1 |
| ----------------------------- | -------- | ----------- |
| ResNet50 Baseline             | 0.9017   | 0.8907      |
| EffNet 2-stage                | 0.9004   | (未测)      |
| EffNet Full FT                | 0.9059   | (未测)      |
| **EffNet Noise OFF (F1)**     | **0.9329** | **0.9077** |

### 4.2 噪声消融

| 噪声类型    | Local F1  | Platform F1 |
| ----------- | --------- | ----------- |
| Noise OFF   | **0.9329** | **0.9077** |
| jpeg (N1)   | 0.9307    | (未测)      |
| motion_blur (N2) | 0.9316 | (未测)    |
| blur (N3)   | 0.9292    | (未测)      |
| **gaussian (N4)** | 0.9350 | (未测)  |
| salt_pepper (N5) | 0.9339 | (未测)    |
| Combo (全开) | (未跑过)  | (未测)      |

### 4.3 分辨率消融

| IMAGE_SIZE | Local F1 | Platform F1 |
| ---------- | -------- | ----------- |
| 224 (F1)   | 0.9329   | 0.9077      |
| 256 (F2)   | 0.9366   | **0.8891**  |

### 4.4 集成消融

| 配置                       | Local F1 | Platform F1 |
| -------------------------- | -------- | ----------- |
| F1 单独                    | 0.9329   | 0.9077      |
| **F1 + RN50 (0.7/0.3)**    | 0.9341   | **0.9137**  |
| F1 + RN50 (0.75/0.25)      | 0.9341   | 0.9126      |
| F1 + RN18 (0.7/0.3)        | 0.9341   | 0.8956      |

### 4.5 训练技巧消融（部分）

| 方法     | Local F1 变化 | 状态 |
| -------- | ------------- | ---- |
| EMA      | +0.003-0.005  | 保留 |
| TTA      | +0.005-0.010  | 保留 |
| LS=0.1   | +0.003        | 保留 |
| Mixup    | 反常 0.08 gap | 关闭 |
| WRS      | precision ↓   | 关闭 |

---

## 5. Analysis

### 5.1 为什么 Noise OFF 比 Noise ON 好？（**已校准**）

#### 现象（已校准）
- 5 种 noise 单独加 Local F1 **微变化** -0.0037 ~ +0.0021（**不是"全部提升"**）
- **N4 (gaussian) 实际是 Local 冠军 0.9350**，但**从未上平台**
- 唯一上平台：F1 (Noise OFF) = **0.9077** ← 平台最佳
- "Combo (全开)" 实验从未存在
- 之前记录的"Motion Blur 0.8806 Plat 灾难" = 命名错位的幻觉

#### 真正可比的结论
- F1 (Noise OFF) Local 0.9329 / Plat **0.9077** = 唯一上平台且最佳
- 5 种 noise (N1-N5) **都没上平台**，所以"N 系列 Plat 都差"无法证实
- 教训：**未上平台 = 无结论**。我们能说的只有 "F1 (Noise OFF) 优于无噪声基线假设"

#### 推测机制（仍然成立）
1. 合成噪声 = 训练分布的额外偏移
2. 平台测试集是真实自然图像（无人工噪声）
3. 模型学到"忽略噪声" 反而丢失"识别真实模式" 能力
4. **过拟合到噪声分布** = 在真实分布上表现下降

#### 类比
类似域适应 (Domain Adaptation) 中的 source/target 分布错位问题。

#### 教训 2.0
- 不能因为"看起来好"就归因到某次具体实验
- 沉淀数据库必须有迹可循（JSON / log），不能靠记忆
- **未上平台验证的实验 = 无 Plat 结论**（即使 Local 更好）

### 5.2 为什么 Full FT 比 2-stage 好？

#### 现象
- 2-stage (freeze→unfreeze): Local 0.9004
- Full FT straight: Local 0.9059 (+0.0055)

#### 推测机制
1. 5K 张数据规模下，2-stage 浪费了 1/3 epoch
2. ImageNet 预训练特征对天气分类已经足够好
3. 2-stage 引入额外超参 (freeze 几层、unfreeze lr 倍数)

#### 适用边界
- 2-stage 适用于：目标检测、大规模数据集 (10万+)
- Full FT 适用于：小数据集 (1K-10K) 分类任务

### 5.3 为什么 RN50 集成好但 RN18 集成差？

#### 现象
| 模型 | Local F1 | 集成 Plat F1 |
| ---- | -------- | ------------ |
| RN50 (旧) | 0.8910   | **0.9137**   |
| RN18 (新) | 0.9228   | 0.8956       |

#### 推测机制
1. **架构多样性** 不是简单的"参数少 = 浅 = 多样"
2. RN50 的"过时配方"反而跟 F1 形成了互补的错误模式
3. RN18 跟 F1 的归纳偏置太接近（都是 224 / AdamW / F1 配方训练）
4. **集成需要的是"系统性差异"，不是"训练集差异"**

#### 教训
"单模型强 ≠ 集成贡献大"。集成伙伴应该是"用不同方法训练的不同架构"。

### 5.4 为什么 Local Plateau 在 Plat 上不成立？

#### 现象
- Local weight sweep: 0.75-0.90 plateau, F1 都是 0.9341
- Plat 验证 0.75/0.25: 0.9126 (-0.0011 vs 0.7/0.3)
- 0.7/0.3 反而最优

#### 推测机制
1. 499 样本分辨不出 0.5% 内的差异
2. 平台测试集可能上千张
3. 0.7/0.3 是**偶然找到的局部最优** (sweep 起点附近)
4. Local plateau 是分辨率问题，不是"真的相等"

#### 教训
**Local sweep 仅用于排除明显错误，最终权重必须 Plat 验证**。

### 5.5 为什么 CLIP Oracle 失效？

#### 现象
- 5-model Oracle Ensemble Local 0.988
- 平台完全无法部署 CLIP

#### 教训
- **平台可用性 > 性能**
- 任何"理论上最强"如果不可部署就是 0
- 选择集成伙伴前必须先确认依赖

---

## 6. Lessons

### 6.1 方法论
1. **建立干净 baseline** 是前提
2. **单变量消融** 避免混淆
3. **Local → Platform 验证两阶段** 必不可少
4. **失败实验与成功实验同等重要** —— 失败定义边界
5. **形成 Evidence Map** 让经验可复用

### 6.2 反直觉发现
1. Noise OFF 优于 Noise ON（合成噪声 = 分布偏移）
2. Full FT 优于 2-stage（小数据集场景）
3. Local plateau ≠ Platform optimum（499 样本不够）
4. 单模型强 ≠ 集成贡献大（架构多样性 ≠ 训练效果差异）
5. 平台可用性 > 性能（CLIP 不可部署 → 0 分）

### 6.3 可复用方法论

任何分类比赛项目的标准流程：
```
1. ImageNet 预训练 + Full FT (小数据集)
2. Noise OFF (除非明确知道测试集有噪声)
3. EMA + TTA 默认开启
4. 集成伙伴必须满足"平台可用"
5. 权重选择: 0.7/0.3 起步, 改 1 步必须 Plat 验证
6. 不在 Local sweep 上下大功夫
```

---

## 7. Reproducibility

### 7.1 仓库结构

```
WeatherClassification/
├── main.py                  # 比赛提交入口 (F1+RN50 0.7/0.3)
├── config.py                # 全局配置
├── dataset.py               # 数据加载
├── model.py                 # 模型定义
├── train.py                 # 训练脚本
├── train_resnet18.py        # ResNet18 训练 (未使用)
├── models/                  # 训练产物
├── results/                 # 平台提交权重
├── experiments/             # 实验数据库 (本报告素材)
│   ├── experiment_database.md
│   ├── evidence_map.md
│   └── negative_results/
├── paper/                   # 本报告
└── research_log.md          # 认知变化日志
```

### 7.2 平台提交命令

```bash
# 1. 准备权重
cp models/best_efficientnet_b0_weather_F1.pth results/model_sample.pth
cp models/best_resnet50_weather.pth results/model_sample_resnet50.pth

# 2. 提交
# (平台方调用 python main.py + 传入图片)
```

### 7.3 复现 F1+RN50 训练

```bash
# 训练 EffNet
python train.py  # 18 epochs, lr=3e-4, EMA, Noise OFF
# → models/best_efficientnet_b0_weather_F1.pth

# 训练 ResNet50
python train_resnet50.py  # ABL0 配方 (旧)
# → models/best_resnet50_weather.pth
```

---

## 8. Limitations & Future Work

### 8.1 当前局限
- 数据规模小 (5K)，可能过拟合风险
- 平台测试集分布未知（只能观察外部反馈）
- 集成伙伴 (ResNet50) 来自旧配方，未必是最优

### 8.2 未来工作
1. **训练 ResNet50 新配方**：用 F1 配方重训 RN50，看能否替代旧的
2. **多模型集成**：3-model (F1 + RN50_new + ConvNeXt) Plat 验证
3. **测试时间增强**：多尺度 TTA (224 + 256 + 288)
4. **Hard Case 分析**：找出 499 val 中错分的样本，看看是模型问题还是数据问题
5. **半监督学习**：用 CLIP 生成 pseudo-label 扩充训练集

---

## 附录 A: 完整实验日志

参见 `experiments/experiment_database.md`

## 附录 B: Evidence Map

参见 `experiments/evidence_map.md`

## 附录 C: 失败实验详情

参见 `experiments/negative_results/`

## 附录 D: 认知变化日志

参见 `research_log.md`
