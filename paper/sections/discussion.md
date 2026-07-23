# 5. Discussion & Analysis

> 节选自 `paper/paper.md` 第 5-8 节

## 5.1 为什么 Noise OFF 比 Noise ON 好?

#### 现象
- 5 种 noise 单独 Local 影响 **微弱** (-0.0037 ~ +0.0021)
- N4 (gaussian) 实际是 Local 冠军 (0.9350),但**从未上平台**
- 唯一上平台:F1 (Noise OFF) = **0.9077** ← 平台最佳

#### 推测机制
1. 合成噪声 = 训练分布的额外偏移
2. 平台测试集是真实自然图像 (无人工噪声)
3. 模型学到"忽略噪声" 反而丢失"识别真实模式" 能力
4. **过拟合到噪声分布** = 在真实分布上表现下降

类比:域适应 (Domain Adaptation) 中的 source/target 分布错位。

## 5.2 为什么 Full FT 比 2-stage 好?

| 方法 | Local F1 |
| ---- | -------- |
| 2-stage (freeze→unfreeze) | 0.9004 |
| Full FT straight | 0.9059 (+0.0055) |

**机制**: 5K 张数据规模下,2-stage 浪费 epoch,ImageNet 预训练特征已足够好。
**适用边界**: 2-stage 适用于目标检测、大规模数据集;Full FT 适用于小数据集分类。

## 5.3 为什么 RN50 集成好但 RN18 集成差?

| 模型 | Local F1 | 集成 Plat F1 |
| ---- | -------- | ------------ |
| RN50 (旧) | 0.8910   | **0.9137**   |
| RN18 (新) | 0.9228   | 0.8956       |

**机制**: 集成需要的是"系统性差异",不是"训练集差异"。RN50 的"过时配方"反而跟 F1 形成互补。

## 5.4 为什么 Local Plateau 在 Plat 上不成立?

- Local weight sweep: 0.75-0.90 plateau, F1 都是 0.9341
- Plat 验证 0.75/0.25: 0.9126 (-0.0011 vs 0.7/0.3)
- 0.7/0.3 反而最优

**机制**: 499 样本分辨不出 0.5% 内的差异;Local plateau 是分辨率问题。

## 5.5 为什么 CLIP Oracle 失效?

- 5-model Oracle Ensemble Local 0.988
- 平台完全无法部署 CLIP

**教训**: 平台可用性 > 性能。任何"理论上最强"如果不可部署就是 0。

---

## 6. Lessons (方法论)

### 6.1 方法论
1. **建立干净 baseline** 是前提
2. **单变量消融** 避免混淆
3. **Local → Platform 验证两阶段** 必不可少
4. **失败实验与成功实验同等重要** —— 失败定义边界
5. **形成 Evidence Map** 让经验可复用

### 6.2 反直觉发现
1. Noise OFF 优于 Noise ON (合成噪声 = 分布偏移)
2. Full FT 优于 2-stage (小数据集场景)
3. Local plateau ≠ Platform optimum (499 样本不够)
4. 单模型强 ≠ 集成贡献大 (架构多样性 ≠ 训练效果差异)
5. 平台可用性 > 性能 (CLIP 不可部署 → 0 分)

### 6.3 可复用方法论

任何分类比赛项目的标准流程:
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

完整复现指南见 `reproducibility/`:
- `environment.md` — Python/系统环境
- `seed.md` — 随机性控制
- `hardware.md` — 硬件需求
- `runtime.md` — 复现命令序列

复现 F1+RN50 (0.9137 Plat) 端到端约 40 min。

---

## 8. Limitations & Future Work

### 8.1 当前局限
- 数据规模小 (5K),可能过拟合风险
- 平台测试集分布未知 (只能观察外部反馈)
- 集成伙伴 (ResNet50) 来自旧配方,未必是最优

### 8.2 未来工作
1. **训练 ResNet50 新配方**:用 F1 配方重训 RN50
2. **多模型集成**:3-model (F1 + RN50_new + ConvNeXt) Plat 验证
3. **多尺度 TTA** (224 + 256 + 288)
4. **Hard Case 分析**:找出 499 val 中错分的样本
5. **半监督学习**:用 CLIP 生成 pseudo-label

完整未来研究方向见 `research/future_work.md`。