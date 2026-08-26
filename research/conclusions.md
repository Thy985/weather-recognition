# Conclusions（结论登记 · 认识状态版 v2）

> 修订：2026-08-26 Freeze 阶段。v1 的"只记录有实验证据的结论"原则保留，新增两条纪律：
> **① 每条结论带认识状态标签**（FACT / OBSERVED / INFERENCE / HYPOTHESIS / UNKNOWN，定义见 `experiments/evidence_ledger.md` §0）；
> **② 每条结论带适用边界**（本数据集 / 本 pipeline / 本平台），禁止越界泛化。
> 数字与一手源的逐条对应见 `experiments/evidence_ledger.md`。

---

## 主结论（研究主轴）

### C-MAIN【INFERENCE】Local validation 与 Platform evaluation 的目标函数不一致

在本任务（小样本 4 分类、499 张内部验证集、隐藏分布平台测试集）中，Local 指标提升与平台指标提升**多次反向**：

| 实验 | Local | Platform |
| ---- | ----- | -------- |
| F2 @256 | ↑ 0.9366 | ↓↓ 0.8891 |
| N4 gaussian | Local 全场最高 0.9350 | 未测（悬案） |
| RN18 入集成 | 单模型 Local 不差（0.9228） | 集成崩至 0.8956 |
| 权重 0.7/0.3 vs 0.75/0.25 | Local 反而更低（0.9301 vs 0.9341） | Plat 更高（0.9137 vs 0.9126） |

由此形成的研究问题（比"刷到多少 F1"更有价值）：
> **在小样本图像分类竞赛中，如何在隐藏测试分布下做可靠的模型选择与实验决策？**

---

## 单点确认（附标签与边界）

✓ **[OBSERVED→INFERENCE] 集成互补性来自系统性差异，不是伙伴单模型精度**
RN50(旧配方, Local 0.8910) 入集成 Plat +0.0060；RN18(新配方, Local 0.9228) 入集成 Plat -0.0121。
**已量化（2026-08-26）**：同配方变体 F1×E03 错误相关 Yule Q=0.9560；分歧率排名中 RN50 是可部署对里最异质的伙伴——伙伴价值排序与分歧率一致、与单模型精度相反（`analysis/ensemble/ensemble_complementarity.md`）。
边界：仅两种伙伴、同一主模型；"架构+配方双差异才互补"是 HYPOTHESIS 级机制解释。
（"单模型 F1 ≠ Ensemble contribution"可独立成立。）

✓ **[FACT + UNKNOWN] Noise OFF 是唯一上平台且最佳的噪声配置**（Plat 0.9077）
但 **不得推广为"合成噪声通常有害"**。真实证明的命题是：
> 在本天气数据集、本训练 pipeline、本平台分布下，关闭当前定义的合成噪声后平台表现显著提高。
而 N4(gaussian) Local 全场最高（0.9350）且从未上平台——说明噪声效果**非单调**，取决于增强分布与目标分布的匹配关系。这比"Noise 不好"更准确，也是更漂亮的科研表述。
边界：N1-N5 均未获 Plat 证据；Combo 从未跑过。

✓ **[OBSERVED，单次] Full FT > 2-stage（Local）**：0.9059 vs 0.9004。
边界：仅小数据集、仅 Local 证据，Plat 方向 UNKNOWN；不适用于检测/大数据场景的外推。

✓ **[FACT] 经验误差下界（error floor）存在**：5 个异构模型 Oracle 后仍 8/499 全错（cloudy↔sunny 集中，snowy 0）。
严谨表述：这些样本表现出强一致性误分类，提示其可能属于数据定义边界模糊、视觉信息不足或标签噪声等不可由当前模型集合解决的误差区域。
边界：**不能直接证明是"数据问题"**；8 个样本不足以统计刻画该区域。

✓ **[OBSERVED] EMA + TTA + LS 是低成本稳定项**（区间估算 +0.003~0.010）。
边界：无独立消融日志，精确增量永久未知（见 ledger 校准清单 #7）；论文禁写精确值。

---

## 已否定（同样附边界）

✗ "加大分辨率必然更好" —— [OBSERVED] F2: Local↑ Plat↓↓。边界：224↔256 一组对照。
✗ "无脑加模型进集成" —— [OBSERVED] ENS3/ENS4。边界：未测第 3 个异构伙伴（ConvNeXt 规划未跑）。
✗ "Mixup/WRS/class-weight 在此设置有效" —— [OBSERVED] 各单次负向；注意 Mixup 实际 best_val_f1=0.9009 并非训练失败，被否决的是反常信号与归因困难（ledger C2）。
✗ "Local plateau 处权重等价" —— [FACT 级冲突 C1] sweep 显示 0.75~0.90 平坦，但 0.70 其实更低（0.9301）且 Plat 反而最优——plateau 不仅误导，还恰好错过了 Plat 最优权重的邻域。

---

## 仍未知（显式封存，不做结论用）

- N4 gaussian 与 Combo(全开) 的 Platform 表现（前者就绪待人工提交，后者从未跑）
- ENS1 Local 双口径冲突成因（0.9301 无 TTA vs 0.9341 口径不明，ledger C1）
- checkpoint 选择指标是否为 val_acc（影响历史 best_val_f1 字段语义，ledger C2 假设）
- CLIP 与 EffNet 的 Plat 组合（依赖不可用，永久关闭）
- cloudy↔sunny 边界的成因分解（标签噪声 vs 真模糊）

---

## 黄金配方（限界重述）

**EffNet-B0 + Full FT + Noise OFF + EMA + LS=0.1，推理 Resize(256)+CenterCrop(224)+h-flip TTA；
集成伙伴 = 旧配方 ResNet50，加权 logit 0.7/0.3。**
平台 F1 macro = 0.9137（本项目 7 次提交中最佳）。
> 注意：这是"本任务局部最优"，其成分均未经全因子消融证明各自不可或缺。
