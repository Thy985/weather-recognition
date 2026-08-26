# 实验数据库 (Experiment Database)

> 项目：天气图像四分类 (cloudy / rainy / snowy / sunny)
> 数据集：~4993 张训练图 (train/train/{class}/*.jpg)，10% 验证集 (SEED=42, 499 samples)
> 平台验证：每次约 40-450s
> 平台冠军：**F1+ResNet50 (0.7/0.3) = 0.9137**

> ⚠️ **数据准确性说明**：本表由会话上下文整理而成。
> 带 `~` 的数字为估算值；日期类标记（`~06-中旬`）= 日期不详。~~带 `?` 的字段请补充~~ → 校准清单已于 2026-08-26 关闭，见文末处置表；无源数字一律不再以 `?` 悬挂。
> 字段含义：
> - **Local F1**：499 样本验证集 macro F1
> - **Platform F1**：平台隐藏测试集 macro F1
> - **Δ**：相对前一相关实验的变化

---

## Master Table (headline view · Local-only 与 Platform-validated 显式分离)

> 访客向摘要表；分区明细表仍为全量记录。`—` = 未上平台。星级定义见 [`evidence_map.md`](evidence_map.md)。

| ID | Model | Change | Local F1 | Platform F1 | Evidence | Status |
| -- | ----- | ------ | -------: | ----------: | -------- | ------ |
| E01 | ResNet50 | baseline (ABL0 recipe) | 0.9017 | 0.8907 | ★★ | Baseline |
| E02 | EffNet-B0 | two-stage FT | 0.9004 | — | ★★ | Local-only |
| E03 | EffNet-B0 | Full FT | 0.9059³ | — | ★★ | Local-only |
| **F1** | **EffNet-B0** | **Noise OFF + EMA + LS** | **0.9329** | **0.9077** | **★★★★★** | **Best single** |
| N4 | EffNet-B0 | gaussian-noise variant | 0.9350 | *pending* | ★★ | Open case |
| F2 | EffNet-B0 | 256px input | 0.9366 ⚠️ | 0.8891 ❌ | ★★★★★ | Rejected |
| CLIP* | ViT-B/16 | FT / LP / zero-shot | 0.93+ | ❌ undeployable | ★★★ | Rejected (deployment gate) |
| ENS2 | F1+RN50 | weights 0.75/0.25 | 0.9341² | 0.9126 | ★★★★ | Rejected |
| ENS3 | F1+RN18 | partner swap | 0.9341² | 0.8956 ❌ | ★★ | Rejected |
| **ENS1** | **F1+RN50** | **0.7/0.3 blend** | 0.9301–0.9341¹² | **🏆 0.9137** | **★★★★★** | **FINAL** |

¹ ENS1 Local 存在两个口径（sweep 实测 0.9301 vs 文档沿袭 0.9341），冲突披露于 ledger §C1。
² plateau 值取自 sweep w≥0.75 区段。
³ 三源一致（log+2×JSON），见 ledger §A7。
\* CLIP：LP=0.9296 有源；FT=0.9321 为未经溯源的记忆值（校准处置表 #6）。

---

## A. 基线与单模型消融

| ID    | 日期       | 模型       | 改动                   |  Recipe   | Local F1    | Platform F1 | Δ (Plat) | 结论       |
| ----- | ---------- | ---------- | ---------------------- | --------- | ----------- | ----------- | -------- | ---------- |
| E01   | ~06-中旬   | ResNet50   | Baseline               | ABL0      | 0.9017      | 0.8907      | —        | Baseline   |
| E02   | ~06-中旬   | EffNet-B0  | 2-stage (freeze→unfreeze) | ABL1   | 0.9004      | (未上平台)  | -0.0013  | 2-stage 反而下降 |
| E03   | ~06-中旬   | EffNet-B0  | Full FT (单阶段)        | F1 配方   | 0.9059      | (未上平台)  | +0.0042  | Full FT 有效 |
| **F1** | ~06-中旬  | EffNet-B0  | **Noise OFF**          | F1        | **0.9329**  | **0.9077**  | +0.0270  | **重大突破：单模型平台冠军** |

---

## B. 噪声增强消融 (5 种)

| ID    | 改动              | Local F1    | Platform F1 | 结论            |
| ----- | ----------------- | ----------- | ----------- | --------------- |
| N1    | jpeg              | 0.9307      | (未上平台)  | Local ↓0.0022 vs F1     |
| N2    | motion_blur       | 0.9316      | (未上平台)  | Local ↓0.0013 vs F1     |
| N3    | blur (gaussian)   | 0.9292      | (未上平台)  | Local ↓0.0037 vs F1     |
| **N4**| **gaussian**      | **0.9350**  | (未上平台)  | **Local ↑0.0021 vs F1** (最高) |
| N5    | salt_pepper       | 0.9339      | (未上平台)  | Local ↑0.0010 vs F1     |
| **F1**| **Noise OFF**     | **0.9329**  | **0.9077**  | **唯一上平台；平台最佳** |

> ⚠️ **校准说明**（基于 `results/noise_ablation_results.json`）：
> 1. 5 种 noise 单独加 Local F1 实际是**微变化**（-0.0037 ~ +0.0021），不是"全部提升"
> 2. **N4 (gaussian) 实际是 Local 最高的 (0.9350)**，但**未上平台验证**
> 3. **N1-N5 都没上平台测试**。0.8806 之前记录的"Plat 灾难"**实际不存在**，是我对 N4=Motion Blur 命名错误的连锁误记
> 4. "Combo (全开)" 实验**从未真正跑过**（config.py 只有 4 种 noise，没跑过全开组合）
> 5. **唯一可靠的 Plat 验证：F1 (Noise OFF) = 0.9077**

---

## C. 输入分辨率实验

| ID    | 模型      | IMAGE_SIZE | Local F1 | Platform F1 | Δ (Plat) | 结论           |
| ----- | --------- | ---------- | -------- | ----------- | -------- | -------------- |
| F1    | EffNet-B0 | 224        | 0.9329   | 0.9077      | —        | 224 是最优      |
| F2    | EffNet-B0 | **256**    | 0.9366   | **0.8891**  | **-0.0186** | **失败**：分辨率提升反而崩盘 |

> 教训：Local Plateau ≠ Platform Optimum。256 训练更"好"，但平台严重过拟合。

---

## D. CLIP 探索（平台不可部署）

| ID    | 模型      | 改动              | Local F1 | Platform F1 | 结论              |
| ----- | --------- | ----------------- | -------- | ----------- | ----------------- |
| CLIP  | ViT-B/16  | Full FT           | 0.9321   | ❌ 平台无 open_clip | 不可部署     |
| CLPL  | ViT-B/16  | Linear Probe      | 0.9296   | ❌ 平台无 open_clip | 不可部署     |
| ORA   | 5-model   | Oracle Ensemble   | 0.9880   | —           | 理论天花板；CLIP 拖累部署 |

> 教训：**平台可用性优先**。Local Diversity ≠ Platform Diversity。

---

## E. Ensemble 实验

| ID    | 模型组合          | 权重             | Local F1 | Platform F1 | Δ (Plat)        | 结论                  |
| ----- | ----------------- | ---------------- | -------- | ----------- | --------------- | --------------------- |
| ENS1  | F1 + ResNet50     | 0.7 / 0.3        | 0.9341   | **0.9137**  | +0.0060 vs F1   | **🏆 平台冠军 (FINAL)** |
| ENS2  | F1 + ResNet50     | 0.75 / 0.25      | 0.9341   | 0.9126      | -0.0011         | Local plateau 平台失效 |
| ENS3  | F1 + **ResNet18** | 0.7 / 0.3        | 0.9341   | **0.8956**  | **-0.0181**     | **严重下降**         |
| ENS4  | F1 + R50 + R18    | 0.7 / 0.2 / 0.1  | —        | (未提交)    | (回滚到 ENS1)   | 用户决定回滚          |

> 关键观察：
> - 集成 +0.6% Plat 提升（vs F1 单模型）
> - ResNet18 替换 ResNet50 → 崩盘，说明 **架构选择 > 训练效果**
> - Local 0.75-0.90 plateau 完全是误导，平台验证必须做

> ⚠️ **数字冲突披露（2026-08-26 审计，详见 evidence_ledger.md C1）**：
> 上表 ENS1 的 Local F1=0.9341 与一手源冲突——`results/weight_sweep.log` 中 w=0.70/0.30 实测 **0.9301**（464/499），0.9341 plateau 自 0.75 起。
> 两口径并存（HYPOTHESIS：TTA/评估脚本差异），核实前引用须注明口径。
> 有趣的副作用：Plat 最优权重 0.7/0.3 在 Local 上反而劣于 0.75/0.25——这**强化**而非削弱"Local 选择误导平台决策"主线。

---

## F. 训练技巧消融（部分已上表）

| 方法           | 方向 | Local F1 变化      | Platform F1 变化 | 最终状态 |
| -------------- | ---- | ------------------ | ---------------- | -------- |
| EMA (decay=0.999) | +   | +0.003~0.005       | +                | **保留** |
| TTA (h-flip)   | +    | +0.005~0.010       | +                | **保留** |
| Label Smoothing 0.1 | + | +0.003             | +                | **保留** |
| Mixup           | −    | val_acc > train_acc 0.08 异常 | -       | **关闭** |
| CutMix          | −    | 同上               | -                | **关闭** |
| WeightedRandomSampler | − | Local↓, 严重破坏 precision | -    | **关闭** |
| Class Weight (balanced) | − | 5.43x 权重比 → precision 暴跌 | - | **关闭** |
| CosineWarm LR   | −    | 比 StepLR 略低     | -                | **关闭** |
| MedianFilter+UnsharpMask (推理) | − | -0.0299 F1 (本地) | - | **关闭** |

---

## 总体成绩曲线（Plat F1）

```
0.9137 ┤                                    ★ ENS1
0.9077 ┤              ★ F1
0.8956 ┤                                     ✗ ENS3
0.8926 ┤        ★ E01
0.8891 ┤              ✗ F2
0.8806 ┤              ✗ N4
       └──────────────────────────────────────
         ResNet50  EffNet  Ens   ResNet18
```

---

## 提交历史（仅 Platform F1，按时间）

| #  | 实验 ID | 描述                       | Plat F1   | 状态        |
| -- | ------- | -------------------------- | --------- | ----------- |
| 1  | E01     | ResNet50 baseline          | 0.8907    | archived    |
| 2  | F1      | EffNet Noise OFF           | 0.9077    | archived    |
| 3  | F2      | EffNet @ 256               | 0.8891    | FAILED      |
| 4  | ENS1    | F1+RN50 0.7/0.3            | **0.9137**| **CHAMPION**|
| 5  | ENS2    | F1+RN50 0.75/0.25          | 0.9126    | FAILED      |
| 6  | ENS3    | F1+RN18 0.7/0.3            | 0.8956    | FAILED      |
| 7  | ENS4    | F1+RN50+RN18 0.7/0.2/0.1   | —         | ROLLED BACK |

---

## 校准清单（2026-08-26 关闭）

> 原始 7 项待校准项的处置结果。原则：**能以仓库内 JSON/log 为源校准的校准；无源的正式封存为"永久未知"，不再以 `?` 悬挂**。
> 复核执行：`research/retrospective.md` Part 5。

| # | 原待校准项 | 处置 | 结果 / 证据 |
| - | ---------- | ---- | ----------- |
| 1 | 各实验准确日期 | ❌ **永久未知（封存）** | `logs/` 全部日志无时间戳（已 grep 核验）；保留相对 Day 序（timeline.md），`~06-中旬` 类标记视为"日期不详"而非估算值 |
| 2 | E01-E03 的 Plat F1 | ✅ **已明确** | 提交历史仅 7 次：E01=0.8907 是唯一上过平台的 A 系实验；**E02/E03 正式记录为"未上平台"**（表中 `?` 改为此口径） |
| 3 | N1/N2/N3/N5 的 Local F1 | ✅ **已校准** | 源 = `results/noise_ablation_results.json`：N1 0.9307 / N2 0.9316 / N3 0.9292 / N4 0.9350 / N5 0.9339 |
| 4 | N4 的具体描述 | ✅ **已确认 gaussian** | 源 = `configs/N4_gaussian.yaml`（enabled_types: [gaussian], std 0~30）+ noise_ablation_results.json；"N4=Motion Blur"为命名错位误记 |
| 5 | E02 (2-stage) 是否上过平台 | ✅ **已明确** | 无任何平台提交记录 → 正式记录为**未上平台**；"Full FT > 2-stage"结论的证据强度相应为 ★★（Local-only），引用时注意 |
| 6 | CLIP Full FT 准确 Local F1 | ⚠️ **部分校准** | **CLIP_LP = 0.9296 已有双源确认**（`results/oracle_ensemble_v2.log` L17 + `oracle_ensemble_analysis.json`）；**CLIP Full FT = 0.9321 无 log/JSON 源，封存为"单次会话记忆、未经溯源"**——引用该数字须带此标注 |
| 7 | CosineWarm/EMA/TTA/LS 精确变化量 | ❌ **永久未知（封存）** | 无独立消融日志；沿用区间估算（EMA +0.003~0.005/epoch、TTA +0.005~0.010、LS ~+0.003），禁止在论文中写成精确值 |

> 关闭后规则：本数据库新增任何数字必须附源文件路径；无源数字不得录入（元教训见 `research_log.md` 第 8 条）。
