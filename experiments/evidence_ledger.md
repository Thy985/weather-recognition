# Evidence Ledger（证据台账 · 认识状态登记册）

> 建立日期：2026-08-26（Freeze 阶段产物 ①③，对应冻结清单"清理所有事实数字 / 给结论标证据等级 / 建立证据血缘"）
> 本文件是全项目**唯一**的「陈述 → 认识状态 → 一手源」对照表。任何文档引用关键数字，应能在此找到行号。
> 维护规则：新增陈述必须带标签和源；标签只升不降需附新证据；冲突不掩盖，登记在 §C。

---

## 0. 认识状态标签

| 标签 | 含义 | 判据 |
| ---- | ---- | ---- |
| **FACT** | 实测事实 | 仓库内一手工件（json/log）可直接复核的数字或观察 |
| **OBSERVED** | 外部观察 | 真实发生但仓库内无原始回执（主要是平台返回分数），依赖人工记录 |
| **INFERENCE** | 推断 | 基于 ≥2 个独立实验的综合判断，超出任一单次实验的直接观测 |
| **HYPOTHESIS** | 机制假设 | 对 OBSERVED/FACT 的解释性猜想，未经直接验证 |
| **UNKNOWN** | 无法判断 | 当前证据不足以判定；显式封存，禁止当结论引用 |

> 边界规则：FACT/OBSERVED 只描述"发生了什么"；HYPOTHESIS 才回答"为什么"。论文中两者不得混排进同一张表。

---

## A. 实测事实登记（FACT · 仓库内可复核）

| # | 陈述 | 数值（精确值） | 一手源 | 备注 |
| - | ---- | -------------- | ------ | ---- |
| A1 | F1 配方单模型 Local F1 | 0.93290 | `results/noise_ablation_results.json` (f1_baseline) + `results/oracle_ensemble_analysis.json` (per_model_f1.F1_EffNet=0.9328986) + `results/f1_vs_e03_diff.json` (f1_macro_f1) + `results/weight_sweep.log` | **四源一致** |
| A2 | N1 jpeg Local F1 | 0.9307 | noise_ablation_results.json (exp=N1_jpeg) | status OK, 1256.7s |
| A3 | N2 motion_blur Local F1 | 0.9316 | 同上 (N2_motion_blur) | 1365.7s |
| A4 | N3 gaussian_blur Local F1 | 0.9292 | 同上 (N3_gaussian_blur) | 1273.5s |
| A5 | N4 gaussian Local F1 | 0.93501 | 同上 (N4_gaussian, f1=0.935) + oracle json (0.9350135) | 双源一致；Local 最高的噪声变体 |
| A6 | N5 salt_pepper Local F1 | 0.9339 | noise_ablation_results.json (N5_salt_pepper) | 6382.0s（异常耗时，未解释） |
| A7 | E03 (Full FT) Local F1 | 0.90590 | `logs/training_E03.log` (best_val_f1=0.9059) + f1_vs_e03_diff.json (e03_macro_f1) + oracle json (E03_EffNet=0.9059001) | **三源一致** |
| A8 | E02 (EffNet 2-stage) Local F1 | 0.9004 | `logs/training_ABL_EffNetB0.log` (best_val_f1=0.9004) | 注意：E02 的日志是 ABL_**EffNetB0**，不是 training_ABL1.log（见 C3） |
| A9 | E04 (Mixup/CutMix) best val F1 | 0.9009 | `logs/training_E04.log` (best_val_f1=0.9009)；末 epoch weighted avg F1≈0.9120 | ⚠️ 文档原记"(失败)"无数字——实际跑完且分数不差；且 best(0.9009) < 末epoch(0.912)，提示 checkpoint 选择指标可能不是 F1（见 C2） |
| A10 | F2 (256) Local F1 | 0.9366 | `models/train_F2_256.log` (best_val_f1=0.9366) | Local 确实高于 F1 (+0.0037) |
| A11 | RN18 单模型最佳 Local F1 | 0.92284 @epoch9 | `models/training_history_resnet18.json` (val_f1 max) | 末 epoch 已回落至 0.9160；best 时 EMA 仅 0.8922 |
| A12 | RN50 单模型 Local F1 | 0.89105 | oracle json (ResNet50=0.8910465) + weight_sweep.log (0.8910) | 双源一致 |
| A13 | CLIP_LP Local F1 | 0.92964 | oracle json + `results/oracle_ensemble_v2.log` L17 (F1=0.9296, correct=458/499) | v1 log (0.9097) 为无效跑次 |
| A14 | Oracle Ensemble 上限 | F1=0.98817；all_wrong=8/499；any_correct=491 | oracle json (oracle_f1/oracle_correct/all_wrong) | per-class all_wrong: cloudy 3 / rainy 1 / snowy 0 / sunny 4 |
| A15 | F1 混淆矩阵（Local 499） | [[189,4,0,14],[2,42,0,1],[1,1,37,0],[11,0,1,196]] | f1_vs_e03_diff.json (confusion_f1) | 与 analysis/confusion_patterns.md 逐格一致 |
| A16 | F1 vs E03 逐样本对比 | corrected=17, broken=13, both_wrong=22, net=+4 | f1_vs_e03_diff.json (diff_summary) | 464 正确 = sweep 的 F1 alone 464/499 ✓ 交叉自洽 |
| A17 | 集成权重 Local 全曲线 | 0.5→0.9206 … 0.70→**0.9301** … 0.75~0.90→0.9341 plateau … 1.0→0.9329 | `results/weight_sweep.log` | ⚠️ 与文档记载冲突，见 C1 |

---

## B. 外部上报观察（OBSERVED-EXTERNAL · 平台分数）

> 平台分数真实发生，但**仓库内不存在任何原始回执**（截图/接口记录）。血缘链终点 = 人工记录（本表与 experiment_database）。这是当前血缘体系最薄弱一环。

| 提交 | 内容 | Plat F1（上报值） | 在库佐证物 |
| ---- | ---- | ----------------- | ---------- |
| 1 | E01 ResNet50 baseline | 0.8907 | models/best_resnet50_weather_ABL0_backup.pth |
| 2 | F1 EffNet Noise OFF | 0.9077 | models/best_efficientnet_b0_weather_F1*.pth |
| 3 | F2 EffNet@256 | 0.8891 | （checkpoint 已被覆盖链冲掉，仅存 log A10） |
| 4 | **ENS1 F1+RN50 0.7/0.3** | **0.9137（冠军）** | results/model_sample.pth + model_sample_resnet50.pth（现役提交物） |
| 5 | ENS2 0.75/0.25 | 0.9126 | 无独立权重（同 A 组合改权重） |
| 6 | ENS3 换 RN18 | 0.8956 | results/model_sample_resnet18.pth |
| 7 | ENS4 三模型 | 未提交（回滚） | — |

---

## C. 冲突与修正登记（审计发现，不掩盖）

### C1 【数字冲突】ENS1 的 Local F1：文档 0.9341 vs 日志 0.9301
- 文档口径：experiment_database §E / README 成绩曲线均写 ENS1 (0.7/0.3) Local = 0.9341。
- 一手源口径：weight_sweep.log 中 w=0.70/0.30 → **0.9301**（464/499）；0.9341 plateau 从 0.75 起才出现。日志还标注该行 "<- current platform submission (0.9137)"。
- 处置：**两数并存，标 UNKNOWN（成因待查）**。HYPOTHESIS：sweep 为无 TTA 口径、而 0.9341 来自含 h-flip TTA 的另一次评估；或评估脚本版本不同。在核实前，论文引用必须写明口径。
- 影响面：「Local plateau 从 0.75 开始」的表述比原文档「0.75-0.90 全平台坦」更准确；且 0.7/0.3 的 Local 其实低于 0.75/0.25 —— 这反而**强化**了 "Local 选择误导平台决策" 主线（Plat 最优组合在 Local 上并非最优）。

### C2 【表述修正】E04 不是"训练失败"，是"配方被否决"
- 实际：训练完成，best_val_f1=0.9009（A9）。被否决的真因是 Mixup/CutMix 的反常信号与归因困难，而非跑不出来。
- 附带发现：best(0.9009) < 末 epoch(0.912) → HYPOTHESIS：checkpoint 按 val_acc 而非 val_f1 选优。此假设若成立，部分历史 "best_val_f1" 字段语义存疑，影响所有复训实验。

### C3 【ID 命名空间冲突】ABL 编号双义
- `logs/training_ABL1.log`(0.8908)/`training_ABL2.log`(0.8937) 是 **ResNet50** 消融跑次（[copy] 行拷贝 resnet50 权重），从未入数据库；
- 而 evidence_map 里 "Recipe ABL1" 又是 E02 (EffNet 2-stage) 的配方名。
- 处置：两个 RN50 跑次补登为 S1/S2 观察项（未上平台、未参与决策）；未来任何新实验启用全新 ID 前缀，禁止复用旧词。

---

## D. 血缘断点登记（provenance gaps · 冻结清单⑦）

| # | 断点 | 后果 | 处置建议 |
| - | ---- | ---- | -------- |
| D1 | **固定文件名覆盖链**：每次训练把 checkpoint 写到同一 `models/best_efficientnet_b0_weather.pth` + `training_history.json`，后跑覆盖先跑 | 多数早期实验（E01/E02/原始 RN50 等）的训练态产物已不可追溯；存活的只有手工改名副本（F1_backup/N 系列/E03/E04_FAILED 等） | 不可逆；从现在起新训练输出带实验 ID 的文件名 |
| D2 | ~~无 git 仓库~~ **【2026-08-26 二次审计修正】**：仓库实际存在（remote=Thy985/weather-recognition，先前误报因目录盘点未显示隐藏项——本条本身即"未验证就下结论"的实例，留档自警）。真实状况：仅 1 个初始提交，**全部历史实验早于 git 历史**，故 commit 层血缘对历史实验仍断裂 | 历史数字无法定位到代码版本；向前血缘已通 | 冻结锚点已建立：`freeze(evidence)` 提交 `e6f5332391766bae507dc0f0165c0d17378f16b0`（tag `freeze-2026-08-26`）；此后每次实验一 commit；如需推送远端由项目所有者执行 |
| D3 | Plat 分数无回执 | OBSERVED 类无法二次核验 | 补救：把每次提交的平台结果页截图/文本存 `results/platform_receipts/` |
| D4 | A/F 系列无独立 yaml | 训练配置靠日志+事后重建 | 冻结期不再重训则接受现状；重训必须先落 config |
| D5 | 时间信息缺失 | 所有日期永久未知（已封存） | 接受；论文用相对顺序（timeline Day 序） |

> 理想血缘链：`结论 → Evidence Map 行 → 实验 ID → result JSON/log → config(yaml) → checkpoint → code commit`。
> 当前实际可达：`结论 → ID → JSON/log ✓`；`→ checkpoint` 仅改名副本存活；`→ commit` 断裂（D2）；Plat 层为人工记录（D3）。

---

## E. 结论级认识状态（对 evidence_map 元结论的重标注）

| # | 结论（限界表述） | 标签 | 依据行 |
| - | ---------------- | ---- | ------ |
| E1 | **主结论**：在本任务中，Local validation 与 Platform evaluation 的目标函数不一致——Local↑ 与 Plat↑ 多次反向（F2/A10-A11 vs B3；C1 中 0.7/0.3 Local 劣于 0.75 但 Plat 反超） | **INFERENCE**（≥4 组独立反向证据） | A10, A17-C1, B3-B6 |
| E2 | 合成噪声的效果**非单调**，取决于增强分布与目标分布的匹配关系：Noise OFF 是唯一上平台且最佳的配置（0.9077），但 N4(gaussian) Local 最高（A5）且 Plat 未知 | FACT（前半）+ UNKNOWN（后半）；**禁止写成"合成噪声通常有害"** | A1-A6, B2 |
| E3 | 单模型性能 ≠ 集成贡献：RN18 单模型 0.92284（A11）优于 RN50 0.89105（A12），集成后 Plat 0.8956 < 0.9137 | OBSERVED（两次提交）→ INFERENCE（互补性机制为 HYPOTHESIS） | A11-A12, B4, B6 |
| E4 | 经验误差下界存在：5 个异构模型 oracle 后仍有 8/499 全错（A14），集中于 cloudy↔sunny | FACT（计数）+ HYPOTHESIS（成因）：这些样本表现出强一致性误分类，提示其可能属于数据定义边界模糊、视觉信息不足或标签噪声等不可由当前模型集合解决的误差区域——**不能直接证明是"数据问题"** | A14 |
| E5 | Full FT > 2-stage | 仅 Local 单次对比：E03 0.9059 > E02 0.9004（A7-A8）；Plat 方向 UNKNOWN | A7, A8 |
| E6 | 教科书操作在本设置失效：Mixup/WRS/class-weight/推理锐化 | OBSERVED（各自单次，Mixup 实际分数见 A9/C2） | A9 及 negative_results 各案 |
| E7 | 平台可用性是一票否决闸门：CLIP 全系不可部署 | FACT（依赖缺失）+ OBSERVED（Oracle Local 0.988 无法兑现） | A13-A14, B 表注 |

---

## 关联
- 数字总表：`experiments/experiment_database.md`（校准处置表在其文末）
- 方法级方向/星级：`experiments/evidence_map.md`
- 认知变化叙事：`research_log.md`
- 研究主线地图：`research/research_map.md`
- 派生量化分析（互补性 Q / 分歧率）：`analysis/ensemble/ensemble_complementarity.md`（源 = A13/A14 所引 json + weight_sweep.log）
