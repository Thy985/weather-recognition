# Research Map（最终研究地图 · Freeze 阶段产物 ⑤）

> 建立日期：2026-08-26。
> 定位：把"一次比赛"重述为"一个可研究的问题域"。本文回答：这个项目**作为研究**是什么、有几条线、每条线的证据走到哪一步、还缺什么。
> 认识状态标签沿用 `experiments/evidence_ledger.md` §0。数字溯源一律指向 ledger 行号。

---

## 0. 研究主问题

> **在小样本图像分类竞赛中，如何在存在隐藏测试分布的情况下，进行可靠的模型选择与实验决策？**

这个项目对该问题的贡献不是答案，而是一组**带证据分级的失败与成功案例**（7 次平台提交 + 20+ 次训练），以及一套事后可审计的证据体系。

---

## 1. 三层结构

```
WeatherClassification
│
├── Competition Layer          ← 比赛成绩层
│   └── Platform F1 macro = 0.9137 (ENS1, 7 submissions)
│
├── Research Layer             ← 研究发现层（四条线，见 §2-§5）
│   ├── L1 Distribution Shift / Local≠Platform   （主轴）
│   ├── L2 Negative Evidence                     （标准实践为何失效）
│   ├── L3 Ensemble Complementarity              （单模型 ≠ 集成价值）
│   └── L4 Error Floor                           （经验下界）
│
└── Methodology Layer          ← 方法论沉淀层（跨项目可迁移）
    ├── Local ≠ Platform（目标函数不一致是常态而非异常）
    ├── Evidence > Intuition（教科书操作必须过单变量消融）
    ├── Negative Results Matter（失败定义边界，须档案化）
    ├── Single-model F1 ≠ Ensemble Value（选伙伴看系统性差异）
    ├── Deployment Constraints Must Be Early Gates（依赖审计前置）
    └── Conclusions Need Provenance & Epistemic Labels（本仓库的 ledger 制度）
```

---

## 2. L1 · Distribution Shift（主轴）

**命题**：Local 与 Platform 的目标函数不一致 [INFERENCE]。

证据链（全部反向对）：
| 对 | Local 方向 | Platform 方向 | ledger |
| -- | ---------- | ------------- | ------ |
| F2 @256 vs F1 | ↑ | ↓↓ (-0.0186) | A10/B3 |
| N4 gaussian | 全场最高 | UNKNOWN（悬案） | A5 |
| RN18 入集成 | 单模型不差 | 崩 (-0.0181) | A11/B6 |
| 权重 0.70 vs 0.75 | 0.9301 < 0.9341 | **0.9137 > 0.9126** | C1/B4-B5 |

状态：主轴成立。缺口：N4 上平台后此表多一行关键数据（就绪待人工）。

## 3. L2 · Negative Evidence（负向链）

**命题**：标准最佳实践在特定数据分布/评价机制下会失效；失效点即边界。

已档案化的失效链（`experiments/negative_results/`）：
Mixup → CosineWarm → WRS → MedianFilter(强负) → 256(Local正/Plat负) → NoiseCombo → Gaussian(Local正/Plat未知) → RN18集成 → ENS2权重。

研究价值排序的提醒：值得写的不是"哪些 trick 有用"，而是**为什么教科书建议在这里失效**——每个失败档案的"机制推测"小节就是论文 Discussion 的素材。注意其中机制解释均为 HYPOTHESIS 级。

## 4. L3 · Ensemble Complementarity

**命题**：单模型性能 ≠ 集成贡献 [OBSERVED→INFERENCE，**已量化**（2026-08-26）]。

量化结果（派生分析见 `analysis/ensemble/ensemble_complementarity.md`）：
- 同配方变体 F1×E03 的错误相关 **Yule's Q = 0.9560** [FACT]——同族模型几乎"一起错"，平均化只净赚 1 个样本（464→465）；
- 分歧率排名中 **RN50 是可部署模型里最异质的伙伴**（0.0741，仅次于不可部署的 CLIP 系）[FACT]；
- 伙伴价值排序与分歧率排序一致、与单模型精度排序相反 [FACT]；RN18 低多样性归因仍为 [HYPOTHESIS]（其 agreement 未存档）；
- 数据债：F1×RN50 逐样本预测缺失，该对的 Q 无法回溯 → 新实验强制 dump `results/preds_<EXP_ID>.json`。

方法论骨架：
```
Candidate Selection = Individual Accuracy × Prediction Diversity × Error Complementarity → Ensemble Value
```
佐证数据：agreement matrix、oracle json `ensemble_results` 曲线、complementarity 文档 §2。

## 5. L4 · Error Floor

**命题**：集成不能无限提升；存在当前模型集合一致失败的样本区 [FACT 计数 + HYPOTHESIS 成因]。

核心数：oracle_f1=0.98817，all_wrong=8/499（cloudy 3 / rainy 1 / snowy 0 / sunny 4）（ledger A14）。
严谨表述（论文可用）：这些样本表现出强一致性误分类，提示其可能属于数据定义边界模糊、视觉信息不足或标签噪声等不可由当前模型集合解决的误差区域。
禁止表述："证明是数据问题"。8 个样本无法统计归因。
配套：Cloudy Audit（1425 样本专项）与 Hard Cases（8 个高置信错）是原始素材，未做终审。

---

## 6. 冻结阶段状态板

| 冻结清单项 | 状态 | 载体 |
| ---------- | ---- | ---- |
| ① 清理所有事实数字 | ✅ 本轮完成（含 2 处冲突披露） | evidence_ledger.md §A/§C |
| ② 给实验建立唯一 ID | ⚠️ 部分：现有 ID 保留，冲突已登记（ABL 双义）；新实验启用新前缀 | ledger §C3 |
| ③ 给每个结论标证据等级 | ✅ 本轮完成 | conclusions.md v2 + ledger §E |
| ④ 修复断链/重复/占位 | ✅ 完成（0 断链；占位目录本轮删除） | retrospective Part5/Part6 |
| ⑤ 建立最终研究地图 | ✅ 本文 | — |
| （追加）证据血缘 provenance | ⚠️ 链路建成但有两处断点（checkpoint 覆盖链、无 git）；Plat 回执缺失 | ledger §D |

## 7. 论文化前的最小剩余动作

1. ~~用现有 json 显式计算集成互补性指标~~ ✅ 已完成（2026-08-26）→ `analysis/ensemble/ensemble_complementarity.md`，L3 升级为有度量观察；
2. N4 平台提交（人工，30 min）→ 关闭 L1 最大悬案；
3. ~~git init + 初始提交~~ ✅ 已完成（2026-08-26）——实际发现仓库已存在（初始提交 7f34dfb），本轮补交冻结快照 `e6f5332` 并打 tag `freeze-2026-08-26`；血缘锚点与 D2 修正确认录 evidence_ledger §D2；
4. paper 各节数字逐一对表 ledger（尤其 §4.4 集成表的 Local 口径）；
5. （新增）未来实验强制 dump 每样本预测 `results/preds_<EXP_ID>.json`，关闭互补性分析的数据债。
