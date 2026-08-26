# 项目复盘 · Retrospective — 训练与总结双重复盘

> 复盘日期：2026-08-26
> 复盘对象：天气图像四分类项目全生命周期（v1 遗留 → 比赛 → 沉淀 → 治理 bootstrap）
> 最终成绩：**Platform F1 macro = 0.9137**（ENS1：F1 + ResNet50, 0.7/0.3，7 次提交中最佳）
> 素材来源：`research/timeline.md`、`experiments/experiment_database.md`、`experiments/evidence_map.md`、`negative_science/findings.md`、`reports/需求文档.md`、`paper/paper.md`、`memory/MEMORY.md`
> 性质声明：本文件是**对"训练过程"和"总结过程"本身的复盘**，不重复罗列实验数字（数字见 experiment_database），只回答三个问题：
> ① 这个项目从 0 到彻底结束到底是怎么走完的？② 训练哪些做对/做错了？③ 总结沉淀本身质量如何、有什么坑？

---

## Part 0 · TL;DR

| 维度 | 判定 | 一句话 |
| ---- | ---- | ------ |
| 训练结果 | ✅ 成功 | ResNet50 baseline 0.8907 → ENS1 0.9137（+0.0230 Plat），且每一步都有实验证据 |
| 训练过程 | ⚠️ 成功但有浪费 | 7 次平台提交中 3 次失败（F2 / ENS2 / ENS3）、1 次回滚（ENS4），失败原因全部是"信了 Local"；N1-N5 噪声系列至今未上平台，结论半悬空 |
| 总结结果 | ✅ 超预期 | 形成了 database → evidence map → negative science → paper 的四层证据体系，负向实验档案化是全项目最有长期价值的资产 |
| 总结过程 | ⚠️ 有过一次幻觉事故 | 曾凭记忆写出不存在的 "Motion Blur Plat 0.8806"，靠对照 `results/noise_ablation_results.json` 校准修正；本次复盘又发现 research_log.md 断链等 5 个沉淀缺陷 |

---

## Part 1 · 从 0 到彻底结束：完整 Workflow

```
Phase -1        Phase 0         Phase 1         Phase 2          Phase 3
v1 经验重构  →  数据接入+框架  →  基线+早期消融 →  F1 配方诞生   →  噪声消融 N1-N5
(旧 CNN 0.66)  (E01 上平台)     (E02/E03/E04)   (Plat 0.9077)    (全部只测 Local)

Phase 4         Phase 5         Phase 6         Phase 7          Phase 8
CLIP 探索    →  分辨率 F2    →  集成 ENS1-4  →  知识沉淀      →  治理 bootstrap
(不可部署)      (Plat 崩盘)     (0.9137 冠军)   (Day13-14 六步)  (2026-07-23)
```

### 各阶段明细（含关键闸门）

| 阶段 | 时间(相对) | 输入 | 动作 | 输出/闸门 | 判定 |
| ---- | ---------- | ---- | ---- | --------- | ---- |
| **P-1 v1 重构** | ~06-25 前 | 旧项目 weather-classification（3 层 CNN，F1~0.66） | 写 `reports/需求文档.md` + `开发文档.md`，重立目标 F1≥0.88 | 明确比赛硬约束（predict 接口 / <100MB / 平台预装环境） | ✅ 约束识别准确 |
| **P0 数据+框架** | Day 0-2 | `train.zip` (~4993 张) | 解压为 `train/train/{class}/`；建 `dataset.py/model.py/train.py/config.py`；SEED=42 切 90/10 (4494/499)；ResNet50 baseline 提交 | **E01 = Plat 0.8907**，确认起点 | ✅ 干净基线先行 |
| **P1 早期消融** | Day 4-7 | E01 配方 | E02 (EffNet 2-stage) → Local 0.9004；E03 (Full FT) → 0.9059；E04 (Mixup/CutMix) 异常回滚 | 单变量消融纪律建立；发现 Mixup val>train 反常 | ✅ 归因清晰 |
| **P2 F1 配方** | Day 8 | E03 | **关掉所有合成噪声** + Full FT + EMA + LS=0.1 | **F1: Local 0.9329 / Plat 0.9077**，锁定单模型冠军 | ✅ 全项目最大单步提升 (+0.0170 Plat) |
| **P3 噪声消融** | Day 9-11 | F1 配方 | N1-N5 五种噪声单独开（jpeg/motion_blur/blur/gaussian/salt_pepper） | Local 全部在 ±0.004 内微变化（N4 gaussian 最高 0.9350）；**全部未上平台** | ⚠️ 半成品：结论悬空 |
| **P4 CLIP 探索** | Day 10-11 | — | zero-shot ~0.85 / Full FT 0.9321 / Linear Probe 0.9296 / 5-model Oracle 0.988 | 平台无 open_clip → 全部不可部署，路线关闭 | ❌ 浪费算力但换来 ★★★★★ 教训 |
| **P5 分辨率** | Day 12 | F1 | IMAGE_SIZE 224→256 (F2) | Local ↑0.0037 但 **Plat ↓0.0186 = 0.8891**，灾难 | ❌ 代价：1 次提交 |
| **P6 集成** | Day 13 | F1 + RN50(旧 ABL0 配方) + RN18(新) | ENS1 0.7/0.3 → **0.9137**；ENS2 0.75/0.25 → 0.9126；ENS3 换 RN18 → 0.8956；ENS4 三模型 OOM 回滚 | 锁定 ENS1 为最终提交 | ✅ 冠军诞生 |
| **P7 知识沉淀** | Day 13-14 | 全部日志/JSON | 六步沉淀法（见 Part 3）；校准噪声命名幻觉；目录整理归档 | experiments/ + analysis/ + knowledge/ + negative_science/ + paper/ + reproducibility/ | ✅ 项目真正资产 |
| **P8 治理 bootstrap** | 07-23 | 协议 v3.0 | CLAUDE.md + .agent/ + memory/ + agentic CI（11 文件，零触碰 ML 源码） | 后续 Agent 可自动接手 | ✅ low-risk standard 流程 |

**Workflow 本身的复盘判定**：阶段顺序是对的——先约束文档、再干净基线、再单变量消融、再平台验证、最后统一沉淀。唯一顺序性失误是 **P3/P4 在"是否值得上平台"上没有成本预算**：N 系列 5 个模型和 CLIP 系列共 6+ 次训练从未获得 Plat 证据，其中 CLIP 是训练完才发现平台没依赖。

---

## Part 2 · 训练复盘

### 2.1 成绩曲线（Plat F1）

```
0.8907 (E01 baseline)
   │
0.9077 (F1 Noise OFF)   ← 最大单步 +0.0170，来自"减法"而非"加法"
   │
0.8891 ✗ (F2 @256)      ← Local↑ Plat↓，信 Local 的代价
   │
0.9137 ★ (ENS1)         ← 架构多样性集成 +0.0060
   ├─ 0.9126 ✗ ENS2 (权重微调，Local plateau 完全误导)
   └─ 0.8956 ✗ ENS3 (RN18 替换 RN50，Local 单模型更强但集成崩盘)
```

### 2.2 做对了什么（按贡献排序）

1. **Noise OFF 是胜负手（★★★★★）**。全项目最大的提升来自"关掉教科书建议"：合成噪声 = 对训练分布人为加偏移，而平台测试集是真实自然图像。这一条同时产出了本项目最反直觉的方法论。
2. **平台验证前置到每个决策点**。E01→F1→F2→ENS1-4，每次方向变更都用 Plat 数字裁决，避免了带着错误假设走远。F2 和 ENS3 的失败各只花了 1 次提交就被截断。
3. **干净基线 + 单变量消融**。E01 固定为地基，E02/E03/F1/N1-N5/F2 每次只改一个变量，事后才能做出干净的 evidence map。
4. **EMA + TTA + Label Smoothing 默认开启**。三项合计约 +0.008~0.015，成本近乎为零，从未被消融推翻。
5. **集成功利主义**。最终冠军伙伴是"用旧配方训练的 ResNet50"而不是更强的 RN18——证明集成要的是系统性差异（架构+配方都不同），不是伙伴的单模型精度。这个认知直接来自 ENS3 崩盘的负向证据。

### 2.3 做错了什么（含代价）

| # | 错误 | 代价 | 根因 |
| - | ---- | ---- | ---- |
| 1 | **N1-N5 五个模型全部未上平台**就进入下一阶段 | "噪声有害"至今只是半证实结论；Local 最优的 N4 (gaussian 0.9350) 是死是活无人知晓 | 把 Local 差异 ±0.004 当成"已消融完毕"，没有为噪声路线预留提交预算 |
| 2 | **CLIP 训练完才检查平台依赖** | 3 次训练（FT/LP/zeroshot）+ Oracle 实验全部不可部署 | 违反了自己写在需求文档里的风险条目"比赛方环境缺包：中概率高影响" |
| 3 | **F2 (256) 直接提交** | 1 次提交，Plat -0.0186 | 被 Local +0.0037 劫持；499 张验证集根本分辨不出这种量级的真假 |
| 4 | **ENS3 用 Local 单模型 F1 选集成伙伴**（RN18 0.9228 > RN50 0.8910） | 1 次提交，Plat -0.0181 | 混淆了"单模型好"和"集成贡献大"两个目标函数 |
| 5 | **Mixup/CutMix、WRS、Class Weight 5.43x、MedianFilter 后处理**四个"教科书操作"逐一试错 | 多轮训练 + Local -0.0299 等 | 先验地信任通用最佳实践，忽视小数据 + 类别不平衡 5.43:1 的具体场景 |

**共性根因只有一条**：把 Local F1 当裁判，而真正的裁判只有一个（平台）。后来这条被固化为 evidence map 第 7 节的第一条 meta-lesson。

### 2.4 训练层面仍然悬空的结论

- Combo（5 种噪声全开）**从未跑过**——config 里只有 4 种噪声开关，所谓"全开实验不存在"；
- N4 gaussian 是否 Plat 有效：未知（future work F2，成本仅 30 分钟无训练）；
- E02/E03 从未单独上平台——"Full FT > 2-stage"目前只有 Local 证据（+0.0055），Plat 方向是推测；
- ConvNeXt-Tiny 基线规划了但没跑。

> 复盘提醒：`conclusions.md` 里 "✓ Full Fine-tune > 2-stage" 这条的标注强度应视为 ★★（单次本地验证），不是 ★★★★★。引用时需注意它是 Local-only 结论。

---

## Part 3 · 总结（沉淀）复盘

### 3.1 沉淀体系实际长成的样子（六步法的产物）

```
第1层 事实层   experiments/experiment_database.md   ← 所有实验 Local/Plat 一览
第2层 证据层   experiments/evidence_map.md          ← 每个方法的方向(+/-) × 证据等级(★1~★5)
第3层 负向层   experiments/negative_results/ (7案)  ← 后来升级为 negative_science/
              （失败模式分类 A-F + 停止信号清单）
第4层 结论层   research/conclusions.md              ← 只收"有实验证据"的结论
第5层 方法层   research/lessons_learned.md          ← 跨项目可复用的 5 流程 + 5 反模式 + 8 原则
第6层 叙事层   paper/paper.md                       ← 8 节论文骨架（方法论导向）
辅助层        reproducibility/{environment,seed,hardware,runtime}
```

### 3.2 沉淀做对了什么

1. **负向科学（Negative Science）是本项目最好的发明**。7 个失败实验各有独立档案 + 失败模式分类（平台过拟合 / 伙伴选择 / 平台约束 / 数据操作 / 后处理 / 权重搜索）+ "何时停止追逐一个方法"的 5 条停止信号。这比成功配方更可复用。
2. **证据分级制度**。每个结论带 ★1~★5 等级和方向标注，并明确 "+/− = Local 与 Plat 矛盾" 这种状态——让半年后的读者能一眼区分"实测事实"和"单次观察"。
3. **幻觉事故的透明校准**。曾凭会话记忆记录"N4 Motion Blur Plat 0.8806 灾难"，校准时对照 `results/noise_ablation_results.json` 发现这是**命名错位导致的连锁误记，该实验从未存在**。校准没有悄悄改数字，而是在数据库/证据地图/paper 三处留下 ⚠️ 说明——这个处理方式本身就是好的科研习惯。
4. **估算值显式标记**（`~06-中旬`、`?` 字段）+ 待校准清单，没有把不确定数字伪装成事实。
5. **"未沉淀的细节 = 半年后遗忘 + 幻觉"** 被写进 README 方法论——这句话被 P3 的幻觉事故反向验证了。

### 3.3 沉淀的缺陷（含本次复盘新发现）

| # | 缺陷 | 影响 | 建议 |
| - | ---- | ---- | ---- |
| 1 | **`research_log.md` 已丢失/未落盘**：README 和 paper 附录 D 都指向它（号称"8 个'原来以为→实验→现在知道'的认知变化"），但根目录不存在该文件 | 断链；8 条认知变化叙事永久缺失，只能从 paper §5 部分复原 | 要么从 paper §5 + timeline 重建该文件，要么从 README/论文附录删除引用 |
| 2 | **README 与现状脱节**：README 写"22 个 .py 实验脚本全部保留在根目录"，但 2026-06-27 scripts migration 后脚本已迁至 `scripts/`（根目录只剩 5 个核心 .py）；README 引用的 `research_log.md` 同样失效 | 新人/Agent 按 README 导航会迷路 | 更新 README 导航段 |
| 3 | **双份平行档案**：`experiments/negative_results/` 与 `negative_science/cases/` 内容重叠；`analysis/confusion_patterns.md` 与 `dataset_analysis/confusion_patterns.md` 同名并存 | 未来更新时容易只改一处造成版本漂移 | 指定单一事实源，另一处改为一行跳转链接 |
| 4 | **占位目录未兑现**：README 称 analysis/ 下 confusion_matrix、hard_cases、oracle 子目录"留待填充"，至今为空 | 目录承诺与交付不符 | 填充或删除占位 |
| 5 | **待校准清单未关闭**：experiment_database 尾部 7 项 ☐（准确日期、E02/E03 Plat、CLIP FT Local 等）自 Day 14 起一直挂着 | 数据库里仍存有带 `?` 的字段 | 能校准的校准，不能校准的正式标"永久未知" |

### 3.4 沉淀过程的元教训

- 沉淀的**第一风险不是"写得少"，而是"凭记忆写"**。所有 Plat 数字必须有 JSON/log 源头，否则就是等待发生的幻觉（已发生 1 次，被抓住 1 次）。
- 校准必须**三处同步**（database / evidence map / paper），否则同一事实出现两个版本。
- 沉淀产物自己也需要一个**收尾验收步骤**（链接检查 + 占位清理）——治理 bootstrap 阶段做过 0 断链自检，但 ML 沉淀阶段（P7）没有做同等检查，于是留下缺陷 #1/#4。

---

## Part 4 · 如果重来一次（可执行改进清单）

1. **提交预算表**：开赛前预估可用提交次数，给每条实验路线分配配额；Local-only 实验（如 N1-N5）必须显式标注"未获 Plat 证据，禁止写入 conclusions"。
2. **依赖检查前置**：任何新模型/新库训练之前，先在平台环境跑 import 冒烟测试（`scripts/smoke_test.py` 思路正确，执行时机错了——应在 CLIP 训练前而不是之后）。
3. **提交即入库**：每次拿到 Plat 分数当场写入 database（附 JSON/log 路径），杜绝事后凭记忆重建——本项目唯一一次幻觉正是"事后重建"造成的。
4. **验证集扩容或 k-fold**：499 张对 0.5% 量级的决策无分辨力；要么 5-fold CV，要么把 Plat 验证留给仅有的 2-3 个候选。
5. **集成伙伴先看架构差异再看精度**：候选池按"架构族 + 训练配方差异"排序，而不是单模型 F1 排序。
6. **沉淀收尾清单**：链接完整性 + 占位目录处置 + 双档案去重，作为 P7 阶段的正式闸门。

---

## Part 5 · 遗留行动项（按 ROI 排序，衔接 future_work.md）

> **执行状态（2026-08-26 更新）**：P0×2、P1-b、P2 已完成；P1-a 就绪待人工提交。

| 优先级行动 | 成本 | 对应 | 状态 |
| ------ | ---- | ---- | ---- |
| P0 修复 `research_log.md` 断链（重建或删引用） | 30 min | 本文 3.3-#1 | ✅ 已重建（8 条认知变化，自 paper§5+timeline 复原，注明重建来源） |
| P0 更新 README 导航段（scripts/ 迁移后现实） | 15 min | 本文 3.3-#2 | ✅ 已更新（根目录 5 个核心 .py + scripts/ 22 脚本 + 目录树重绘） |
| P1 N4 (gaussian) 上平台补一次验证，关闭噪声结论 | 30 min，无需训练 | future_work F2 | ⏳ 待人工提交（权重/配置/操作要点已备好，见 future_work F2 状态块） |
| P1 合并双份 negative_results / confusion_patterns 档案 | 30 min | 本文 3.3-#3 | ✅ 已完成：事实源 = `experiments/negative_results/` 与 `analysis/`（9 对重复文件 SHA256 校验一致）；冗余方已改为跳转桩，全部活跃链接改指事实源 |
| P2 关闭或落实 experiment_database 的 7 项待校准 ☐ | 视情况 | 本文 3.3-#5 | ✅ 已关闭：N 系列 Local + N4=gaussian 已校准（json/yaml 源）；E02/E03 正式记"未上平台"；CLIP_LP=0.9296 双源确认；日期与技巧精确增量封存为永久未知 |
| P2 F1 配方重训 RN50（未来最高 ROI 实验不变） | 1-2 h | future_work F1 | ⬜ 未开始 |

---

## 附：本文与其他沉淀的关系

- 本文**不替代** `lessons_learned.md`（跨项目方法论）与 `evidence_map.md`（方法级证据）；
- 本文新增的价值在于：**对流程本身和沉淀体系本身的评价**（哪一步顺序错了、哪个文档断了链）；
- 若后续执行 Part 5 行动项，请在本文件对应条目标注完成状态，保持复盘可审计。

---

## Part 6 · 整理现状与深度审计（2026-08-26）

### 6.1 硬核验结果（非自评，脚本/工具实测）

| 检查项 | 方法 | 结果 |
| ------ | ---- | ---- |
| 全仓 .md 相对链接完整性 | pwsh 正则解析 56 个链接逐个 Test-Path | **0 断链** |
| 去重正确性 | 9 对重复文件 SHA256 两两比对 | 全部一致后才合并，跳转桩就位 |
| 关键数字溯源 | noise json / N4 yaml / oracle v2 log+json | CLIP_LP、N 系列、N4=gaussian 均有源 |
| 根目录整洁度 | 目录盘点 | 仅 5 核心 .py + 导航文档 + 配置，无散落脚本 |
| 微瑕修复 | train.zip 实际不存在但 README 树仍写；DB 头部旧"？待补充"口径 | 本轮已修 |

### 6.2 整理深度分层评估

| 层级 | 范围 | 完成度 | 深度判定 |
| ---- | ---- | ------ | -------- |
| L1 结构归位 | 目录职责 / 去重 / 单一事实源 | ~95% | **深**——不是挪文件，而是按引用方向定事实源 + SHA256 验证 + 兼容桩 |
| L2 内容校准 | 证据分级 / 数字溯源 / 未知封存 | ~90% | **深**——双源确认、永久未知显式化、幻觉数字隔离标注 |
| L3 导航一致性 | README / 索引 / research_log | ~98% | 深——0 断链闭环；重建文件注明复原来源 |
| L4 资产清单化 | 权重 / 日志 / 结果文件的 manifest 化 | ~40% | **浅**——见 6.3，是当前整理的最大未覆盖面 |
| L5 治理流程 | CLAUDE/.agent/memory 回写 | 持续 | 正常运转（router 决策、经验回写均有痕） |

> **一句话结论：文档架构级的整理已经做完且经实测验证；"资产级"整理（二进制产物清单化）基本未动。**

---

## Part 7 · Freeze 阶段第一批产物（2026-08-26，回应"认识论级整理"要求）

> 触发：外部评审指出当前整理停留在结构/导航级，缺少证据分层（FACT/OBSERVED/HYPOTHESIS/INFERENCE/UNKNOWN）、结论限界与证据血缘。本轮按冻结清单执行：

| 产物 | 内容 | 要点 |
| ---- | ---- | ---- |
| `experiments/evidence_ledger.md` | 证据台账 | A: 17 条 FACT 全部带一手源路径与精确值；B: 7 次平台提交标 OBSERVED-EXTERNAL（无仓库内回执，血缘最弱环）；C: 冲突披露；D: 血缘断点登记；E: 结论级标签重分类 |
| `research/conclusions.md` v2 | 结论登记认识状态版 | 主结论重排为 "Local≠Platform 目标函数不一致"[INFERENCE]；Noise OFF 降格为限界命题；error floor 采用严谨措辞（不得断言"数据问题"） |
| `research/research_map.md` | 最终研究地图 | 研究主问题 + 三层结构 + 四条线（分布偏移/负向链/集成互补/误差下界）+ 论文化前最小动作 |

### 审计实际抓到的问题（证明这步不是形式主义）

1. **ENS1 Local 双口径冲突**：文档通篇 0.9341，但 weight_sweep.log 一手源显示 0.7/0.3 = **0.9301**（0.9341 自 0.75 起）。已双处披露（DB §E + ledger C1），成因 UNKNOWN。
2. **E04 从未"失败"**：日志给出 best_val_f1=**0.9009**（文档原记"(失败)"无数字）；且 best < 末 epoch(≈0.912)，提示 checkpoint 可能按 val_acc 选优——波及所有历史 best_val_f1 字段语义（ledger C2 假设）。
3. **ABL 编号双义**：training_ABL1/2.log 实为未入册的 ResNet50 跑次（0.8908/0.8937），而 "ABL1" 又是 E02 配方名 → 坐实冻结项②（唯一 ID）的必要性。
4. **正面交叉验证**：E03=0.9059 三源一致；F1 混淆矩阵逐格吻合；diff_summary(net+4) 与 sweep(464/499) 独立自洽——体系主体是可靠的。

### Part 6 缺口表状态更新

6.3-#3（空占位目录）已于本轮删除处置 ✅；其余缺口不变；新增两条待办见 research_map §7（互补性量化计算、git init）。

### 6.3 残留缺口（按优先级，供下批行动项）

| # | 缺口 | 说明 | 建议 |
| - | ---- | ---- | ---- |
| 1 | `results/` 无 MANIFEST | 21 个文件混放多代备份权重（*_backup/_stage15/E03/N5...）、日志、图片，冠军权重与废弃备份无区分 | 仿照 `models/manifest.md` 补一份 results/MANIFEST.md，标注哪个是 FINAL 提交物 |
| 2 | `logs/` 无索引 | 14 个日志三种命名风格（logs_stage* / training_* / *h2*.log）无说明 | 补一段 logs/README 或并入 scripts/README 索引 |
| 3 | analysis 三个空占位目录 | confusion_matrix/hard_cases/oracle 均 0 文件（本文 3.3-#4，上批行动项漏列） | 填充或删除占位 |
| 4 | 根 `__pycache__/` 构建产物在库 | 4 个 .pyc | 清理并确认 .gitignore 覆盖 |
| 5 | CONTEXT.md 仍是种子版 | 自 bootstrap 后未随沉淀更新 | 下次功能开发时用 grill-with-docs 刷新 |
| 6 | paper 与最终口径的全文一致性 | §5.1 已带校准说明、附录 D 已有效；未做逐节终审 | 论文化前做一次全文终审 |
| 7 | N4 平台验证 | Part 5 P1-a，就绪待人工提交 | 按 future_work F2 步骤执行 |
