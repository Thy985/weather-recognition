# MEMORY.md（跨会话经验）

- 项目关键决策与踩坑记录（由 Agent 在 Step6 回写）。
- 复用约定：见 `CLAUDE.md` 与 `.agent/` 下各模板。

## 2026-07-23 · 治理脚手架 bootstrap
- 将《通用 Agent 项目初始化协议 v3.0》落进本项目：新增 `CLAUDE.md`（harness 原生护照）、`.agent/`、`memory/`、`docs/WORKFLOW.md`、`.github/workflows/agentic-ci.yml`（Python 适配五层 CI）。
- 教训/确认：Claude Code 项目护照用 `CLAUDE.md` 而非 `AGENTS.md`；Python 项目的 CI 不能用 npm 命令，需 `ruff/mypy/pip-audit/pytest`。
- Router 选型：本任务 = documentation/bootstrap，risk=low → Standard Flow 精简版（跳过 grill-me / G_human），验证了「固定原则、不固定路径」。

## 2026-08-26 · 全生命周期复盘
- 产出 `research/retrospective.md`：P-1→P8 九阶段 workflow 还原 + 训练复盘 + 沉淀复盘。
- 训练侧核心判定：最大提升来自"减法"（Noise OFF +0.0170 Plat）；三次提交失败（F2/ENS2/ENS3）共性根因都是"信 Local 不信 Plat"；N1-N5 噪声系列至今未上平台，噪声结论仍半悬空。
- 沉淀侧核心判定：负向科学档案是全项目最可复用资产；但发现 `research_log.md` 断链（README/paper 附录 D 引用而文件不存在）、README 导航滞后于 scripts/ 迁移、negative_results 与 negative_science 双份平行档案等 5 个缺陷（详见 retrospective Part 3.3 与 Part 5 行动项）。
- 元教训：沉淀第一风险是"凭记忆写"——所有数字必须有 JSON/log 源头；沉淀收尾应有链接完整性检查闸门。

## 2026-08-26 · 复盘行动项执行
- P0 双项完成：`research_log.md` 已重建（8 条认知变化，注明复原来源）；README 导航段更新为 scripts/ 迁移后现实。
- P1-b 档案去重完成：9 对重复文件经 SHA256 校验完全一致；单一事实源定为 `experiments/negative_results/` 与 `analysis/`（依据：仓库内 index/knowledge/paper/tables 的既有链接全部指向它们）；`negative_science/cases/` 与 `dataset_analysis/{confusion_patterns,per_class_f1}.md` 改为跳转桩，5 个 knowledge 文件链接已改指事实源。
- P2 校准清单已关闭（处置表见 experiment_database 尾部）：关键收获 = CLIP_LP=0.9296 获得 `oracle_ensemble_v2.log`+json 双源确认；CLIP_FT=0.9321 无源、封存为"未经溯源"；logs 全部无时间戳 → 日期类信息永久未知。
- P1-a N4 平台验证就绪待人工：权重 `models/best_efficientnet_b0_weather_N4_gaussian.pth` 在位，操作要点（备份→换权重→W_F1/W_RN50=1.0/0.0→提交→恢复）写入 `research/future_work.md` F2 状态块。平台提交需账号登录，Agent 不代办。
- 方法确认：跨文件批量编辑时 mtime 变更守卫会拦截 stale 编辑——先重读再编辑即可，不要绕过。

## 2026-08-26 · Freeze 阶段启动（认识论级整理）
- 外部评审定性准确：此前整理止步于结构/导航级。本轮补齐证据分层与血缘：新建 `experiments/evidence_ledger.md`（FACT/OBSERVED/HYPOTHESIS/INFERENCE/UNKNOWN 五级标签 × 17 条一手源事实 × 冲突与血缘断点登记）、重写 `research/conclusions.md`（每条结论带标签+适用边界）、新建 `research/research_map.md`（研究主问题"隐藏测试分布下如何做可靠模型选择"+ 四条研究线 + 三层结构）。
- 审计战果：抓到 ENS1 Local 双口径冲突（文档 0.9341 vs sweep 一手源 0.9301@0.7/0.3，成因 UNKNOWN 双披露）、E04 真实分数 0.9009（原记"失败"，且 best<末epoch 提示 checkpoint 或按 val_acc 选优）、ABL 编号双义（两个未入册 RN50 跑次 0.8908/0.8937）。同时确认 E03=0.9059 三源一致、混淆矩阵逐格一致——主体可信。
- 制度要点：Plat 分数全部标 OBSERVED-EXTERNAL（无回执，勿当 FACT 引用）；机制解释一律 HYPOTHESIS；"合成噪声有害"禁用，正确命题是"噪声效果非单调、依赖增强分布与目标分布匹配"；error floor 只能写"强一致性误分类提示…"，不能断言数据问题。
- 待人工：N4 平台提交（关闭 L1 悬案）；建议 git init 打通血缘最后一环（当前无 .git）。

## 2026-08-26 · Freeze ②③：互补性量化 + 血缘锚定（含一次自纠错）
- ②完成 `experiments/ensemble_complementarity.md`（纯派生、零训练）：F1×E03 错误相关 Yule Q=0.9560 [FACT]；分歧率排名 RN50=可部署对中最异质（0.0741）；伙伴价值排序与分歧率一致、与单模型精度相反；realized 平均只兑现 +1 样本而 Plat +0.0060。L3 线升级为有度量观察。数据债：F1×RN50 无逐样本预测，今后实验强制 dump results/preds_<EXP_ID>.json。
- ③修正+锚定：**"无 git 仓库"是误报**（隐藏 .git 漏检，remote=Thy985/weather-recognition，先前仅 1 个初始提交 7f34dfb）。冻结快照已提交 `e6f5332`（51 files, tag freeze-2026-08-26），强制纳入 logs/ 与 models/ 的 json/log 一手源（<0.1MB）。历史实验仍无 commit 层血缘（早于 git 历史），向前已通。未推送远端（由项目所有者决定）。
- 制度回响：同一工作日内出现两次未验证结论（research_log 断链判断是对的，但"无 .git"是错的）——台账的冲突披露条款同样适用于 Agent 自己的审计结论。
