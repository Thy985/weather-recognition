# CLAUDE.md（项目护照 · Claude Code 原生规范文件）

> 本项目使用 **Claude Code** 作为 Agent harness（`.claude/` 已存在）。
> 本文件即协议 §4「规范文件可插拔」原则下的 harness 原生化身 —— 在 Claude Code 中读作 `CLAUDE.md`（而非通用的 `AGENTS.md`）。

本项目遵循 **通用 Agent 项目初始化协议 v3.0（Agent 工程操作系统）**。
- 任务进入**先过 Adaptive Workflow Router 选路**（minimal / standard / full_governance / research），不确定默认 **standard**；升降级都要写理由到 `.agent/router-decision.md`。
- 落笔前应先走需求澄清：优先 Matt Pocock `/grill-me` 技能族（下载见 `docs/WORKFLOW.md`）；本 harness 未安装时可退化为 `.agent/grill-me.md` 留档 + 任务契约（`.agent/task-contract.md`）。
- 高价值 / 不可逆动作走 HITL：须 Human 批准才执行（见 `.agent/permission-matrix.md`）。
- 所有改动须过五层 Agentic CI（`.github/workflows/agentic-ci.yml`）。
- 经验回写 `memory/MEMORY.md`，跨会话复用。
- 触发停止红线时升级给人（见 `.agent/stop-conditions.md`）。

## 项目速览（领域模型见 CONTEXT.md）
- 比赛级天气图像多分类（sunny / cloudy / rainy / snowy），平台 F1 = 0.9137。
- 核心流水线：`dataset.py` → `model.py` → `train.py` → `config.py`；实验配置在 `configs/*.yaml`。
- 既有沉淀（勿破坏）：`experiments/`、`analysis/`、`dataset_analysis/`、`error_analysis/`、`docs/superpowers/{plans,specs}`、`Cloudy Audit/`、`Hard Cases/`。
