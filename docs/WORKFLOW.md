# WORKFLOW.md

本项目的 Agent 接入协议：**通用 Agent 项目初始化协议 v3.0（Agent 工程操作系统）**。

> 单一事实源（Single Source of Truth）：
> `D:\Learning\AI编程\02_人机协同方法论\Agent工作流\通用Agent项目初始化协议.md`

任何 Agent 接手本项目时：
1. **先读取该协议**，并按 §6 脚手架自检基础设施是否齐备（本项目已落地：`CLAUDE.md` + `.agent/` + `memory/` + 本文件 + `.github/workflows/agentic-ci.yml`）。
2. **任务到来先过 Adaptive Workflow Router（§3）选路** —— 按 `任务类型 × 复杂度/风险` 选 minimal / standard / full_governance / research，再在 6 步内核上执行。
3. 高风险 / 架构变更动作走 HITL（见 `.agent/permission-matrix.md`）。

## 需求澄清技能（Matt Pocock · 权威来源，不另写本地文档）
- 仓库：`https://github.com/mattpocock/skills`
- `/grill-me`：中小/无代码库需求，落笔前 AI 化身 Tech Lead 反向盘问
- `/grill-with-docs`：已有代码库，盘问同时沉淀 `CONTEXT.md` + `docs/adr/`
- `/wayfinder`：超大/模糊到 /grill-me 会上下文溢出时，建「决策地图」（依赖 DAG）
- 本 harness（Claude Code）未安装时，退化：需求澄清结论留档 `.agent/grill-me.md` + 任务契约 `.agent/task-contract.md`。
