# MEMORY.md（跨会话经验）

- 项目关键决策与踩坑记录（由 Agent 在 Step6 回写）。
- 复用约定：见 `CLAUDE.md` 与 `.agent/` 下各模板。

## 2026-07-23 · 治理脚手架 bootstrap
- 将《通用 Agent 项目初始化协议 v3.0》落进本项目：新增 `CLAUDE.md`（harness 原生护照）、`.agent/`、`memory/`、`docs/WORKFLOW.md`、`.github/workflows/agentic-ci.yml`（Python 适配五层 CI）。
- 教训/确认：Claude Code 项目护照用 `CLAUDE.md` 而非 `AGENTS.md`；Python 项目的 CI 不能用 npm 命令，需 `ruff/mypy/pip-audit/pytest`。
- Router 选型：本任务 = documentation/bootstrap，risk=low → Standard Flow 精简版（跳过 grill-me / G_human），验证了「固定原则、不固定路径」。
