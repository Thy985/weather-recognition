# 任务契约（Step4）

- **Goal**：将《通用 Agent 项目初始化协议 v3.0》落进「天气识别」项目，补齐治理脚手架，使后续任意 Agent 接手本项目时自动继承「先过 Router 选路」的引导协议。

- **Scope**：
  - 要建：`.agent/`（router-decision / task-contract / pr-checklist / stop-conditions / permission-matrix）、`CLAUDE.md`（项目护照）、`CONTEXT.md`（领域模型种子）、`memory/MEMORY.md`、`memory/USER.md`、`docs/WORKFLOW.md`（协议引用）、`.github/workflows/agentic-ci.yml`（五层 CI，Python 适配）。
  - 明确**不碰**：`main.py` / `model.py` / `dataset.py` / `train.py` / `config.py` / `configs/` 等 ML 源码；既有 `.claude/settings.json` 与 `.claude/settings.local.json`；`experiments/`、`analysis/`、`docs/superpowers/` 等既有沉淀；不执行 `git commit` / 不合 main / 不推送受保护分支。

- **Expected Behavior**：
  - Before：根目录无 `CLAUDE.md`、无 `.agent/`、无 `memory/`、无 `docs/WORKFLOW.md`；后续 Agent 接手无统一引导。
  - After：上述 11 个治理文件就位；`CLAUDE.md` 被 Claude Code 自动注入；`docs/WORKFLOW.md` 指向协议并声明「先过 Router」。

- **Validation Plan**：
  - 链接核验：脚本扫描所有新增文件内部相对链接，0 断链。
  - 加载核验：`CLAUDE.md` 命名符合 Claude Code harness（`.claude/` 已存在）。
  - 可追溯：`.agent/router-decision.md` 记录选路理由，供后续 Agent 理解。

- **Success Criteria**：11 文件全部落盘 + 内部链接 0 断链 + 协议路径已在 `docs/WORKFLOW.md` 与 `CLAUDE.md` 中引用。

- **Rollback Plan**：删除 `.agent/`、`memory/`、`CLAUDE.md`、`CONTEXT.md`、`docs/WORKFLOW.md`、`.github/` 六个新增项即完全还原（均为独立新增，无原地修改）。

- **Risk Assessment**：纯新增治理文件，blast_radius=low、irreversibility=low → **Risk Level: Low**。

- **Approval**：无需 Human 前置审批（Low 风险 + 用户已显式授权在本目录执行）。高风险/架构变更动作才需 HITL，本任务不涉及。
