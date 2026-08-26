# Router 选路结论（Adaptive Workflow Layer · 执行状态模型）

> 本文件由「通用 Agent 项目初始化协议 v3.1」的 Adaptive Workflow Router 产出。
> 位置：任务进入 → **S-1 Project Discovery 认环境** → Router 选路 → 再在 6 步内核上执行 → Evaluation Loop 校准。可审计、供后续 Agent 理解。

## S-1 Project Discovery 结论
- **Harness**：claude-code（检测信号：`.claude/` 目录存在）
- **Language / Framework**：Python（检测依据：`pyproject.toml` / `requirements` 类依赖 + `*.py` 源码 + 比赛级 ML 项目）
- **既有 Agent 配置**：有（`.claude/`），但根目录无 `CLAUDE.md` → 护照缺失需补建
- **既有规范**：有丰富沉淀（`configs/` `docs/` `experiments/` `analysis/` `dataset_analysis/` `error_analysis/`）→ 无需从零，认领即可
- **风险面 baseline_risk**：low（非生产仓库；比赛项目；本任务仅新增治理文件，无不可逆资源改动）
- **结论**：Step1 采用既有约定并补建缺失护照（经 Harness Adapter → `CLAUDE.md`）+ Python CI 模板（`.agent/ci/python.yml`）

## 选路参数
- **Task Type**：documentation（项目治理脚手架 bootstrap）
  - 说明：本任务不是改 ML 代码，而是把通用引导协议落进本项目，补齐治理层。
- **Complexity / Risk**：
  - file_count: 11（全部为新增治理文件）
  - modification_scope: 仅新增独立治理目录（`.agent/`、`memory/`、`docs/`、`CLAUDE.md`、`CONTEXT.md`、CI），**不触碰任何 ML 源码**
  - blast_radius: **low**（新增文件彼此隔离，无源码耦合）
  - irreversibility: **low**（全部为可删除的新文件，回滚零成本）
  - **risk_score**: **low**
- **Selected Flow**：**standard**（但子步按 low risk 主动裁剪，见下表）
- **Active Gates**：`G_ci`（五层 Agentic CI，命令已按 Python 项目适配）+ `G_stop`（停止条件与升级路径）
- **Role Sequence**：[Bootstrap Operator（单 Agent 自举）→ Self-Reviewer（落地后自检链接/一致性）]

## 阶段执行状态（Status Model）

| 阶段 / 子步 | 状态 | 理由 |
|------------|------|------|
| S-1 项目发现 | **Completed** | 已扫描 harness=Claude Code / Python / 风险面=low / 护照缺失 |
| Step1 识别规范 | **Completed** | 发现既有丰富沉淀但缺 `CLAUDE.md`，采纳约定并补建护照（Adapter→`CLAUDE.md`） |
| Step2 加载上下文 | **Completed** | 读 README / 源码结构 / `.claude/settings.json` 确认边界 |
| Step3 确认身份权限 | **Completed** | 仅在本项目目录内创建治理文件，不触代码/不改 CI/不合 main；权限边界清晰 |
| Step4 grill-me（盘问） | **Skipped** | 任务定义已由用户显式给定（"拿协议去这个目录跑一轮"），无需反向盘问澄清 |
| Step4 任务契约 | **Completed** | 已建 `.agent/task-contract.md`（Goal/Scope/Validation/Rollback/Risk） |
| ADR（架构决策记录） | **Skipped** | 本任务无架构决策需要记录（纯治理 bootstrap，非设计变更） |
| 多 Agent 编排 | **Skipped** | 单 Agent 自举即可，无需 Architect/Developer×N 拆分 |
| G_human（人批） | **Skipped** | risk_score=low 且用户已显式授权在本目录操作，无需 Human 前置审批 |
| Step5/S-execute（落地脚手架） | **Completed** | 11 个治理文件就位，harness 原生护照 `CLAUDE.md` + Python CI |
| Step5/S-prepr（自检） | **Completed** | 链接核验 0 断链；CI 命令与 Python 工具链对齐 |
| Step6 反馈经验 | **Completed** | 经验回写 `memory/MEMORY.md` + 协议 v3.1 修订回灌知识库正本 |
| Evaluation Loop（§11） | **Completed** | 复盘本次选路：Standard+跳过 grill-me/G_human 合理；暴露的护照/CI 修订已回流协议 |

> **未执行 ≠ 遗漏**：上表所有 Skipped 项均为 conscious、有据可查的主动跳过（附理由），与"遗忘/不知"本质不同。后续 Agent 读此表即可秒懂"为什么这个项目是 standard 却没走完整套"。

## 理由总结
1. 任务边界清晰、纯新增、低风险 → 无需 grill-me / 人批，直接 Standard Flow 的精简版（固定原则、不固定路径）。
2. harness = Claude Code（`.claude/` 存在）→ 项目护照必须用 `CLAUDE.md`（而非通用 `AGENTS.md`），遵循协议 §4 Harness Adapter「规范文件可插拔」原则——这是 v3.0 在真实项目跑出的关键修正。
3. 项目是 Python ML → CI 五层从 npm 适配为 `ruff / mypy / pip-audit / pytest / agentic-review`，且测试层在无测试时优雅跳过，避免红 CI 干扰比赛仓库。
4. 完成判据：11 文件就位 + 0 断链 + `docs/WORKFLOW.md` 引用协议 → 后续任意 Agent 接手自动继承「先过 Discovery + Router」。

---

# 追加选路 · 复盘任务（2026-08-26）

## 选路参数
- **Task Type**：documentation / retrospective analysis（对训练与总结过程做全生命周期复盘）
- **Complexity / Risk**：新增 `research/retrospective.md` + 追加本文件 + 回写 `memory/MEMORY.md`；不触碰 ML 源码/权重；blast_radius=low；irreversibility=low → **risk_score: low**
- **Selected Flow**：standard（精简版）
- **Skipped 及理由**：grill-me（任务由用户显式给定："复盘训练和总结"）；G_human（低风险纯新增文档）；ADR / 多 Agent 编排（无架构决策）

## 产出
- `research/retrospective.md`：Part1 全生命周期 workflow（P-1~P8）· Part2 训练复盘 · Part3 沉淀复盘（含新发现的 5 个沉淀缺陷，如 `research_log.md` 断链）· Part4 改进清单 · Part5 行动项
- 复盘关键发现回写 `memory/MEMORY.md`

## Evaluation Loop
- 选 standard 精简版合理；复盘暴露的沉淀断链问题验证了「沉淀收尾需链接自检闸门」，该条应回流后续项目 Step6 检查清单。
