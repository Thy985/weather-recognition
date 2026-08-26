# CLIP Route — Undeployable (Deployment-Gate Failure)

> **Negative Evidence Card**
> - **Question**: Can CLIP ViT-B/16 features beat EffNet on this task?
> - **Hypothesis**: Stronger vision-language pretraining transfers better; worth fine-tuning.
> - **Setup**: zero-shot / Linear Probe / Full FT variants (`scripts/clip/`); LP with L2-normalization matters (−0.020 F1 without). LP result is dual-source verified: `results/oracle_ensemble_v2.log` + `oracle_ensemble_analysis.json` → 0.9296.
> - **Result**: CLIP-LP Local 0.9296 ≈ EffNet F1 (0.9329). CLIP-FT recorded as 0.9321 but that number has **no surviving log/JSON source** — flagged "unverified memory" in the ledger calibration table (#6).
> - **Fatal issue**: platform image lacks `open_clip` → model cannot even deserialize. A 5-model oracle ensemble containing CLIP hit Local 0.98817 and was worth exactly **0** on the platform.
> - **Why it looked promising**: strongest available representation family.
> - **Why it failed**: dependency audit happened *after* training instead of before; deployment feasibility is a binary veto, not a weighted criterion.
> - **Evidence strength**: ★★★★★ (as a methodology lesson: gates precede experiments)
> - **What we learned**: any new library/model gets an import smoke-test in the target environment *before* its first training run. Codified into future-work rules.
> - **Revisit?**: No — unless the platform environment changes.

## 为什么做
CLIP ViT-B/16 特征强大，期望 Linear Probe 或 Fine-tune 比 EffNet 强。

## 实验设计
- CLIP-FT: Fine-tune 整个 CLIP, 4 类
- CLIP-LP: Frozen features + Linear classifier（L2 归一化对 LP 关键）

## 致命问题
**平台环境没有 `open_clip` 包**。模型无法反序列化，ensemble 不可部署。
Oracle 5-model ensemble Local ceiling = 0.988 但 Plat 不可用。

## 最终结论
**完全放弃 CLIP 路径**。平台可用性 > Local 性能。
