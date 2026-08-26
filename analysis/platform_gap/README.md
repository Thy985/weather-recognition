# analysis/platform_gap/ — The Local ↔ Platform Gap

**The main research line of this project.** Local validation improvements repeatedly failed
to transfer (or actively inverted) on the hidden platform test set.

| Case | Local | Platform | Reading |
| ---- | ----- | -------- | ------- |
| Resolution 256 (F2) | ↑ 0.9366 | ↓↓ 0.8891 | overfit to train-time distribution |
| Gaussian-only noise (N4) | best-in-class 0.9350 | unverified (pending submission) | open case |
| RN18 into ensemble | strong single 0.9228 | ensemble crash 0.8956 | diversity ≠ depth |
| Ensemble weight 0.70 vs 0.75 | 0.9301 < 0.9341 | **0.9137 > 0.9126** | local ranking misleads |

Canonical write-ups:

- Formal conclusion with epistemic labels: [`research/conclusions.md`](../../research/conclusions.md) § C-MAIN
- Claim→source registry: [`experiments/evidence_ledger.md`](../../experiments/evidence_ledger.md) (§B external observations, §C conflicts)
- Research-line context: [`research/research_map.md`](../../research/research_map.md) § 2

Status labels used across this repo:
`FACT` (in-repo verifiable) · `OBSERVED` (platform-reported, no receipt yet) ·
`INFERENCE` (multi-experiment synthesis) · `HYPOTHESIS` (mechanism guess) · `UNKNOWN`.
Definitions: [ledger §0](../../experiments/evidence_ledger.md#0-认识状态标签).
