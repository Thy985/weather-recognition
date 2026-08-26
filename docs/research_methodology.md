# Research Methodology

> How knowledge is produced and audited in this repo. Not a tutorial — the operating system of the evidence.

## The epistemic-label system

Every conclusion carries one of five labels ([definitions](../experiments/evidence_ledger.md#0-认识状态标签)):
`FACT` (verifiable in-repo artifact) · `OBSERVED` (happened, no receipt — e.g., platform scores) ·
`INFERENCE` (multi-experiment synthesis) · `HYPOTHESIS` (mechanism guess) · `UNKNOWN` (explicitly shelved).
Rules: facts describe *what happened*; hypotheses answer *why*; the two never share a table row silently;
labels only move up with new evidence; conflicts are disclosed (ledger §C), never edited away.

## The reading funnel

```text
README → RESEARCH.md → conclusions(labeled) → evidence_map(Confirmed/Conditional/Rejected)
      → experiment_database(all runs) → evidence_ledger(claim→source rows) → raw json/log/checkpoint
```
Each layer may only summarize the one below it.

## Negative science

Failed experiments get first-class case files ([experiments/negative_results/](../experiments/negative_results/))
plus a cross-case taxonomy with stop-signals ([negative_science/findings.md](../negative_science/findings.md)).
A method is closed when: dependency unavailable, 2× platform losses, paradoxical local behavior, or mechanism explained.

## Provenance chain & known gaps

Target chain: `claim → ledger row → experiment ID → result JSON/log → config → checkpoint → commit`.
Current reach and registered gaps (overwritten checkpoints, pre-git history, missing platform receipts):
[ledger §D](../experiments/evidence_ledger.md#d-血缘断点登记provenance-gaps--冻结清单).

## Deeper background

Narrative lessons: [`RESEARCH.md`](../RESEARCH.md) · transferable rules: [`research/lessons_learned.md`](../research/lessons_learned.md) ·
research lines: [`research/research_map.md`](../research/research_map.md) · full retrospective: [`research/retrospective.md`](../research/retrospective.md).
