# Final Report — Weather Classification

> Capstone summary of the frozen project state (2026-08-26). Full narrative: [`research/retrospective.md`](../research/retrospective.md) · research framing: [`RESEARCH.md`](../RESEARCH.md).

## Objective

Train the best possible 4-class weather classifier under competition constraints
(hidden test set, `predict(ndarray)->str` entry point, <100 MB weights), and leave behind an
auditable record of *why* every decision was made.

## Result

**Platform macro-F1 = 0.9137** — EfficientNet-B0 (Noise-OFF recipe) + ResNet50 (legacy recipe),
0.7/0.3 weighted logit ensemble with horizontal-flip TTA. Baseline→final: **+0.0230 platform F1**.

## How performance moved

| Step | Platform Δ | What it taught |
| ---- | ---------: | -------------- |
| ResNet50 baseline (E01) | 0.8907 | clean floor for all ablations |
| EffNet + Noise OFF (F1) | **+0.0170** → 0.9077 | augmentation must match target distribution |
| 256px experiment (F2) | −0.0186 ❌ | local gains can be distribution overfitting |
| Heterogeneous ensemble (ENS1) | **+0.0060** → **0.9137** | diversity beats partner strength |

## Findings (labeled, sourced)

See [`research/conclusions.md`](../research/conclusions.md) — headline: Local vs platform objective
misalignment [INFERENCE], noise non-monotonicity, error-correlation quantification (Q=0.956),
an empirical error floor at 8/499 consensus errors.

## Deliverables index

- Reproduce: [`docs/experiment_guide.md`](../docs/experiment_guide.md) · weights: [`models/README.md`](../models/README.md)
- Audit: [`experiments/evidence_ledger.md`](../experiments/evidence_ledger.md) → database → raw artifacts
- Learn: [`RESEARCH.md`](../RESEARCH.md) · [`negative_science/findings.md`](../negative_science/findings.md)

## Limitations

499-image validation lacks resolution for <0.5% decisions; platform receipts not yet archived;
historical checkpoints partially overwritten; single-seed runs throughout.
