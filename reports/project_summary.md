# Project Summary (1-pager)

| | |
| --- | --- |
| Task | weather image → {sunny, cloudy, rainy, snowy} |
| Data | ~4,993 train images, 4 classes, imbalance 5.4:1, hidden platform test set |
| Final model | EfficientNet-B0 + ResNet50 weighted-logit ensemble (0.7/0.3) + h-flip TTA |
| **Score** | **Platform macro-F1 0.9137** (baseline 0.8907 → +0.0230) |
| Best single | EfficientNet-B0, Full-FT + noise-augmentation OFF + EMA (Local 0.9329 / Platform 0.9077) |
| Headline lesson | Local validation and the hidden test judge disagree; decisions need labeled evidence, not leaderboard vibes |
| Evidence system | 5-level epistemic labels · claim→source ledger · negative-results archive · conflict disclosure policy |
| Code | `src/` (pipeline) · `scripts/` (22 tools in 6 themes) · `configs/` (per-experiment YAML) |
| Status | experiments frozen; paper in preparation; N4 platform submission pending |

Fast links: [results](../README.md#final-result) · [findings](../README.md#-key-findings) ·
[audit trail](../experiments/evidence_ledger.md) · [reproduce](../docs/experiment_guide.md)
