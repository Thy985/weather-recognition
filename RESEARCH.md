# RESEARCH.md — What This Project Actually Learned

> README answers "what is this?" — this file answers "what did it teach?".
> Written for reviewers, interviewers, and future collaborators. Every claim links to evidence.

---

## 1. The project in one paragraph

A competition-grade weather image classifier (4 classes, ~5K images, hidden platform test set)
became the vehicle for a sharper question: **when your validation set cannot represent the
judge, how do you make model-selection decisions at all?** Over ~14 working days we ran
20+ trainings, made 7 platform submissions (3 failures, 1 rollback), and froze the outcome
into an auditable evidence system: Platform macro-F1 **0.9137** with every claim labeled and sourced.

## 2. Why the baseline changed twice

- v0 was a 3-layer CNN at Local F1 ≈ 0.66 — replaced by a proper transfer-learning baseline
  (ResNet50 → **E01 = 0.8907 platform**) before any optimization, so every later ablation had a fixed floor.
- The single-model champion then came from *removing* things, not adding: turning synthetic
  noise augmentation off jumped the platform score +0.017 (**F1 recipe = 0.9077**).
- Mechanism guess ([HYPOTHESIS]): synthetic corruption shifts the training distribution away from
  the real photos on the hidden set. Supporting oddity: gaussian-only noise was the *best*
  Local variant (0.9350) — noise effects are non-monotonic, distribution-matching is the real variable.

## 3. How local validation kept lying — and how we noticed

The recurring pattern (all four rows are independent experiments):

| looked better locally | platform said |
| --- | --- |
| 256px input | −0.0186 crash |
| stronger RN18 as ensemble partner | −0.0121 ensemble crash |
| blend weight 0.75 (local-optimal) | −0.0011 vs local-worse 0.70 |
| CLIP in oracle mix (Local 0.988 ceiling) | undeployable → worth 0 |

Responses that worked: treat Local as a *filter* not a *judge*; spend platform submissions only
on candidates that passed cheap sanity gates; record every platform number next to its Local value
([experiment database](experiments/experiment_database.md)) so reversions become visible as a class, not anecdotes.

## 4. How negative evidence redirected the search

Seven failures got their own archive ([negative_results/](experiments/negative_results/),
taxonomy in [negative_science/](negative_science/)): Mixup/CutMix (inverted train/val gap),
weighted sampling & class weights (precision collapse), inference sharpening (−0.03 F1),
resolution upscale, composite noise, RN18 ensembling, weight-sweep plateau trust.
Two rules fell out: **a failed experiment defines a boundary**, and chasing stops when
(2× platform submissions lost) or (dependency unavailable) or (Local behaves paradoxically).

## 5. Why the ensemble succeeded where "add a strong model" failed

Quantified post-hoc ([full analysis](analysis/ensemble/ensemble_complementarity.md)):
same-recipe models share their errors (Yule Q = 0.956 between two EffNet variants), while the
old-recipe ResNet50 — *worse standalone* (0.891) — was the most diverse deployable partner
(disagreement 0.074). Averaging realized +1 sample locally yet +0.0060 on platform:
complementarity pays where the judge actually looks. Recipe: heterogeneous architecture ×
heterogeneous training recipe × deployment-safe dependencies.

## 6. What remains honestly unknown

- Gaussian-only noise on the platform: weights ready, submission pending ([future work F2](research/future_work.md)).
- Why architecture-level diversity decorrelates errors more than recipe-level diversity ([HYPOTHESIS]).
- Whether the 8 consensus-errors are label noise or genuine ambiguity (needs annotation study).
- Full FT > two-stage has Local-only support; platform direction unverified.

## 7. What we would do differently

1. Budget platform submissions per hypothesis *before* training (N-series never went up; CLIP trained before dependency check).
2. Log per-sample predictions for every experiment from day one (`results/preds_<ID>.json`) — retroactive complementarity analysis is impossible without it.
3. Grow the validation set / use k-fold for any decision inside ±0.005.
4. Write numbers into the database at submission time, never from memory — one hallucinated
   experiment ("Motion Blur 0.8806") survived weeks before calibration caught it ([post-mortem](research_log.md)).
5. Freeze early, audit hard: the freeze-phase audit found two real number conflicts in our own docs within hours.

## 8. Transferable methodology

Distilled, reusable version lives in [`research/lessons_learned.md`](research/lessons_learned.md)
(process rules, anti-patterns) and [`knowledge/`](knowledge/) (per-topic notes).
The epistemic-label system (`FACT/OBSERVED/INFERENCE/HYPOTHESIS/UNKNOWN`) is defined in
[`experiments/evidence_ledger.md`](experiments/evidence_ledger.md) §0 and applied repo-wide.
