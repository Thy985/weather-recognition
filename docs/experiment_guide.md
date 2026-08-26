# Experiment Guide

> Reproduce or extend the experiments. Recipes & provenance: [`experiments/experiment_database.md`](../experiments/experiment_database.md).

## Environment

Python ≥3.9, PyTorch ≥2.0 (`pip install -r requirements.txt`); dataset at `train/train/{class}/*.jpg`
(not included). Exact versions/hardware: [`reproducibility/`](../reproducibility/).

## Train

```bash
python src/train.py                 # champion F1 recipe (defaults live in src/config.py)
```

Rules that keep the evidence chain intact:
1. **One variable per run** — change exactly one thing vs the reference recipe.
2. **Named outputs** — never let two runs share one checkpoint filename (historical runs did; see ledger §D1).
3. **Dump per-sample predictions** to `results/preds_<EXP_ID>.json` (idx/true/pred/conf).
4. **Register the run** in `experiments/experiment_database.md` immediately, with source paths.

## Scripts (all auto-inject repo-root and `src/` into `sys.path`; run from anywhere)

| Area | Script | Purpose |
| ---- | ------ | ------- |
| training | `scripts/training/train_resnet18.py` | RN18 baseline trainer |
| noise | `scripts/noise/run_noise_ablation.py` | N1–N5 corruption ablation → `results/noise_ablation_results.json` |
| noise | `scripts/noise/test_noise.py` | robustness under corruptions |
| ensemble | `scripts/ensemble/weight_sweep.py` | blend-weight sweep (produced the 0.9301-vs-0.9341 finding) |
| ensemble | `scripts/ensemble/oracle_ensemble.py` | oracle ceiling + agreement matrix |
| ensemble | `scripts/ensemble/tta_offline.py` | offline TTA blending |
| evaluation | `scripts/evaluation/eval_tta.py` | Local F1 with h-flip TTA |
| evaluation | `scripts/evaluation/bench_inference.py`, `test_infer_configs.py` | latency / inference-config A/B |
| evaluation | `scripts/evaluation/smoke_test.py`, `inspect_pth.py` | sanity & checkpoint inspection |
| analysis | `scripts/analysis/*` | error dumps, hard cases, per-class diffs |
| clip | `scripts/clip/*` | CLIP zero-shot / LP / FT (kept as negative-evidence provenance: platform lacks open_clip) |

Configs per experiment: [`configs/`](../configs/) YAMLs.
