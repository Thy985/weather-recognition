# Scripts Index

> All scripts auto-inject repo root **and** `src/` into `sys.path` — run from anywhere:
> `python scripts/<area>/<script>.py`. Recipes/configs: [`configs/`](../configs/) · guide: [`docs/experiment_guide.md`](../docs/experiment_guide.md).

## training/
- `train_resnet18.py` — RN18 baseline trainer (ensemble-partner candidate; see ENS3 case)

## clip/ *(negative-evidence provenance: platform lacks open_clip)*
- `clip_zeroshot.py` / `clip_linear_probe.py` / `clip_full_ft.py` / `clip_save_model.py`

## noise/
- `run_noise_ablation.py` — N1–N5 corruption ablation → `results/noise_ablation_results.json`
- `test_noise.py` — robustness under corruptions

## ensemble/
- `weight_sweep.py` — blend-weight sweep (source of the disclosed 0.9301-vs-0.9341 conflict)
- `oracle_ensemble.py` — oracle ceiling, agreement matrix, per-model stats
- `tta_offline.py` — offline TTA logit blending

## evaluation/
- `eval_tta.py` — Local macro-F1 with h-flip TTA
- `bench_inference.py` / `test_infer_configs.py` — latency & inference-config A/B
- `smoke_test.py` / `inspect_pth.py` — pipeline sanity / checkpoint inspection

## analysis/
- `analyze_errors.py`, `dump_errors.py`, `dump_hard_cases.py`, `sample_audit.py` — error mining
- `analyze_f1_vs_e03.py` — per-sample recipe diff (fed `results/f1_vs_e03_diff.json`)
- `analyze_r1_layer_delta.py` — layer-wise delta probe
