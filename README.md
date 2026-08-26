# Weather Classification — An Evidence-Traced Empirical Study

> **A systematic empirical study of weather image classification under limited data and hidden-test distribution shift.**
> 天气图像四分类（sunny / cloudy / rainy / snowy）· 小样本 · 隐藏测试分布 · 每个结论都有证据等级与一手源。

---

## 🏁 Final Result

```text
Platform Macro-F1   0.9137          ← hidden test set, 7 submissions
Final Model         EfficientNet-B0 + ResNet50 ensemble (0.7 / 0.3 weighted logits, h-flip TTA)
Data                ~4.99K train images, 4 classes, imbalanced 5.4:1
```

| Model | Change | Local F1¹ | Platform F1 | Status |
| ----- | ------ | --------: | ----------: | ------ |
| ResNet50 | baseline | 0.9017 | 0.8907 | baseline |
| EfficientNet-B0 | two-stage FT | 0.9004 | — | local-only |
| EfficientNet-B0 | Full FT | 0.9059 | — | local-only |
| **EfficientNet-B0** | **+ Noise OFF** | **0.9329** | **0.9077** | best single |
| EfficientNet-B0 | 256px input | 0.9366 ⚠️ | 0.8891 ❌ | rejected |
| Gaussian-noise variant | N4 ablation | 0.9350 ⚠️ | *pending* | open case |
| **EffNet-B0 + ResNet50** | **heterogeneous ensemble** | 0.9301–0.9341² | **0.9137 🏆** | **FINAL** |

¹ Local = 499-image held-out split (SEED=42). Small enough that ±0.005 differences are noise.
² Two evaluation readings disagree; disclosed in [`experiments/evidence_ledger.md`](experiments/evidence_ledger.md) §C1.

> ⚠️ marks the project's core phenomenon: **Local↑ did not mean Platform↑.**

---

## 🔑 Key Findings

Each claim carries an epistemic label (`FACT / OBSERVED / INFERENCE / HYPOTHESIS / UNKNOWN`)
and a primary source — full registry in the [Evidence Ledger](experiments/evidence_ledger.md).

1. **[INFERENCE] Local validation and platform evaluation had misaligned objectives.**
   Four independent Local↑→Platform↓ reversals (resolution, noise, ensemble partner, blend weight).
2. **[FACT+UNKNOWN] Turning synthetic noise OFF was the single biggest win (+0.017 platform)** — but N4
   shows noise effects are *non-monotonic*; the honest law is "augmentation must match target distribution", not "noise bad".
3. **[OBSERVED] Ensemble value came from systematic difference, not partner strength.**
   Weaker RN50 (Local 0.891) helped (+0.006); stronger RN18 (Local 0.923) crashed the ensemble (−0.012).
   Quantified: same-recipe models share errors at Yule's Q = 0.956 ([analysis](analysis/ensemble/ensemble_complementarity.md)).
4. **[FACT] An error floor exists**: five heterogeneous models still agree-wrong on 8/499 samples,
   concentrated in cloudy↔sunny — consistent with label-boundary ambiguity, not proven to be.
5. **[OBSERVED] Textbook tricks failed here**: Mixup, CutMix, weighted sampling, class weights,
   inference sharpening — all negative or anomalous on this distribution.
6. **[FACT] Deployment constraints veto performance**: CLIP variants (Local ≈0.93, Oracle 0.988 with it)
   were undeployable → worth zero. Dependency checks now precede any training.
7. **[OBSERVED, single-run] Full fine-tune beat two-stage transfer** on this small dataset — Local-only evidence.

## 🧭 How the work flowed

```text
Dataset ──▶ Baseline ──▶ Ablation (one variable at a time)
   │                          │
   │                          ▼
   │                   Error Analysis ──▶ Backbone Comparison ──▶ Ensemble Search
   │                                                                     │
   └──────────────────────▶ Platform Validation ◀────────────────────────┘
                                   │
                             Evidence Freeze ──▶ Research Synthesis ──▶ Paper (in prep.)
```

---

## 📂 Repository Map

```text
├── src/                 core pipeline: main.py(competition entry) · config · dataset · model · train
├── scripts/             experiment tooling by theme: training/ clip/ noise/ ensemble/ evaluation/ analysis/
├── configs/             per-experiment YAML recipes (E01..F2, N1..N5, ensemble)
├── experiments/         ⭐ scientific database: experiment_database · evidence_map · evidence_ledger
│   └── negative_results/    7 failure case studies (Negative Evidence Archive)
├── analysis/            ⭐ result analysis: confusion/per-class · dataset/ · ensemble/ · platform_gap/ · error_analysis/
├── research/            timeline · conclusions(labeled) · lessons_learned · research_map · retrospective
├── paper/               manuscript in preparation: draft · outline · tables · figure generator
├── reports/             final_report · project_summary
├── reproducibility/     environment · seed · hardware · runtime
├── results/             primary artifacts (JSON/logs referenced by every number)
├── logs/                raw training logs (committed as primary sources)
├── knowledge/           cross-project methodology notes (augmentation, ensemble, noise, ...)
└── negative_science/    failure taxonomy A–F + stop-signals for chasing dead ends
```

### Reading path

| Time | Read |
| ---- | ---- |
| 30 sec | this README |
| 5 min | [`RESEARCH.md`](RESEARCH.md) — what this project actually learned |
| 15 min | [`reports/final_report.md`](reports/final_report.md) + [`research/conclusions.md`](research/conclusions.md) |
| Deep audit | [`experiments/evidence_ledger.md`](experiments/evidence_ledger.md) → [`experiment_database.md`](experiments/experiment_database.md) → any `results/*.json` |

---

## 🚀 Quickstart

```bash
pip install -r requirements.txt        # Python ≥3.9, PyTorch ≥2.0

# train the champion single model (F1 recipe is default in src/config.py)
python src/train.py                    # ~30 min on RTX 3060-class GPU

# evaluate with TTA / run analyses (all paths injected automatically)
python scripts/evaluation/eval_tta.py --help
python scripts/noise/run_noise_ablation.py --help
python scripts/ensemble/weight_sweep.py --help
```

Dataset layout expected: `train/train/{sunny,cloudy,rainy,snowy}/*.jpg` (not included — see notice below).

## 🔎 Provenance & integrity

- Every headline number resolves to a committed artifact via the
  [Evidence Ledger](experiments/evidence_ledger.md); conflicts are disclosed there, not erased.
- Epistemic labels separate measured facts from platform-reported numbers and mechanism guesses.
- Freeze snapshot: tag [`freeze-2026-08-26`](https://github.com/Thy985/weather-recognition/releases) (commit `e6f5332`).
- Known lineage gaps (overwritten checkpoints, pre-git history) are registered, not hidden.

## 📄 License & data notice

Code: MIT (see [LICENSE](LICENSE)).
The competition dataset is **not included**; verify the platform's data-license before reuse.
Model weights are distributed separately (see [`models/README.md`](models/README.md)).

Paper status: **manuscript in preparation** ([`paper/outline.md`](paper/outline.md)).

## 🤗 Hugging Face

The published model (with the same two checkpoints documented in `models/README.md`):
**https://huggingface.co/Thy985/weather-recognition** — MIT, PyTorch, image-classification.
Reproducibility verified end-to-end: `hf_hub_download` → `load_weather_checkpoint` → ensemble
inference → 4-class output (see `hf-publish/e2e/step5_chain_proof.py` for the proof script).
