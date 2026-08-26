# Architecture

> Code-level map for contributors. Scientific context lives in [RESEARCH.md](../RESEARCH.md).

## Module graph

```text
src/config.py      ← zero-dependency constants (image size 224, classes, hyperparams)
     ▲
src/model.py       WeatherClassifier factory: efficientnet_b0 / resnet50 / resnet18 (+optional clip head)
     ▲
src/dataset.py     ImageFolder-style loader · SEED=42 90/10 split · train aug / eval transform
     ▲
src/train.py       training loop: AdamW, StepLR(7,0.1), EMA(0.999), LS=0.1, best-F1 checkpointing
     ▲
src/main.py        ⭐ competition entry — SELF-CONTAINED predict(X)->str (inlines the model,
                    loads results/model_sample{,_resnet50}.pth, 0.7/0.3 logit blend, h-flip TTA)
```

## Inference pipeline (final submission)

```text
cv2 BGR ndarray → RGB → PIL → Resize(256)+CenterCrop(224) → ImageNet-normalize
  → EffNet-B0 logits (×2 with h-flip TTA, averaged) ─┐
  → ResNet50  logits (×2 with h-flip TTA, averaged) ─┴→ 0.7·a + 0.3·b → argmax → label str
```

Why these choices are frozen (224px, Noise OFF, no post-processing): each was platform-validated —
see [analysis/platform_gap](../analysis/platform_gap/README.md) and the
[evidence ledger](../experiments/evidence_ledger.md).

## Submission packaging

The grading harness expects `main.py` + `results/model_sample*.pth` at a root. From this repo:

```bash
cp src/main.py <pkg>/main.py
cp results/model_sample.pth results/model_sample_resnet50.pth <pkg>/results/
```
