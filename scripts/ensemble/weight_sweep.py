"""
F1+ResNet50 weight sweep on LOCAL val set (499 samples, CPU).
Identifies local optimum and proposes platform test candidates.
"""
import torch
import numpy as np
from torchvision import datasets
from sklearn.metrics import f1_score
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import config
from model import create_model
from PIL import Image
from torchvision import transforms

DEVICE = torch.device("cpu")
VAL_SIZE = 224

# Build ImageNet transform (matches main.py inference)
TF = transforms.Compose([
    transforms.Resize(VAL_SIZE + 32),
    transforms.CenterCrop(VAL_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_effnet(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = create_model(phase=2)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()
    return model


def load_resnet50(path):
    from torchvision import models as tvm
    from torch import nn
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    m = tvm.resnet50(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, 4))
    sd = {k[len("model."):]: v for k, v in ckpt["model_state_dict"].items() if k.startswith("model.")}
    m.load_state_dict(sd)
    m.to(DEVICE).eval()
    return m


def predict(model, val_set, val_split):
    preds, logits_all = [], []
    with torch.no_grad():
        for idx in val_split.indices:
            path, _ = val_set.samples[idx]
            img = Image.open(path).convert("RGB")
            x = TF(img).unsqueeze(0).to(DEVICE)
            logits = model(x)
            preds.append(int(logits.argmax(1).item()))
            logits_all.append(logits.numpy()[0])
    return np.array(preds), np.array(logits_all)


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def main():
    print("[Sweep] Loading val set (SEED=42, 10%)...")
    val_set = datasets.ImageFolder(root=str(config.TRAIN_DIR))
    n_total = len(val_set)
    n_val = int(n_total * config.VAL_RATIO)
    g = torch.Generator().manual_seed(config.SEED)
    _, val_split = torch.utils.data.random_split(val_set, [n_total - n_val, n_val], generator=g)
    y_true = np.array([val_set.samples[idx][1] for idx in val_split.indices])
    print(f"  val size: {n_val}")

    print("\n[Sweep] Loading F1 (EffNet-B0)...")
    f1 = load_effnet("models/best_efficientnet_b0_weather_F1.pth")
    print("[Sweep] Predicting F1...")
    _, logits_f1 = predict(f1, val_set, val_split)
    p_f1 = softmax(logits_f1)
    del f1

    print("[Sweep] Loading ResNet50...")
    rn = load_resnet50("models/best_resnet50_weather.pth")
    print("[Sweep] Predicting ResNet50...")
    _, logits_rn = predict(rn, val_set, val_split)
    p_rn = softmax(logits_rn)
    del rn

    f1_f1 = f1_score(y_true, p_f1.argmax(-1), average="macro")
    f1_rn = f1_score(y_true, p_rn.argmax(-1), average="macro")
    print(f"\n[Sweep] Single model F1:")
    print(f"  F1 alone:       {f1_f1:.4f}")
    print(f"  ResNet50 alone: {f1_rn:.4f}")

    # Fine sweep around 0.7
    weights = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
    print(f"\n[Sweep] Logit average weight sweep (focus around 0.7):")
    print(f"  {'w_f1':>5}  {'w_rn':>5}  {'F1':>7}  {'n_correct':>9}  note")
    results = {}
    for w in weights:
        w_rn = 1.0 - w
        p = w * p_f1 + w_rn * p_rn
        y_pred = p.argmax(-1)
        f1s = f1_score(y_true, y_pred, average="macro")
        n_corr = int((y_pred == y_true).sum())
        results[w] = (f1s, n_corr)
        marker = ""
        if abs(w - 0.70) < 0.001:
            marker = "  <- current platform submission (0.9137)"
        print(f"  {w:>5.2f}  {w_rn:>5.2f}  {f1s:>7.4f}  {n_corr}/{n_val}    {marker}")

    # Find top-3 weights
    top = sorted(results.items(), key=lambda x: -x[1][0])[:3]
    print(f"\n[Sweep] Top 3 weights (by local F1):")
    for w, (f1s, n_corr) in top:
        print(f"  w_f1={w:.2f}, w_rn={1-w:.2f}  -> local F1={f1s:.4f}, correct={n_corr}/{n_val}")

    print(f"\n[Sweep] Done.")


if __name__ == "__main__":
    main()