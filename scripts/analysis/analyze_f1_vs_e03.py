"""
F1 vs E03: 详细分析 Noise OFF 提升 +0.027 的原因
  1. Per-class precision/recall/F1 (E03 vs F1)
  2. Side-by-side confusion matrices
  3. Prediction diff: 修正/破坏图片清单 + per-class 统计
  4. 输出: results/f1_vs_e03_confusion.png + per_class.png + diff.json
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, f1_score,
    precision_recall_fscore_support,
)
from torchvision import datasets
from pathlib import Path

import config
from dataset import get_val_transforms
from model import create_model

E03_PATH = "models/best_efficientnet_b0_weather_E03.pth"
F1_PATH = "models/best_efficientnet_b0_weather_F1.pth"
OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)

_VAL_TF = None
def val_tf():
    global _VAL_TF
    if _VAL_TF is None:
        _VAL_TF = get_val_transforms()
    return _VAL_TF


def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=config.DEVICE, weights_only=False)
    model = create_model(phase=2)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(config.DEVICE).eval()
    return model


def get_val_split():
    """与 train.py 共享同一个 val split (SEED=42, VAL_RATIO=0.10, ImageFolder)"""
    vset = datasets.ImageFolder(root=str(config.TRAIN_DIR), transform=val_tf())
    n_total = len(vset)
    n_val = int(n_total * config.VAL_RATIO)
    g = torch.Generator().manual_seed(config.SEED)
    _, val_split = torch.utils.data.random_split(vset, [n_total - n_val, n_val], generator=g)
    return vset, val_split


@torch.no_grad()
def predict_all(model, val_set, val_split, batch_size=32):
    y_true, y_pred, paths = [], [], []
    indices = list(val_split.indices)
    tf = val_tf()
    for i in range(0, len(indices), batch_size):
        batch_idx = indices[i:i + batch_size]
        xs, labels, ps = [], [], []
        for idx in batch_idx:
            path, label = val_set.samples[idx]
            img = datasets.folder.default_loader(path)
            xs.append(tf(img))
            labels.append(label)
            ps.append(path)
        x = torch.stack(xs).to(config.DEVICE)
        preds = model(x).argmax(1).cpu().numpy()
        y_true.extend(labels); y_pred.extend(preds.tolist()); paths.extend(ps)
    return np.array(y_true), np.array(y_pred), paths


def main():
    print("[analysis] Loading val set...")
    val_set, val_split = get_val_split()
    print(f"  val size: {len(val_split)}  classes: {val_set.classes}")

    print("\n[analysis] Predicting E03 (Noise ON)...")
    m_e03 = load_model(E03_PATH)
    y_e03, p_e03, paths = predict_all(m_e03, val_set, val_split)
    del m_e03; torch.cuda.empty_cache()

    print("[analysis] Predicting F1 (Noise OFF)...")
    m_f1 = load_model(F1_PATH)
    y_f1, p_f1, _ = predict_all(m_f1, val_set, val_split)
    del m_f1; torch.cuda.empty_cache()

    class_names = val_set.classes  # ['cloudy', 'rainy', 'snowy', 'sunny']

    # ===== Per-class metrics =====
    prec_e, rec_e, f1_e, _ = precision_recall_fscore_support(
        y_e03, p_e03, average=None, labels=range(4), zero_division=0)
    prec_f, rec_f, f1_f, _ = precision_recall_fscore_support(
        y_f1, p_f1, average=None, labels=range(4), zero_division=0)
    macro_e = f1_score(y_e03, p_e03, average="macro", zero_division=0)
    macro_f = f1_score(y_f1, p_f1, average="macro", zero_division=0)

    print(f"\n{'='*70}\nPer-class comparison")
    print(f"{'='*70}")
    print(f"{'class':<10} {'metric':<10} {'E03 (Noise ON)':>15} {'F1 (Noise OFF)':>15} {'Δ':>10}")
    for i, name in enumerate(class_names):
        for m_name, m_e, m_f in [("precision", prec_e[i], prec_f[i]),
                                  ("recall", rec_e[i], rec_f[i]),
                                  ("f1", f1_e[i], f1_f[i])]:
            print(f"{name:<10} {m_name:<10} {m_e:>15.4f} {m_f:>15.4f} {m_f - m_e:>+10.4f}")
    print(f"{'macro':<10} {'f1':<10} {macro_e:>15.4f} {macro_f:>15.4f} {macro_f - macro_e:>+10.4f}")

    # ===== Confusion matrices =====
    cm_e = confusion_matrix(y_e03, p_e03, labels=range(4))
    cm_f = confusion_matrix(y_f1, p_f1, labels=range(4))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, cm, title in [
        (axes[0], cm_e, f"E03 (Noise ON)   F1={macro_e:.4f}"),
        (axes[1], cm_f, f"F1  (Noise OFF)  F1={macro_f:.4f}"),
    ]:
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(title)
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)
        for i in range(4):
            for j in range(4):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=11)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.suptitle(f"Confusion matrix: E03 vs F1   (Δ macro F1 = {macro_f - macro_e:+.4f})", y=1.02)
    plt.tight_layout()
    cm_path = OUT_DIR / "f1_vs_e03_confusion.png"
    plt.savefig(cm_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\n[analysis] confusion matrices → {cm_path}")

    # ===== Per-class F1 bar chart =====
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(class_names))
    w = 0.35
    ax.bar(x - w/2, f1_e, w, label="E03 (Noise ON)", color="steelblue", alpha=0.75)
    ax.bar(x + w/2, f1_f, w, label="F1 (Noise OFF)", color="darkorange", alpha=0.75)
    for i in range(4):
        ax.text(i - w/2, f1_e[i] + 0.005, f"{f1_e[i]:.3f}", ha="center", fontsize=9)
        ax.text(i + w/2, f1_f[i] + 0.005, f"{f1_f[i]:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(class_names)
    ax.set_ylabel("F1")
    ax.set_title("Per-class F1:  E03 (Noise ON)  vs  F1 (Noise OFF)")
    ax.set_ylim(0.7, 1.0)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    bar_path = OUT_DIR / "f1_vs_e03_per_class.png"
    plt.savefig(bar_path, dpi=120)
    plt.close()
    print(f"[analysis] per-class bar  → {bar_path}")

    # ===== Prediction diff =====
    corrected, broken, both_wrong, both_right = [], [], [], []
    for i, (ye, yf, yt, path) in enumerate(zip(p_e03, p_f1, y_e03, paths)):
        record = {"idx": i, "path": path, "true": int(yt),
                  "true_name": class_names[int(yt)],
                  "e03_pred": int(ye), "e03_pred_name": class_names[int(ye)],
                  "f1_pred": int(yf), "f1_pred_name": class_names[int(yf)]}
        if ye != yt and yf == yt:
            corrected.append(record)
        elif ye == yt and yf != yt:
            broken.append(record)
        elif ye != yt and yf != yt:
            both_wrong.append(record)
        else:
            both_right.append(record)

    n_val = len(y_e03)
    print(f"\n{'='*70}\nPrediction diff summary (n_val={n_val})")
    print(f"{'='*70}")
    print(f"  Both correct:                       {len(both_right):>4}  ({len(both_right)/n_val*100:.1f}%)")
    print(f"  E03 wrong → F1 correct (corrected): {len(corrected):>4}")
    print(f"  E03 correct → F1 wrong (broken):    {len(broken):>4}")
    print(f"  Both wrong:                         {len(both_wrong):>4}")
    print(f"  Net change: {len(corrected) - len(broken):+d}  (corrected - broken)")

    print(f"\n{'='*70}\nPer-class prediction diff")
    print(f"{'='*70}")
    print(f"{'class':<10} {'corrected':>12} {'broken':>10} {'net':>8}")
    for i, name in enumerate(class_names):
        c = sum(1 for x in corrected if x["true"] == i)
        b = sum(1 for x in broken if x["true"] == i)
        print(f"{name:<10} {c:>12} {b:>10} {c - b:>+8}")

    # ===== Confusion matrix delta (F1 - E03) =====
    cm_delta = cm_f.astype(int) - cm_e.astype(int)
    print(f"\n{'='*70}\nConfusion matrix delta (F1 - E03) — diagonal = net per-class")
    print(f"{'='*70}")
    print(f"  (rows=true, cols=pred)  {'':>10}" + " ".join(f"{n:>8}" for n in class_names))
    for i, name in enumerate(class_names):
        row = " ".join(f"{cm_delta[i, j]:>+8d}" for j in range(4))
        print(f"  {name:<22}  {row}")
    print(f"  (Sum of diagonal = {cm_delta.trace():+d}, total net = {len(corrected) - len(broken):+d})")

    # ===== Save JSON =====
    diff_data = {
        "e03_macro_f1": float(macro_e),
        "f1_macro_f1": float(macro_f),
        "delta": float(macro_f - macro_e),
        "per_class_e03": {name: {"precision": float(prec_e[i]),
                                  "recall": float(rec_e[i]),
                                  "f1": float(f1_e[i])}
                           for i, name in enumerate(class_names)},
        "per_class_f1": {name: {"precision": float(prec_f[i]),
                                 "recall": float(rec_f[i]),
                                 "f1": float(f1_f[i])}
                          for i, name in enumerate(class_names)},
        "confusion_e03": cm_e.tolist(),
        "confusion_f1": cm_f.tolist(),
        "confusion_delta": cm_delta.tolist(),
        "diff_summary": {
            "both_correct": len(both_right),
            "corrected": len(corrected),
            "broken": len(broken),
            "both_wrong": len(both_wrong),
            "n_val": n_val,
            "net_change": len(corrected) - len(broken),
        },
        "corrected_per_class": {name: sum(1 for x in corrected if x["true"] == i)
                                for i, name in enumerate(class_names)},
        "broken_per_class": {name: sum(1 for x in broken if x["true"] == i)
                              for i, name in enumerate(class_names)},
        "corrected_samples": corrected[:30],
        "broken_samples": broken[:30],
    }
    diff_path = OUT_DIR / "f1_vs_e03_diff.json"
    with open(diff_path, "w") as f:
        json.dump(diff_data, f, indent=2, ensure_ascii=False)
    print(f"\n[analysis] diff data → {diff_path}")


if __name__ == "__main__":
    main()
