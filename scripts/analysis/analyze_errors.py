"""
混淆矩阵 + per-class 错误分析 - 基于当前 best 模型
用法: python analyze_errors.py [model_path]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import sys
import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix, f1_score,
    precision_recall_fscore_support
)

import config
from dataset import get_dataloaders
from model import create_model


def load_model(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location=config.DEVICE, weights_only=False)
    model = create_model(phase=2)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(config.DEVICE).eval()
    return model


@torch.no_grad()
def predict_all(model, loader):
    y_true, y_pred, y_prob = [], [], []
    for x, y in loader:
        x = x.to(config.DEVICE)
        out = model(x)
        prob = torch.softmax(out, dim=1).cpu().numpy()
        pred = out.argmax(1).cpu().numpy()
        y_pred.extend(pred)
        y_true.extend(y.numpy())
        y_prob.append(prob)
    return np.array(y_true), np.array(y_pred), np.concatenate(y_prob, axis=0)


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else str(config.MODEL_DIR / f"best_{config.MODEL_NAME}_weather.pth")
    print(f"[analyze] model: {ckpt}")
    print(f"[analyze] device: {config.DEVICE}")

    train_loader, val_loader, c2i, cn, _ = get_dataloaders()
    model = load_model(ckpt)
    y_true, y_pred, y_prob = predict_all(model, val_loader)

    f1m = f1_score(y_true, y_pred, average="macro")
    acc = (y_true == y_pred).mean()
    print(f"\n[overall]  acc={acc:.4f}  F1 macro={f1m:.4f}  N={len(y_true)}")

    print("\n[per-class]")
    p, r, f, sup = precision_recall_fscore_support(y_true, y_pred, labels=range(len(cn)))
    for i, name in enumerate(cn):
        flag = "" if f[i] >= 0.85 else (" [LOW]" if f[i] >= 0.75 else " [BAD]")
        print(f"  {name:<8}  P={p[i]:.4f}  R={r[i]:.4f}  F1={f[i]:.4f}  sup={sup[i]}{flag}")

    cm = confusion_matrix(y_true, y_pred, labels=range(len(cn)))
    print("\n[confusion matrix]  rows=true, cols=pred")
    header = "true\\pred".ljust(12) + "  ".join(f"{n:>7}" for n in cn) + "   total"
    print(header)
    for i, row in enumerate(cm):
        total = row.sum()
        cells = "  ".join(f"{v:>7}" for v in row)
        print(f"{cn[i]:<12}  {cells}   {total}")

    print("\n[top misclassifications]  (true → pred)")
    pairs = []
    for i in range(len(cn)):
        for j in range(len(cn)):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], cn[i], cn[j], cm[i, j] / max(cm[i].sum(), 1)))
    pairs.sort(reverse=True)
    for n, t, p_, frac in pairs[:8]:
        print(f"  {n:>3}  ({frac*100:5.1f}% of true {t})  →  {p_}")

    print("\n[confidence distribution]")
    correct_conf = y_prob[np.arange(len(y_true)), y_pred][y_true == y_pred]
    wrong_conf = y_prob[np.arange(len(y_true)), y_pred][y_true != y_pred]
    print(f"  correct:  mean={correct_conf.mean():.4f}  median={np.median(correct_conf):.4f}  N={len(correct_conf)}")
    print(f"  wrong:    mean={wrong_conf.mean():.4f}  median={np.median(wrong_conf):.4f}  N={len(wrong_conf)}")
    high_conf_wrong = (wrong_conf > 0.8).sum()
    print(f"  high-conf wrong (>0.8): {high_conf_wrong} ({high_conf_wrong/max(len(wrong_conf),1)*100:.1f}% of errors)")

    print("\n[analysis]")
    print(f"  balanced weight ratio (max/min): {max(2.805,3.091,0.64,0.569)/min(2.805,3.091,0.64,0.569):.2f}x")

    print("\n[class support in val set]")
    for i, name in enumerate(cn):
        pct = sup[i] / sup.sum() * 100
        print(f"  {name:<8}  {sup[i]:>4}  ({pct:5.1f}%)")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()