"""
TTA 离线验证 - 不重训,在现有 Stage 1.5 模型上测 TTA 增益
对比:
  1) 单视图(基线)
  2) 原图 + 水平翻转 (logits 平均)
  3) 2-view 多数投票
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import f1_score

import config
from model import create_model
from dataset import get_val_transforms


def load_model(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location=config.DEVICE, weights_only=False)
    model = create_model(phase=2)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(config.DEVICE).eval()
    return model


def get_val_loader_paths():
    val_tf = get_val_transforms()
    val_set = datasets.ImageFolder(root=str(config.TRAIN_DIR), transform=val_tf)
    n_total = len(val_set)
    n_val = int(n_total * config.VAL_RATIO)
    g = torch.Generator().manual_seed(config.SEED)
    _, val_split = torch.utils.data.random_split(val_set, [n_total - n_val, n_val], generator=g)
    loader = DataLoader(val_split, batch_size=config.BATCH_SIZE, shuffle=False,
                        num_workers=config.NUM_WORKERS, pin_memory=False)
    return loader, val_set.classes


@torch.no_grad()
def predict_logits(model, loader, hflip=False):
    all_logits, all_true = [], []
    for x, y in loader:
        x = x.to(config.DEVICE)
        logits = model(x)
        if hflip:
            logits_flip = model(torch.flip(x, dims=[3]))
            logits = (logits + logits_flip) / 2
        all_logits.append(logits.cpu().numpy())
        all_true.extend(y.numpy())
    return np.concatenate(all_logits, axis=0), np.array(all_true)


def f1_from_logits(logits, y_true):
    pred = logits.argmax(axis=1)
    return f1_score(y_true, pred, average="macro"), pred


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else str(config.MODEL_DIR / f"best_{config.MODEL_NAME}_weather.pth")
    print(f"[tta] model: {ckpt}")
    print(f"[tta] device: {config.DEVICE}")

    model = load_model(ckpt)
    loader, cn = get_val_loader_paths()
    print(f"[tta] classes: {cn}, N val: {len(loader.dataset)}\n")

    print("Running single-view baseline...")
    logits_base, y_true = predict_logits(model, loader, hflip=False)
    f1_base, pred_base = f1_from_logits(logits_base, y_true)
    print(f"  [1] single-view       F1 = {f1_base:.4f}")

    print("Running hflip TTA (2 views, logit avg)...")
    logits_hflip, _ = predict_logits(model, loader, hflip=True)
    f1_hflip, pred_hflip = f1_from_logits(logits_hflip, y_true)
    print(f"  [2] +hflip (logit avg) F1 = {f1_hflip:.4f}   Δ = {f1_hflip - f1_base:+.4f}")

    print("Running 2-view majority vote...")
    pred1 = logits_base.argmax(axis=1)
    logits_flip_only, _ = predict_logits(model, loader, hflip=False)
    pred_flip_only = logits_flip_only.argmax(axis=1)
    pred_flip_only = (torch.flip(torch.tensor(logits_base), dims=[1]).numpy()).argmax(axis=1)
    counts = np.zeros((len(y_true), 4), dtype=np.int32)
    for p in [pred1, pred_flip_only]:
        for j in range(len(y_true)):
            counts[j, p[j]] += 1
    pred_vote = counts.argmax(axis=1)
    f1_vote = f1_score(y_true, pred_vote, average="macro")
    print(f"  [3] 2-view vote       F1 = {f1_vote:.4f}   Δ = {f1_vote - f1_base:+.4f}")

    print("\n[comparison]")
    print(f"  baseline (single-view)    : {f1_base:.4f}")
    print(f"  + hflip (logit avg)      : {f1_hflip:.4f}  ({f1_hflip - f1_base:+.4f})")
    print(f"  + hflip (majority vote)  : {f1_vote:.4f}  ({f1_vote - f1_base:+.4f})")

    changed = (pred_base != pred_hflip).sum()
    wrong_to_correct = ((pred_base != y_true) & (pred_hflip == y_true)).sum()
    correct_to_wrong = ((pred_base == y_true) & (pred_hflip != y_true)).sum()
    wrong_to_wrong = ((pred_base != y_true) & (pred_hflip != y_true) & (pred_base != pred_hflip)).sum()
    print(f"\n[flip impact on single-view vs hflip]")
    print(f"  samples changed by flip: {changed} / {len(y_true)}")
    print(f"    wrong -> correct: {wrong_to_correct}")
    print(f"    correct -> wrong: {correct_to_wrong}")
    print(f"    wrong -> other wrong: {wrong_to_wrong}")
    print(f"  NET improvement: {wrong_to_correct - correct_to_wrong:+d}")


if __name__ == "__main__":
    main()