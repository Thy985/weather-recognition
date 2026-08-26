"""
CLIP Linear Probe
- ViT-B/16 backbone FROZEN (openai pretrained)
- Single linear layer (4 classes) trained on top
- Pre-extract features once (cache), then train fast
- 决策阈值 (per user ladder):
    F1 > 0.92 → 强信号,考虑 Full FT
    F1 > 0.85 → 中等,可选 Full FT
    F1 < 0.85 → 弱,跳过 CLIP 路线 → ConvNeXt-Tiny
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from pathlib import Path
import torch
import open_clip
from torchvision import datasets
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import (
    f1_score, classification_report, precision_recall_fscore_support
)
import config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["cloudy", "rainy", "snowy", "sunny"]
MODEL_NAME = "ViT-B-16"
PRETRAINED = "openai"
CACHE_PATH = config.MODEL_DIR / "clip_features_train.pt"

# Linear Probe 超参 (v2: 修复欠拟合 bug)
#   v1: LR=1e-3, EPOCHS=30 → loss=0.85 未收敛, F1=0.71 (假阴性)
#   v2: LR=1e-2, EPOCHS=100 → 期待 loss<0.30, F1>0.85
LR = 1e-2
WEIGHT_DECAY = 1e-2
EPOCHS = 100
BATCH_SIZE = 256
LABEL_SMOOTHING = 0.1


def extract_features(model, preprocess, dataset_indices, full_set):
    feats, labels = [], []
    sub = Subset(full_set, dataset_indices)
    loader = DataLoader(sub, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            f = model.encode_image(x)
            f = f / f.norm(dim=-1, keepdim=True)  # L2 normalize
            feats.append(f.cpu())
            labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def main():
    print(f"[CLIP-LP] Loading {MODEL_NAME} ({PRETRAINED})...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED
    )
    model.to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"  device: {DEVICE}  backbone frozen")

    # Load full dataset (val split logic from dataset.py)
    print(f"\n[CLIP-LP] Loading dataset from {config.TRAIN_DIR}...")
    full_set = datasets.ImageFolder(root=str(config.TRAIN_DIR), transform=preprocess)
    n_total = len(full_set)
    n_val = int(n_total * config.VAL_RATIO)
    n_train = n_total - n_val
    g = torch.Generator().manual_seed(config.SEED)
    perm = torch.randperm(n_total, generator=g)
    train_idx = perm[:n_train].tolist()
    val_idx = perm[n_train:].tolist()
    print(f"  train={n_train}  val={n_val}  classes={full_set.classes}")

    # Extract (or load cache)
    if CACHE_PATH.exists():
        print(f"\n[CLIP-LP] Loading cached features from {CACHE_PATH}")
        cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
        train_feats, train_labels = cache["train_feats"], cache["train_labels"]
        val_feats, val_labels = cache["val_feats"], cache["val_labels"]
    else:
        print(f"\n[CLIP-LP] Extracting CLIP features (train={n_train}, val={n_val})...")
        train_feats, train_labels = extract_features(model, preprocess, train_idx, full_set)
        print(f"  train features: {train_feats.shape}")
        val_feats, val_labels = extract_features(model, preprocess, val_idx, full_set)
        print(f"  val features:   {val_feats.shape}")
        torch.save({
            "train_feats": train_feats, "train_labels": train_labels,
            "val_feats": val_feats, "val_labels": val_labels,
        }, CACHE_PATH)
        print(f"  cached → {CACHE_PATH}")
    print(f"  feat_dim: {train_feats.shape[1]}")

    # Train linear classifier on cached features
    print(f"\n[CLIP-LP] Training linear head (epochs={EPOCHS}, lr={LR}, wd={WEIGHT_DECAY})...")
    feat_dim = train_feats.shape[1]
    linear = torch.nn.Linear(feat_dim, 4).to(DEVICE)
    optimizer = torch.optim.AdamW(linear.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    train_feats_gpu = train_feats.to(DEVICE)
    train_labels_gpu = train_labels.to(DEVICE)
    val_feats_gpu = val_feats.to(DEVICE)

    best_f1, best_epoch = 0.0, 0
    for epoch in range(EPOCHS):
        linear.train()
        perm_e = torch.randperm(len(train_feats_gpu))
        total_loss, n_seen = 0.0, 0
        for i in range(0, len(train_feats_gpu), BATCH_SIZE):
            idx = perm_e[i:i + BATCH_SIZE]
            x = train_feats_gpu[idx]
            y = train_labels_gpu[idx]
            logits = linear(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
            n_seen += len(idx)

        # Eval
        linear.eval()
        with torch.no_grad():
            val_logits = linear(val_feats_gpu)
            val_pred = val_logits.argmax(dim=-1).cpu()
        val_f1 = f1_score(val_labels, val_pred, average="macro")
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch + 1
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == EPOCHS - 1:
            print(f"  epoch {epoch + 1:3d}/{EPOCHS}  loss={total_loss / n_seen:.4f}  val_f1={val_f1:.4f}  best={best_f1:.4f} (epoch {best_epoch})")

    # Final report
    print(f"\n{'='*60}")
    print(f"CLIP Linear Probe Results")
    print(f"{'='*60}")
    print(f"  Best val F1: {best_f1:.4f}  (epoch {best_epoch})")
    print(f"  Zero-shot F1: 0.7642")
    print(f"  Delta:        {best_f1 - 0.7642:+.4f}")

    prec, rec, f1c, _ = precision_recall_fscore_support(
        val_labels, val_pred, average=None, labels=range(4), zero_division=0)
    print(f"\n  Per-class (last epoch):")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    {name:<10} P={prec[i]:.4f}  R={rec[i]:.4f}  F1={f1c[i]:.4f}")

    print(f"\n  Classification Report:")
    print(classification_report(val_labels, val_pred, target_names=CLASS_NAMES, digits=4))

    # Decision
    print(f"{'='*60}")
    print(f"DECISION:")
    print(f"{'='*60}")
    if best_f1 > 0.92:
        print(f"  STRONG (>{0.92}): Strong signal for Full FT")
        print(f"     Next: CLIP Full Fine-tune")
    elif best_f1 > 0.85:
        print(f"  MODERATE (0.85-0.92): Promising, consider Full FT")
        print(f"     Decision: Compare with Full FT cost/benefit")
    else:
        print(f"  WEAK (<{0.85}): CLIP features not useful enough")
        print(f"     Try ConvNeXt-Tiny / EfficientNetV2-S")

    return best_f1


if __name__ == "__main__":
    main()