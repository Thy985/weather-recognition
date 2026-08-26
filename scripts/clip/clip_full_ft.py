"""
CLIP Full Fine-tune
- ViT-B/16 backbone FULL trainable (openai pretrained)
- 4-class classifier head on top of encoded_image features
- Gentle augmentation (CLIP was trained with minimal aug)
- CLIP normalization (different from ImageNet)
- Decision vs Linear Probe (0.9199):
    F1 > Linear Probe + 0.01  →  STRONG (Full FT worth)
    F1 > Linear Probe          →  MARGINAL (publish both)
    F1 < Linear Probe          →  Full FT hurts (use Linear Probe)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from pathlib import Path  # noqa: F811
import time
import torch
import torch.nn as nn
import open_clip
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import f1_score, classification_report, precision_recall_fscore_support
import config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["cloudy", "rainy", "snowy", "sunny"]
MODEL_NAME = "ViT-B-16"
PRETRAINED = "openai"

# CLIP normalization (与 ImageNet 不同!)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# Full FT 超参 (基于 Linear Probe 实验和 ViT-B/16 fine-tuning 标准实践)
LR = 5e-5             # 标准 ViT-B/16 fine-tune LR (Linear Probe 是 1e-2 因为只训 head)
WEIGHT_DECAY = 0.01
EPOCHS = 18           # 与 F1 baseline 对齐
BATCH_SIZE = 32       # ViT-B/16 + 224 比 EffNet-B0 显存占用更大
LABEL_SMOOTHING = 0.1


class CLIPForClassification(nn.Module):
    """CLIP ViT-B/16 + 4-class head, 全参数可训练"""
    def __init__(self, clip_model, num_classes=4):
        super().__init__()
        self.clip_model = clip_model
        # ViT-B/16 projected feature dim = 512
        feat_dim = 512
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        # encode_image returns [B, 512] (after projection)
        features = self.clip_model.encode_image(x)
        return self.classifier(features)


def get_train_transforms():
    """CLIP fine-tuning 用温和的 augmentation (避免破坏预训练特征)"""
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        # 不加 ColorJitter / Rotation / Noise — pretrained model 需要稳定输入
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


def get_val_transforms():
    """Val: Resize(256) → CenterCrop(224) → CLIP normalize"""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


def main():
    print(f"[CLIP-FT] Loading {MODEL_NAME} ({PRETRAINED})...")
    clip_model, _, _ = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED
    )
    model = CLIPForClassification(clip_model, num_classes=config.NUM_CLASSES)
    model.to(DEVICE)
    # 全参数 trainable (Full FT)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  device: {DEVICE}  trainable params: {n_params:,}")

    # Train/val dataset (separate transforms, 共享 perm)
    train_tf = get_train_transforms()
    val_tf = get_val_transforms()
    train_set = datasets.ImageFolder(root=str(config.TRAIN_DIR), transform=train_tf)
    val_set = datasets.ImageFolder(root=str(config.TRAIN_DIR), transform=val_tf)
    n_total = len(train_set)
    n_val = int(n_total * config.VAL_RATIO)
    n_train = n_total - n_val
    g = torch.Generator().manual_seed(config.SEED)
    perm = torch.randperm(n_total, generator=g)
    train_split = Subset(train_set, perm[:n_train].tolist())
    val_split = Subset(val_set, perm[n_train:].tolist())

    train_loader = DataLoader(
        train_split, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=config.NUM_WORKERS, pin_memory=False,
    )
    val_loader = DataLoader(
        val_split, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=False,
    )
    print(f"  train={n_train}  val={n_val}  classes={train_set.classes}")

    # Optimizer + criterion + scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
    )
    # Cosine schedule over 18 epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    best_f1, best_epoch, best_state = 0.0, 0, None
    t_total = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        total_loss, n_seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
            n_seen += len(x)
        scheduler.step()

        # Eval
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(DEVICE)
                logits = model(x)
                y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
                y_true.extend(y.tolist())
        val_f1 = f1_score(y_true, y_pred, average="macro")

        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"  epoch {epoch:2d}/{EPOCHS}  loss={total_loss/n_seen:.4f}  "
              f"val_f1={val_f1:.4f}  best={best_f1:.4f} (epoch {best_epoch})  "
              f"lr={scheduler.get_last_lr()[0]:.2e}  ({time.time()-t0:.1f}s)")

    elapsed = time.time() - t_total
    print(f"\n  Total training time: {elapsed/60:.1f} min")

    # Final eval with best_state
    model.load_state_dict(best_state)
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(DEVICE)
            logits = model(x)
            y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
            y_true.extend(y.tolist())

    final_f1 = f1_score(y_true, y_pred, average="macro")
    prec, rec, f1c, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=range(4), zero_division=0)

    print(f"\n{'='*60}")
    print(f"CLIP Full FT Results  (best epoch {best_epoch})")
    print(f"{'='*60}")
    print(f"  Best val F1:     {best_f1:.4f}  (epoch {best_epoch})")
    print(f"  Linear Probe F1: 0.9199")
    print(f"  EffNet-B0 F1:    0.9329")
    print(f"  Delta vs LP:     {best_f1 - 0.9199:+.4f}")
    print(f"  Delta vs EffNet: {best_f1 - 0.9329:+.4f}")
    print(f"\n  Per-class:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    {name:<10} P={prec[i]:.4f}  R={rec[i]:.4f}  F1={f1c[i]:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

    # Save model
    save_path = config.MODEL_DIR / f"best_{MODEL_NAME.replace('-', '_').lower()}_weather_CLIP_FT.pth"
    torch.save({
        "model_state_dict": best_state,
        "model_name": "clip_vit_b16",
        "num_classes": config.NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "class_to_idx": train_set.class_to_idx,
        "best_val_f1": best_f1,
        "best_epoch": best_epoch,
        "image_size": 224,
        "img_mean": list(CLIP_MEAN),
        "img_std": list(CLIP_STD),
        "transform": "clip_normalize",
    }, save_path)
    print(f"\n  model saved → {save_path.name}")

    # Decision
    print(f"{'='*60}")
    print(f"DECISION:")
    print(f"{'='*60}")
    delta_lp = best_f1 - 0.9199
    if delta_lp > 0.01:
        print(f"  STRONG (Full FT +{delta_lp:.4f} > LP): Worth keeping")
        print(f"     Submit Full FT to platform")
    elif delta_lp > 0:
        print(f"  MARGINAL (Full FT +{delta_lp:.4f} > LP): Marginal gain")
        print(f"     Either Full FT or Linear Probe both viable")
    else:
        print(f"  NEGATIVE (Full FT {delta_lp:+.4f} <= LP): Full FT hurts!")
        print(f"     Keep Linear Probe as CLIP route winner")

    return best_f1


if __name__ == "__main__":
    main()