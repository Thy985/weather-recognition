"""
Train ResNet18 from scratch with F1's recipe (single-phase full fine-tune, Noise OFF).
- ImageNet pretrained ResNet18
- Phase 2 only (18 epochs, lr=3e-4, label smoothing=0.1, EMA)
- Save to models/best_resnet18_weather.pth
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import f1_score
from torchvision import models as tvm

import config
from dataset import get_dataloaders

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_EPOCHS = 18
LR = 3e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
EMA_DECAY = 0.999
SAVE_PATH = config.MODEL_DIR / "best_resnet18_weather.pth"
CLASS_NAMES = ["cloudy", "rainy", "snowy", "sunny"]


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()

    @torch.no_grad()
    def evaluate_f1(self, model, loader):
        backup = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        model.eval()
        all_pred, all_true = [], []
        for x, y in loader:
            x = x.to(DEVICE)
            all_pred.extend(model(x).argmax(1).cpu().numpy())
            all_true.extend(y.numpy())
        f1 = f1_score(all_true, all_pred, average="macro", zero_division=0)
        model.load_state_dict(backup)
        return f1


def build_resnet18(num_classes=4):
    m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, num_classes))
    return m


def main():
    print(f"[R18] Device: {DEVICE}")
    print(f"[R18] IMAGE_SIZE = {config.IMAGE_SIZE} (should be 224)")
    if config.IMAGE_SIZE != 224:
        print(f"[R18] WARNING: IMAGE_SIZE != 224, overriding to 224 for F1 recipe parity")
        config.IMAGE_SIZE = 224

    print(f"\n[R18] Loading data...")
    train_loader, val_loader, c2i, cns, class_weights = get_dataloaders()

    print(f"\n[R18] Building ResNet18 (ImageNet pretrained)...")
    model = build_resnet18(num_classes=config.NUM_CLASSES).to(DEVICE)
    print(f"[R18] Total params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = StepLR(optimizer, step_size=7, gamma=0.1)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    ema = EMA(model, decay=EMA_DECAY)

    best_f1, best_state = 0.0, None
    best_epoch = 0
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        model.train()
        total_loss, n_seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ema.update(model)
            total_loss += loss.item() * len(y)
            n_seen += len(y)

        scheduler.step()

        # Regular eval
        model.eval()
        all_pred, all_true = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(DEVICE)
                all_pred.extend(model(x).argmax(1).cpu().numpy())
                all_true.extend(y.numpy())
        val_f1 = f1_score(all_true, all_pred, average="macro", zero_division=0)

        # EMA eval
        val_f1_ema = ema.evaluate_f1(model, val_loader)

        current_best = max(val_f1, val_f1_ema)
        marker = ""
        if current_best > best_f1:
            best_f1 = current_best
            best_epoch = epoch
            # Save EMA weights if EMA was better, else regular
            if val_f1_ema > val_f1:
                backup = {k: v.clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema.shadow)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(backup)
                marker = f" * best (EMA={val_f1_ema:.4f})"
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                marker = f" * best (regular={val_f1:.4f})"

        history.append({
            "epoch": epoch,
            "loss": total_loss / n_seen,
            "val_f1": float(val_f1),
            "val_f1_ema": float(val_f1_ema),
            "lr": optimizer.param_groups[0]["lr"],
            "time_s": time.time() - t0,
        })
        if epoch == 1 or epoch % 3 == 0 or epoch == NUM_EPOCHS or marker:
            print(f"  epoch {epoch:2d}/{NUM_EPOCHS}  loss={total_loss/n_seen:.4f}  val_f1={val_f1:.4f}  val_f1_ema={val_f1_ema:.4f}  best={best_f1:.4f} (ep{best_epoch})  ({time.time()-t0:.0f}s){marker}")

    print(f"\n[R18] Best F1: {best_f1:.4f} at epoch {best_epoch}")

    # Save
    ckpt = {
        "model_state_dict": best_state,
        "model_name": "resnet18",
        "num_classes": 4,
        "class_names": CLASS_NAMES,
        "class_to_idx": {c: i for i, c in enumerate(CLASS_NAMES)},
        "best_val_f1": float(best_f1),
        "best_val_acc": float(best_f1),
        "img_mean": [0.485, 0.456, 0.406],
        "img_std": [0.229, 0.224, 0.225],
        "image_size": 224,
        "train_method": "single_phase_full_ft",
        "recipe": "F1_replica_18ep_lr3e-4",
    }
    torch.save(ckpt, SAVE_PATH)
    print(f"[R18] Saved -> {SAVE_PATH} ({SAVE_PATH.stat().st_size/1024/1024:.1f} MB)")

    # Save history
    hist_path = config.MODEL_DIR / "training_history_resnet18.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[R18] History -> {hist_path}")


if __name__ == "__main__":
    main()