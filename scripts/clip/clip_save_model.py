"""
CLIP Linear Probe v2 + save model in main.py-compatible format
- Reuses cached CLIP features from clip_linear_probe.py
- Trains linear head with proper hyperparams (LR=1e-2, 100 epochs)
- Saves checkpoint with keys matching main.py's WeatherClassifier(clip_vit_b16)
  → clip_model.<original_open_clip_key>
  → classifier.weight / classifier.bias
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from pathlib import Path
import torch
import open_clip
from sklearn.metrics import f1_score
import config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["cloudy", "rainy", "snowy", "sunny"]
MODEL_NAME = "ViT-B-16"
PRETRAINED = "openai"
CACHE_PATH = config.MODEL_DIR / "clip_features_train.pt"
OUTPUT_PATH = config.MODEL_DIR / "clip_linear_probe.pth"

LR = 1e-2
WEIGHT_DECAY = 1e-2
EPOCHS = 100
BATCH_SIZE = 256
LABEL_SMOOTHING = 0.1


def main():
    print(f"[CLIP-LP-v2] Loading cached features from {CACHE_PATH}")
    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
    train_feats, train_labels = cache["train_feats"], cache["train_labels"]
    val_feats, val_labels = cache["val_feats"], cache["val_labels"]
    print(f"  train: {train_feats.shape}  val: {val_feats.shape}")
    print(f"  feat_dim: {train_feats.shape[1]}")

    # Train linear head (LR=1e-2, 100 epochs - fix for v1 undertraining)
    print(f"\n[CLIP-LP-v2] Training linear head (epochs={EPOCHS}, lr={LR}, wd={WEIGHT_DECAY})...")
    feat_dim = train_feats.shape[1]
    linear = torch.nn.Linear(feat_dim, 4).to(DEVICE)
    optimizer = torch.optim.AdamW(linear.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    train_feats_gpu = train_feats.to(DEVICE)
    train_labels_gpu = train_labels.to(DEVICE)
    val_feats_gpu = val_feats.to(DEVICE)

    best_f1, best_state, best_epoch = 0.0, None, 0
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

        linear.eval()
        with torch.no_grad():
            val_logits = linear(val_feats_gpu)
            val_pred = val_logits.argmax(dim=-1).cpu()
        val_f1 = f1_score(val_labels, val_pred, average="macro")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in linear.state_dict().items()}
        if (epoch + 1) % 20 == 0 or epoch == 0 or epoch == EPOCHS - 1:
            print(f"  epoch {epoch + 1:3d}/{EPOCHS}  loss={total_loss / n_seen:.4f}  val_f1={val_f1:.4f}  best={best_f1:.4f} (epoch {best_epoch})")

    print(f"\n[CLIP-LP-v2] Best Linear Probe F1: {best_f1:.4f}  (epoch {best_epoch})")
    print(f"[CLIP-LP-v2] Reference (Zero-shot): 0.7642  Δ={best_f1 - 0.7642:+.4f}")

    # Save complete CLIP checkpoint (CLIP backbone + trained classifier head)
    print(f"\n[CLIP-LP-v2] Loading {MODEL_NAME} ({PRETRAINED}) for saving...")
    clip_model, _, _ = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)

    # State dict 重组:open_clip keys 加 "clip_model." 前缀, classifier 加 "classifier." 前缀
    state_dict = {}
    for k, v in clip_model.state_dict().items():
        state_dict[f"clip_model.{k}"] = v.cpu()
    state_dict.update({f"classifier.{k}": v for k, v in best_state.items()})

    ckpt = {
        "model_state_dict": state_dict,
        "model_name": "clip_vit_b16",
        "num_classes": 4,
        "class_names": CLASS_NAMES,
        "class_to_idx": {c: i for i, c in enumerate(CLASS_NAMES)},
        "best_val_f1": float(best_f1),
        "best_val_acc": float(best_f1),
        "img_mean": [0.48145466, 0.4578275, 0.40821073],
        "img_std": [0.26862954, 0.26130258, 0.27577711],
        "image_size": 224,
        "transform": "clip_vit_b16",
        "train_method": "linear_probe",
        "linear_probe_epoch": best_epoch,
    }
    torch.save(ckpt, OUTPUT_PATH)
    size_mb = OUTPUT_PATH.stat().st_size / 1024 / 1024
    print(f"\n[CLIP-LP-v2] Saved → {OUTPUT_PATH}  ({size_mb:.1f} MB)")
    print(f"[CLIP-LP-v2] keys prefix: clip_model.*  +  classifier.*")


if __name__ == "__main__":
    main()