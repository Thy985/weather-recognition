"""
CLIP Zero-shot test on val set
- ViT-B/16 via open_clip (openai pretrained)
- Simple text prompts (no ensemble)
- Single deterministic run
- ~5 min on RTX 4060
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import torch
import open_clip
from torchvision import datasets
from PIL import Image
from sklearn.metrics import f1_score, classification_report
import config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["cloudy", "rainy", "snowy", "sunny"]  # 与 config.WEATHER_CLASSES 一致
MODEL_NAME = "ViT-B-16"
PRETRAINED = "openai"

# 简单 prompt (Phase 1: 不用 ensemble, Phase 3 再做 Prompt Engineering)
PROMPTS = [
    "a photo of cloudy weather",
    "a photo of rainy weather",
    "a photo of snowy weather",
    "a photo of sunny weather",
]


def main():
    print(f"[CLIP] Loading {MODEL_NAME} ({PRETRAINED})...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED
    )
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model.to(DEVICE).eval()
    print(f"  device: {DEVICE}")
    print(f"  preprocess: {preprocess}")

    # Tokenize text + compute text features once
    text_tokens = tokenizer(PROMPTS).to(DEVICE)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    # Load val split (与 train.py 共享 SEED=42, VAL_RATIO=0.10)
    print(f"\n[CLIP] Loading val set from {config.TRAIN_DIR}...")
    val_set = datasets.ImageFolder(root=str(config.TRAIN_DIR))
    n_total = len(val_set)
    n_val = int(n_total * config.VAL_RATIO)
    g = torch.Generator().manual_seed(config.SEED)
    _, val_split = torch.utils.data.random_split(
        val_set, [n_total - n_val, n_val], generator=g
    )
    print(f"  val size: {len(val_split)}")

    # Inference
    y_true, y_pred = [], []
    print(f"\n[CLIP] Running zero-shot inference...")
    with torch.no_grad():
        for i, idx in enumerate(val_split.indices):
            path, label = val_set.samples[idx]
            img = Image.open(path).convert("RGB")
            x = preprocess(img).unsqueeze(0).to(DEVICE)
            image_features = model.encode_image(x)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            # cosine similarity (with temperature)
            logits = (image_features @ text_features.T) * 100.0
            pred = logits.argmax(dim=-1).item()
            y_true.append(label)
            y_pred.append(pred)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(val_split)}")

    # Metrics
    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_per_class = f1_score(y_true, y_pred, average=None)
    acc = (torch.tensor(y_true) == torch.tensor(y_pred)).float().mean().item()

    print(f"\n{'='*60}")
    print(f"CLIP Zero-shot Results  (ViT-B/16 openai, simple prompts)")
    print(f"{'='*60}")
    print(f"  Macro F1: {f1_macro:.4f}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Per-class F1:")
    for name, f1 in zip(CLASS_NAMES, f1_per_class):
        marker = " [+]" if f1 > 0.85 else (" [!]" if f1 < 0.50 else "")
        print(f"    {name:<10}: {f1:.4f}{marker}")
    print(f"\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

    # Decision rule (per user's ladder)
    print(f"{'='*60}")
    print(f"DECISION:")
    print(f"{'='*60}")
    if f1_macro > 0.80:
        print(f"  ✅ STRONG (>{0.80}): Enter CLIP route")
        print(f"     Next step: Linear Probe")
    elif f1_macro > 0.60:
        print(f"  ⚠️ MODERATE (0.60-0.80): Limited utility")
        print(f"     Consider Linear Probe, but expectations low")
    else:
        print(f"  ❌ WEAK (<{0.60}): Skip CLIP route")
        print(f"     Try ConvNeXt-Tiny / EfficientNetV2-S")
    return f1_macro


if __name__ == "__main__":
    main()