"""
Oracle Ensemble Analysis - 计算预测一致率、共同错误率、互补正确率、Oracle F1

策略:
  1. 加载 4 个有代表性的模型: F1 (EffNet best), N4 (was best), E03 (Noise ON), CLIP LP
  2. 在 val set (SEED=42, 499 samples) 上预测
  3. 计算:
     - 每模型 F1
     - Pairwise agreement matrix
     - Oracle F1 (任一模型正确 → 算正确)
     - "全部错" 样本数 = Ensemble 提升的天花板
     - Logit Average + Weighted Ensemble 实际效果
  4. 输出: results/oracle_ensemble_analysis.json + .png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import json
from pathlib import Path
from collections import Counter
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from PIL import Image
from sklearn.metrics import f1_score

import config
from model import create_model

DEVICE = torch.device("cpu")  # 强制 CPU,避免与 F2 训练抢 GPU (F2 在 background 跑)
CLASS_NAMES = ["cloudy", "rainy", "snowy", "sunny"]

# 强制 val size 224 (config 当前是 256 因为 F2 训练中)
VAL_SIZE = 224

MODELS = {
    "F1_EffNet": {
        "type": "effnet",
        "path": "models/best_efficientnet_b0_weather_F1.pth",
        "transform": "imagenet",
    },
    "N4_EffNet": {
        "type": "effnet",
        "path": "models/best_efficientnet_b0_weather_N4_gaussian.pth",
        "transform": "imagenet",
    },
    "E03_EffNet": {
        "type": "effnet",
        "path": "models/best_efficientnet_b0_weather_E03.pth",
        "transform": "imagenet",
    },
    "ResNet50": {
        "type": "resnet50",
        "path": "models/best_resnet50_weather.pth",
        "transform": "imagenet",
    },
    "CLIP_LP": {
        "type": "clip",
        "path": "models/clip_linear_probe.pth",
        "transform": "clip",
    },
}


def build_transform(kind):
    if kind == "imagenet":
        return transforms.Compose([
            transforms.Resize(VAL_SIZE + 32),
            transforms.CenterCrop(VAL_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    elif kind == "clip":
        return transforms.Compose([
            transforms.Resize(VAL_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(VAL_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                 std=[0.26862954, 0.26130258, 0.27577711]),
        ])


def load_effnet(path):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model = create_model(phase=2)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()
    return model


def load_resnet50(path):
    """Load ResNet50 from WeatherClassifier checkpoint (keys prefixed with 'model.')"""
    from torchvision import models as tvm
    from torch import nn
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    m = tvm.resnet50(weights=None)
    m.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(m.fc.in_features, 4),
    )
    # ckpt 来自 WeatherClassifier(model_name='resnet50'): self.model = resnet50(...)
    # 因此权重前缀是 "model.conv1.weight" 等,需要剥掉
    sd = ckpt["model_state_dict"]
    sd_stripped = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    m.load_state_dict(sd_stripped)
    m.to(DEVICE).eval()
    return m


def load_clip(path):
    import open_clip
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    sd = ckpt["model_state_dict"]
    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained=None)
    clip_sd = {k[len("clip_model."):]: v for k, v in sd.items() if k.startswith("clip_model.")}
    clip_model.load_state_dict(clip_sd, strict=False)
    clip_model.to(DEVICE).eval()
    classifier = torch.nn.Linear(512, 4)
    cls_sd = {k[len("classifier."):]: v for k, v in sd.items() if k.startswith("classifier.")}
    classifier.load_state_dict(cls_sd)
    classifier.to(DEVICE).eval()
    return clip_model, classifier


def predict_effnet(model, val_set, val_split, tf):
    y_pred, logits_all = [], []
    with torch.no_grad():
        for idx in val_split.indices:
            path, _ = val_set.samples[idx]
            img = Image.open(path).convert("RGB")
            x = tf(img).unsqueeze(0).to(DEVICE)
            logits = model(x)
            y_pred.append(int(logits.argmax(1).item()))
            logits_all.append(logits.cpu().numpy()[0])
    return np.array(y_pred), np.array(logits_all)


def predict_clip(clip_model, classifier, val_set, val_split, tf):
    """CLIP-LP inference.
    IMPORTANT: 必须 L2 归一化 features 才能匹配 Linear Probe 训练时的输入分布
       (clip_linear_probe.py 提取特征时做了 f / f.norm(dim=-1, keepdim=True))
       否则会从 0.9296 掉到 0.9097 (上一轮 Oracle 测得)。
    """
    y_pred, logits_all = [], []
    with torch.no_grad():
        for idx in val_split.indices:
            path, _ = val_set.samples[idx]
            img = Image.open(path).convert("RGB")
            x = tf(img).unsqueeze(0).to(DEVICE)
            features = clip_model.encode_image(x)
            features = features / features.norm(dim=-1, keepdim=True)  # L2 norm!
            logits = classifier(features)
            y_pred.append(int(logits.argmax(1).item()))
            logits_all.append(logits.cpu().numpy()[0])
    return np.array(y_pred), np.array(logits_all)


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def main():
    print("[Oracle] Loading val set (SEED=42, VAL_RATIO=0.10)...")
    val_set = datasets.ImageFolder(root=str(config.TRAIN_DIR))
    n_total = len(val_set)
    n_val = int(n_total * config.VAL_RATIO)
    g = torch.Generator().manual_seed(config.SEED)
    _, val_split = torch.utils.data.random_split(val_set, [n_total - n_val, n_val], generator=g)
    print(f"  val size: {n_val}")
    y_true = np.array([val_set.samples[idx][1] for idx in val_split.indices])

    predictions, logits_dict = {}, {}
    print("\n[Oracle] Predicting each model...")
    for name, info in MODELS.items():
        print(f"  {name:<14} ...", end=" ", flush=True)
        try:
            tf = build_transform(info["transform"])
            if info["type"] == "effnet":
                model = load_effnet(info["path"])
                y_pred, logits = predict_effnet(model, val_set, val_split, tf)
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            elif info["type"] == "resnet50":
                model = load_resnet50(info["path"])
                y_pred, logits = predict_effnet(model, val_set, val_split, tf)
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                clip_model, classifier = load_clip(info["path"])
                y_pred, logits = predict_clip(clip_model, classifier, val_set, val_split, tf)
                del clip_model, classifier
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            predictions[name] = y_pred
            logits_dict[name] = logits
            f1 = f1_score(y_true, y_pred, average="macro")
            n_correct = (y_pred == y_true).sum()
            print(f"F1={f1:.4f}  correct={n_correct}/{n_val}")
        except Exception as e:
            print(f"FAILED: {type(e).__name__}: {str(e)[:80]}")

    model_names = list(predictions.keys())
    n_models = len(model_names)

    # === Per-model F1 ===
    print(f"\n[Oracle] Per-model F1:")
    for n in model_names:
        f1 = f1_score(y_true, predictions[n], average="macro")
        n_correct = (predictions[n] == y_true).sum()
        print(f"  {n:<14}  F1={f1:.4f}  correct={n_correct}/{n_val}")

    # === Pairwise agreement ===
    agreement = np.zeros((n_models, n_models))
    for i, n1 in enumerate(model_names):
        for j, n2 in enumerate(model_names):
            agreement[i, j] = (predictions[n1] == predictions[n2]).mean()
    print(f"\n[Oracle] Pairwise agreement (diagonal=1.0):")
    header = "  " + " " * 14 + "  " + " ".join(f"{n[:6]:>7}" for n in model_names)
    print(header)
    for i, n in enumerate(model_names):
        row = " ".join(f"{agreement[i, j]:>7.3f}" for j in range(n_models))
        print(f"  {n:<14}  {row}")

    # === Oracle F1 ===
    any_correct = np.zeros(n_val, dtype=bool)
    for n in model_names:
        any_correct |= (predictions[n] == y_true)
    n_any_correct = int(any_correct.sum())
    n_all_wrong = n_val - n_any_correct

    oracle_pred = y_true.copy()
    for i in range(n_val):
        if not any_correct[i]:
            votes = [predictions[n][i] for n in model_names]
            oracle_pred[i] = Counter(votes).most_common(1)[0][0]

    oracle_f1 = f1_score(y_true, oracle_pred, average="macro")
    oracle_correct = int((oracle_pred == y_true).sum())

    print(f"\n[Oracle] Oracle F1 (upper bound):")
    print(f"  Oracle F1 = {oracle_f1:.4f}")
    print(f"  Oracle correct: {oracle_correct}/{n_val}  ({oracle_correct/n_val*100:.1f}%)")
    print(f"  Any correct:   {n_any_correct}/{n_val}  ({n_any_correct/n_val*100:.1f}%)")
    print(f"  All wrong:     {n_all_wrong}/{n_val}  ({n_all_wrong/n_val*100:.1f}%) <-- Ensemble 救不回来")

    # === Per-class ===
    print(f"\n[Oracle] Per-class breakdown:")
    for i, cname in enumerate(CLASS_NAMES):
        mask = y_true == i
        n_in_class = int(mask.sum())
        any_in_class = int((any_correct & mask).sum())
        all_wrong_in_class = int(((~any_correct) & mask).sum())
        print(f"  {cname:<10}  total={n_in_class}  any_correct={any_in_class}  all_wrong={all_wrong_in_class}")

    # === Cross-model error pattern (first 30 all-wrong samples) ===
    print(f"\n[Oracle] First 30 all-wrong samples:")
    shown = 0
    for i in range(n_val):
        if not any_correct[i]:
            preds = [int(predictions[n][i]) for n in model_names]
            true_label = CLASS_NAMES[int(y_true[i])]
            pred_str = " ".join(f"{model_names[j][:4]}={CLASS_NAMES[preds[j]]}" for j in range(n_models))
            print(f"  [{i:4d}] true={true_label:<8}  {pred_str}")
            shown += 1
            if shown >= 30:
                break
    if shown == 0:
        print("  (no all-wrong samples — all models agree on every sample's correctness)")

    # === Logit Average + Weighted Ensemble ===
    ensemble_results = {}
    if "F1_EffNet" in logits_dict and "CLIP_LP" in logits_dict:
        print(f"\n[Oracle] Logit Average + Weighted Ensemble (F1 + CLIP):")
        p_eff = softmax(logits_dict["F1_EffNet"])
        p_clip = softmax(logits_dict["CLIP_LP"])
        for w_eff, w_clip, label in [(0.5, 0.5, "50_50"), (0.7, 0.3, "70_30"), (0.3, 0.7, "30_70"), (0.8, 0.2, "80_20"), (0.2, 0.8, "20_80")]:
            p = w_eff * p_eff + w_clip * p_clip
            y_pred = p.argmax(axis=-1)
            f1 = f1_score(y_true, y_pred, average="macro")
            n_correct_e = (y_pred == y_true).sum()
            ensemble_results[label] = float(f1)
            print(f"  {label.replace('_', ':')} (Eff {w_eff} / CLIP {w_clip})  F1={f1:.4f}  correct={n_correct_e}/{n_val}")

    # === Save ===
    results = {
        "models": model_names,
        "n_val": int(n_val),
        "per_model_f1": {n: float(f1_score(y_true, predictions[n], average="macro")) for n in model_names},
        "per_model_acc": {n: float((predictions[n] == y_true).mean()) for n in model_names},
        "agreement_matrix": agreement.tolist(),
        "oracle_f1": float(oracle_f1),
        "oracle_correct": oracle_correct,
        "any_correct": n_any_correct,
        "all_wrong": n_all_wrong,
        "per_class": {
            cname: {
                "total": int((y_true == i).sum()),
                "any_correct": int((any_correct & (y_true == i)).sum()),
                "all_wrong": int(((~any_correct) & (y_true == i)).sum()),
            }
            for i, cname in enumerate(CLASS_NAMES)
        },
        "ensemble_results": ensemble_results,
    }
    out_path = Path("results/oracle_ensemble_analysis.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Oracle] Saved → {out_path}")

    # === Plot ===
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    im = axes[0].imshow(agreement, cmap="Blues", vmin=0.7, vmax=1.0)
    axes[0].set_xticks(range(n_models))
    axes[0].set_yticks(range(n_models))
    axes[0].set_xticklabels(model_names, rotation=45, ha="right")
    axes[0].set_yticklabels(model_names)
    for i in range(n_models):
        for j in range(n_models):
            color = "white" if agreement[i, j] > 0.9 else "black"
            axes[0].text(j, i, f"{agreement[i, j]:.3f}", ha="center", va="center", color=color, fontsize=10)
    axes[0].set_title("Pairwise prediction agreement")
    plt.colorbar(im, ax=axes[0])

    f1s = [results["per_model_f1"][n] for n in model_names]
    colors = ["steelblue", "darkorange", "seagreen", "purple"][:n_models]
    axes[1].bar(model_names, f1s, color=colors, alpha=0.8)
    axes[1].axhline(oracle_f1, color="red", linestyle="--", linewidth=2, label=f"Oracle F1={oracle_f1:.4f}")
    if ensemble_results:
        best_ens_name = max(ensemble_results, key=ensemble_results.get)
        axes[1].axhline(ensemble_results[best_ens_name], color="green", linestyle=":", linewidth=2,
                        label=f"Best Ens ({best_ens_name})={ensemble_results[best_ens_name]:.4f}")
    for i, f1 in enumerate(f1s):
        axes[1].text(i, f1 + 0.003, f"{f1:.4f}", ha="center", fontsize=9)
    axes[1].set_ylabel("Macro F1")
    axes[1].set_title("Per-model F1 vs Oracle ceiling vs Ensemble")
    axes[1].legend(loc="lower right")
    axes[1].set_ylim(0.7, 1.0)
    axes[1].grid(True, alpha=0.3, axis="y")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    out_png = Path("results/oracle_ensemble_analysis.png")
    plt.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Oracle] Plot → {out_png}")


if __name__ == "__main__":
    main()