"""
推理配置 7-配置消融测试 - 找"平台掉点"的主因
  每个组件独立测:Median, Unsharp, TTA(hflip)
  2^3 = 8 组合,选 7 个关键配置(去掉 1 个冗余)

用法: python test_infer_configs.py [--model PATH]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import argparse
import time
import numpy as np
import cv2
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import f1_score

import config
from dataset import get_val_transforms
from model import create_model


def load_model(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location=config.DEVICE, weights_only=False)
    model = create_model(phase=2)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(config.DEVICE).eval()
    return model


def get_val_set_and_split():
    val_tf = get_val_transforms()
    val_set = datasets.ImageFolder(root=str(config.TRAIN_DIR), transform=val_tf)
    n_total = len(val_set)
    n_val = int(n_total * config.VAL_RATIO)
    g = torch.Generator().manual_seed(config.SEED)
    _, val_split = torch.utils.data.random_split(val_set, [n_total - n_val, n_val], generator=g)
    return val_set, val_split


def imread_chinese_safe(path: str) -> np.ndarray:
    """修复 cv2.imread 在 Windows 中文路径下失败的 bug
    用 np.fromfile + cv2.imdecode 替代 cv2.imread
    """
    img_array = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"cannot read: {path}")
    return bgr


def apply_filters(bgr: np.ndarray, use_median: bool, use_unsharp: bool) -> Image.Image:
    """对 BGR numpy 应用可选的 filter 链,返回 PIL RGB Image"""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    if use_median:
        pil = pil.filter(ImageFilter.MedianFilter(size=3))
    if use_unsharp:
        pil = pil.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    return pil


_INFER_TF = None
def get_infer_tf():
    global _INFER_TF
    if _INFER_TF is None:
        _INFER_TF = transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE + 32),
            transforms.CenterCrop(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMG_MEAN, std=config.IMG_STD),
        ])
    return _INFER_TF


@torch.no_grad()
def predict_batch(model, pil_images, tta: bool):
    tf = get_infer_tf()
    tensors = torch.stack([tf(p) for p in pil_images]).to(config.DEVICE)
    logits = model(tensors)
    if tta:
        logits_flip = model(torch.flip(tensors, dims=[3]))
        logits = (logits + logits_flip) / 2.0
    return torch.softmax(logits, dim=1).cpu().numpy()


def run_config(model, bgr_cache, labels, use_median: bool, use_unsharp: bool, tta: bool):
    """跑一个配置:对预解码的 bgr_cache 应用不同 filter 链"""
    t0 = time.time()
    all_probs = []
    pil_batch = []
    for bgr, label in zip(bgr_cache, labels):
        pil = apply_filters(bgr, use_median, use_unsharp)
        pil_batch.append(pil)
        if len(pil_batch) == config.BATCH_SIZE:
            probs = predict_batch(model, pil_batch, tta=tta)
            all_probs.append(probs)
            pil_batch = []
    if pil_batch:
        probs = predict_batch(model, pil_batch, tta=tta)
        all_probs.append(probs)

    probs = np.concatenate(all_probs, axis=0)
    y_true = np.array(labels)
    pred = probs.argmax(axis=1)
    f1m = f1_score(y_true, pred, average="macro", zero_division=0)
    elapsed = time.time() - t0
    return f1m, (pred == y_true).sum(), len(y_true), elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.MODEL_DIR / f"best_{config.MODEL_NAME}_weather.pth"))
    args = ap.parse_args()

    print(f"[test] model: {args.model}")
    print(f"[test] device: {config.DEVICE}")

    model = load_model(args.model)
    val_set, val_split = get_val_set_and_split()
    print(f"[test] N val: {len(val_split)}")

    # 预解码所有 val 图像(只做一次,避开 cv2 中文路径 bug)
    print("[test] pre-decoding images (one-time)...")
    t0 = time.time()
    bgr_cache = []
    labels = []
    for idx in val_split.indices:
        path, label = val_set.samples[idx]
        bgr_cache.append(imread_chinese_safe(path))
        labels.append(label)
    print(f"[test] decoded {len(bgr_cache)} images in {time.time()-t0:.1f}s\n")

    # 7 配置消融(2^3=8,去掉一个 unsharp-only-TTA 冗余)
    configs = [
        ("0", False, False, False, "clean                       (baseline, matches training)"),
        ("1", True,  False, False, "+ Median 3x3"),
        ("2", False, True,  False, "+ Unsharp"),
        ("3", True,  True,  False, "+ Median + Unsharp  (no TTA)"),
        ("4", False, False, True,  "+ TTA(hflip)"),
        ("5", True,  False, True,  "+ Median + TTA  (no Unsharp)"),
        ("6", True,  True,  True,  "+ Median + Unsharp + TTA  (CURRENT main.py)"),
    ]

    results = []
    print("[7-config ablation]")
    for tag, m, u, t, desc in configs:
        f1, correct, total, elapsed = run_config(model, bgr_cache, labels, m, u, t)
        results.append((tag, desc, m, u, t, f1, correct, total, elapsed))
        print(f"  [{tag}] F1={f1:.4f}  acc={correct/total:.4f}  time={elapsed:.1f}s  {desc}")

    # 排名
    print("\n[ranked by F1]")
    results_sorted = sorted(results, key=lambda r: -r[5])
    for tag, desc, m, u, t, f1, correct, total, elapsed in results_sorted:
        marker = "  ← best" if tag == results_sorted[0][0] else ""
        print(f"  [{tag}] F1={f1:.4f}{marker}  {desc}")

    # 对比基线 0
    base = next(r for r in results if r[0] == "0")
    print(f"\n[vs baseline 0: F1={base[5]:.4f}]")
    for tag, desc, m, u, t, f1, correct, total, elapsed in results:
        if tag == "0":
            continue
        delta = f1 - base[5]
        sign = "+" if delta >= 0 else ""
        comp = []
        if m: comp.append("M")
        if u: comp.append("U")
        if t: comp.append("T")
        comp_str = "+".join(comp) if comp else "TTA-only"
        print(f"  [{tag}] {sign}{delta:+.4f}  ({comp_str})  {desc}")

    # 当前(A 对应配置 6)的影响
    current = next(r for r in results if r[0] == "6")
    print(f"\n[vs current (config 6): F1={current[5]:.4f}]")
    for tag, desc, m, u, t, f1, correct, total, elapsed in results:
        if tag == "6":
            continue
        delta = f1 - current[5]
        sign = "+" if delta >= 0 else ""
        print(f"  [{tag}] {sign}{delta:+.4f}  {desc}")

    # 单变量消融(主效应分解)
    print("\n[main effect ablation: 单变量边际效应]")
    cfgs_by_id = {r[0]: r for r in results}

    def delta_with(flag_name):
        # 测开启 X 时 F1 变化(配对:相同其它条件)
        if flag_name == "median":
            # no_TTA: 0 → 1; with_TTA: 4 → 5
            d0 = cfgs_by_id["1"][5] - cfgs_by_id["0"][5]
            d1 = cfgs_by_id["5"][5] - cfgs_by_id["4"][5]
            return (d0, d1)
        if flag_name == "unsharp":
            # no_TTA: 0 → 2; with_TTA: 5 → 6
            d0 = cfgs_by_id["2"][5] - cfgs_by_id["0"][5]
            d1 = cfgs_by_id["6"][5] - cfgs_by_id["5"][5]
            return (d0, d1)
        if flag_name == "tta":
            # clean: 0 → 4; median_only: 1 → 5; median+unsharp: 3 → 6
            d0 = cfgs_by_id["4"][5] - cfgs_by_id["0"][5]
            d1 = cfgs_by_id["5"][5] - cfgs_by_id["1"][5]
            d2 = cfgs_by_id["6"][5] - cfgs_by_id["3"][5]
            return (d0, d1, d2)

    for name in ["median", "unsharp", "tta"]:
        ds = delta_with(name)
        ds_str = "  ".join(f"{d:+.4f}" for d in ds)
        print(f"  {name:<8}: {ds_str}")

    # 推荐
    best = results_sorted[0]
    print(f"\n[recommendation]  本地 val 最优: 配置 {best[0]}  F1={best[5]:.4f}")
    print(f"  当前 main.py (配置 6): F1={current[5]:.4f}  Δ = {best[5] - current[5]:+.4f}")
    if best[0] != "6":
        print(f"  改 main.py 用此配置 → 平台分数可能 0.8422 → 0.8422 + {best[5] - current[5]:+.4f} = {0.8422 + (best[5] - current[5]):.4f}")
    else:
        print(f"  当前配置已最优,平台掉点来自其他原因(数据分布/平台差异)")


if __name__ == "__main__":
    main()
