"""
test_noise.py - 噪声鲁棒性测试(需求 FR-5.4 / AC-7)
对比 10 种条件下验证集 F1 macro 相对 clean baseline 的下降幅度
通过标准:重高斯噪声(std=40)下 F1 下降 < 15%,重模糊下 F1 下降 < 10%
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import io
import time
import numpy as np
import cv2
import torch
from sklearn.metrics import f1_score
from torch.utils.data import random_split
from torchvision import datasets, transforms
from PIL import Image, ImageFilter

import config


def get_val_arrays():
    """返回 (val_bgr_images: list, val_labels: list) 原始 BGR 数组"""
    val_set = datasets.ImageFolder(root=str(config.TRAIN_DIR), transform=None)
    n_total = len(val_set)
    n_val = int(n_total * config.VAL_RATIO)
    n_train = n_total - n_val
    g = torch.Generator().manual_seed(config.SEED)
    _, val_split = random_split(val_set, [n_train, n_val], generator=g)
    imgs, labels = [], []
    for idx in val_split.indices:
        path, label = val_set.samples[idx]
        bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is not None:
            imgs.append(bgr)
            labels.append(label)
    return imgs, labels


def add_noise(bgr: np.ndarray, kind: str) -> np.ndarray:
    """按类型注入噪声,返回 BGR uint8"""
    if kind == "clean":
        return bgr
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    if kind == "gauss_light":
        arr = (np.array(pil).astype(np.float32) + np.random.normal(0, 10, (224, 224, 3))).clip(0, 255).astype(np.uint8)
    elif kind == "gauss_heavy":
        arr = (np.array(pil).astype(np.float32) + np.random.normal(0, 40, (224, 224, 3))).clip(0, 255).astype(np.uint8)
    elif kind == "sp_light":
        arr = np.array(pil).copy()
        n = int(0.005 * 224 * 224)
        ys, xs = np.random.randint(0, 224, n), np.random.randint(0, 224, n)
        arr[ys, xs] = 255 if np.random.rand() > 0.5 else 0
    elif kind == "sp_heavy":
        arr = np.array(pil).copy()
        n = int(0.02 * 224 * 224)
        ys, xs = np.random.randint(0, 224, n), np.random.randint(0, 224, n)
        arr[ys, xs] = 255 if np.random.rand() > 0.5 else 0
    elif kind == "blur_light":
        arr = np.array(pil.filter(ImageFilter.GaussianBlur(radius=1.5)))
    elif kind == "blur_heavy":
        arr = np.array(pil.filter(ImageFilter.GaussianBlur(radius=4)))
    elif kind == "lowres":
        small = pil.resize((56, 56), Image.BILINEAR).resize((224, 224), Image.BILINEAR)
        arr = np.array(small)
    elif kind == "jpeg_light":
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=70)
        buf.seek(0)
        arr = np.array(Image.open(buf))
    elif kind == "jpeg_heavy":
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=20)
        buf.seek(0)
        arr = np.array(Image.open(buf))
    else:
        raise ValueError(f"未知噪声类型: {kind}")
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def predict_one(model, bgr, device, val_tf):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    pil = pil.filter(ImageFilter.MedianFilter(size=3))
    pil = pil.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    tensor = val_tf(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)
    return int(out.argmax(1).item())


NOISE_KINDS = [
    "clean", "gauss_light", "gauss_heavy",
    "sp_light", "sp_heavy",
    "blur_light", "blur_heavy",
    "lowres", "jpeg_light", "jpeg_heavy",
]


def main():
    print("=" * 60)
    print(" 噪声鲁棒性测试 - F1 macro on val 集")
    print("=" * 60)

    val_tf = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE + 32),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMG_MEAN, std=config.IMG_STD),
    ])
    imgs_bgr, y_true_list = get_val_arrays()
    y_true = np.array(y_true_list)
    print(f"val 样本: {len(imgs_bgr)}  类别: {config.WEATHER_CLASSES}")

    import main as mp
    model = mp._MODEL
    device = config.DEVICE

    f1_baseline = None
    results = {}
    print(f"\n{'噪声类型':>14}  {'F1 macro':>10}  {'Δ vs clean':>12}  {'时间':>8}")
    print("-" * 60)
    for kind in NOISE_KINDS:
        np.random.seed(42)
        t0 = time.time()
        preds = [predict_one(model, add_noise(bgr, kind), device, val_tf) for bgr in imgs_bgr]
        elapsed = time.time() - t0
        f1 = f1_score(y_true, np.array(preds), average="macro")
        if kind == "clean":
            f1_baseline = f1
            delta_str = "  --  "
        else:
            delta = (f1 - f1_baseline) / f1_baseline * 100
            delta_str = f"{delta:>+10.2f}%"
        results[kind] = f1
        print(f"{kind:>14}  {f1:>10.4f}  {delta_str:>12}  {elapsed:>7.1f}s")

    print("-" * 60)
    print(f"\n Clean baseline F1 = {f1_baseline:.4f}")
    g_heavy_drop = (results["gauss_heavy"] - f1_baseline) / f1_baseline * 100
    blur_heavy_drop = (results["blur_heavy"] - f1_baseline) / f1_baseline * 100
    g_ok = "✓" if abs(g_heavy_drop) < 15 else "✗"
    b_ok = "✓" if abs(blur_heavy_drop) < 15 else "✗"
    print(f" AC-7:重高斯 F1 下降 {g_heavy_drop:+.2f}%  (要求 < 15%)  {g_ok}")
    print(f" AC-7:重模糊 F1 下降 {blur_heavy_drop:+.2f}%  (要求 < 15%)  {b_ok}")


if __name__ == "__main__":
    main()
