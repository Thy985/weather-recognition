"""
TTA 评估脚本 - 对比单次推理 vs TTA 在验证集上的 F1 macro
使用与训练相同的 random_split (seed=42, VAL_RATIO=0.10)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import time

import numpy as np
import torch
import torch.nn.functional as F
import cv2
from sklearn.metrics import f1_score
from torch.utils.data import random_split
from torchvision import datasets, transforms
from PIL import Image, ImageFilter

import config


def get_val_split():
    val_tf = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE + 32),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMG_MEAN, std=config.IMG_STD),
    ])
    val_set = datasets.ImageFolder(root=str(config.TRAIN_DIR), transform=val_tf)
    n_total = len(val_set)
    n_val = int(n_total * config.VAL_RATIO)
    n_train = n_total - n_val
    g = torch.Generator().manual_seed(config.SEED)
    _, val_split = random_split(val_set, [n_train, n_val], generator=g)
    return val_split, val_set.classes


def preprocess_pil(img_array_bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(img_array_bgr, cv2.COLOR_BGR2RGB) if img_array_bgr.shape[2] == 3 else img_array_bgr
    pil = Image.fromarray(rgb)
    pil = pil.filter(ImageFilter.MedianFilter(size=3))
    pil = pil.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    return pil


def predict_single(model, pil, device):
    tf = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE + 32),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMG_MEAN, std=config.IMG_STD),
    ])
    tensor = tf(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        return model(tensor)


def predict_tta(model, pil, device):
    probs = []
    with torch.no_grad():
        for size in [config.IMAGE_SIZE, config.IMAGE_SIZE + 32]:
            for hflip in [False, True]:
                img = pil.transpose(Image.FLIP_LEFT_RIGHT) if hflip else pil
                tf = transforms.Compose([
                    transforms.Resize(size + 32),
                    transforms.CenterCrop(size),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=config.IMG_MEAN, std=config.IMG_STD),
                ])
                t = tf(img).unsqueeze(0).to(device)
                logits = model(t)
                probs.append(F.softmax(logits, dim=1))
    return torch.stack(probs, dim=0).mean(dim=0)


def main():
    print("=" * 60)
    print(" TTA 评估 - val 集 F1 macro 对比")
    print("=" * 60)

    val_split, classes = get_val_split()
    print(f"val samples: {len(val_split)}  classes: {classes}")

    import main as mp
    model = mp._MODEL
    device = config.DEVICE

    y_true, y_pred_single, y_pred_tta = [], [], []
    t0 = time.time()
    mean_t = torch.tensor(config.IMG_MEAN).view(3, 1, 1)
    std_t = torch.tensor(config.IMG_STD).view(3, 1, 1)
    for i, (x, y) in enumerate(val_split):
        denorm = x * std_t + mean_t
        arr = (denorm.clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        pil = preprocess_pil(bgr)

        out_s = predict_single(model, pil, device)
        out_t = predict_tta(model, pil, device)
        y_pred_single.append(int(out_s.argmax(1).item()))
        y_pred_tta.append(int(out_t.argmax(1).item()))
        y_true.append(int(y))
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(val_split)}  elapsed={time.time()-t0:.1f}s")

    y_true = np.array(y_true)
    y_pred_single = np.array(y_pred_single)
    y_pred_tta = np.array(y_pred_tta)

    f1_s = f1_score(y_true, y_pred_single, average="macro")
    f1_t = f1_score(y_true, y_pred_tta, average="macro")
    acc_s = (y_true == y_pred_single).mean()
    acc_t = (y_true == y_pred_tta).mean()

    print("\n" + "=" * 60)
    print(" 验证集结果")
    print("=" * 60)
    print(f"{'':>20}  {'Single':>10}  {'TTA':>10}  {'delta':>10}")
    print(f"{'F1 macro':>20}  {f1_s:>10.4f}  {f1_t:>10.4f}  {f1_t-f1_s:>+10.4f}")
    print(f"{'Accuracy':>20}  {acc_s:>10.4f}  {acc_t:>10.4f}  {acc_t-acc_s:>+10.4f}")

    print("\n 各类 F1:")
    print(f"  {'class':>10}  {'Single':>8}  {'TTA':>8}  {'delta':>8}")
    for i, cls in enumerate(classes):
        s_f1 = f1_score(y_true == i, y_pred_single == i)
        t_f1 = f1_score(y_true == i, y_pred_tta == i)
        print(f"  {cls:>10}  {s_f1:>8.4f}  {t_f1:>8.4f}  {t_f1-s_f1:>+8.4f}")

    n_change = (y_pred_single != y_pred_tta).sum()
    print(f"\n 预测被 TTA 改变的样本数: {n_change}/{len(y_true)} ({100*n_change/len(y_true):.1f}%)")
    print(f" 总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
