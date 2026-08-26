"""
bench_inference.py - 推理耗时基准测试(需求 NFR-1.4 / NFR-1.5)
单图 CPU/GPU 推理 + 多 batch 推理,报告 p50 / p95 / p99
通过标准:
  NFR-1.4: CPU 单图推理 ≤ 1.5s
  NFR-1.5: GPU 单图推理 ≤ 0.05s
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import io
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torchvision import transforms

import config


def warm_up(model, device, val_tf, sample_bgr, n=5):
    """前 n 次推理热身(避免首次 CUDA 初始化计入)"""
    model.eval()
    for _ in range(n):
        rgb = cv2_bgr_to_rgb(sample_bgr)
        pil = Image.fromarray(rgb)
        pil = pil.filter(ImageFilter.MedianFilter(size=3))
        pil = pil.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
        tensor = val_tf(pil).unsqueeze(0).to(device)
        with torch.no_grad():
            model(tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()


def cv2_bgr_to_rgb(bgr):
    import cv2
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def time_one(model, bgr, device, val_tf):
    """单次推理(包含 main.py 同款预处理),返回耗时(秒)"""
    rgb = cv2_bgr_to_rgb(bgr)
    pil = Image.fromarray(rgb)
    pil = pil.filter(ImageFilter.MedianFilter(size=3))
    pil = pil.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    tensor = val_tf(pil).unsqueeze(0).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - t0


def time_batch(model, batch_bgrs, device, val_tf, batch_size):
    """按 batch 推理,返回 平均 单图耗时(秒)"""
    # 把所有图预处理好
    tensors = []
    for bgr in batch_bgrs[:batch_size]:
        rgb = cv2_bgr_to_rgb(bgr)
        pil = Image.fromarray(rgb)
        pil = pil.filter(ImageFilter.MedianFilter(size=3))
        pil = pil.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
        tensors.append(val_tf(pil))
    batch = torch.stack(tensors).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / batch_size


def percentile(arr, p):
    return float(np.percentile(arr, p))


def main():
    print("=" * 60)
    print(" 推理耗时基准测试")
    print("=" * 60)

    val_tf = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE + 32),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMG_MEAN, std=config.IMG_STD),
    ])

    import main as mp
    import cv2
    src_dir = config.TRAIN_DIR / "cloudy"
    sample_files = sorted(src_dir.glob("*.jpg"))[:64]
    if len(sample_files) < 64:
        print(f"[WARN] 只有 {len(sample_files)} 张 sample,改用其他类补足")
        for cls in config.WEATHER_CLASSES:
            extra = sorted((config.TRAIN_DIR / cls).glob("*.jpg"))
            sample_files.extend(extra)
            if len(sample_files) >= 64:
                break
        sample_files = sample_files[:64]
    sample_bgrs = []
    for p in sample_files:
        bgr = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is not None:
            sample_bgrs.append(bgr)
    print(f"已加载 {len(sample_bgrs)} 张 sample (224×224 RGB)")

    # ---- 1. 单图 CPU 推理 (NFR-1.4) ----
    print("\n[1] 单图推理 - CPU  (NFR-1.4 要求 ≤ 1.5s)")
    model_cpu = mp._MODEL
    model_cpu.to("cpu")
    model_cpu.eval()
    warm_up(model_cpu, torch.device("cpu"), val_tf, sample_bgrs[0], n=3)
    latencies_cpu = [time_one(model_cpu, bgr, torch.device("cpu"), val_tf) for bgr in sample_bgrs]
    p50 = percentile(latencies_cpu, 50)
    p95 = percentile(latencies_cpu, 95)
    p99 = percentile(latencies_cpu, 99)
    print(f"  p50 = {p50*1000:>7.2f} ms")
    print(f"  p95 = {p95*1000:>7.2f} ms")
    print(f"  p99 = {p99*1000:>7.2f} ms")
    print(f"  mean= {np.mean(latencies_cpu)*1000:>7.2f} ms")
    nfr14_ok = p95 <= 1.5
    print(f"  NFR-1.4 (CPU p95 ≤ 1500 ms): {p95*1000:.1f} ms  → {'PASS ✓' if nfr14_ok else 'FAIL ✗'}")

    # ---- 2. 单图 GPU 推理 (NFR-1.5) ----
    if torch.cuda.is_available():
        print("\n[2] 单图推理 - GPU  (NFR-1.5 要求 ≤ 50 ms)")
        model_gpu = model_cpu.to(config.DEVICE)
        model_gpu.eval()
        warm_up(model_gpu, config.DEVICE, val_tf, sample_bgrs[0], n=10)
        latencies_gpu = [time_one(model_gpu, bgr, config.DEVICE, val_tf) for bgr in sample_bgrs]
        p50g = percentile(latencies_gpu, 50)
        p95g = percentile(latencies_gpu, 95)
        p99g = percentile(latencies_gpu, 99)
        print(f"  p50 = {p50g*1000:>7.2f} ms")
        print(f"  p95 = {p95g*1000:>7.2f} ms")
        print(f"  p99 = {p99g*1000:>7.2f} ms")
        print(f"  mean= {np.mean(latencies_gpu)*1000:>7.2f} ms")
        nfr15_ok = p95g <= 0.05
        print(f"  NFR-1.5 (GPU p95 ≤ 50 ms): {p95g*1000:.1f} ms  → {'PASS ✓' if nfr15_ok else 'FAIL ✗'}")
    else:
        print("\n[2] 单图推理 - GPU  跳过(无 CUDA)")

    # ---- 3. 多 batch GPU 推理 ----
    if torch.cuda.is_available():
        print("\n[3] 多 batch GPU 推理  (平均单图耗时)")
        for bs in (1, 8, 16, 32, 64):
            avg = time_batch(model_gpu, sample_bgrs, config.DEVICE, val_tf, bs)
            print(f"  batch_size={bs:>3}  →  {avg*1000:>7.2f} ms/张")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
