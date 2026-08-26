"""
冒烟测试 - 验证 pipeline 端到端可用
1. 数据加载
2. 模型创建 + GPU 前向/反向
3. 训练 mini-batches,验证 loss 可下降
4. 保存/加载 checkpoint
5. predict() 推理 4 张样本
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import io
import shutil
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import cv2

import config
from dataset import get_dataloaders
from model import create_model


def silent(caller):
    buf = io.StringIO()
    with redirect_stdout(buf):
        return caller()


print("=" * 60)
print(" 冒烟测试 - 端到端验证")
print("=" * 60)

# 1. 数据加载
print("\n[1/5] 数据加载")
train_loader, val_loader, c2i, cn, cw = silent(get_dataloaders)
print(f"  classes={cn}  class_to_idx={c2i}")
print(f"  train batches={len(train_loader)}  val batches={len(val_loader)}")
xb, yb = next(iter(train_loader))
print(f"  sample batch: x={tuple(xb.shape)} y={tuple(yb.shape)}  dtype={xb.dtype}")
print(f"  x range: [{xb.min():.3f}, {xb.max():.3f}]  y unique={yb.unique().tolist()}")

# 2. 模型创建
print("\n[2/5] 模型创建 (Phase 1, 冻结 backbone)")
model = create_model(phase=1).to(config.DEVICE)
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  total={total:,}  trainable={trainable:,}  (冻结后仅 fc 训练)")

# 3. 前向/反向
print("\n[3/5] 前向 + 反向传播 (5 mini-batches)")
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3)

model.train()
t0 = time.time()
for i, (x, y) in enumerate(train_loader):
    if i >= 5:
        break
    x, y = x.to(config.DEVICE), y.to(config.DEVICE)
    optimizer.zero_grad()
    out = model(x)
    loss = criterion(out, y)
    loss.backward()
    optimizer.step()
    acc = (out.argmax(1) == y).float().mean().item()
    print(f"  batch {i+1}: loss={loss.item():.4f}  acc={acc:.4f}")
print(f"  5 batches 用时: {time.time()-t0:.1f}s")

# 4. Checkpoint 保存/加载
print("\n[4/5] Checkpoint 保存/加载")
ckpt_path = Path("./models/smoke_test.pth")
ckpt_path.parent.mkdir(parents=True, exist_ok=True)
ckpt = {
    "model_state_dict": model.state_dict(),
    "model_name": config.MODEL_NAME,
    "num_classes": config.NUM_CLASSES,
    "class_names": cn,
    "class_to_idx": c2i,
    "best_val_acc": 0.5,
    "img_mean": config.IMG_MEAN,
    "img_std": config.IMG_STD,
    "image_size": config.IMAGE_SIZE,
}
torch.save(ckpt, ckpt_path)
print(f"  saved: {ckpt_path}  size={ckpt_path.stat().st_size/1024:.1f} KB")

ckpt2 = torch.load(ckpt_path, map_location=config.DEVICE, weights_only=False)
m2 = create_model(phase=1).to(config.DEVICE)
m2.load_state_dict(ckpt2["model_state_dict"])
m2.eval()
model.eval()  # BN running stats 在 train 模式会更新,需两侧都 eval
with torch.no_grad():
    out_eval = model(xb.to(config.DEVICE))   # 重新 eval 模式推理
    out2 = m2(xb.to(config.DEVICE))
match = torch.allclose(out_eval, out2, atol=1e-5)
print(f"  load_state_dict 验证: 一致={match}")

# 5. predict() 推理
print("\n[5/5] predict() 推理测试")
# 使用 results/model_sample.pth(已训练模型),不覆盖它
# (smoke checkpoint 仅用于验证 save/load 闭环)
import main as mp
mp._MODEL = mp._load_model()  # 加载默认路径的已训练模型

TRAIN_DIR = config.TRAIN_DIR
# 扩到 10 张:每类 1-3 张,覆盖 AC-4
per_class_count = {cls: 3 for cls in cn}
per_class_count[cn[0]] = 1  # 总数 1+3+3+3 = 10
for cls, k in per_class_count.items():
    cls_dir = TRAIN_DIR / cls
    imgs = sorted(cls_dir.glob("*.jpg"))[:k]
    if not imgs:
        print(f"  [WARN] {cls} 无图片")
        continue
    for img_path in imgs:
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  [WARN] 无法读取: {img_path}")
            continue
        pred = mp.predict(img)
        tag = "OK" if pred == cls else "MISMATCH"
        print(f"  [{tag}] {cls}/{img_path.name}  ->  predict={pred}")

print("\n" + "=" * 60)
print(" 冒烟测试完成")
print("=" * 60)
