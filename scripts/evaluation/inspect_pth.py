"""
inspect_pth.py - Checkpoint 诊断工具(需求 AC-5)
无需加载模型权重,只解析 metadata,快速查看 checkpoint 内容
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import argparse
import sys
from pathlib import Path

import torch


def inspect(path: str) -> int:
    p = Path(path)
    if not p.exists():
        print(f"[ERR] 文件不存在: {p}")
        return 1

    size_mb = p.stat().st_size / 1024 / 1024
    print("=" * 60)
    print(f" Checkpoint 诊断: {p}")
    print("=" * 60)
    print(f" 文件大小: {size_mb:.2f} MB")

    try:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"[ERR] 加载失败: {e}")
        return 1

    if not isinstance(ckpt, dict):
        print(f"[ERR] 不是 dict 格式,实际类型: {type(ckpt)}")
        return 1

    print(f"\n[Metadata]")
    for k in ("model_name", "num_classes", "class_names", "class_to_idx",
              "best_val_acc", "img_mean", "img_std", "image_size"):
        if k in ckpt:
            v = ckpt[k]
            print(f"  {k:>15}: {v}")
        else:
            print(f"  {k:>15}: <缺失>")

    if "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
        n_params = sum(v.numel() if hasattr(v, "numel") else 0 for v in sd.values())
        print(f"\n[Weights]")
        print(f"  state_dict 键数: {len(sd)}")
        print(f"  参数量: {n_params:,}  ({n_params/1e6:.2f} M)")
        sample_keys = list(sd.keys())[:5]
        print(f"  前 5 个 keys:")
        for k in sample_keys:
            v = sd[k]
            if hasattr(v, "shape"):
                print(f"    {k:>40}  {tuple(v.shape)}  {str(v.dtype).replace('torch.','')}")
            else:
                print(f"    {k:>40}  (非 tensor)")

    print(f"\n[兼容性检查]")
    model_name = ckpt.get("model_name", "<缺失>")
    if model_name == "resnet50":
        limit = 100
        status = "OK" if size_mb < limit else f"WARN(超{limit}MB限制)"
        print(f"  模型: {model_name}  大小: {size_mb:.2f}/{limit} MB  → {status}")
    elif model_name in ("resnet18", "efficientnet_b0"):
        print(f"  模型: {model_name}  大小: {size_mb:.2f} MB  → OK")
    else:
        print(f"  模型: {model_name}  ← 未知类型,需检查")

    print("=" * 60)
    return 0


def main():
    parser = argparse.ArgumentParser(description="Checkpoint 诊断工具")
    parser.add_argument("path", nargs="?", default="./results/model_sample.pth",
                        help="checkpoint 路径(默认 ./results/model_sample.pth)")
    args = parser.parse_args()
    sys.exit(inspect(args.path))


if __name__ == "__main__":
    main()
