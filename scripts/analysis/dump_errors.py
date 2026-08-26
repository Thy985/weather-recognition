"""
错误样本挖掘 - 按混淆对分组,导出 Top-K 高置信度错误供人工审查
输出:
  error_analysis/
    summary.txt           - 各类错分数量 + 占比汇总
    top_<true>_<pred>.txt - 特定混淆对的 Top-K 错误列表
    images/<pair>/*.jpg    - Top 错误图片副本(便于人工浏览)

用法: python dump_errors.py [model_path] [--top-k 50]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import argparse
import shutil
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import confusion_matrix

import config
from dataset import get_val_transforms
from model import create_model


def load_model(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location=config.DEVICE, weights_only=False)
    model = create_model(phase=2)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(config.DEVICE).eval()
    return model


def get_val_loader_with_paths():
    val_tf = get_val_transforms()
    val_set = datasets.ImageFolder(root=str(config.TRAIN_DIR), transform=val_tf)
    n_total = len(val_set)
    n_val = int(n_total * config.VAL_RATIO)
    g = torch.Generator().manual_seed(config.SEED)
    _, val_split = torch.utils.data.random_split(val_set, [n_total - n_val, n_val], generator=g)
    loader = DataLoader(val_split, batch_size=config.BATCH_SIZE, shuffle=False,
                        num_workers=config.NUM_WORKERS, pin_memory=False)
    sample_paths = [str(Path(val_set.samples[i][0])) for i in val_split.indices]
    return loader, sample_paths, val_set.classes


@torch.no_grad()
def predict_with_paths(model, loader, sample_paths):
    idx = 0
    results = []
    for x, y in loader:
        x = x.to(config.DEVICE)
        prob = torch.softmax(model(x), dim=1).cpu().numpy()
        pred = prob.argmax(axis=1)
        for i in range(len(y)):
            results.append({
                "true": int(y[i]),
                "pred": int(pred[i]),
                "conf": float(prob[i, pred[i]]),
                "path": sample_paths[idx],
            })
            idx += 1
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.MODEL_DIR / f"best_{config.MODEL_NAME}_weather.pth"))
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--out", default="error_analysis")
    args = ap.parse_args()

    out_dir = Path(args.out)
    img_dir = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    print(f"[dump] model: {args.model}")
    print(f"[dump] device: {config.DEVICE}")
    print(f"[dump] output: {out_dir}/")

    loader, paths, class_names = get_val_loader_with_paths()
    model = load_model(args.model)
    results = predict_with_paths(model, loader, paths)

    n = len(results)
    n_err = sum(1 for r in results if r["true"] != r["pred"])
    correct = [r for r in results if r["true"] == r["pred"]]
    wrong = [r for r in results if r["true"] != r["pred"]]
    summary_lines = [
        f"# Error Analysis Summary",
        f"model: {args.model}",
        f"N total: {n}  errors: {n_err}  acc: {1 - n_err/n:.4f}",
        f"avg error confidence:   {np.mean([r['conf'] for r in wrong]):.4f}",
        f"avg correct confidence: {np.mean([r['conf'] for r in correct]):.4f}",
        "",
        "## Confusion pairs (sorted by count, descending)",
    ]

    pairs = {}
    for r in wrong:
        pairs.setdefault((r["true"], r["pred"]), []).append(r)
    pair_summary = sorted(pairs.items(), key=lambda x: -len(x[1]))
    for (t, p), rs in pair_summary:
        true_name = class_names[t]
        pred_name = class_names[p]
        line = f"  {true_name:>6} -> {pred_name:<6} : {len(rs):>3}  (avg conf {np.mean([r['conf'] for r in rs]):.3f})"
        summary_lines.append(line)
        print(line)

    (out_dir / "summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"\n[save] {out_dir / 'summary.txt'}")

    for (t, p), rs in pair_summary:
        if t == p:
            continue
        true_name = class_names[t]
        pred_name = class_names[p]
        rs_sorted = sorted(rs, key=lambda r: -r["conf"])
        top = rs_sorted[:args.top_k]

        pair_dir = img_dir / f"{true_name}_to_{pred_name}"
        pair_dir.mkdir(parents=True, exist_ok=True)

        list_lines = [
            f"# {true_name} -> {pred_name}  Top-{len(top)} high-confidence errors",
            f"# model predicted '{pred_name}' for true '{true_name}' images",
            "",
        ]
        for i, r in enumerate(top, 1):
            src = Path(r["path"])
            dst = pair_dir / f"{i:03d}_conf{r['conf']:.3f}_{src.name}"
            try:
                shutil.copy2(src, dst)
            except Exception:
                pass
            list_lines.append(f"{i:3d}. conf={r['conf']:.4f}  {src}")
        list_path = out_dir / f"top_{true_name}_to_{pred_name}.txt"
        list_path.write_text("\n".join(list_lines), encoding="utf-8")

    print(f"\n[save] {len(pair_summary) - sum(1 for (t,p),_ in pair_summary if t==p)} pair text files")
    print(f"[save] Top-{args.top_k} images per pair in {img_dir}/")
    print(f"\n[hint] 人工浏览 images/<pair>/*.jpg,判断错误类型:")
    print(f"  - 标签错误(图片看起来不像 {class_names})")
    print(f"  - 分辨率/质量问题")
    print(f"  - 视觉模糊(Bayes Error,数据本身不可分)")


if __name__ == "__main__":
    main()