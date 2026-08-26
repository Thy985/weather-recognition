"""
高置信错误专项导出 - 把模型 >0.8 自信但实际答错的图片集中到 Hard Cases 文件夹
供人工审核是否存在标签噪声 / 视觉不可分 / 图片质量问题

用法: python dump_hard_cases.py [--model PATH] [--threshold 0.8]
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
    ap.add_argument("--threshold", type=float, default=0.8, help="high-conf threshold (default 0.8)")
    ap.add_argument("--out", default="Hard Cases")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[hard] model     : {args.model}")
    print(f"[hard] threshold : conf > {args.threshold}")
    print(f"[hard] output    : {out_dir.resolve()}/")

    loader, paths, class_names = get_val_loader_with_paths()
    model = load_model(args.model)
    results = predict_with_paths(model, loader, paths)

    # 筛 wrong AND conf > threshold
    hard_cases = [r for r in results if r["true"] != r["pred"] and r["conf"] > args.threshold]
    hard_cases.sort(key=lambda r: -r["conf"])

    n_err = sum(1 for r in results if r["true"] != r["pred"])
    n_total = len(results)
    print(f"\n[hard] val total: {n_total}  errors: {n_err}  hard cases: {len(hard_cases)}\n")

    # 按混淆对分组
    by_pair = {}
    for r in hard_cases:
        by_pair.setdefault((r["true"], r["pred"]), []).append(r)

    summary_lines = [
        "# Hard Cases - 高置信错误专项审核",
        f"model: {args.model}",
        f"threshold: conf > {args.threshold}",
        f"val total: {n_total}  errors: {n_err}  hard cases: {len(hard_cases)}",
        "",
        "## 审核目标",
        "- 判断每张图是否属于:",
        "  1. 标签错误(图看起来不像 'true' 类别)",
        "  2. 视觉模糊(Bayes error,数据本身不可分)",
        "  3. 图片质量低(模糊/遮挡/过小)",
        "- 记录在每个子文件夹的 review.md",
        "",
        "## 混淆对汇总",
    ]

    for (t, p), rs in sorted(by_pair.items(), key=lambda x: -len(x[1])):
        true_name = class_names[t]
        pred_name = class_names[p]
        line = f"  {true_name:>6} -> {pred_name:<6} : {len(rs):>3}  (avg conf {np.mean([r['conf'] for r in rs]):.3f})"
        summary_lines.append(line)
        print(line)

    summary_lines.append("")
    summary_lines.append("## 全部 hard cases 详情(按置信度降序)")
    summary_lines.append("")
    summary_lines.append("| # | conf | true | pred | file |")
    summary_lines.append("|---|------|------|------|------|")

    # 每个混淆对一个子文件夹
    for i, r in enumerate(hard_cases, 1):
        true_name = class_names[r["true"]]
        pred_name = class_names[r["pred"]]
        pair_dir = out_dir / f"{true_name}_to_{pred_name}"
        pair_dir.mkdir(parents=True, exist_ok=True)

        src = Path(r["path"])
        dst = pair_dir / f"{i:03d}_conf{r['conf']:.3f}_{src.name}"
        shutil.copy2(src, dst)

        summary_lines.append(
            f"| {i:>2} | {r['conf']:.4f} | {true_name} | {pred_name} | `{dst.relative_to(out_dir)}` |"
        )

    # 在每个 pair 文件夹下放一个 review.md 模板
    for (t, p), rs in by_pair.items():
        true_name = class_names[t]
        pred_name = class_names[p]
        pair_dir = out_dir / f"{true_name}_to_{pred_name}"
        review_lines = [
            f"# {true_name} -> {pred_name}  审核记录",
            f"共 {len(rs)} 张,model 预测 {pred_name} 但真实标签是 {true_name}",
            "",
            "| # | conf | file | 审核结果 | 备注 |",
            "|---|------|------|----------|------|",
        ]
        for j, r in enumerate(rs, 1):
            short = Path(r["path"]).name
            review_lines.append(
                f"| {j} | {r['conf']:.3f} | {short} | [ ] 标签错 [ ] 视觉模糊 [ ] 质量差 [ ] 正常 |  |"
            )
        review_lines.append("")
        review_lines.append("## 审核说明")
        review_lines.append("- 在 [ ] 中打 x 标记问题类型")
        review_lines.append("- 标签错 → 建议从训练集中删除或重标注")
        review_lines.append("- 视觉模糊 → Bayes error,保留即可,模型已尽力")
        review_lines.append("- 质量差 → 建议删除低质量样本")
        (pair_dir / "review.md").write_text("\n".join(review_lines), encoding="utf-8")

    (out_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"\n[save] {out_dir / 'summary.md'}")
    print(f"[save] {len(by_pair)} pair subfolders with review.md")
    print(f"[save] {len(hard_cases)} images copied")
    print(f"\n[hint] 打开 '{out_dir}/summary.md' 查看全部 hard case 清单")
    print(f"[hint] 进入每个子文件夹,在 review.md 中标记问题类型")


if __name__ == "__main__":
    main()
