"""
Cloudy 类独立抽样审核 - 估计 P(标签错 | true=cloudy) 的真实值

按 4 阶段抽样实验设计:
  Step 1: 从 train/train/cloudy/ 随机抽 100 张
  Step 2: 用户人工按图重标(忽略原标签)
  Step 3: 统计真实错标率
  Step 4: 决定是否扩大清洗

用法: python sample_audit.py [--n 100] [--seed 42] [--out "Cloudy Audit"]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import argparse
import csv
import random
import shutil
from pathlib import Path

import config


VERDICTS = ["true_cloudy", "looks_sunny", "looks_rainy", "looks_snowy", "ambiguous"]
VERDICT_LABEL = {
    "true_cloudy": "真 cloudy",
    "looks_sunny": "更像 sunny",
    "looks_rainy": "更像 rainy",
    "looks_snowy": "更像 snowy",
    "ambiguous": "无法判断",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="抽样数 (default 100)")
    ap.add_argument("--seed", type=int, default=42, help="随机种子 (default 42)")
    ap.add_argument("--out", default="Cloudy Audit", help="输出目录 (default 'Cloudy Audit')")
    ap.add_argument("--src-class", default="cloudy", help="被审核的类别 (default cloudy)")
    args = ap.parse_args()

    src_dir = config.TRAIN_DIR / args.src_class
    if not src_dir.exists():
        raise FileNotFoundError(f"源目录不存在: {src_dir}")

    out_dir = Path(args.out)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    (out_dir / "images").mkdir(parents=True)

    all_images = sorted(src_dir.glob("*.jpg"))
    if len(all_images) == 0:
        raise FileNotFoundError(f"在 {src_dir} 没找到 jpg 文件")

    rng = random.Random(args.seed)
    if args.n > len(all_images):
        print(f"[warn] 抽样数 {args.n} > 总数 {len(all_images)},改为全量抽样")
        samples = all_images
    else:
        samples = rng.sample(all_images, args.n)

    print(f"[sample] src: {src_dir}")
    print(f"[sample] total cloudy images: {len(all_images)}")
    print(f"[sample] sampled (seed={args.seed}): {len(samples)}")
    print(f"[sample] output: {out_dir.resolve()}/")

    for i, src in enumerate(samples, 1):
        dst = out_dir / "images" / f"{i:03d}_{src.name}"
        shutil.copy2(src, dst)

    samples_csv = out_dir / "samples.csv"
    with open(samples_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "original_path", "original_label", "audit_verdict", "notes"])
        for i, src in enumerate(samples, 1):
            w.writerow([i, str(src), args.src_class, "", ""])

    results_csv = out_dir / "audit_results.csv"
    with open(results_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "filename", "original_label", "audit_verdict", "notes"])
        for i, src in enumerate(samples, 1):
            w.writerow([i, src.name, args.src_class, "", ""])

    review_md = out_dir / "REVIEW.md"
    verdict_lines = "\n".join(f"  - {v}: {VERDICT_LABEL[v]}" for v in VERDICTS)
    review_md.write_text(f"""# Cloudy 类独立抽样审核

## 目的
估计 P(标签错 | true=cloudy) 的真实值。

## 设计
- 从 `train/train/cloudy/` 随机抽 {args.n} 张(seed={args.seed})
- **看图时忽略原标签**,按视觉特征重标
- 独立同分布抽样 → 结果可推回总体

## 审核流程
1. 打开 `images/001_xxx.jpg` ~ `images/{args.n:03d}_xxx.jpg`
2. 对每张图判断属下面 5 类之一:
{verdict_lines}
3. 把结果填到 `audit_results.csv` 的 `audit_verdict` 列
4. 备注列写简短说明(如"蓝天<2成","阴雨", "清晰阳光"等)

## 输出统计(完成审核后跑)
```bash
python "Cloudy Audit/stats.py"
```

## 判读标准
| 错标率 | 结论 | 建议 |
|---|---|---|
| < 5% | 局部问题,Hard Cases 放大 | 不需要清洗 |
| 5-15% | cloudy 类系统性偏差 | 改 4 张后重训 |
| > 15% | 数据集严重问题 | 全量重标或换数据集 |

## 重要提醒
- **不要看原标签再判断**(避免确认偏误)
- **如果感觉介于 cloudy 与 sunny 之间**,请标 ambiguous
- 判读标准:气象学中 sunny 指云量 < 2 成,cloudy 指 5-8 成
- 参考:Hard Cases 审核中 4 张 cloudy 错标都是"蓝天<2成被错标 cloudy"

## 当前状态
- samples: {len(samples)} 张(已复制到 images/)
- audit_results.csv: 空模板,等用户填写
""", encoding="utf-8")

    stats_script = out_dir / "stats.py"
    stats_script.write_text(f'''"""
统计审核结果 - 跑完人工审核后用
用法: python "Cloudy Audit/stats.py"
"""
import csv
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
results = []
with open(HERE / "audit_results.csv", encoding="utf-8") as f:
    r = csv.DictReader(f)
    for row in r:
        if row["audit_verdict"].strip():
            results.append(row)

n = len(results)
print(f"已审核: {{n}} / {args.n}")
if n == 0:
    print("[!] audit_results.csv 还没填写,先人工审核 images/ 下的 {{args.n}} 张图")
    raise SystemExit(0)

c = Counter(r["audit_verdict"] for r in results)
print("\\n[分布]")
for v, cnt in c.most_common():
    pct = cnt / n * 100
    print(f"  {{v:<14}} : {{cnt:>3}}  ({{pct:5.1f}}%)")

wrong = sum(1 for r in results if r["audit_verdict"] not in ("true_cloudy", "ambiguous", ""))
ambig = sum(1 for r in results if r["audit_verdict"] == "ambiguous")
wrong_rate = wrong / n * 100

print(f"\\n[结论]")
print(f"  错标率 P(标签错 | true=cloudy) = {{wrong}}/{{n}} = {{wrong_rate:.1f}}%")
print(f"  ambiguous: {{ambig}}/{{n}} = {{ambig/n*100:.1f}}%")

if wrong_rate < 5:
    print("  → 局部问题,不需要清洗")
elif wrong_rate < 15:
    print("  → cloudy 类系统性偏差,值得扩大清洗")
else:
    print("  → 数据集严重问题,需要全量重标")
''', encoding="utf-8")

    print(f"\n[save] {samples_csv}")
    print(f"[save] {results_csv}  <-- 用户填写")
    print(f"[save] {out_dir / 'REVIEW.md'}")
    print(f"[save] {len(samples)} images → {out_dir / 'images'}/")
    print(f"[save] {stats_script}  <-- 审核完后跑")
    print(f"\n[next] 请人工浏览 images/ 下 {args.n} 张图,把判断填到 audit_results.csv")
    print(f"[next] 完成后跑: python \"{stats_script}\"")


if __name__ == "__main__":
    main()
