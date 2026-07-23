"""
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
print(f"已审核: {n} / 100")
if n == 0:
    print("[!] audit_results.csv 还没填写,先人工审核 images/ 下的 {args.n} 张图")
    raise SystemExit(0)

c = Counter(r["audit_verdict"] for r in results)
print("\n[分布]")
for v, cnt in c.most_common():
    pct = cnt / n * 100
    print(f"  {v:<14} : {cnt:>3}  ({pct:5.1f}%)")

wrong = sum(1 for r in results if r["audit_verdict"] not in ("true_cloudy", "ambiguous", ""))
ambig = sum(1 for r in results if r["audit_verdict"] == "ambiguous")
wrong_rate = wrong / n * 100

print(f"\n[结论]")
print(f"  错标率 P(标签错 | true=cloudy) = {wrong}/{n} = {wrong_rate:.1f}%")
print(f"  ambiguous: {ambig}/{n} = {ambig/n*100:.1f}%")

if wrong_rate < 5:
    print("  → 局部问题,不需要清洗")
elif wrong_rate < 15:
    print("  → cloudy 类系统性偏差,值得扩大清洗")
else:
    print("  → 数据集严重问题,需要全量重标")
