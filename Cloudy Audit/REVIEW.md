# Cloudy 类独立抽样审核

## 目的
估计 P(标签错 | true=cloudy) 的真实值。

## 设计
- 从 `train/train/cloudy/` 随机抽 100 张(seed=42)
- **看图时忽略原标签**,按视觉特征重标
- 独立同分布抽样 → 结果可推回总体

## 审核流程
1. 打开 `images/001_xxx.jpg` ~ `images/100_xxx.jpg`
2. 对每张图判断属下面 5 类之一:
  - true_cloudy: 真 cloudy
  - looks_sunny: 更像 sunny
  - looks_rainy: 更像 rainy
  - looks_snowy: 更像 snowy
  - ambiguous: 无法判断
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
- samples: 100 张(已复制到 images/)
- audit_results.csv: 空模板,等用户填写
