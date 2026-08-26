# Label Noise Analysis (标签噪声分析)

> 数据来源: `analysis/confusion_patterns.md` 第 4 节 (高置信错误专项审核)

## 高置信错误 (Hard Cases) 总览

**定义**: F1 模型预测时,错误且 confidence > 0.8 的样本。验证集共 499 样本,43 个错误,**8 个高置信错误**。

| 类别 | 数量 | 比例 |
| ---- | ---- | ---- |
| 全部错误 | 43 | 8.6% |
| 高置信错误 | 8 | 1.6% |
| **疑似标签错误** | **6/8** | **75% of hard cases** |

## 8 个高置信错误详情

| # | conf | true → pred | 文件 | 推测性质 |
| -- | ---- | ----------- | ---- | -------- |
| 1 | 0.9288 | rainy → cloudy | rainy_00404.jpg | 标签错误/雨天不明显 |
| 2 | 0.9205 | sunny → cloudy | sunny_00055.jpg | 标签错误/被云覆盖 |
| 3 | 0.9034 | sunny → cloudy | sunny_00118.jpg | 标签错误 |
| 4 | 0.8570 | cloudy → sunny | cloudy_00054.jpg | 标签错误/亮度过高 |
| 5 | 0.8535 | sunny → cloudy | sunny_01585.jpg | 标签错误 |
| 6 | 0.8466 | cloudy → snowy | cloudy_01398.jpg | 视觉模糊/雪云难分 |
| 7 | 0.8387 | cloudy → sunny | cloudy_00089.jpg | 标签错误 |
| 8 | 0.8161 | cloudy → sunny | cloudy_00134.jpg | 标签错误 |

## 错误方向分类

### sunny ↔ cloudy 互错 (6 个,占高置信 75%)

- sunny → cloudy: 3 个 (推测都是标签错误)
- cloudy → sunny: 3 个 (推测都是标签错误)
- **核心问题**: sunny 和 cloudy 的**边界本身就是模糊的**

### 真正难分 (2 个)

- rainy → cloudy (1 个): 雨天特征不明显
- cloudy → snowy (1 个): 雪云视觉边界模糊

## Bayes Error 估计

| 指标 | 数值 |
| ---- | ---- |
| 5-model Oracle F1 | 0.988 (Local) |
| 5-model all-wrong 样本 | 8/499 = 1.6% |
| **估计 Bayes error** | **~1.6%** (下限) |

**含义**: 即便用完美的集成模型,数据本身仍有 ~1.6% 样本无法分类。这是**数据驱动的天花板**。

## 标签修正 ROI

**假设**: 能修复 6-10 个 sunny↔cloudy 标签错误
- 当前 F1 错误率: 8.6% (43/499)
- 修复后错误率: ~6.6% (假设 8 个高置信中 6 个标签错误)
- **预期 F1 提升**: +0.005 ~ +0.01

## Cloudy 类专项审计

详见 `Cloudy Audit/` (在项目根目录):
- 1425 张抽样样本 (100 张人工审核模板)
- 估计 P(标签错 | true=cloudy) 真实值
- 抽样工作流: `python scripts/sample_audit.py`

## 核心洞察

> **数据集标签质量可能是当前最大瓶颈。**
>
> 进一步优化模型架构的投入产出比已经很低,重点应转向数据清洗。