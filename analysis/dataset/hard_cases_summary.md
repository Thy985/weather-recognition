# Hard Cases - 高置信错误专项审核
model: D:\Projects\weather\天气识别\models\best_resnet50_weather.pth
threshold: conf > 0.8
val total: 499  errors: 43  hard cases: 8

## 审核目标
- 判断每张图是否属于:
  1. 标签错误(图看起来不像 'true' 类别)
  2. 视觉模糊(Bayes error,数据本身不可分)
  3. 图片质量低(模糊/遮挡/过小)
- 记录在每个子文件夹的 review.md

## 混淆对汇总
   sunny -> cloudy :   3  (avg conf 0.892)
  cloudy -> sunny  :   3  (avg conf 0.837)
   rainy -> cloudy :   1  (avg conf 0.929)
  cloudy -> snowy  :   1  (avg conf 0.847)

## 全部 hard cases 详情(按置信度降序)

| # | conf | true | pred | file |
|---|------|------|------|------|
|  1 | 0.9288 | rainy | cloudy | `rainy_to_cloudy\001_conf0.929_rainy_00404.jpg` |
|  2 | 0.9205 | sunny | cloudy | `sunny_to_cloudy\002_conf0.920_sunny_00055.jpg` |
|  3 | 0.9034 | sunny | cloudy | `sunny_to_cloudy\003_conf0.903_sunny_00118.jpg` |
|  4 | 0.8570 | cloudy | sunny | `cloudy_to_sunny\004_conf0.857_cloudy_00054.jpg` |
|  5 | 0.8535 | sunny | cloudy | `sunny_to_cloudy\005_conf0.853_sunny_01585.jpg` |
|  6 | 0.8466 | cloudy | snowy | `cloudy_to_snowy\006_conf0.847_cloudy_01398.jpg` |
|  7 | 0.8387 | cloudy | sunny | `cloudy_to_sunny\007_conf0.839_cloudy_00089.jpg` |
|  8 | 0.8161 | cloudy | sunny | `cloudy_to_sunny\008_conf0.816_cloudy_00134.jpg` |