# 噪声增强 Composite — 失败档案

## 为什么做
训练集视觉变化有限，期望通过合成噪声（Gaussian, S&P, Blur, Motion）增强鲁棒性。

## 实验设计
5 种噪声单独 + 复合 (combo) 实验：
- N1: Gaussian only (std=0~30)
- N2: Salt & Pepper (amount=0.02)
- N3: Blur (radius=2, prob=0.2)
- N4: Motion Blur (length=15, prob=0.2)
- N5: Combo (全开, prob=0.4)

## 观察

| 噪声类型   | Local F1  | Platform F1 | 结论     |
| ---------- | --------- | ----------- | -------- |
| Noise OFF  | **0.9329** | **0.9077** | **最佳** |
| Gaussian   | ~0.93?    | (未测)      | Local+   |
| S&P        | ~0.93?    | (未测)      | Local+   |
| Blur       | ~0.93?    | (未测)      | Local+   |
| Motion     | 0.9350    | **0.8806**  | **Plat 严重下降** |
| Combo      | ~0.93?    | (未测，预期差) | Local+ |

## 失败原因
- 噪声 = 分布偏移：训练分布 ≠ 平台分布
- Composite 让模型学到"忽略噪声" 但平台测试集没有这些噪声
- Motion Blur 是最致命：让模型对"运动模糊的图像"过拟合

## 最终结论
**Noise 全关 (F1 配方)**。这是项目最关键的发现之一 —— **Local 上有提升的方法必须上 Plat 验证**。
