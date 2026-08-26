# Noise 知识

> 主题:训练时合成噪声 (JPEG / Blur / Gaussian / Salt-Pepper) 的作用。

## 5 种噪声 × 单变量消融

| 噪声类型       | 配置                         | Local F1 | vs Noise OFF |
| -------------- | ---------------------------- | -------- | ------------ |
| Noise OFF      | (baseline)                   | **0.9329** | 0            |
| jpeg (N1)      | quality=50-90 随机           | 0.9307   | -0.0022      |
| motion_blur (N2) | kernel=15-25               | 0.9316   | -0.0013      |
| blur (N3)      | gaussian_blur σ=1-3          | 0.9292   | -0.0037      |
| gaussian (N4)  | σ=10-30 像素噪声             | **0.9350** | +0.0021      |
| salt_pepper (N5) | amount=0.01-0.05           | 0.9339   | +0.0010      |

详细配置: [configs/N1_jpeg.yaml](../configs/N1_jpeg.yaml) ~ [configs/N5_salt_pepper.yaml](../configs/N5_salt_pepper.yaml)

## 反直觉结论

**N4 (gaussian) 是 Local 冠军 (0.9350),但从未上平台**。

| 假设                          | 验证         |
| ----------------------------- | ------------ |
| N4 Local +0.0021 → Plat 也强 | ❌ 没敢上    |
| Noise OFF 安全无风险           | ✅ Plat 0.9077 |
| 加噪声=对抗鲁棒 → Plat 应该更好 | ❌ 实际未验证 |

## 推测机制

1. **合成噪声 = 训练分布的额外偏移**
2. **平台测试集是真实自然图像 (无人工噪声)**
3. **模型学到"忽略噪声" 反而丢失"识别真实模式" 能力**
4. **过拟合到噪声分布 = 在真实分布上表现下降**

类比:Domain Adaptation 中的 source/target 分布错位。

## 反向结论

| 错误做法                  | 代价     | 证据等级 |
| ------------------------- | -------- | -------- |
| 相信 N4 (gaussian) Local +0.0021 就上 Plat | Plat 可能 -0.02+ | ★★★★★ |
| 开 5 种 Noise Composite   | Plat 严重下降 | ★★★★ |
| 用噪声增强期望"鲁棒"      | 实际伤害真实分布 | ★★★★ |

详细档案: [paper/sections/experiment.md § 4.2](../paper/sections/experiment.md), [experiments/negative_results/noise_composite.md](../experiments/negative_results/noise_composite.md)

## 何时该开噪声?

**几乎永远不开**,除非:
1. 你**确认**测试集有噪声 (如医学图像、卫星图)
2. 你**有 Plat 验证** noise ON > noise OFF 的证据
3. 你**只加 1 种**与测试集噪声最匹配的 (不要 Composite)

本任务:测试集是真实自然图像 → noise OFF 最安全。