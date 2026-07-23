# Seed & Randomness (随机性控制)

> 复现性的核心:固定所有随机种子。

## Python 端 (config.py)

```python
SEED = 42
```

`SEED=42` 控制:
- 训练/验证划分 (90% / 10%)
- 数据增强 (Random Resized Crop, Horizontal Flip, Rotation, Color Jitter)
- 噪声增强 (Gaussian, Salt-Pepper 等)
- DataLoader 的随机顺序 (PyTorch Generator)

## PyTorch 端

每次训练脚本启动时:

```python
import random, numpy as np, torch
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

> ⚠️ 当前 `train.py` 没有显式设置 cudnn deterministic
> = 训练结果会有 ±0.001 级别浮点抖动,但**训练-验证分割固定**

## 训练-验证分割

- `torch.randperm(n_total, generator=torch.Generator().manual_seed(SEED))`
- 同一 `SEED` → 同一 perm → 同一 train/val 划分
- Local F1 数值可在 ±0.001 范围内复现

## 不被 SEED 控制的部分

| 来源 | 影响 |
| ---- | ---- |
| GPU 非确定性算法 (atomicAdd 等) | ±0.001 抖动 |
| cuDNN 算法选择 | 不固定,dataset.py 未开启 deterministic |
| 多线程 DataLoader | 图片读取顺序可能变 |

## 平台测试

平台隐藏测试集,**完全不可控**:
- 测试样本未知
- 每次平台提交可能有极小波动 (±0.0001-0.001)
- "Plat F1 = 0.9137" 是多次提交的平均值附近

## 单次 vs 多次 Plat 验证

- 单次 Plat 提交:可能 ±0.001-0.002 抖动
- 3 次平均:误差 ±0.0007
- 我们有 7 次提交记录,数值**整体稳定**