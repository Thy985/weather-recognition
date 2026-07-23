# Hardware (硬件)

> 开发与训练所用硬件。影响复现性的速度,但不直接影响模型质量。

## 开发机

| 项目 | 配置 |
| ---- | ---- |
| OS | Windows 11 (中文版) |
| CPU | (未记录,本地笔记本) |
| GPU | NVIDIA GeForce RTX 3090 (推测,~24GB) |
| 显存 | 24GB |
| CUDA | 11.8+ |
| 内存 | (推测 32GB) |

## 训练耗时 (RTX 3090 估算)

| 实验 | 模型 | 数据量 | 训练时间 (估) |
| ---- | ---- | ------ | ------------ |
| E01 | ResNet50 | 4494 | ~15 min |
| E02 | EffNet 2-stage | 4494 | ~12 min |
| E03 | EffNet Full FT | 4494 | ~10 min |
| **F1** | **EffNet Full FT + EMA + LS** | **4494** | **~12 min** |
| N1-N5 | EffNet + Noise | 4494 | ~12-14 min (noise 慢一点) |
| F2 | EffNet @ 256 | 4494 | ~18 min (256 大于 224) |
| CLIP-FT | ViT-B/16 | 4494 | ~60-90 min |
| CLIP-LP | ViT-B/16 | 4494 | ~5 min |

## 推理性能

| 设备 | EffNet 单模型 | ENS1 (2 模型 + TTA) |
| ---- | ------------- | ------------------- |
| CPU (估) | ~50ms/张 | ~200ms/张 |
| RTX 3090 | ~5ms/张 | ~20ms/张 |
| 平台 (估, CPU) | ~1000ms/张限制 | 可能紧 |

## 平台硬件

- **未知**
- 推测为 CPU-only 部署 (因 EMA/TorchVision 通用)
- 推理时间可能受限
- 当前 main.py 未做推理 batch 优化

## 文件系统

- Windows 路径,中文目录: `D:/Projects/weather/天气识别/`
- 代码用 `Path(__file__).parent` 解析,不依赖 CWD
- 数据读取用 `cv2.imdecode(np.fromfile(...))` 绕过 Windows 中文路径问题