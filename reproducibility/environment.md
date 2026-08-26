# Environment (运行环境)

> 完整复现 F1+RN50 (0.9137 Plat) 所需的 Python/系统环境。

## Python 版本
- Python 3.10.x (开发环境实际版本,具体小版本以 requirements.txt 为准)

## 核心依赖 (requirements.txt 摘要)

| 包 | 版本 | 用途 |
| --- | ---- | ---- |
| torch | 2.x (CUDA 11.8+) | 模型训练/推理 |
| torchvision | 0.15+ | ImageNet pretrained backbones |
| opencv-python | 4.x | cv2.imdecode 读图 (Windows 中文路径) |
| numpy | 1.24+ | 数据 |
| scikit-learn | 1.x | f1_score / classification_report |
| pillow | 9.x | PIL.Image 转换 |
| matplotlib | 3.x | 训练曲线 |
| open_clip | (可选) | CLIP 实验 (平台不可用,仅 Local) |

## 完整列表

参见 `requirements.txt` (项目根目录)。复现前请:

```bash
pip install -r requirements.txt
```

## ImageNet 标准化 (固定)

```python
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD = [0.229, 0.224, 0.225]
```

CLIP 标准化不同 (CLIP 系列实验):
```python
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
```

## 数据集目录约定

```
train/
  train/
    cloudy/*.jpg
    rainy/*.jpg
    snowy/*.jpg
    sunny/*.jpg
```

- 训练/验证: `train/train/` (90% / 10%, SEED=42)
- 平台测试: 平台注入,无需本地准备

## 不依赖的文件/目录

- `Cloudy Audit/` — 用户独立抽样审核,非训练必需
- `Hard Cases/` — 错误分析副产物,非训练必需
- `analysis/error_analysis/` — 中间产物