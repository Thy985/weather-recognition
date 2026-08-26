"""
比赛提交入口 - 天气图像四分类
============================================
⭐ 必含 predict(X) 函数,签名严格遵守比赛规定:
    X : np.ndarray, 由 cv2.imread 读取的图片数据, shape (H, W, 3), BGR 格式
    return : str, 取值为 'sunny' / 'cloudy' / 'rainy' / 'snowy' 之一
============================================
本文件设计为自包含:不依赖 model.py / config.py,确保比赛方服务器仅凭本文件即可运行。
"""
import os
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# === 比赛方强约束(请勿修改) ===
LABELS = ["cloudy", "rainy", "snowy", "sunny"]   # 类别索引顺序,与训练一致
NUM_CLASSES = 4
IMAGE_SIZE = 224   # F2@256 平台实测 0.8891 ← 严重下降,回滚到 F1@224 (平台冠军 0.9077)
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD = [0.229, 0.224, 0.225]
MODEL_PATH = "./results/model_sample.pth"          # F1 (EffNet-B0) 权重
MODEL_PATH_RESNET50 = "./results/model_sample_resnet50.pth"  # ResNet50 权重 (platform champion 0.9137)
W_F1 = 0.7          # F1 (EffNet-B0) 权重
W_RESNET50 = 0.3    # ResNet50 权重
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# === 内联模型定义(确保无外部依赖) ===

class WeatherClassifier(nn.Module):
    """与 model.py 完全一致;此处内联避免依赖"""

    def __init__(self, num_classes=NUM_CLASSES, model_name="resnet50"):
        super().__init__()
        self.num_classes = num_classes
        self.model_name = model_name
        if model_name == "resnet50":
            m = models.resnet50(weights=None)
            m.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(m.fc.in_features, num_classes),
            )
        elif model_name == "resnet18":
            m = models.resnet18(weights=None)
            m.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(m.fc.in_features, num_classes),
            )
        elif model_name == "efficientnet_b0":
            m = models.efficientnet_b0(weights=None)
            in_features = m.classifier[1].in_features
            m.classifier[1] = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(in_features, num_classes),
            )
        elif model_name == "clip_vit_b16":
            try:
                import open_clip
            except ImportError:
                raise ImportError(
                    "CLIP model needs open_clip_torch.\n"
                    "Install with: pip install open_clip_torch"
                )
            clip_model, _, _ = open_clip.create_model_and_transforms(
                "ViT-B-16", pretrained=None
            )
            self.clip_model = clip_model
            self.classifier = nn.Linear(512, num_classes)
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        if model_name != "clip_vit_b16":
            self.model = m

    def forward(self, x):
        if self.model_name == "clip_vit_b16":
            features = self.clip_model.encode_image(x)
            return self.classifier(features)
        return self.model(x)


# === 加载模型(模块级,只加载一次) ===

def _load_single_model(path):
    """Load a single WeatherClassifier from checkpoint path (used by ensemble).
    加载时强制 map_location='cpu' 避免 CUDA 标记 tensor 在 CPU 环境反序列化失败。
    Auto-prefix `model.` to state_dict keys if missing (兼容 train_resnet18.py 裸 key 输出)。
    """
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model_name = ckpt.get("model_name", "efficientnet_b0")
    num_classes = ckpt.get("num_classes", NUM_CLASSES)
    model = WeatherClassifier(num_classes=num_classes, model_name=model_name)
    sd = ckpt["model_state_dict"]
    if sd and not next(iter(sd)).startswith("model."):
        sd = {f"model.{k}": v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.to(DEVICE).eval()
    print(f"[main]   loaded: {model_name}  ({os.path.getsize(path)/1024/1024:.1f} MB)  ← {path}")
    return model


def _load_ensemble():
    """Load F1 + ResNet50 ensemble. Sets global _INFER_TF (ImageNet normalization)."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"模型权重不存在: {MODEL_PATH}\n"
            f"请先运行 train.py 训练模型,产物会自动复制到 {MODEL_PATH}"
        )
    if not os.path.exists(MODEL_PATH_RESNET50):
        raise FileNotFoundError(
            f"ResNet50 权重不存在: {MODEL_PATH_RESNET50}\n"
            f"请先 cp models/best_resnet50_weather.pth {MODEL_PATH_RESNET50}"
        )

    # Ensemble 中两个模型都用 ImageNet normalization
    global _INFER_TF
    _INFER_TF = transforms.Compose([
        transforms.Resize(IMAGE_SIZE + 32),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ])

    print(f"[main] Ensemble 加载: F1 ({W_F1}) + ResNet50 ({W_RESNET50})")
    f1 = _load_single_model(MODEL_PATH)
    resnet50 = _load_single_model(MODEL_PATH_RESNET50)
    return f1, resnet50


_MODEL_F1, _MODEL_RESNET50 = _load_ensemble()


# === predict() - 比赛方唯一调用入口 ===

def predict(X: np.ndarray) -> str:
    """
    模型预测
    --------------------------------------------
    param:
        X : np.ndarray, 由 cv2.imread 读取的图片数据, shape (H, W, 3)。
            注意 cv2 默认读入为 BGR 格式,此处自动转 RGB。
    return:
        y_predict : str, 天气类别标签, 取值为
                    'sunny', 'cloudy', 'rainy', 'snowy' 之一。
    --------------------------------------------
    """
    if X is None or X.size == 0:
        raise ValueError("predict(): 输入图片为空")

    # BGR → RGB
    if X.ndim == 3 and X.shape[2] == 3:
        rgb = cv2.cvtColor(X, cv2.COLOR_BGR2RGB)
    else:
        rgb = X

    pil = Image.fromarray(rgb)

    # 推理预处理:仅 Resize + CenterCrop + ToTensor + Normalize(贴近训练 pipeline)
    # 注意:已删除 MedianFilter + UnsharpMask
    #   本地 7-config ablation 证明 M+U 组合 -0.0299 F1(配置 6: 0.8718 → 配置 4: 0.9017)
    #   训练阶段未做滤波/锐化,推理侧加处理反而引入 train/infer 分布偏移

    tensor = _INFER_TF(pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        # F1 forward (with horizontal flip TTA)
        logits_f1 = _MODEL_F1(tensor)
        logits_f1_flip = _MODEL_F1(torch.flip(tensor, dims=[3]))
        logits_f1 = (logits_f1 + logits_f1_flip) / 2.0

        # ResNet50 forward (with horizontal flip TTA)
        logits_rn = _MODEL_RESNET50(tensor)
        logits_rn_flip = _MODEL_RESNET50(torch.flip(tensor, dims=[3]))
        logits_rn = (logits_rn + logits_rn_flip) / 2.0

        # Weighted logit average
        logits = W_F1 * logits_f1 + W_RESNET50 * logits_rn

    idx = int(torch.argmax(logits, dim=1).item())
    return LABELS[idx]


# === 本地自测 ===

if __name__ == "__main__":
    import sys
    from pathlib import Path

    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        candidates = list(Path("./train/train").rglob("*.jpg"))[:4]
        if not candidates:
            print("未找到测试图片,请在命令行传入图片路径")
            sys.exit(1)
        img_path = str(candidates[0])

    img = cv2.imread(img_path)
    if img is None:
        print(f"无法读取图片: {img_path}")
        sys.exit(1)

    pred = predict(img)
    print(f"[main] {img_path}  →  {pred}")
