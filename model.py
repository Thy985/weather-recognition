"""
模型定义 - 预训练 ResNet(迁移学习)+ 可切换 resnet18 / efficientnet_b0
"""
import torch
import torch.nn as nn
from torchvision import models
import config


class WeatherClassifier(nn.Module):
    """天气图片分类模型 - 基于 ImageNet 预训练 backbone"""

    def __init__(self, num_classes=None, model_name=None, pretrained=True):
        super().__init__()
        self.num_classes = num_classes or config.NUM_CLASSES
        self.model_name = model_name or config.MODEL_NAME
        self.model = self._build_model(pretrained)

    def _build_model(self, pretrained: bool) -> nn.Module:
        """构建 backbone + 自定义分类头"""
        if self.model_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            m = models.resnet50(weights=weights)
            m.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(m.fc.in_features, self.num_classes),
            )
        elif self.model_name == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            m = models.resnet18(weights=weights)
            m.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(m.fc.in_features, self.num_classes),
            )
        elif self.model_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            m = models.efficientnet_b0(weights=weights)
            in_features = m.classifier[1].in_features
            m.classifier[1] = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(in_features, self.num_classes),
            )
        else:
            raise ValueError(f"不支持的模型: {self.model_name}")
        return m

    def freeze_backbone(self):
        """冻结 backbone,仅训练分类头 (Phase 1)"""
        for p in self.model.parameters():
            p.requires_grad = False
        if self.model_name.startswith("resnet"):
            for p in self.model.fc.parameters():
                p.requires_grad = True
        elif self.model_name.startswith("efficientnet"):
            for p in self.model.classifier.parameters():
                p.requires_grad = True

    def unfreeze_backbone(self):
        """解冻全部参数 (Phase 2)"""
        for p in self.model.parameters():
            p.requires_grad = True

    def forward(self, x):
        return self.model(x)

    def get_trainable_params(self, phase: int):
        """返回优化器所需的参数迭代器"""
        if phase == 1:
            if self.model_name.startswith("resnet"):
                return self.model.fc.parameters()
            if self.model_name.startswith("efficientnet"):
                return self.model.classifier.parameters()
        return self.model.parameters()


def create_model(phase: int = 1) -> WeatherClassifier:
    """工厂函数:创建模型并配置训练阶段"""
    model = WeatherClassifier(
        num_classes=config.NUM_CLASSES,
        model_name=config.MODEL_NAME,
        pretrained=config.PRETRAINED,
    )
    if phase == 1:
        model.freeze_backbone()
    else:
        model.unfreeze_backbone()
    return model


if __name__ == "__main__":
    m = create_model(phase=1)
    m.eval()
    dummy = torch.randn(2, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    out = m(dummy)
    print(f"[sanity] model={config.MODEL_NAME}  in={tuple(dummy.shape)}  out={tuple(out.shape)}")
    print(f"[sanity] total params: {sum(p.numel() for p in m.parameters()):,}")
    print(f"[sanity] trainable:    {sum(p.numel() for p in m.parameters() if p.requires_grad):,}")
