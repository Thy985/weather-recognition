"""
全局配置 - 所有魔法值集中在此,训练/推理脚本不出现硬编码超参。
"""
from pathlib import Path
import torch

# === 路径 ===
PROJECT_DIR = Path(__file__).parent
# 当前数据实际位置:train/train/{class}/*.jpg
# 若已迁移到 data/train/{class}/*.jpg,改为 PROJECT_DIR / "data" / "train"
TRAIN_DIR = PROJECT_DIR / "train" / "train"

MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

# === 类别(顺序固定!predict() 中 label 必须与此一致)===
WEATHER_CLASSES = ["cloudy", "rainy", "snowy", "sunny"]
NUM_CLASSES = len(WEATHER_CLASSES)

# === 图像 ===
# F1 baseline: 224  |  F2 实验: 256 — 验证更大输入分辨率对 EffNet-B0 的影响
IMAGE_SIZE = 256
# ImageNet 标准化(使用预训练模型必须采用)
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD = [0.229, 0.224, 0.225]

# === 模型 ===
MODEL_NAME = "efficientnet_b0"   # Stage 3.A: 只换 Backbone,Recipe 全保留
PRETRAINED = True

# === 训练 ===
BATCH_SIZE = 32
NUM_WORKERS = 0                  # Windows 必须 0
VAL_RATIO = 0.10
SEED = 42

NUM_EPOCHS_PHASE1 = 0            # E03: 单阶段 full fine-tune,P1 关闭
NUM_EPOCHS_PHASE2 = 18           # E03: 单阶段 18 epochs(参考项目)

LEARNING_RATE_PHASE1 = 1e-3      # P1 关闭,本配置不再使用
LEARNING_RATE_PHASE2 = 3e-4      # E03: 单阶段 LR(参考项目)
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1

# === 学习率调度 ===
SCHEDULER_STEP_SIZE = 7
SCHEDULER_GAMMA = 0.1

# === 几何/颜色增强(总是启用)===
TRAIN_AUGMENTATIONS = {
    "random_resized_crop": True,
    "random_horizontal_flip": True,
    "random_rotation": 15,
    "color_jitter": {
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.2,
        "hue": 0.1,
    },
}

# === 噪声增强(可关闭)===
NOISE_AUGMENTATION = {
    "enable": False,            # F1 baseline: Noise OFF
    "enabled_types": [],
    "gaussian_std_range": [0, 30],
    "salt_pepper_amount": 0.02,
    "blur_prob": 0.2,
    "blur_radius": 2,
    "motion_blur_prob": 0.2,
    "motion_blur_length": 15,
    "probability": 0.4,
}

# === 训练控制 ===
EARLY_STOPPING_PATIENCE = 7      # Stage1: F1 macro 不提升时早停(0=不启用)

# === EMA(指数权重滑动平均,仅 Phase 2 启用)===
EMA_DECAY = 0.999                 # 0.999 = 大约 1000 步的滑动平均
EMA_EVAL = True                   # 每 Phase 2 epoch 评估 EMA,与 regular F1 比较取优
SAVE_BEST_ONLY = True
LOG_INTERVAL = 10

# === Mixup / CutMix(Stage1 关闭 - 避免 val_acc>train_acc 0.08 的反常) ===
MIXUP_ALPHA = 0.0               # 0 关闭
CUTMIX_ALPHA = 0.0              # 0 关闭
MIXUP_PROB = 0.0                # 总概率 0
MIXUP_SWITCH_PROB = 0.5

# === Class Weight(Stage1 关闭 - balanced 5.43x 权重比导致 precision 暴跌) ===
USE_CLASS_WEIGHT = False
CLASS_WEIGHT_MODE = "balanced"  # 保留以便后续 Stage 启用

# === WeightedRandomSampler(E04: 独立于 Class Weight,只换 Sampler) ===
USE_WEIGHTED_SAMPLER = False    # E05: 回滚 E04(E05 单变量 = 关 Noise)

# === 设备 ===
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
