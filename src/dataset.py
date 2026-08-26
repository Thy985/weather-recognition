"""
数据加载与数据增强
- 自定义 Transform:GaussianNoise / SaltPepperNoise / MotionBlur(模拟真实场景噪声)
- get_dataloaders:返回 train/val DataLoader
"""
import io
import random
import numpy as np
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, random_split, Subset, WeightedRandomSampler
from torchvision import datasets, transforms
import torch
import config


# === 自定义 Transform(作用于 PIL Image,必须在 ToTensor 之前) ===

class GaussianNoise:
    """高斯噪声 - 模拟传感器噪声"""

    def __init__(self, std_range=(0, 30), p=0.5):
        self.std_range = std_range
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        std = random.uniform(*self.std_range)
        arr = np.array(img).astype(np.float32)
        noise = np.random.normal(0, std, arr.shape)
        noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy)


class SaltPepperNoise:
    """椒盐噪声 - 模拟传感器坏点"""

    def __init__(self, amount=0.02, p=0.5):
        self.amount = amount
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        arr = np.array(img).copy()
        h, w = arr.shape[:2]
        n = int(self.amount * h * w * 0.5)
        # 盐(白)
        sy = np.random.randint(0, h, n)
        sx = np.random.randint(0, w, n)
        arr[sy, sx, :] = 255
        # 椒(黑)
        py = np.random.randint(0, h, n)
        px = np.random.randint(0, w, n)
        arr[py, px, :] = 0
        return Image.fromarray(arr)


class RandomGaussianBlur:
    """高斯模糊 - 模拟失焦"""

    def __init__(self, radius_range=(1, 3), p=0.2):
        self.radius_range = radius_range
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        radius = random.uniform(*self.radius_range)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))


class RandomJPEGCompression:
    """JPEG 压缩 - 模拟压缩失真"""

    def __init__(self, quality_range=(50, 90), p=0.3):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        q = random.randint(*self.quality_range)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf)


class MotionBlur:
    """运动模糊 - 模拟手抖/物体移动"""

    def __init__(self, length_range=(5, 20), p=0.2):
        self.length_range = length_range
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        length = random.randint(*self.length_range)
        angle = random.uniform(0, 360)
        arr = np.array(img, dtype=np.float64)
        h, w = arr.shape[:2]
        rad = np.radians(angle)
        half_l = length // 2
        result = np.zeros_like(arr)
        count = np.zeros((h, w), dtype=np.float64)
        for i in range(length):
            offset = int(i - half_l)
            sx = int(round(offset * np.cos(rad)))
            sy = int(round(offset * np.sin(rad)))
            x1, y1 = max(0, -sx), max(0, -sy)
            x2, y2 = min(w, w - sx), min(h, h - sy)
            dx1, dy1 = max(0, sx), max(0, sy)
            dx2, dy2 = dx1 + (x2 - x1), dy1 + (y2 - y1)
            if dx2 <= dx1 or dy2 <= dy1:
                continue
            result[dy1:dy2, dx1:dx2] += arr[y1:y2, x1:x2]
            count[dy1:dy2, dx1:dx2] += 1
        count = np.maximum(count, 1)
        result = result / count[..., np.newaxis]
        return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))


# === Transform 组合 ===

def get_train_transforms():
    """训练集增强流水线"""
    aug = config.TRAIN_AUGMENTATIONS
    tfs = []
    if aug.get("random_resized_crop"):
        tfs.append(transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.8, 1.0)))
    if aug.get("random_horizontal_flip"):
        tfs.append(transforms.RandomHorizontalFlip())
    if aug.get("random_rotation"):
        tfs.append(transforms.RandomRotation(aug["random_rotation"]))
    if aug.get("color_jitter"):
        cj = aug["color_jitter"]
        tfs.append(transforms.ColorJitter(
            brightness=cj.get("brightness", 0),
            contrast=cj.get("contrast", 0),
            saturation=cj.get("saturation", 0),
            hue=cj.get("hue", 0),
        ))

    # 噪声增强(支持 enabled_types 子集,用于 N1-N5 noise ablation)
    #   enable=False / enabled_types=[]  →  全部 off
    #   enable=True + enabled_types 缺失  →  全部 5 种(向后兼容 E02/E03)
    #   enable=True + enabled_types=[X]  →  只开 X
    noise = config.NOISE_AUGMENTATION
    if noise.get("enable"):
        _all_types = ["gaussian", "salt_pepper", "blur", "jpeg", "motion_blur"]
        types = set(noise.get("enabled_types", _all_types))
        p = noise.get("probability", 0.5)
        if "gaussian" in types:
            tfs.append(GaussianNoise(std_range=noise["gaussian_std_range"], p=p))
        if "salt_pepper" in types:
            tfs.append(SaltPepperNoise(amount=noise["salt_pepper_amount"], p=p))
        if "blur" in types:
            tfs.append(RandomGaussianBlur(
                radius_range=(1, noise.get("blur_radius", 2)),
                p=noise.get("blur_prob", 0.2),
            ))
        if "jpeg" in types:
            tfs.append(RandomJPEGCompression(p=p * 0.6))
        if "motion_blur" in types:
            tfs.append(MotionBlur(
                length_range=(5, noise.get("motion_blur_length", 15)),
                p=noise.get("motion_blur_prob", 0.2),
            ))

    tfs.append(transforms.ToTensor())
    tfs.append(transforms.Normalize(mean=config.IMG_MEAN, std=config.IMG_STD))
    return transforms.Compose(tfs)


def get_val_transforms():
    """验证/测试集:仅 resize + 标准化(无增强)"""
    return transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE + 32),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMG_MEAN, std=config.IMG_STD),
    ])


def compute_class_weights(targets, mode="balanced"):
    """根据训练集各类频率计算权重
    - balanced: weight = N / (n_classes * count_c)  (sklearn 标准)
    - sqrt:     weight = 1 / sqrt(count_c), 归一化到均值 1
    - effective: weight = (1 - beta^c) / (1 - beta), beta=0.999
    """
    targets = np.asarray(targets)
    classes, counts = np.unique(targets, return_counts=True)
    n_classes = len(classes)
    if mode == "balanced":
        w = len(targets) / (n_classes * counts)
    elif mode == "sqrt":
        w = 1.0 / np.sqrt(counts)
        w = w / w.mean()
    elif mode == "effective":
        beta = 0.999
        w = (1.0 - np.power(beta, counts)) / (1.0 - beta)
        w = w / w.mean()
    else:
        raise ValueError(f"未知 mode: {mode}")
    weight_tensor = torch.zeros(n_classes, dtype=torch.float32)
    for c, wi in zip(classes, w):
        weight_tensor[c] = wi
    return weight_tensor


def get_dataloaders():
    """
    返回 (train_loader, val_loader, class_to_idx, class_names, class_weights)
    同一目录创建两次 Dataset(train/val transform 不同),然后随机切分
    """
    if not config.TRAIN_DIR.exists():
        raise FileNotFoundError(
            f"训练目录不存在: {config.TRAIN_DIR}\n"
            f"请将 train.zip 解压到该目录,结构应为 {config.TRAIN_DIR}/{{class}}/*.jpg"
        )

    train_tf = get_train_transforms()
    val_tf = get_val_transforms()

    train_set = datasets.ImageFolder(root=str(config.TRAIN_DIR), transform=train_tf)
    val_set = datasets.ImageFolder(root=str(config.TRAIN_DIR), transform=val_tf)

    n_total = len(train_set)
    n_val = int(n_total * config.VAL_RATIO)
    n_train = n_total - n_val

    # 修复 val 污染 bug:
    #   旧逻辑:val_split = random_split(train_set, ...) → val_loader 加载时调用 train_set[i]
    #          → 应用 train_tf(带噪声/增强),导致训练时"验证"实际在污染数据上评估
    #   修复:用同一组 randperm indices,train_split 走 train_set(train_tf),
    #                                val_split   走 val_set(val_tf,无噪声/增强)
    #   等价于"两次 random_split 共享一个 generator"(random_split 内部就是 randperm)
    g = torch.Generator().manual_seed(config.SEED)
    perm = torch.randperm(n_total, generator=g)
    train_split = Subset(train_set, perm[:n_train].tolist())
    val_split = Subset(val_set, perm[n_train:].tolist())  # 关键:val_set → val_tf

    if config.USE_WEIGHTED_SAMPLER:
        # E04: 用 WeightedRandomSampler 替换 shuffle,1/count 平衡采样
        train_targets = [train_set.targets[i] for i in train_split.indices]
        counts = np.bincount(train_targets, minlength=config.NUM_CLASSES)
        sample_weights = 1.0 / np.maximum(counts[train_targets], 1)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_targets),
            replacement=True,
        )
        train_loader = DataLoader(
            train_split, batch_size=config.BATCH_SIZE, sampler=sampler,
            num_workers=config.NUM_WORKERS, pin_memory=False,
        )
        print(f"[data] WeightedRandomSampler: 1/count weights, counts={counts.tolist()}")
    else:
        train_loader = DataLoader(
            train_split, batch_size=config.BATCH_SIZE, shuffle=True,
            num_workers=config.NUM_WORKERS, pin_memory=False,
        )
    val_loader = DataLoader(
        val_split, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=False,
    )

    if config.USE_CLASS_WEIGHT:
        train_targets = [train_set.targets[i] for i in train_split.indices]
        class_weights = compute_class_weights(train_targets, mode=config.CLASS_WEIGHT_MODE)
    else:
        class_weights = None

    print(f"[data] root: {config.TRAIN_DIR}")
    print(f"[data] classes: {train_set.classes}  →  class_to_idx: {train_set.class_to_idx}")
    print(f"[data] total={n_total}  train={n_train}  val={n_val}")
    if class_weights is not None:
        print(f"[data] class_weights: {[round(w, 3) for w in class_weights.tolist()]}  mode={config.CLASS_WEIGHT_MODE}")

    return train_loader, val_loader, train_set.class_to_idx, train_set.classes, class_weights


if __name__ == "__main__":
    tl, vl, c2i, cn = get_dataloaders()
    x, y = next(iter(tl))
    print(f"[sanity] batch: x={tuple(x.shape)}  y={tuple(y.shape)}")
