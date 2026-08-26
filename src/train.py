"""
训练入口 - 两阶段迁移学习
  Phase 1: 冻结 backbone,仅训练分类头 (10 epochs, lr=1e-3)
  Phase 2: 解冻,微调整网 (20 epochs, lr=1e-4)
"""
import json
import time
import copy
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import classification_report, f1_score

import config
from dataset import get_dataloaders
from model import create_model

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# === Mixup / CutMix 数据增强 ===

def mixup_data(x, y, alpha=0.4):
    """Mixup: x_mixed = lam * x + (1-lam) * x[perm]
    返回 (x_mixed, y_a, y_b, lam)
    """
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    perm = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1.0 - lam) * x[perm], y, y[perm], lam


def cutmix_data(x, y, alpha=1.0):
    """CutMix: 在 x 上贴一个 x[perm] 的随机矩形
    返回 (x_mixed, y_a, y_b, lam),其中 lam 按实际裁剪面积比
    """
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    perm = torch.randperm(x.size(0), device=x.device)
    _, _, H, W = x.shape
    cut_rat = float(np.sqrt(1.0 - lam))
    cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
    cx, cy = np.random.randint(W), np.random.randint(H)
    bbx1, bby1 = np.clip(cx - cut_w // 2, 0, W), np.clip(cy - cut_h // 2, 0, H)
    bbx2, bby2 = np.clip(cx + cut_w // 2, 0, W), np.clip(cy + cut_h // 2, 0, H)
    x_mixed = x.clone()
    x_mixed[:, :, bby1:bby2, bbx1:bbx2] = x[perm, :, bby1:bby2, bbx1:bbx2]
    lam = 1.0 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    return x_mixed, y, y[perm], lam


def soft_ce_loss(logits, y_a, y_b, lam, weight=None):
    """软标签交叉熵(支持 class_weight):lam * CE(a) + (1-lam) * CE(b)"""
    return lam * nn.functional.cross_entropy(logits, y_a, weight=weight) + \
           (1.0 - lam) * nn.functional.cross_entropy(logits, y_b, weight=weight)


class EMA:
    """指数权重滑动平均(包含 BN buffers)"""
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()

    @torch.no_grad()
    def f1_score(self, model, loader, device):
        """在 EMA 权重下评估 val F1,期间临时切换权重后还原"""
        backup = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        model.eval()
        all_pred, all_true = [], []
        for x, y in loader:
            x = x.to(device)
            all_pred.extend(model(x).argmax(1).cpu().numpy())
            all_true.extend(y.numpy())
        f1 = f1_score(all_true, all_pred, average="macro", zero_division=0)
        model.load_state_dict(backup)
        return f1


class Trainer:
    def __init__(self):
        torch.manual_seed(config.SEED)
        np.random.seed(config.SEED)

        self.device = config.DEVICE
        print(f"[device] {self.device}")
        if self.device.type == "cuda":
            print(f"[device] GPU: {torch.cuda.get_device_name(0)}")

        self.train_loader, self.val_loader, self.class_to_idx, self.class_names, self.class_weights = get_dataloaders()

        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_f1": []}
        self.best_val_f1 = 0.0
        self.best_wts = None
        self.epochs_no_improve = 0

    def _train_one_epoch(self, model, loader, criterion, optimizer):
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        use_mix = config.MIXUP_PROB > 0 and (config.MIXUP_ALPHA > 0 or config.CUTMIX_ALPHA > 0)
        weight = self.class_weights.to(self.device) if self.class_weights is not None else None
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            optimizer.zero_grad()
            if use_mix and np.random.rand() < config.MIXUP_PROB:
                # 二选一:Mixup or CutMix
                if np.random.rand() < config.MIXUP_SWITCH_PROB and config.MIXUP_ALPHA > 0:
                    x_m, y_a, y_b, lam = mixup_data(x, y, config.MIXUP_ALPHA)
                elif config.CUTMIX_ALPHA > 0:
                    x_m, y_a, y_b, lam = cutmix_data(x, y, config.CUTMIX_ALPHA)
                else:
                    x_m, y_a, y_b, lam = x, y, y, 1.0
                out = model(x_m)
                loss = soft_ce_loss(out, y_a, y_b, lam, weight=weight)
            else:
                out = model(x)
                loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * x.size(0)
            # mixup 时 argmax 对 y_a 不完全准确,但作为 train_acc 估计可接受
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
        return run_loss / total, correct / total

    @torch.no_grad()
    def _validate(self, model, loader, criterion):
        model.eval()
        run_loss, correct, total = 0.0, 0, 0
        all_pred, all_true = [], []
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            out = model(x)
            run_loss += criterion(out, y).item() * x.size(0)
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            total += x.size(0)
            all_pred.extend(pred.cpu().numpy())
            all_true.extend(y.cpu().numpy())
        f1m = f1_score(all_true, all_pred, average="macro", zero_division=0)
        return run_loss / total, correct / total, f1m

    def train_phase(self, model, phase, num_epochs, lr):
        title = "冻结 Backbone (Phase 1)" if phase == 1 else "微调整网 (Phase 2)"
        print(f"\n{'='*60}\nPhase {phase}: {title}\n  lr={lr}  epochs={num_epochs}\n{'='*60}")

        if phase == 1:
            model.freeze_backbone()
        else:
            model.unfreeze_backbone()
        model.to(self.device)

        optimizer = optim.AdamW(
            model.get_trainable_params(phase),
            lr=lr,
            weight_decay=config.WEIGHT_DECAY,
        )
        scheduler = StepLR(
            optimizer,
            step_size=config.SCHEDULER_STEP_SIZE,
            gamma=config.SCHEDULER_GAMMA,
        )
        weight = self.class_weights.to(self.device) if self.class_weights is not None else None
        criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=config.LABEL_SMOOTHING)

        ema = EMA(model, decay=config.EMA_DECAY) if (phase == 2 and config.EMA_EVAL) else None

        for epoch in range(1, num_epochs + 1):
            t0 = time.time()
            tl, ta = self._train_one_epoch(model, self.train_loader, criterion, optimizer)
            vl, va, vf = self._validate(model, self.val_loader, criterion)
            scheduler.step()

            ema_f1 = 0.0
            if ema is not None:
                ema.update(model)
                ema_f1 = ema.f1_score(model, self.val_loader, self.device)

            best_f1_epoch = max(vf, ema_f1)
            if best_f1_epoch > self.best_val_f1:
                self.best_val_f1 = best_f1_epoch
                if ema_f1 > vf:
                    self.best_wts = copy.deepcopy(ema.shadow)
                else:
                    self.best_wts = copy.deepcopy(model.state_dict())
                self.epochs_no_improve = 0
            else:
                self.epochs_no_improve += 1

            self.history["train_loss"].append(tl)
            self.history["train_acc"].append(ta)
            self.history["val_loss"].append(vl)
            self.history["val_acc"].append(va)
            self.history["val_f1"].append(vf)

            tag = " * best" if vf >= self.best_val_f1 else ""
            print(f"  Epoch {epoch:>2}/{num_epochs}  "
                  f"({time.time()-t0:>4.0f}s)  "
                  f"loss={tl:.4f}  acc={ta:.4f}  "
                  f"val_loss={vl:.4f}  val_acc={va:.4f}  val_f1={vf:.4f}{tag}")

            if config.EARLY_STOPPING_PATIENCE > 0 and self.epochs_no_improve >= config.EARLY_STOPPING_PATIENCE:
                print(f"  [early stop] F1 未提升 {self.epochs_no_improve} epochs,提前停止")
                break

        return model

    @torch.no_grad()
    def final_report(self, model):
        model.eval()
        y_true, y_pred = [], []
        for x, y in self.val_loader:
            x = x.to(self.device)
            pred = model(x).argmax(1).cpu().numpy()
            y_pred.extend(pred)
            y_true.extend(y.numpy())
        f1m = f1_score(y_true, y_pred, average="macro")
        print(f"\n[final] F1 macro = {f1m:.4f}   best_val_f1 = {self.best_val_f1:.4f}")
        print(classification_report(y_true, y_pred, target_names=self.class_names, digits=4))
        return f1m

    def save_artifacts(self):
        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

        ckpt_path = config.MODEL_DIR / f"best_{config.MODEL_NAME}_weather.pth"
        torch.save({
            "model_state_dict": self.best_wts,
            "model_name": config.MODEL_NAME,
            "num_classes": config.NUM_CLASSES,
            "class_names": self.class_names,
            "class_to_idx": self.class_to_idx,
            "best_val_acc": self.best_val_f1,
            "img_mean": config.IMG_MEAN,
            "img_std": config.IMG_STD,
            "image_size": config.IMAGE_SIZE,
        }, ckpt_path)
        print(f"\n[save] checkpoint → {ckpt_path}")

        hist_path = config.MODEL_DIR / "training_history.json"
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2, ensure_ascii=False)
        print(f"[save] history    → {hist_path}")

        if HAS_MPL:
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
            a1.plot(self.history["train_loss"], label="train")
            a1.plot(self.history["val_loss"], label="val")
            a1.set_title("Loss"); a1.set_xlabel("epoch"); a1.legend(); a1.grid(True)
            a2.plot(self.history["train_acc"], label="train")
            a2.plot(self.history["val_acc"], label="val")
            a2.set_title("Accuracy"); a2.set_xlabel("epoch"); a2.legend(); a2.grid(True)
            plt.tight_layout()
            curve_path = config.MODEL_DIR / "training_curves.png"
            plt.savefig(curve_path, dpi=120)
            plt.close()
            print(f"[save] curves     → {curve_path}")

    def copy_to_results(self):
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        src = config.MODEL_DIR / f"best_{config.MODEL_NAME}_weather.pth"
        dst = config.RESULTS_DIR / "model_sample.pth"
        shutil.copy2(src, dst)
        print(f"[copy] {src.name} → results/model_sample.pth")


def main():
    print("="*60)
    print(f" 天气图像四分类训练")
    print(f" model={config.MODEL_NAME}  pretrained={config.PRETRAINED}")
    print(f" epochs: P1={config.NUM_EPOCHS_PHASE1} + P2={config.NUM_EPOCHS_PHASE2}")
    print("="*60)

    trainer = Trainer()

    model = create_model(phase=1)
    model = trainer.train_phase(
        model, phase=1,
        num_epochs=config.NUM_EPOCHS_PHASE1,
        lr=config.LEARNING_RATE_PHASE1,
    )

    model = trainer.train_phase(
        model, phase=2,
        num_epochs=config.NUM_EPOCHS_PHASE2,
        lr=config.LEARNING_RATE_PHASE2,
    )

    model.load_state_dict(trainer.best_wts)
    trainer.final_report(model)
    trainer.save_artifacts()
    trainer.copy_to_results()

    print("\n" + "="*60)
    print(f" [done] best_val_f1={trainer.best_val_f1:.4f}")
    print("="*60)


if __name__ == "__main__":
    main()
