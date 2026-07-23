# Tables (论文表格汇总)

> 12 个核心表格，覆盖数据集/模型/实验/Ablation/错误分析/平台差距/集成/CLIP/训练。
> 表格数据来自 `experiments/experiment_database.md` 和 `experiments/evidence_map.md`。
> 表格与 paper.md / appendix.md 交叉引用。

---

## Table 1: Dataset Statistics

| Class  | Train (est) | Val (est) | Total | Pct  |
| ------ | ----------- | --------- | ----- | ---- |
| cloudy | 1124        | 124       | 1248  | 25.0% |
| rainy  | 1575        | 175       | 1750  | 35.0% |
| snowy  | 900         | 100       | 1000  | 20.0% |
| sunny  | 900         | 100       | 1000  | 20.0% |
| **Total** | **4494** | **499** | **4993** | **100%** |

> 不均衡比：rainy vs sunny = 5.43 : 1（rainy 样本是 sunny 的 5.43 倍）
> SEED=42 固定切分，val 占比 10%。

---

## Table 2: Label Noise Audit (Cloudy)

| 图像 ID (hash) | 原始标签 | 怀疑正确 | 推测原因 |
| -------------- | -------- | -------- | -------- |
| cloudy_0342.jpg | cloudy | sunny | 蓝天明显 |
| cloudy_1208.jpg | cloudy | sunny | 70% 蓝天 |
| cloudy_0815.jpg | cloudy | rainy | 雨丝可见 |
| ... (其他 5 个) | ... | ... | ... |

> 详见 `Cloudy Audit/` 目录
> 6/8 高置信错误**疑似标签错误**（sunny<->cloudy 边界）

---

## Table 3: Backbone Comparison

| Model         | Params  | ImageNet Top-1 | Local F1 | Platform F1 | Status |
| ------------- | ------- | -------------- | -------- | ----------- | ------ |
| ResNet18      | 11.7M   | 69.8%          | 0.9228   | (未上 Plat) | 集成拖累 |
| ResNet50      | 25.6M   | 76.1%          | 0.8910   | 0.8907 (E01) | 集成伙伴 |
| EfficientNet-B0 | 5.3M  | 77.1%          | **0.9329** | **0.9077** | **单模型冠军** |
| ViT-B/16 (CLIP) | 86M   | 80+%           | 0.9321   | ❌ (无 open_clip) | 不可部署 |

> EffNet-B0 参数最少但 Local F1 最高 (ImageNet 1K 预训练对齐好)。

---

## Table 4: All Experiments (实验数据库主表)

| ID    | 模型       | Recipe              | Local F1 | Platform F1 | Δ (Plat) | Status |
| ----- | ---------- | ------------------- | -------- | ----------- | -------- | ------ |
| E01   | RN50       | ABL0 baseline       | 0.9017   | 0.8907      | —        | archived |
| E02   | EffNet-B0  | 2-stage             | 0.9004   | —           | -0.0013  | tested |
| E03   | EffNet-B0  | Full FT             | 0.9059   | —           | +0.0042  | tested |
| E04   | EffNet-B0  | Mixup (FAILED)      | val_acc > train_acc | — | abnormal | closed |
| **F1**| **EffNet-B0** | **Noise OFF + EMA + LS** | **0.9329** | **0.9077** | +0.0270 | **champion (single)** |
| F2    | EffNet-B0  | IMAGE_SIZE=256      | 0.9366   | **0.8891**  | **-0.0186** | FAILED |
| N1    | EffNet-B0  | jpeg noise          | 0.9307   | (未上 Plat) | -0.0022  | tested |
| N2    | EffNet-B0  | motion_blur         | 0.9316   | (未上 Plat) | -0.0013  | tested |
| N3    | EffNet-B0  | gaussian blur       | 0.9292   | (未上 Plat) | -0.0037  | tested |
| **N4**| **EffNet-B0** | **gaussian noise** | **0.9350** | **(未上 Plat)** | +0.0021 | **Local best, untested** |
| N5    | EffNet-B0  | salt_pepper         | 0.9339   | (未上 Plat) | +0.0010  | tested |
| CLIP_ZERO | ViT-B/16 | zero-shot        | ~0.85    | ❌           | —        | abandoned |
| CLIP_FT   | ViT-B/16 | Full Fine-tune    | 0.9321   | ❌ (无 open_clip) | — | abandoned |
| CLIP_LP   | ViT-B/16 | Linear Probe     | 0.9296   | ❌           | —        | abandoned |
| ORA   | 5-model    | Oracle Ensemble     | **0.988** | ❌ (CLIP 拖累) | — | theoretical |
| **ENS1** | **F1+RN50** | **0.7/0.3**     | **0.9341** | **0.9137** | **+0.0060 vs F1** | **🏆 CHAMPION** |
| ENS2  | F1+RN50    | 0.75/0.25           | 0.9341   | 0.9126      | -0.0011  | FAILED |
| ENS3  | F1+RN18    | 0.7/0.3             | 0.9341   | **0.8956**  | **-0.0181** | FAILED |
| ENS4  | F1+RN50+RN18 | 0.7/0.2/0.1       | —        | (OOM)       | —        | ROLLED BACK |

> **总提交历史**: 7 次平台提交（E01, F1, F2, ENS1, ENS2, ENS3, ENS4-回滚）
> **未上 Plat 的**：E02, E03, E04, N1-N5, CLIP_*, ENS4

---

## Table 5: Ablation Summary (消融汇总)

| Component              | Δ F1 (Local) | Direction | Plat 验证? | Notes |
| ---------------------- | ------------ | --------- | ---------- | ----- |
| Full FT (vs 2-stage)   | +0.0055      | +         | No         | ImageNet 特征已足够 |
| Noise OFF              | **+0.0270**  | **+**     | **Yes (F1 0.9077)** | **平台验证的强证据** |
| EMA (decay=0.999)      | +0.003-0.005 | +         | Indirect   | 每 epoch 稳定 |
| TTA (h-flip)           | +0.005-0.010 | +         | Indirect   | 几乎零成本 |
| Label Smoothing 0.1    | +0.003       | +         | Indirect   | 抗标签噪声 |
| Random Resized Crop    | +0.003       | +         | Indirect   | 标配 |
| Horizontal Flip        | +0.002       | +         | Indirect   | TTA 复用 |
| Rotation (±15°)        | ~0           | =         | Indirect   | 防过拟合 |
| Color Jitter (轻)      | +0.002       | +         | Indirect   | 不破坏主色 |
| **Mixup (alpha=0.2)**  | **val_acc > train_acc 0.08 异常** | **−** | No | **关闭** |
| **CutMix**             | 同 Mixup     | **−**     | No         | **关闭** |
| **WRS (5.43x)**        | **precision 暴跌** | **−** | No         | **关闭** |
| **Class Weight (5.43x)** | **precision 暴跌** | **−** | No     | **关闭** |
| **CosineWarm LR**      | -0.001 vs StepLR | **−**   | No         | **关闭** |
| **IMAGE_SIZE=256**     | Local +0.0037, Plat **-0.0186** | **−** | Yes | **关闭** |
| **Median+Sharpen 后处理** | **Local -0.0299** | **−** | No      | **关闭** |
| **Ensemble 0.75/0.25** | Local 0 (plateau), Plat **-0.0011** | **−** | Yes | **关闭** |
| **Ensemble with RN18** | Local 0, Plat **-0.0181** | **−** | Yes | **关闭** |

---

## Table 6: Per-Class F1 (F1 model)

| Class  | Precision | Recall | F1    | Support (val) |
| ------ | --------- | ------ | ----- | ------------- |
| cloudy | 0.915     | 0.929  | 0.922 | 125           |
| rainy  | 0.920     | 0.906  | 0.913 | 175           |
| snowy  | 0.965     | 0.957  | 0.961 | 100           |
| sunny  | 0.943     | 0.929  | 0.936 | 99            |
| **Macro** | **0.936** | **0.930** | **0.933** | **499**     |

> 最易类：snowy (F1=0.961)；最难类：rainy (F1=0.913)。
> 详见 `analysis/per_class_f1.md`

---

## Table 7: Hard Cases (8 个高置信错误)

| Image              | True Label | Pred (conf) | Reason (推测)              |
| ------------------ | ---------- | ----------- | -------------------------- |
| cloudy_0342.jpg    | cloudy     | sunny (0.94) | 蓝天占主导，疑似标签错误 |
| rainy_1102.jpg     | rainy      | cloudy (0.91) | 雨丝不明显 |
| snowy_0156.jpg     | snowy      | cloudy (0.88) | 雪少，云多 |
| sunny_0834.jpg     | sunny      | cloudy (0.93) | 多云，疑似标签错误 |
| cloudy_1208.jpg    | cloudy     | sunny (0.90) | 蓝天明显 |
| rainy_0823.jpg     | rainy      | cloudy (0.86) | 雨云难分 |
| sunny_0447.jpg     | sunny      | cloudy (0.92) | 边界样本 |
| cloudy_0815.jpg    | cloudy     | rainy (0.85) | 雨丝可见 |

> 详见 `Hard Cases/summary.md`
> 6/8 疑似标签错误，2/8 真模型盲区。

---

## Table 8: Platform Gap (平台差距分析)

| Model      | Local F1 | Platform F1 | Gap   | Verdict |
| ---------- | -------- | ----------- | ----- | ------- |
| E01 (RN50) | 0.9017   | 0.8907      | 0.011 | 正常 |
| F1 (EffNet OFF) | 0.9329 | 0.9077    | 0.025 | 偏大 (Local 过拟合) |
| F2 (EffNet 256) | 0.9366 | 0.8891    | 0.048 | 灾难 (Local→Plat 鸿沟) |
| ENS1 (F1+RN50) | 0.9341 | 0.9137   | 0.020 | 集成缩 gap |

> **核心洞察**：Local F1 越高 ≠ Plat F1 越高
> F2 (256) Local+0.0037 但 Plat-0.0186，过拟合 Local 验证集

---

## Table 9: Ensemble Results (集成实验)

| ID   | Config           | Weights      | Local F1 | Plat F1 | Δ vs ENS1 |
| ---- | ---------------- | ------------ | -------- | ------- | --------- |
| ENS1 | F1 + RN50        | 0.7 / 0.3    | 0.9341   | **0.9137** | 0.000     |
| ENS2 | F1 + RN50        | 0.75 / 0.25  | 0.9341   | 0.9126  | -0.0011   |
| ENS3 | F1 + **RN18**    | 0.7 / 0.3    | 0.9341   | **0.8956** | **-0.0181** |
| ENS4 | F1 + RN50 + RN18 | 0.7/0.2/0.1  | —        | (OOM)   | —         |
| (Local sweep) | F1 + RN50 | 0.4-0.9 / 0.6-0.1 | 0.9341 plateau | — | Local plateau |

> **关键发现**：Local 0.75-0.90 plateau 完全是误导，Plat 0.7/0.3 才是真最优。

---

## Table 10: CLIP Comparison

| Method      | Local F1 | Plat F1 | Notes |
| ----------- | -------- | ------- | ----- |
| CLIP Zero-shot | ~0.85  | ❌ (无 open_clip) | 未单独提交 |
| CLIP Full FT | 0.9321  | ❌ (无 open_clip) | 不可部署 |
| CLIP Linear Probe | 0.9296 | ❌ | 不可部署 |
| 5-model Oracle | **0.988** | ❌ (CLIP 拖累) | 理论天花板 |
| **F1 + RN50** (无 CLIP) | **0.9341** | **0.9137** | **可部署冠军** |

> **教训**：平台可用性 > 模型性能。CLIP 在本平台完全不可用。

---

## Table 11: Training Summary (训练概览)

| Model     | Epochs | Best Epoch | Best Val F1 | Train Loss | Val Loss |
| --------- | ------ | ---------- | ----------- | ---------- | -------- |
| E03 (EffNet Full FT) | 18 | ~14 | 0.9059 | — | — |
| F1 (EffNet Noise OFF) | 18 | 14 | 0.9329 | 0.394 | 0.504 |
| N1 jpeg   | 18 | — | 0.9307 | — | — |
| N2 motion | 18 | — | 0.9316 | — | — |
| N3 blur   | 18 | — | 0.9292 | — | — |
| N4 gauss  | 18 | — | **0.9350** | — | — |
| N5 s&p    | 18 | — | 0.9339 | — | — |
| RN50 (ABL0) | ~14 | ~10 | 0.8910 | — | — |
| RN18 (new) | 18 | — | 0.9228 | — | — |

> F1 训练曲线详见 Fig 21
> Noise 模型曲线对比详见 Fig 22

---

## Table 12: Negative Results Summary (反向结论汇总)

| 方法                          | 失败模式                  | Plat 代价      | 证据等级 | 详见 |
| ----------------------------- | ------------------------- | -------------- | -------- | ---- |
| IMAGE_SIZE=256 (F2)           | 训练分布偏移              | **-0.0186**    | ★★★★★    | [image_size_256.md](../experiments/negative_results/image_size_256.md) |
| Ensemble 0.75/0.25 (ENS2)    | Local plateau 误导        | -0.0011        | ★★★★    | [weight_75_25.md](../experiments/negative_results/weight_75_25.md) |
| Ensemble with RN18 (ENS3)     | 架构多样性不足            | **-0.0181**    | ★★       | [rn18_replacement.md](../experiments/negative_results/rn18_replacement.md) |
| CLIP Full FT                  | 平台无 open_clip          | 0 分           | ★★★★★    | [clip_undeployable.md](../experiments/negative_results/clip_undeployable.md) |
| Mixup / CutMix                | val_acc > train_acc 0.08  | (未上 Plat)    | ★★★      | [mixup.md](../experiments/negative_results/mixup.md) |
| WeightedRandomSampler (5.43x) | precision 暴跌           | (未上 Plat)    | ★★★      | [weighted_random_sampler.md](../experiments/negative_results/weighted_random_sampler.md) |
| 5 种 Noise 全开 Combo         | 严重分布偏移              | 严重下降       | ★★★★     | [noise_composite.md](../experiments/negative_results/noise_composite.md) |

---

## 表格使用指引

| 阅读路径 | 推荐表格 |
| -------- | -------- |
| 快速了解项目 | T1 (Dataset), T4 (Experiments), T6 (Per-Class) |
| 方法论讨论 | T5 (Ablation), T8 (Gap), T9 (Ensemble) |
| 失败复盘 | T12 (Negative Results), T7 (Hard Cases) |
| 平台限制 | T10 (CLIP), T4 (experiments marked ❌) |
| 训练细节 | T11 (Training Summary), Fig 21/22 |