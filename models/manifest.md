# Models Manifest (权重清单)

> `models/` 目录下所有 `.pth` 权重文件的索引表。生成时间 2026-06-27。

## 当前目录

- 总计: 19 个 `.pth` 权重文件 + 9 个训练历史 JSON + 6 个训练曲线 PNG + 2 个训练 log
- 总大小: ~1.7 GB (含 2 个 600MB 的 CLIP 权重)

## 主力权重 (Platform Champion)

| 文件名 | 大小 | 模型 | Local F1 | Plat F1 | 状态 |
| ------ | ---- | ---- | -------- | ------- | ---- |
| `best_efficientnet_b0_weather_F1.pth` | 15.6 MB | EffNet-B0 (F1) | 0.9329 | **0.9077** | 🏆 单模型冠军 |
| `best_resnet50_weather.pth` | 90.0 MB | ResNet50 (ABL0) | 0.9017 | — | 🏆 集成伙伴 |

## 集成配置 (`main.py` 加载)

```
F1 (15.6 MB) + RN50 (90.0 MB)  →  Plat 0.9137 🏆
权重: 0.7 * F1 + 0.3 * RN50 (logit average + h-flip TTA)
```

## 实验历史权重

| 文件名 | 实验 | 大小 | Local F1 | Plat F1 | 备注 |
| ------ | ---- | ---- | -------- | ------- | ---- |
| `best_resnet50_weather.pth` | E01 / ABL0 | 90 MB | 0.9017 | 0.8907 | Baseline (集成伙伴) |
| `best_resnet50_weather_ABL0_backup.pth` | ABL0 备份 | 90 MB | — | — | 旧权重备份 |
| `best_resnet50_weather_ABL1_FAILED.pth` | ABL1 | 90 MB | — | — | 失败: 2-stage freeze→unfreeze (RN50) |
| `best_resnet50_weather_ABL2_FAILED.pth` | ABL2 | 90 MB | — | — | 失败: 2-stage 变体 |
| `best_efficientnet_b0_weather_Stage3A.pth` | Stage 3A | 15.6 MB | — | — | Backbone 切换中间态 |
| `best_efficientnet_b0_weather_E03.pth` | E03 | 15.6 MB | 0.9059 | (未测) | Full FT straight |
| `best_efficientnet_b0_weather_E04_FAILED.pth` | E04 | 15.6 MB | — | — | 失败: WeightedRandomSampler |
| `best_efficientnet_b0_weather.pth` | (当前 config) | 15.6 MB | — | — | 当前默认 (等同 F1) |
| `best_efficientnet_b0_weather_F1.pth` | **F1** | 15.6 MB | **0.9329** | **0.9077** | **冠军单模型** |
| `best_efficientnet_b0_weather_F1_backup.pth` | F1 备份 | 15.6 MB | — | — | F1 训练时备份 |
| `best_efficientnet_b0_weather_N1_jpeg.pth` | N1 | 15.6 MB | 0.9307 | (未测) | jpeg 噪声 |
| `best_efficientnet_b0_weather_N2_motion_blur.pth` | N2 | 15.6 MB | 0.9316 | (未测) | motion blur |
| `best_efficientnet_b0_weather_N3_gaussian_blur.pth` | N3 | 15.6 MB | 0.9292 | (未测) | gaussian blur |
| `best_efficientnet_b0_weather_N4_gaussian.pth` | N4 | 15.6 MB | **0.9350** | (未测) | gaussian noise (Local 最高) |
| `best_efficientnet_b0_weather_N5_salt_pepper.pth` | N5 | 15.6 MB | 0.9339 | (未测) | salt-pepper |
| `best_vit_b_16_weather_CLIP_FT.pth` | CLIP-FT | 571 MB | 0.9321 | ❌ | 平台无 open_clip |
| `clip_linear_probe.pth` | CLIP-LP | 571 MB | 0.9296 | ❌ | Linear Probe,平台不可部署 |
| `clip_features_train.pt` | CLIP feat | 10 MB | — | — | 缓存特征 (Linear Probe 用) |
| `baseline_pre_stage1.pth` | 早期 | 90 MB | — | — | 迁移前权重 |
| `Stage1.5_final.pth` | Stage1.5 | 90 MB | — | — | 中间产物 |
| `v1.0_ema_f1_0.9017.pth` | v1.0 | 90 MB | 0.9017 | — | 早期 EMA 训练 |
| `best_resnet18_weather.pth` | RN18 (新) | 42.7 MB | 0.9228 | 0.8956 (集成) | ENS3 失败方案 |
| `smoke_test.pth` | smoke | 15.6 MB | — | — | 冒烟测试产物 |

## 训练曲线 & 历史

每个实验配对文件:
- `training_curves_<exp>.png` — 训练 loss + val F1 曲线
- `training_history_<exp>.json` — 每 epoch 数值历史

| 实验 | 曲线 PNG | 历史 JSON | log |
| ---- | -------- | --------- | --- |
| F1 (主) | `training_curves.png` | `training_history.json` | — |
| F2 (256) | — | — | `train_F2_256.log` |
| N1 jpeg | `training_curves_N1_jpeg.png` | `training_history_N1_jpeg.json` | — |
| N2 motion_blur | `training_curves_N2_motion_blur.png` | `training_history_N2_motion_blur.json` | — |
| N3 blur | `training_curves_N3_gaussian_blur.png` | `training_history_N3_gaussian_blur.json` | — |
| N4 gaussian | `training_curves_N4_gaussian.png` | `training_history_N4_gaussian.json` | — |
| N5 salt_pepper | `training_curves_N5_salt_pepper.png` | `training_history_N5_salt_pepper.json` | — |
| RN18 (新) | — | `training_history_resnet18.json` | `train_resnet18.log` |

## 命名约定

```
best_{model}_{recipe}[_modifier].pth
```

| 后缀 | 含义 |
| ---- | ---- |
| `_backup` | 同 recipe 的早期版本备份 |
| `_FAILED` | 该实验失败,留作纪念 (不在生产使用) |
| `_N{1-5}_{type}` | 噪声消融实验编号 + 类型 |

## 清理建议

- `_FAILED` 权重共 4 个 (~226 MB):**可删除**(已记录失败原因于 `experiments/negative_results/`)
- `_backup` 权重共 1 个 (F1):保留作为安全网
- `clip_features_train.pt` (10 MB):如不重用 CLIP-LP 可删
- `baseline_pre_stage1.pth` / `Stage1.5_final.pth`:中间产物,可删

## 平台提交时

```bash
# 复制冠军权重到 results/
cp models/best_efficientnet_b0_weather_F1.pth results/model_sample.pth
cp models/best_resnet50_weather.pth results/model_sample_resnet50.pth
```

## 权重版本说明

- 当前 `best_efficientnet_b0_weather.pth` 与 `best_efficientnet_b0_weather_F1.pth` 内容相同 (都是 F1 配方)
- 改名只是为了方便识别当前默认