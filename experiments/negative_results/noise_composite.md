# Synthetic Noise Augmentation — Negative / Inconclusive Evidence Archive

> **Negative Evidence Card**
> - **Question**: Does synthetic corruption augmentation (jpeg / blur / motion / gaussian / salt-pepper, alone or combined) improve robustness on the hidden test set?
> - **Hypothesis**: Training-time corruptions simulate real-world degradation → better platform generalization.
> - **Setup**: Five single-noise variants (N1 jpeg, N2 motion_blur, N3 gaussian_blur, N4 gaussian, N5 salt_pepper) on the F1 recipe. Source: `results/noise_ablation_results.json`, configs `configs/N*.yaml`.
> - **Result**: Local deltas vs Noise OFF were tiny (−0.0037 … +0.0021; N4 gaussian highest at 0.9350). **Only Noise OFF ever reached the platform: 0.9077.** Combo (all-on) was never run — it does not exist in any config or log.
> - **Why it looked promising**: textbook robustness training.
> - **Why it failed / stayed inconclusive**: ±0.004 Local differences are below the 499-sample resolution; no submission budget was reserved for the N-series, so the mechanism ("synthetic corruption = distribution shift away from real photos") remains a [HYPOTHESIS].
> - **Evidence strength**: OFF-as-best = ★★★★★ (platform-verified); "noise hurts" as a general claim = ★★ (Local-only).
> - **What we learned**: (a) the biggest win of the project came from *removing* an augmentation; (b) noise effects are non-monotonic and hinge on augmentation-vs-target distribution match; (c) earlier notes claiming "Motion Blur Plat 0.8806" were a naming-confusion hallucination corrected during calibration — that experiment never existed.
> - **Revisit?**: Yes, partially — N4 (gaussian) platform submission is prepared ([future_work F2](../../research/future_work.md)); combo only after N4's verdict.

## 校准后的完整数据（唯一权威表）

| 配置 | Local F1 | Platform F1 | 源 |
| ---- | -------: | ----------: | -- |
| **Noise OFF (F1)** | 0.9329 | **0.9077** | json + 3×交叉 |
| N1 jpeg | 0.9307 | 未测 | noise_ablation_results.json |
| N2 motion_blur | 0.9316 | 未测 | 同上 |
| N3 gaussian_blur | 0.9292 | 未测 | 同上 |
| **N4 gaussian** | **0.9350** | 待提交 | 同上 + oracle json 双源 |
| N5 salt_pepper | 0.9339 | 未测 | json |
| Combo 全开 | 从未运行 | 从未提交 | config 中无此开关 |

> ⚠️ 历史勘误（2026-08-26 复查本档案时发现残留）：本文件旧版表格含"Motion Blur Plat 0.8806"及与 configs 矛盾的 N 编号映射——均为校准前误记，已按上表修正。校准当时只同步了 database/evidence_map/paper 三处，漏掉了本档案，恰是"校准必须全处同步"教训的实证。
