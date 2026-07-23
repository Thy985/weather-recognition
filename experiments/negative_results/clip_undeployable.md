# CLIP 实验 — 不可部署

## 为什么做
CLIP ViT-B/16 特征强大，期望 Linear Probe 或 Fine-tune 比 EffNet 强。

## 实验设计
- CLIP-FT: Fine-tune 整个 CLIP, 4 类
- CLIP-LP: Frozen features + Linear classifier
- 验证 L2 归一化对 LP 的关键作用 (缺失则 -0.020 F1)

## 观察
- CLIP-FT Local: 0.9321
- CLIP-LP Local: 0.9296
- 都接近 EffNet F1 (0.9329)

## 致命问题
**平台环境没有 `open_clip` 包**。CLIP 模型无法反序列化，ensemble 不可部署。
Oracle 5-model ensemble (含 CLIP) Local ceiling = 0.988 但 Plat 不可用。

## 最终结论
**完全放弃 CLIP 路径**。平台可用性 > Local 性能。这是项目最深刻的教训之一。
