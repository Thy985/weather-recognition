# CLIP 知识

> 主题:OpenAI CLIP 在本任务上的尝试与失败。

## 平台约束 (硬阻断)

- 平台推理环境:**PyTorch 2.x + torchvision**,**无 open_clip**
- 即使 Local 训练成功,部署 = 0 分
- 教训:**任何依赖必须先验证 Plat 可用**

## 尝试 1: CLIP Fine-Tune (失败)

| 项     | 值                                |
| ------ | --------------------------------- |
| 模型   | ViT-B/32 (open_clip)              |
| 方法   | image encoder finetune            |
| Local F1 | 0.9321                          |
| Plat F1 | **❌ 全部 0 (不可部署)**          |

## 尝试 2: CLIP Linear Probe (失败)

| 项     | 值                                |
| ------ | --------------------------------- |
| 模型   | ViT-B/32 冻结 + 4-class head      |
| 方法   | 只训最后一层 Linear               |
| Local F1 | 0.9296                          |
| Plat F1 | **❌ 全部 0 (不可部署)**          |

## 尝试 3: CLIP Oracle Ensemble (理论上最强)

| 项     | 值                                |
| ------ | --------------------------------- |
| 配置   | 5-model CLIP (不同 prompt / scale) |
| Local F1 | 0.988 (理论天花板)              |
| Plat F1 | **❌ 0 (无法部署)**               |

## 教训

1. **Local 性能 ≠ 部署性能**
2. **理论最强 ≠ 实际可用** — CLIP 0.988 Local 在比赛里就是 0 分
3. **平台可用性 > 性能** 是首要原则
4. **依赖审计前置**:任何第三方模型库必须先 `pip install` 验证 + 平台镜像清单确认

详细档案: [experiments/negative_results/clip_undeployable.md](../experiments/negative_results/clip_undeployable.md)

## 可复用的"平台约束检查清单"

- [ ] 模型权重 ≤ 平台上传限制?
- [ ] 所有 import 在平台基础镜像里?
- [ ] 推理不依赖 GPU 之外资源 (大内存 / 磁盘)?
- [ ] 推理时间 ≤ 平台 timeout?
- [ ] 推理 pipeline 与训练一致 (无数据格式转换风险)?

CLIP 在 (1) 失败 (权重上传没问题) + (2) 失败 (open_clip 缺失)。