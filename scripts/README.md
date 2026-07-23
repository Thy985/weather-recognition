# Scripts

本目录存放项目的**工具/分析/实验脚本**。每个脚本通过文件头部的 sys.path 注入访问根目录的核心模块（`config.py`, `dataset.py`, `model.py`, `train.py`, `main.py`）。

## 运行方式

```bash
# 从项目根目录运行
python scripts/<script_name>.py [args...]
```

或在 `scripts/` 内运行：

```bash
cd scripts
python <script_name>.py [args...]
```

两种方式等价（sys.path hack 基于脚本文件位置，与 CWD 无关）。

## sys.path 注入机制

每个脚本头部都有如下 3 行（紧跟 docstring 之后）：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

`Path(__file__).resolve().parent.parent` 从脚本位置回溯两级，得到项目根目录。
根目录被加入 `sys.path[0]` 后，`import config` / `from model import create_model`
等语句能解析到根目录的同名模块。

## 脚本索引

### 训练
- `train_resnet18.py` — ResNet18 基线训练

### 推理与基准
- `eval_tta.py` — 带 TTA 的模型评估
- `tta_offline.py` — 离线 TTA 增强结果生成
- `bench_inference.py` — 推理速度/显存基准
- `test_infer_configs.py` — 不同推理配置对比
- `inspect_pth.py` — 检查 .pth 权重文件内容
- `test_noise.py` — 噪声鲁棒性测试

### CLIP 系列实验
- `clip_zeroshot.py` — CLIP zero-shot 分类
- `clip_linear_probe.py` — CLIP 线性探针
- `clip_full_ft.py` — CLIP 全参数微调
- `clip_save_model.py` — 保存 CLIP 微调后的权重

### 错误分析
- `analyze_errors.py` — 错误样本统计分析
- `analyze_f1_vs_e03.py` — F1 与 epsilon03 关系分析
- `analyze_r1_layer_delta.py` — R1 层间 delta 分析
- `dump_errors.py` — 导出错误样本到本地
- `dump_hard_cases.py` — 导出难例到本地
- `oracle_ensemble.py` — Oracle Ensemble 实验

### 实验自动化
- `run_noise_ablation.py` — 噪声消融实验
- `weight_sweep.py` — 权重扫描
- `sample_audit.py` — 单样本审计工具

### 测试与冒烟
- `smoke_test.py` — 端到端冒烟测试（会 import main）

## 添加新脚本

新脚本请放在本目录，并在 docstring 之后立即添加 sys.path 注入 3 行：

```python
"""脚本说明 docstring"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 其余 imports ...
```
