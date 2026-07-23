# Scripts 目录迁移设计

**日期:** 2026-06-27
**作者:** Claude (brainstorming)
**状态:** Draft (待用户审阅)

## 目标

将根目录下 21 个非核心 `.py` 脚本迁移到 `scripts/` 子目录，根目录仅保留 5 个核心/入口文件，使项目结构符合"科研项目"组织标准——根目录是入口，脚本是工具。

## 文件分类

### 留在根目录 (5 个核心/入口文件)

| 文件 | 角色 | 原因 |
|------|------|------|
| `config.py` | 核心配置 | 几乎所有脚本都 `import config` |
| `dataset.py` | 数据加载 | 训练/评估脚本依赖 |
| `model.py` | 模型工厂 | 训练/评估脚本依赖 |
| `train.py` | 训练入口 | 主要训练脚本 |
| `main.py` | 推理入口 | 主要推理脚本（被 `smoke_test.py` 引用） |

### 迁移到 `scripts/` (21 个)

1. `analyze_errors.py`
2. `analyze_f1_vs_e03.py`
3. `analyze_r1_layer_delta.py`
4. `bench_inference.py`
5. `clip_full_ft.py`
6. `clip_linear_probe.py`
7. `clip_save_model.py`
8. `clip_zeroshot.py`
9. `dump_errors.py`
10. `dump_hard_cases.py`
11. `eval_tta.py`
12. `inspect_pth.py`
13. `oracle_ensemble.py`
14. `run_noise_ablation.py`
15. `sample_audit.py`
16. `smoke_test.py`
17. `test_infer_configs.py`
18. `test_noise.py`
19. `train_resnet18.py`
20. `tta_offline.py`
21. `weight_sweep.py`

## sys.path 注入模式

每个被迁移的脚本在其 docstring 之后、其它 import 之前，插入如下 3 行：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

**为什么这样选：**
- 用户明确选择"per-script sys.path hack"，而非转换为包
- 每个脚本自包含，无外部构建配置依赖
- 仍可通过 `python scripts/foo.py` 直接运行（无需 `python -m`）

**为什么放最前面：**
- Python 在 import 第一个项目内模块前必须先 `sys.path.insert`，否则 `ModuleNotFoundError`
- docstring 之后立即插入，不破坏现有注释/许可头

## 必要的代码修复

### `sample_audit.py:134`

当前代码：
```python
HERE = Path(__file__).parent
```

迁移后会指向 `scripts/`，而非项目根。修改为：
```python
HERE = Path(__file__).resolve().parent.parent
```

**为什么不用 `config.PROJECT_DIR`：**
- 与脚本其它部分（已有 `__file__` 引用）保持风格一致
- 减少跨文件耦合

## 迁移顺序（低风险 → 高风险）

| 批次 | 文件 | 风险点 |
|------|------|--------|
| 1 (低) | `analyze_r1_layer_delta.py`, `inspect_pth.py`, `run_noise_ablation.py` | 仅标准库 + torch，无项目内依赖 |
| 2 (中-低) | `clip_full_ft.py`, `clip_linear_probe.py`, `clip_save_model.py`, `clip_zeroshot.py`, `eval_tta.py`, `weight_sweep.py`, `sample_audit.py`, `test_noise.py`, `bench_inference.py` | 仅 `import config` |
| 3 (中) | `oracle_ensemble.py`, `tta_offline.py`, `dump_errors.py`, `dump_hard_cases.py`, `test_infer_configs.py`, `train_resnet18.py`, `analyze_errors.py`, `analyze_f1_vs_e03.py` | 同时依赖 `config`, `dataset`, `model` |
| 4 (高) | `smoke_test.py` | 跨脚本 import: `import main as mp` |

每批次迁移后做一次语法验证（见下方"验证"）。

## 验证步骤

### 每批次后

对刚迁移的脚本逐一做语法检查：

```bash
python -c "import ast; ast.parse(open('scripts/<file>.py').read())"
```

### 全部迁移后

1. **删除 `__pycache__/`**：避免旧字节码干扰 import
   ```bash
   rm -rf __pycache__ scripts/__pycache__
   ```

2. **批量 import 验证**：从 root 跑，确认所有脚本的导入语句可解析：
   ```python
   import ast, os
   for f in sorted(os.listdir('scripts')):
       if f.endswith('.py'):
           ast.parse(open(f'scripts/{f}').read())
   print("All scripts parse OK")
   ```

3. **代表性运行**：选取 `smoke_test.py`（最高风险）做一次端到端确认。

## 风险与缓解

| 风险 | 缓解 |
|------|------|
| 旧 `__pycache__/` 导致 `import config` 找到旧字节码 | 迁移后立即清空 `__pycache__` |
| `smoke_test.py` 跨脚本 `import main` | sys.path hack 已覆盖（main.py 在 root，root 在 path） |
| `sample_audit.py` 路径偏移 | 显式修改 `__file__` 解析 |
| 用户运行时不进入 root 目录 | sys.path hack 用 `Path(__file__).resolve()`，基于脚本位置，与 CWD 无关 |
| 误删/移动错误 | **回滚机制：用户迁移前自行 `git add . && git commit` 推送到远程仓库** |

## 范围外（不做的事）

- **不**创建 `scripts/__init__.py`（保持脚本是脚本，不是包）
- **不**转换 `config.py`/`dataset.py`/`model.py` 为包
- **不**改 `train.py`/`main.py`（它们是入口，留 root）
- **不**新增 CLI 包装（如 `python -m scripts.run`）
- **不**自动修复脚本内部硬编码的字符串路径（如有，需要时单独处理）

## 完成定义 (Definition of Done)

- 根目录 `.py` 文件数从 26 降至 5
- `scripts/` 目录包含 21 个迁移后的脚本
- 所有脚本通过 `ast.parse` 验证
- `smoke_test.py`（最高风险样本）能成功 `import main`
- 旧 `__pycache__/` 已清空
- `README.md` 或新文件 `scripts/README.md` 说明了脚本组织方式
