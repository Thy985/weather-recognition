# Scripts 目录迁移实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将根目录下 21 个非核心 `.py` 脚本迁移到 `scripts/` 子目录，每个脚本通过 sys.path hack 保留对根目录核心模块的导入能力。

**Architecture:** 根目录保留 5 个核心/入口文件（`config.py`, `dataset.py`, `model.py`, `train.py`, `main.py`）。21 个脚本搬到 `scripts/` 后，每个脚本在其 docstring 之后插入 3 行 sys.path 注入，使 `import config` / `from model import create_model` 等仍能解析到根目录模块。脚本仍可通过 `python scripts/foo.py` 直接运行，无需 `python -m`。

**Tech Stack:** Python 3.x，标准库 `sys`, `pathlib`，无新增依赖。

**关联设计文档:** [2026-06-27-scripts-migration-design.md](../specs/2026-06-27-scripts-migration-design.md)

---

## 文件结构总览

### 修改（21 个脚本，每个加 3 行 sys.path 注入；其中 sample_audit.py 多改 1 行）

| 源文件 | 目标路径 |
|--------|----------|
| `analyze_r1_layer_delta.py` | `scripts/analyze_r1_layer_delta.py` |
| `inspect_pth.py` | `scripts/inspect_pth.py` |
| `run_noise_ablation.py` | `scripts/run_noise_ablation.py` |
| `clip_full_ft.py` | `scripts/clip_full_ft.py` |
| `clip_linear_probe.py` | `scripts/clip_linear_probe.py` |
| `clip_save_model.py` | `scripts/clip_save_model.py` |
| `clip_zeroshot.py` | `scripts/clip_zeroshot.py` |
| `eval_tta.py` | `scripts/eval_tta.py` |
| `weight_sweep.py` | `scripts/weight_sweep.py` |
| `sample_audit.py` | `scripts/sample_audit.py` |
| `test_noise.py` | `scripts/test_noise.py` |
| `bench_inference.py` | `scripts/bench_inference.py` |
| `oracle_ensemble.py` | `scripts/oracle_ensemble.py` |
| `tta_offline.py` | `scripts/tta_offline.py` |
| `dump_errors.py` | `scripts/dump_errors.py` |
| `dump_hard_cases.py` | `scripts/dump_hard_cases.py` |
| `test_infer_configs.py` | `scripts/test_infer_configs.py` |
| `train_resnet18.py` | `scripts/train_resnet18.py` |
| `analyze_errors.py` | `scripts/analyze_errors.py` |
| `analyze_f1_vs_e03.py` | `scripts/analyze_f1_vs_e03.py` |
| `smoke_test.py` | `scripts/smoke_test.py` |

### 创建

- `scripts/README.md`：脚本索引

### 不变（保留在根目录）

- `config.py`, `dataset.py`, `model.py`, `train.py`, `main.py`
- 所有非 `.py` 文件（README.md, requirements.txt, 数据/结果/日志目录等）

---

## 任务清单

- [ ] **Task 1**: Batch 1 — 迁移 3 个低风险脚本（无项目内依赖）
- [ ] **Task 2**: Batch 2 — 迁移 9 个 config-only 脚本（含 sample_audit.py 路径修复）
- [ ] **Task 3**: Batch 3 — 迁移 8 个 config+dataset+model 脚本
- [ ] **Task 4**: Batch 4 — 迁移 smoke_test.py（跨脚本 import `main`）
- [ ] **Task 5**: 清理 `__pycache__/` + 全量验证 + 写 scripts/README.md

---

### Task 1: Batch 1 — 迁移 3 个低风险脚本

**Files:**
- Move: `analyze_r1_layer_delta.py` → `scripts/analyze_r1_layer_delta.py`
- Move: `inspect_pth.py` → `scripts/inspect_pth.py`
- Move: `run_noise_ablation.py` → `scripts/run_noise_ablation.py`

**风险:** 这三个脚本只 import 标准库 + torch / numpy / matplotlib，无项目内依赖。即使 sys.path hack 写得不对，import 阶段不会爆——迁移后做语法检查即可。

#### Step 1.1: 迁移 `analyze_r1_layer_delta.py`

- [ ] **Step 1.1a: 在文件中加 sys.path 注入**

打开 `analyze_r1_layer_delta.py`，找到最前面的 docstring（如果有），在 docstring 结束行（`"""` 之后）立即插入如下 3 行：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 1.1b: 移到 scripts/**

```bash
mv "analyze_r1_layer_delta.py" "scripts/analyze_r1_layer_delta.py"
```

- [ ] **Step 1.1c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/analyze_r1_layer_delta.py', encoding='utf-8').read())"
```

预期：静默通过，无输出。

#### Step 1.2: 迁移 `inspect_pth.py`

- [ ] **Step 1.2a: 在文件中加 sys.path 注入**

打开 `inspect_pth.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 1.2b: 移到 scripts/**

```bash
mv "inspect_pth.py" "scripts/inspect_pth.py"
```

- [ ] **Step 1.2c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/inspect_pth.py', encoding='utf-8').read())"
```

预期：静默通过，无输出。

#### Step 1.3: 迁移 `run_noise_ablation.py`

- [ ] **Step 1.3a: 在文件中加 sys.path 注入**

打开 `run_noise_ablation.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 1.3b: 移到 scripts/**

```bash
mv "run_noise_ablation.py" "scripts/run_noise_ablation.py"
```

- [ ] **Step 1.3c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/run_noise_ablation.py', encoding='utf-8').read())"
```

预期：静默通过，无输出。

---

### Task 2: Batch 2 — 迁移 9 个 config-only 脚本

**Files:**
- Move: `clip_full_ft.py` → `scripts/clip_full_ft.py`
- Move: `clip_linear_probe.py` → `scripts/clip_linear_probe.py`
- Move: `clip_save_model.py` → `scripts/clip_save_model.py`
- Move: `clip_zeroshot.py` → `scripts/clip_zeroshot.py`
- Move: `eval_tta.py` → `scripts/eval_tta.py`
- Move: `weight_sweep.py` → `scripts/weight_sweep.py`
- Move: `sample_audit.py` → `scripts/sample_audit.py`（**需要额外修复 `__file__` 路径**）
- Move: `test_noise.py` → `scripts/test_noise.py`
- Move: `bench_inference.py` → `scripts/bench_inference.py`

**风险:** 这批脚本都 `import config`。sys.path 注入后 `config` 模块可被解析。如果漏了注入，`ModuleNotFoundError: No module named 'config'` 立即报错。`sample_audit.py` 还有第 134 行 `Path(__file__).parent` 的问题需要单独修。

#### Step 2.1: 迁移 `clip_full_ft.py`

- [ ] **Step 2.1a: 加 sys.path 注入**

打开 `clip_full_ft.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 2.1b: 移到 scripts/**

```bash
mv "clip_full_ft.py" "scripts/clip_full_ft.py"
```

- [ ] **Step 2.1c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/clip_full_ft.py', encoding='utf-8').read())"
```

预期：静默通过。

#### Step 2.2: 迁移 `clip_linear_probe.py`

- [ ] **Step 2.2a: 加 sys.path 注入**

打开 `clip_linear_probe.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 2.2b: 移到 scripts/**

```bash
mv "clip_linear_probe.py" "scripts/clip_linear_probe.py"
```

- [ ] **Step 2.2c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/clip_linear_probe.py', encoding='utf-8').read())"
```

预期：静默通过。

#### Step 2.3: 迁移 `clip_save_model.py`

- [ ] **Step 2.3a: 加 sys.path 注入**

打开 `clip_save_model.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 2.3b: 移到 scripts/**

```bash
mv "clip_save_model.py" "scripts/clip_save_model.py"
```

- [ ] **Step 2.3c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/clip_save_model.py', encoding='utf-8').read())"
```

预期：静默通过。

#### Step 2.4: 迁移 `clip_zeroshot.py`

- [ ] **Step 2.4a: 加 sys.path 注入**

打开 `clip_zeroshot.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 2.4b: 移到 scripts/**

```bash
mv "clip_zeroshot.py" "scripts/clip_zeroshot.py"
```

- [ ] **Step 2.4c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/clip_zeroshot.py', encoding='utf-8').read())"
```

预期：静默通过。

#### Step 2.5: 迁移 `eval_tta.py`

- [ ] **Step 2.5a: 加 sys.path 注入**

打开 `eval_tta.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 2.5b: 移到 scripts/**

```bash
mv "eval_tta.py" "scripts/eval_tta.py"
```

- [ ] **Step 2.5c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/eval_tta.py', encoding='utf-8').read())"
```

预期：静默通过。

#### Step 2.6: 迁移 `weight_sweep.py`

- [ ] **Step 2.6a: 加 sys.path 注入**

打开 `weight_sweep.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 2.6b: 移到 scripts/**

```bash
mv "weight_sweep.py" "scripts/weight_sweep.py"
```

- [ ] **Step 2.6c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/weight_sweep.py', encoding='utf-8').read())"
```

预期：静默通过。

#### Step 2.7: 迁移 `sample_audit.py`（含 `__file__` 路径修复）

- [ ] **Step 2.7a: 加 sys.path 注入**

打开 `sample_audit.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 2.7b: 修复 `Path(__file__).parent` 路径**

文件中第 134 行（位于脚本内部函数 `audit_image` 内），将：

```python
HERE = Path(__file__).parent
```

改为：

```python
HERE = Path(__file__).resolve().parent.parent
```

**为什么必须改：** 原代码假设脚本位于项目根目录（`HERE` 应为根目录）。移到 `scripts/` 后，`__file__.parent` 变成 `scripts/`，所有基于 `HERE` 构建的相对路径都会指向错误位置。改 `.parent.parent` 让其重新指向项目根。

- [ ] **Step 2.7c: 移到 scripts/**

```bash
mv "sample_audit.py" "scripts/sample_audit.py"
```

- [ ] **Step 2.7d: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/sample_audit.py', encoding='utf-8').read())"
```

预期：静默通过。

- [ ] **Step 2.7e: 验证 `HERE` 路径解析**

```bash
cd "scripts" && python -c "import sample_audit; print(sample_audit.HERE)"
```

预期：打印项目根目录的绝对路径（形如 `D:\Projects\weather\天气识别`，取决于实际位置）。

#### Step 2.8: 迁移 `test_noise.py`

- [ ] **Step 2.8a: 加 sys.path 注入**

打开 `test_noise.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 2.8b: 移到 scripts/**

```bash
mv "test_noise.py" "scripts/test_noise.py"
```

- [ ] **Step 2.8c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/test_noise.py', encoding='utf-8').read())"
```

预期：静默通过。

#### Step 2.9: 迁移 `bench_inference.py`

- [ ] **Step 2.9a: 加 sys.path 注入**

打开 `bench_inference.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 2.9b: 移到 scripts/**

```bash
mv "bench_inference.py" "scripts/bench_inference.py"
```

- [ ] **Step 2.9c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/bench_inference.py', encoding='utf-8').read())"
```

预期：静默通过。

---

### Task 3: Batch 3 — 迁移 8 个 config+dataset+model 脚本

**Files:**
- Move: `oracle_ensemble.py` → `scripts/oracle_ensemble.py`
- Move: `tta_offline.py` → `scripts/tta_offline.py`
- Move: `dump_errors.py` → `scripts/dump_errors.py`
- Move: `dump_hard_cases.py` → `scripts/dump_hard_cases.py`
- Move: `test_infer_configs.py` → `scripts/test_infer_configs.py`
- Move: `train_resnet18.py` → `scripts/train_resnet18.py`
- Move: `analyze_errors.py` → `scripts/analyze_errors.py`
- Move: `analyze_f1_vs_e03.py` → `scripts/analyze_f1_vs_e03.py`

**风险:** 这批脚本同时依赖 `config`, `dataset`, `model`。sys.path 注入后三个模块都要能解析。任何漏改任一 import 都将 `ModuleNotFoundError`。每个脚本都做语法检查。

#### Step 3.1: 迁移 `oracle_ensemble.py`

- [ ] **Step 3.1a: 加 sys.path 注入**

打开 `oracle_ensemble.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 3.1b: 移到 scripts/**

```bash
mv "oracle_ensemble.py" "scripts/oracle_ensemble.py"
```

- [ ] **Step 3.1c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/oracle_ensemble.py', encoding='utf-8').read())"
```

预期：静默通过。

#### Step 3.2: 迁移 `tta_offline.py`

- [ ] **Step 3.2a: 加 sys.path 注入**

打开 `tta_offline.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 3.2b: 移到 scripts/**

```bash
mv "tta_offline.py" "scripts/tta_offline.py"
```

- [ ] **Step 3.2c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/tta_offline.py', encoding='utf-8').read())"
```

预期：静默通过。

#### Step 3.3: 迁移 `dump_errors.py`

- [ ] **Step 3.3a: 加 sys.path 注入**

打开 `dump_errors.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 3.3b: 移到 scripts/**

```bash
mv "dump_errors.py" "scripts/dump_errors.py"
```

- [ ] **Step 3.3c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/dump_errors.py', encoding='utf-8').read())"
```

预期：静默通过。

#### Step 3.4: 迁移 `dump_hard_cases.py`

- [ ] **Step 3.4a: 加 sys.path 注入**

打开 `dump_hard_cases.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 3.4b: 移到 scripts/**

```bash
mv "dump_hard_cases.py" "scripts/dump_hard_cases.py"
```

- [ ] **Step 3.4c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/dump_hard_cases.py', encoding='utf-8').read())"
```

预期：静默通过。

#### Step 3.5: 迁移 `test_infer_configs.py`

- [ ] **Step 3.5a: 加 sys.path 注入**

打开 `test_infer_configs.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 3.5b: 移到 scripts/**

```bash
mv "test_infer_configs.py" "scripts/test_infer_configs.py"
```

- [ ] **Step 3.5c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/test_infer_configs.py', encoding='utf-8').read())"
```

预期：静默通过。

#### Step 3.6: 迁移 `train_resnet18.py`

- [ ] **Step 3.6a: 加 sys.path 注入**

打开 `train_resnet18.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 3.6b: 移到 scripts/**

```bash
mv "train_resnet18.py" "scripts/train_resnet18.py"
```

- [ ] **Step 3.6c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/train_resnet18.py', encoding='utf-8').read())"
```

预期：静默通过。

#### Step 3.7: 迁移 `analyze_errors.py`

- [ ] **Step 3.7a: 加 sys.path 注入**

打开 `analyze_errors.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 3.7b: 移到 scripts/**

```bash
mv "analyze_errors.py" "scripts/analyze_errors.py"
```

- [ ] **Step 3.7c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/analyze_errors.py', encoding='utf-8').read())"
```

预期：静默通过。

#### Step 3.8: 迁移 `analyze_f1_vs_e03.py`

- [ ] **Step 3.8a: 加 sys.path 注入**

打开 `analyze_f1_vs_e03.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- [ ] **Step 3.8b: 移到 scripts/**

```bash
mv "analyze_f1_vs_e03.py" "scripts/analyze_f1_vs_e03.py"
```

- [ ] **Step 3.8c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/analyze_f1_vs_e03.py', encoding='utf-8').read())"
```

预期：静默通过。

---

### Task 4: Batch 4 — 迁移 smoke_test.py（跨脚本 import `main`）

**Files:**
- Move: `smoke_test.py` → `scripts/smoke_test.py`

**风险:** 这是最高风险的脚本——它在第 105 行 `import main as mp`，跨脚本引用根目录的入口文件。sys.path 注入后根目录在 path 上，`import main` 能解析到 `main.py`。如果 sys.path hack 没加或加错位置，会在 import 阶段就崩。

#### Step 4.1: 迁移 smoke_test.py

- [ ] **Step 4.1a: 加 sys.path 注入**

打开 `smoke_test.py`，在 docstring 结束之后插入：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

**注意位置：必须放在第 1 行 `import io` 之前**，否则 `import config` 等先于 sys.path 设置执行，会 `ModuleNotFoundError`。

- [ ] **Step 4.1b: 移到 scripts/**

```bash
mv "smoke_test.py" "scripts/smoke_test.py"
```

- [ ] **Step 4.1c: 验证语法**

```bash
python -c "import ast; ast.parse(open('scripts/smoke_test.py', encoding='utf-8').read())"
```

预期：静默通过。

- [ ] **Step 4.1d: 验证 `import main as mp` 可解析**

```bash
cd "scripts" && python -c "import smoke_test; print('OK')"
```

预期：打印 `OK`。如失败，会抛 `ModuleNotFoundError: No module named 'main'` 或 `No module named 'config'`——回到 4.1a 检查 sys.path 注入是否到位。

---

### Task 5: 清理 + 全量验证 + 写 scripts/README.md

**Files:**
- Delete: `__pycache__/`（根目录旧字节码）
- Delete: `scripts/__pycache__/`（新生成的字节码，可选——开发期会反复生成，但留着不会影响 import 正确性）
- Create: `scripts/README.md`

**风险:** 旧 `__pycache__/` 可能包含迁移前的 `config.cpython-*.pyc`，导致 import 解析到旧版本（虽内容应该一致，但清掉更安全）。

#### Step 5.1: 删除根目录 `__pycache__/`

```bash
rm -rf "__pycache__"
```

预期：无输出。

#### Step 5.2: 全量 ast.parse 验证

```bash
python -c "
import ast, os
ok = 0
for f in sorted(os.listdir('scripts')):
    if f.endswith('.py'):
        ast.parse(open(f'scripts/{f}', encoding='utf-8').read())
        ok += 1
print(f'All {ok} scripts parse OK')
"
```

预期：打印 `All 21 scripts parse OK`。

如果某个文件打印 `SyntaxError`，定位到该文件回查 sys.path 注入位置。

#### Step 5.3: 确认根目录只剩 5 个 .py

```bash
ls -1 *.py
```

预期输出（5 行）：
```
config.py
dataset.py
main.py
model.py
train.py
```

#### Step 5.4: 创建 scripts/README.md

- [ ] **Step 5.4a: 写入 README**

创建文件 `scripts/README.md`，内容如下：

```markdown
# Scripts

本目录存放项目的**工具/分析/实验脚本**。每个脚本通过文件头部的 sys.path 注入访问根目录的核心模块（`config.py`, `dataset.py`, `model.py`, `train.py`, `main.py`）。

## 运行方式

\`\`\`bash
# 从项目根目录运行
python scripts/<script_name>.py [args...]
\`\`\`

或在 `scripts/` 内运行：

\`\`\`bash
cd scripts
python <script_name>.py [args...]
\`\`\`

两种方式等价（sys.path hack 基于脚本文件位置，与 CWD 无关）。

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
```

预期：文件创建成功。

#### Step 5.5: 最终确认

```bash
ls -1 scripts/ | head -30
```

预期输出：包含 21 个 `.py` 文件 + `README.md` + 可能的 `__pycache__/`。

---

## 完成定义 (Definition of Done)

- [ ] 根目录 `.py` 文件数为 5（`config.py`, `dataset.py`, `model.py`, `train.py`, `main.py`）
- [ ] `scripts/` 目录含 21 个迁移后的脚本 + `README.md`
- [ ] `scripts/` 下所有 21 个脚本通过 `ast.parse` 验证
- [ ] `smoke_test.py` 能成功 `import main as mp`（sys.path hack 验证）
- [ ] 根目录旧 `__pycache__/` 已删除
- [ ] `scripts/README.md` 存在并描述脚本分类与运行方式
- [ ] **用户后续操作**：自行 `git add . && git commit` 推送到远程仓库（迁移完成前的回滚点）
