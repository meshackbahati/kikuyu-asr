# Kikuyu ASR — Kaggle Training Guide

> **Isolated Environment Fix** — Using Miniconda to bypass Kaggle's broken global
> dependency environment. Every package is installed inside a pristine conda env
> so PyPI version conflicts, numpy binary incompatibilities, and CUDA mismatch
> issues are eliminated entirely.

---

## Table of Contents

1. [Why Isolated Environments?](#1-why-isolated-environments)
2. [Notebook Settings](#2-notebook-settings)
3. [Quick Start (Notebook)](#3-quick-start-notebook)
4. [Quick Start (Script)](#4-quick-start-script)
5. [How It Works](#5-how-it-works)
6. [Troubleshooting](#6-troubleshooting)

---

## 1. Why Isolated Environments?

Kaggle's base Docker image pins specific versions of `numpy`, `torch`, `transformers`,
and other packages. When you `pip install pyctcdecode` or `bitsandbytes`, pip's
dependency resolver often **upgrades numpy**, which then breaks every other
package linked against the old ABI. Symptoms:

```
ImportError: Numpy is not compatible with this build
ValueError: numpy.dtype size changed, may indicate binary incompatibility
ModuleNotFoundError: No module named 'bitsandbytes'
```

**Solution**: Install a fresh Miniconda environment. Conda-forge packages ship
with their own compiled binaries and are isolated from the global namespace.
Every command runs inside `source activate kaggle_env && ...`, so the global
environment is never touched.

---

## 2. Notebook Settings

Before running, configure your Kaggle notebook:

| Setting | Value |
|---------|-------|
| **Accelerator** | GPU T4 x2 or GPU P100 |
| **Internet** | On (required for conda package downloads) |
| **Language** | Python 3 |
| **Persistence** | Session output preserved for 9 h |

To set these: open the notebook → Settings (right panel) → Accelerator → **GPU T4 x2**.

---

## 3. Quick Start (Notebook)

Use the master template at `notebooks/kaggle_training_template.ipynb`.

### Step 1 — Bootstrap Conda

```python
!pip install -q condacolab
import condacolab
condacolab.install()
```

**The kernel will restart here.** This is normal. Run all cells from the top after restart.

### Step 2 — Create Environment

```python
!conda create -n kaggle_env python=3.10 -y
!conda install -c conda-forge pytorch torchvision torchaudio pytorch-cuda=11.8 -y
!conda install -c conda-forge transformers datasets accelerate -y
!source activate kaggle_env && pip install \
    peft bitsandbytes audiomentations kenlm pyctcdecode onnx onnxruntime pandas
```

### Step 3 — Run Pipeline

Every training/export/inference command is wrapped:

```python
!source activate kaggle_env && python3 src/train.py
!source activate kaggle_env && python3 src/quantize.py
!source activate kaggle_env && python3 src/inference.py --output predictions.csv
```

---

## 4. Quick Start (Script)

For bash-based execution (e.g., Kaggle bash cells, CI, or local runs with conda):

```bash
# 1. Bootstrap environment (one-time)
bash setup.sh

# 2. Run individual steps
bash run_kaggle.sh train
bash run_kaggle.sh export
bash run_kaggle.sh inference

# 3. Or run everything
bash run_kaggle.sh all
```

---

## 5. How It Works

```
condacolab.install()
    │
    ▼
Downloads Miniconda → installs to /usr/local/conda/
    │
    ▼
conda create -n kaggle_env python=3.10
    │
    ▼
conda install -c conda-forge pytorch+cuda114 transformers datasets accelerate
    │  (pre-compiled, no ABI conflicts)
    ▼
pip install peft bitsandbytes audiomentations ...
    │  (inside conda env — isolated from global)
    ▼
source activate kaggle_env && python3 src/train.py
    │  (execution stays inside isolated env)
    ▼
All packages work without conflicts
```

The key insight: **conda-forge packages are self-contained binaries**. They don't
depend on or interfere with the global `/usr/lib/python3.*/site-packages/`.
And `pip install` inside the conda env only modifies that env, not the global
namespace.

---

## 6. Troubleshooting

### Kernel restarts after `condacolab.install()`

**Expected**. CondaColab modifies the system PATH and Python executable to point
to the new Miniconda installation. The kernel must restart to pick up the changes.
After restart, simply run all cells from the top.

### `conda: command not found` in bash cells

If running bash cells manually (not using the template), ensure you initialize conda:

```bash
eval "$(/usr/local/conda/bin/conda shell.bash hook)"
conda activate kaggle_env
```

### `bitsandbytes` still fails after install

`bitsandbytes` requires a CUDA-compatible PyTorch. Verify CUDA is visible inside
the env:

```python
!source activate kaggle_env && python3 -c "import torch; print(torch.cuda.is_available())"
```

If `False`, ensure the notebook has a GPU accelerator enabled (Settings → Accelerator).

### `lmplz: command not found`

The `kenlm` package installs the `lmplz` binary, but it may not be on PATH inside
the conda env. Use the full path or invoke via python:

```python
!source activate kaggle_env && python3 -m kenlm.lmplz -o 3 --text transcripts.txt --arpa out.arpa
```

### Out of disk space

Conda environments take ~5-8 GB. Kaggle provides ~20 GB of working disk. If you
run low:

```bash
# Remove cached tarballs
conda clean -a -y
```

### `pyctcdecode` causes numpy version conflict

If numpy gets upgraded inside the conda env, pin it before installing:

```python
!source activate kaggle_env && pip install numpy==1.26.4 && pip install pyctcdecode
```

### `onnxruntime` fails to install

Try the `onnxruntime-gpu` variant or pin to a specific version:

```python
!source activate kaggle_env && pip install onnxruntime==1.17.1
```

---

> **Golden Rule**: Never `pip install` outside the conda env on Kaggle. Always
> prepend `source activate kaggle_env &&` to any pip or python command.
