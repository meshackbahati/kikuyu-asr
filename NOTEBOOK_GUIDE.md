# Kikuyu ASR — Notebook Environment Guide

> **Isolated Environment Fix** — Using Miniconda to bypass notebook platforms'
> broken global dependency environments. Every package is installed inside a pristine
> conda env so PyPI version conflicts, numpy binary incompatibilities, and CUDA
> mismatch issues are eliminated entirely.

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
Every command runs inside `conda run -n $ENV`, so the global
environment is never touched.

---

## 2. Notebook Settings

Before running, configure your notebook platform:

### Google Colab

| Setting | Value |
|---------|-------|
| **Runtime** | T4 GPU (free) or A100 (Pro) |
| **Internet** | On (default) |
| **Language** | Python 3 |

To set these: Runtime → Change runtime type → **T4 GPU**.

> **Colab runtime limits**: Free tier disconnects after ~12h or idle timeout.
> Training saves every 500 steps — resume with
> `trainer.train(resume_from_checkpoint="./mms-kikuyu/checkpoint-500")`.

### Kaggle

| Setting | Value |
|---------|-------|
| **Accelerator** | GPU T4 x2 or GPU P100 |
| **Internet** | On (required for conda package downloads) |
| **Language** | Python 3 |
| **Persistence** | Session output preserved for 9 h |

To set these: open the notebook → Settings (right panel) → Accelerator → **GPU T4 x2**.

---

## 3. Quick Start (Notebook)

Use the master notebook at `notebooks/asr_pipeline.ipynb`.

### Step 1 — Bootstrap Conda

```python
!pip install -q condacolab
import condacolab
condacolab.install()
```

**The kernel will restart here.** This is normal. Run all cells from the top after restart.

### Step 2 — Create Environment

```python
!conda create -n asr_env python=3.10 -y

# ALL packages via pip — avoids conda/pip PyTorch version conflict
!conda run -n asr_env pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 torchaudio==2.6.0+cu118 --index-url https://download.pytorch.org/whl/cu118 -q
!conda run -n asr_env pip install numpy==1.26.4
!conda run -n asr_env pip install 'transformers>=4.36.0,<5.0.0' 'datasets>=3.0.0,<4.0.0' accelerate peft bitsandbytes audiomentations pyctcdecode onnx onnxruntime pandas soundfile kenlm
```

### Step 3 — Set Hugging Face token (gated dataset)

The dataset `Anv-ke/kikuyu` is gated. Get a read token at
https://huggingface.co/settings/tokens, then:

```python
import os
os.environ["HF_TOKEN"] = "hf_your_token_here"
```

All scripts (`build_lm.py`, `train.py`, `inference.py`) pick up `HF_TOKEN`
automatically. Set it once per session and you're done.

### Step 4 — Run Pipeline

```python
!conda run -n asr_env python3 lm/build_lm.py
!apt-get update -qq && apt-get install -y libboost-all-dev zlib1g-dev -q
!rm -rf /tmp/kenlm && git clone https://github.com/kpu/kenlm.git /tmp/kenlm
!mkdir -p /tmp/kenlm/build && cd /tmp/kenlm/build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j4
!conda run -n asr_env /tmp/kenlm/build/bin/lmplz -o 3 --text all_kikuyu_transcripts.txt --arpa kikuyu_3gram.arpa
!conda run -n asr_env python3 src/train.py --batch-size 8 --grad-accum 2 --epochs 2
!conda run -n asr_env python3 src/quantize.py
!conda run -n asr_env python3 src/inference.py --alpha 0.6 --beta 1.0 --output predictions.csv
```

---

## 4. Quick Start (Script)

For bash-based execution (e.g., Kaggle bash cells, CI, or local runs with conda):

```bash
# 1. Bootstrap environment (one-time)
bash setup.sh

# 2. Run individual steps
bash run_pipeline.sh train
bash run_pipeline.sh export
bash run_pipeline.sh inference

# 3. Or run everything
bash run_pipeline.sh all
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
ENV = "asr_env"
conda create -n $ENV python=3.10
    │
    ▼
conda install -n $ENV -c pytorch -c nvidia -c conda-forge 'pytorch>=2.6.0' torchvision torchaudio pytorch-cuda=11.8 -y
    │  (pre-compiled, no ABI conflicts)
    ▼
conda run -n $ENV pip install peft bitsandbytes audiomentations ...
    │  (inside conda env — isolated from global)
    ▼
conda run -n $ENV python3 src/train.py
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

See [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md) for a comprehensive guide covering
internet issues on Kaggle/Colab, dataset access errors, GPU memory problems,
condacolab failures, and package-specific fixes.

### Quick reference — common issues

| Symptom | Likely fix |
|---------|------------|
| `condacolab.install()` restarts | **Expected** — run all cells from top after restart |
| `conda: command not found` | `!eval "$(/usr/local/conda/bin/conda shell.bash hook)"` |
| `torch.cuda.is_available() = False` | Reinstall PyTorch via pip: `torch==2.6.0+cu118` from cu118 index |
| `lmplz: command not found` | Build from source: `apt-get update && apt-get install -y libboost-all-dev && cmake + make` (see Cell 6) |
| `boost_program_options` not found | `!apt-get update -qq` before `apt-get install` |
| `numpy` version conflict | `pip install numpy==1.26.4` before other packages |
| OOM during training | `--batch-size 4 --grad-accum 4` |
| NaN loss | Reduce LR to 2e-5 or `fp16=False, bf16=True` |
| Colab disconnects mid-training | Resume from checkpoint (saves every 500 steps) |

---

> **Golden Rule**: Never `pip install` outside the conda env. Always
> use `conda run -n asr_env` to execute any pip or python command.
