# Troubleshooting — Kikuyu ASR

## Table of Contents

1. [Colab Environment Setup Errors](#1-colab-environment-setup-errors)
2. [KenLM / lmplz Errors](#2-kenlm--lmplz-errors)
3. [CUDA / GPU Errors](#3-cuda--gpu-errors)
4. [Package Installation Errors](#4-package-installation-errors)
5. [Training Errors](#5-training-errors)
6. [ONNX / Quantization Errors](#6-onnx--quantization-errors)
7. [Inference / Decoding Errors](#7-inference--decoding-errors)

---

## 1. Colab Environment Setup Errors

### `CondaValueError: Invalid environment name: '/root/.bashrc'`

**Cause**: `$ENV` variable in `!conda run -n $ENV` doesn't expand to the shell — Python variables aren't available in `!` shell commands after a kernel restart.

**Fix**: Hardcode the environment name in shell commands:
```python
!conda run -n asr_env python3 -c "import torch; print(torch.__version__)"
```

### `SyntaxError: unterminated string literal` in `!conda run -n $ENV python3 -c "..."`

**Cause**: Multi-line Python string inside `!conda run ... python3 -c "..."` breaks shell quoting.

**Fix**: Use single-line `python3 -c` commands:
```python
!conda run -n asr_env python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

### `condacolab.install()` causes kernel restart

**Expected behavior**. After restart, run all cells from the top.

### `conda: command not found` after restart

**Fix**:
```python
!eval "$(/usr/local/conda/bin/conda shell.bash hook)"
```

---

## 2. KenLM / lmplz Errors

### `lmplz: command not found`

**Cause**: `pip install kenlm` (and `pip install https://github.com/kpu/kenlm/archive/master.zip`) only builds the Python C extension — the `lmplz` binary is a separate C++ tool that is NOT included.

**Fix**: Build lmplz from source via apt + cmake:
```python
!apt-get update -qq && apt-get install -y libboost-all-dev zlib1g-dev -q
!rm -rf /tmp/kenlm && git clone https://github.com/kpu/kenlm.git /tmp/kenlm
!mkdir -p /tmp/kenlm/build && cd /tmp/kenlm/build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j4
```
Then run lmplz at `/tmp/kenlm/build/bin/lmplz`.

### `conda install kenlm` fails with zlib version conflict

**Cause**: kenlm from conda-forge requires `libzlib >=1.2.13,<1.3.0a0` but PyTorch requires `libzlib >=1.3.2,<2.0a0`. These are incompatible in the same conda environment.

**Fix**: Don't install kenlm via conda. Build lmplz from source (see above).

### CMake fails: `boost_program_options` not found

**Cause**: `apt-get install libboost-all-dev` failed silently because `python3.10-dev` returned a 404 (stale mirror).

**Fix**: Always run `apt-get update` before install:
```python
!apt-get update -qq && apt-get install -y libboost-all-dev zlib1g-dev -q
```

### CMake fails: `Could NOT find Eigen3`

**Warning only** — KenLM builds without Eigen3. Ignore it.

---

## 3. CUDA / GPU Errors

### `torch.cuda.is_available()` returns `False` (T4 GPU is set)

**Cause**: conda solver installed CPU-only PyTorch instead of CUDA build.

**Fix**: Install PyTorch via pip with the CUDA index URL:
```python
!conda run -n asr_env pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 torchaudio==2.6.0+cu118 --index-url https://download.pytorch.org/whl/cu118 -q
```

### `RuntimeError: operator torchvision::nms does not exist`

**Cause**: torchvision from conda doesn't match PyTorch from pip — different builds, incompatible operators.

**Fix**: All three (`torch`, `torchvision`, `torchaudio`) must come from the same pip index with matching versions:
```python
!conda run -n asr_env pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 torchaudio==2.6.0+cu118 --index-url https://download.pytorch.org/whl/cu118 -q
```

### `torchvision 0.22.1+cu118 requires torch==2.7.1` (version mismatch)

**Cause**: conda reinstalled its own `pytorch 2.6.0` when installing transformers, then pip installed a torchvision that expects a different torch version.

**Fix**: Drop conda for ML packages entirely. Install everything via pip to avoid conda/pip conflicts:
```python
!conda env remove -n asr_env -y
!conda create -n asr_env python=3.10 -y
!conda run -n asr_env pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 torchaudio==2.6.0+cu118 --index-url https://download.pytorch.org/whl/cu118 -q
!conda run -n asr_env pip install numpy==1.26.4
!conda run -n asr_env pip install transformers 'datasets>=3.0.0,<4.0.0' accelerate peft bitsandbytes audiomentations pyctcdecode onnx onnxruntime pandas soundfile kenlm
```
**Rule**: Never `conda install` packages that depend on PyTorch (transformers, datasets, accelerate). Use pip for the entire ML stack.

### CUDA out of memory during training

**Fixes**:
1. `--batch-size 4 --grad-accum 4` (reduces peak VRAM by ~4 GB)
2. `import gc, torch; gc.collect(); torch.cuda.empty_cache()`
3. `!nvidia-smi` to check memory usage

### `bitsandbytes` error: `CUDA SETUP: CUDA driver not found`

**Fix**: Ensure PyTorch with CUDA is installed first (see above), then:
```python
!conda run -n asr_env pip install bitsandbytes --no-binary bitsandbytes
```

---

## 4. Package Installation Errors

### `pip install pyctcdecode` downgrades numpy

**Fix**: Pin numpy before installing:
```python
!conda run -n asr_env pip install numpy==1.26.4
!conda run -n asr_env pip install pyctcdecode
```

### `apt-get install` fails with 404 on `python3.10-dev`

**Cause**: Stale apt mirror on Colab.

**Fix**:
```python
!apt-get update -qq && apt-get install -y libboost-all-dev zlib1g-dev -q
```

### `conda install transformers datasets accelerate` hangs at `Solving environment`

**Fix**: Use `libmamba` solver or install transformers via pip instead.

---

## 5. Training Errors

### `ValueError: Invalid task type: 'CTC'. Must be one of: SEQ_CLS, SEQ_2_SEQ_LM, ...`

**Cause**: peft >= 0.19 dropped `CTC` as a valid task type.

**Fix**: Use `FEATURE_EXTRACTION` instead in LoraConfig (already fixed in `src/train.py`):
```python
lora_config = LoraConfig(
    r=64, lora_alpha=32, target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1, bias="none", task_type="FEATURE_EXTRACTION",
)
```

### `TypeError: expected str, bytes or os.PathLike object, not NoneType` (AutoProcessor)

**Cause**: transformers v5 broke `AutoProcessor` for MMS-300M — the tokenizer can't find its vocab file.

**Fix**: Use `AutoTokenizer` + `AutoFeatureExtractor` separately (already fixed in `src/train.py`):
```python
feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/mms-300m")
tokenizer = AutoTokenizer.from_pretrained("facebook/mms-300m")
```

### Training loss is NaN

**Fixes**:
- Reduce `learning_rate` to 2e-5
- Set `fp16=False, bf16=True`
- Add `max_grad_norm=1.0` (already set in our TrainingArguments)

### `RuntimeError: CUDA error: device-side assert triggered`

**Cause**: Label id out of range. Ensure processor matches model:
```python
processor = AutoProcessor.from_pretrained("facebook/mms-300m")
```

---

## 6. ONNX / Quantization Errors

### `torch.onnx.export` fails with LoRA adapters attached

**Fix**: Merge LoRA before export (handled automatically by `src/quantize.py`):
```python
from peft import PeftModel
model = PeftModel.from_pretrained(base, checkpoint_path)
model = model.merge_and_unload()
```

### ONNX output is garbage

**Fix**: Compare ONNX vs PyTorch output on same input:
```python
with torch.no_grad():
    ref = model(dummy).logits.numpy()
ort_out = sess.run(None, {"input_values": dummy.numpy()})[0]
print("Max diff:", np.abs(ref - ort_out).max())
```

---

## 7. Inference / Decoding Errors

### Decoding produces empty strings

**Fixes**:
- Verify logits are non-zero: `print(logits.min(), logits.max())`
- Try greedy CTC without LM: `processor.decode(np.argmax(logits, axis=-1))`

### `IndexError: index out of range` during decode

**Fix**: Ensure decoder vocab matches model vocab:
```python
print(f"Vocab: {len(processor.tokenizer.get_vocab())}, Logits dim: {logits.shape[-1]}")
```

---

> **Still stuck?** Open an issue at
> [github.com/meshackbahati/kikuyu-asr/issues](https://github.com/meshackbahati/kikuyu-asr/issues)
