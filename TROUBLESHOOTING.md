# Troubleshooting — Kikuyu ASR

## Table of Contents

1. [Internet / Connectivity on Kaggle](#1-internet--connectivity-on-kaggle)
2. [Internet / Connectivity on Colab](#2-internet--connectivity-on-colab)
3. [Dataset Access Errors](#3-dataset-access-errors)
4. [CondaColab / Environment Bootstrap Failures](#4-condacolab--environment-bootstrap-failures)
5. [Conda Environment Issues](#5-conda-environment-issues)
6. [CUDA / GPU Errors](#6-cuda--gpu-errors)
7. [Package Installation Failures](#7-package-installation-failures)
8. [Training Errors](#8-training-errors)
9. [ONNX / Quantization Errors](#9-onnx--quantization-errors)
10. [Inference / Decoding Errors](#10-inference--decoding-errors)

---

## 1. Internet / Connectivity on Kaggle

### Symptom: `condacolab.install()` hangs or fails with connection timeout

**Cause**: Kaggle's internet is intermittent; Miniconda (400+ MB) must be downloaded
from `repo.anaconda.com` or `github.com/conda-forge`.

**Fixes**:

- **Verify internet is enabled**: Notebook Settings (right panel) → **Internet → On**.
- **Retry**: The download is resumable. Run `condacolab.install()` again.
- **Manual download**: If it keeps failing, download Miniconda yourself:
  ```python
  !wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  !bash Miniconda3-latest-Linux-x86_64.sh -b -p /usr/local/conda/
  !eval "$(/usr/local/conda/bin/conda shell.bash hook)" && conda init
  ```

### Symptom: `pip install` times out (`ReadTimeoutError`)

**Cause**: Kaggle's outbound pip traffic can be slow for large packages like PyTorch.

**Fixes**:

- Increase pip timeout:
  ```python
  !pip install --default-timeout=300 torch torchaudio
  ```
- Use a mirror:
  ```python
  !pip install -i https://pypi.tuna.tsinghua.edu.cn/simple torch torchaudio
  ```
- Install core ML stack via conda-forge instead (this is already the default in
  our bootstrap — conda-forge uses CDNs that are faster on Kaggle).

### Symptom: Kaggle internet toggle is grayed out / restricted

Some Kaggle competitions restrict internet access. This project requires internet
for its entire pipeline (downloading Miniconda, conda packages, Hugging Face datasets,
pretrained model). If internet is restricted:

1. Enable internet in Notebook Settings (requires internet toggle to be available).
2. If the dataset competition enforces no-internet, you must **pre-download all
   dependencies** to the dataset input directory — see
   [Kaggle's offline dependency docs](https://www.kaggle.com/docs/datasets#offline-dependencies).

### Symptom: `conda install` fails with `CondaHTTPError`

**Cause**: Conda cannot reach the conda-forge CDN.

**Fixes**:

- Retry with verbose output:
  ```python
  !conda install -v -c pytorch -c nvidia -c conda-forge pytorch torchaudio pytorch-cuda=11.8 -y
  ```
- Use a different conda channel:
  ```python
  !conda install -c pytorch -c nvidia -c conda-forge pytorch torchaudio pytorch-cuda=11.8 -y
  ```
- If the environment is already partially created, resume with:
  ```python
  !conda install --rev 0 && conda install -c conda-forge pytorch ...
  ```

---

## 2. Internet / Connectivity on Colab

### Symptom: `condacolab.install()` kernel restart loops

**Cause**: CondaColab modifies `sys.executable`. On Colab this can sometimes cause
multiple restarts or an infinite restart loop.

**Fixes**:

- **Wait**: Let the restart complete fully (up to 2 minutes). Do not interrupt.
- **Manual approach**: Skip condacolab and use Colab's built-in environment instead.
  Colab's global packages are less restricted than Kaggle's. Run:
  ```python
  !pip install transformers accelerate peft bitsandbytes audiomentations soundfile
  !pip install 'datasets>=3.0.0,<4.0.0' --force-reinstall
  !pip uninstall torchcodec -y 2>/dev/null
  !pip install https://github.com/kpu/kenlm/archive/master.zip 2>&1 | tail -3
  !pip install pyctcdecode onnx onnxruntime pandas
  ```
  (No conda isolation needed on Colab — it works with plain pip in most cases.)

### Symptom: Colab GPU runtime disconnects during long training

**Cause**: Colab free-tier runtimes are limited to ~4 hours and disconnect on idle.

**Fixes**:

- **Pro+ / Pay-as-you-go**: Upgrade for longer runtimes (up to 24 h).
- **Checkpointing**: Training saves every 500 steps. You can resume from a checkpoint:
  ```python
  trainer.train(resume_from_checkpoint="./mms-kikuyu/checkpoint-500")
  ```
- **Keep-alive**: Add a cell that prints progress periodically to prevent idle timeout.
  Training itself logs every 50 steps, which keeps the runtime alive.

---

## 3. Dataset Access Errors

### Symptom: `load_dataset("Anv-ke/kikuyu", ...)` asks for login or returns 401

**Cause**: The dataset `Anv-ke/kikuyu` is **gated** — you must accept the terms and
authenticate with a Hugging Face token.

**Fix**:

1. Create a Hugging Face account at https://huggingface.co/join
2. Visit https://huggingface.co/datasets/Anv-ke/kikuyu and click
   "Agree and access repository" to accept the terms.
3. Generate a read token at https://huggingface.co/settings/tokens
4. Set the token before loading the dataset:
   ```python
   import os
   os.environ["HF_TOKEN"] = "hf_your_token_here"
   ```
   All scripts (`build_lm.py`, `train.py`, `inference.py`) read this
   automatically. Set it once per session.

### Symptom: `DatasetNotFoundError: Dataset 'Anv-ke/kikuyu' not found`

**Cause**: The repository name is case-sensitive. Make sure you use `Anv-ke/kikuyu`
(exactly as shown) — not `Anv-Ke/kik` or `anv-ke/kikuyu`.

### Symptom: `StreamingIterable is not iterable` or `StopIteration` during iteration

**Cause**: The streaming dataset exhausted its buffer or the connection to Hugging
Face's CDN dropped.

**Fix**: Recreate the dataset handle:
```python
dataset = load_dataset("Anv-ke/kikuyu", split="train", streaming=True)
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
```

### Symptom: `len()` not supported on streaming dataset

**Cause**: Streaming datasets do not know their length upfront. This is by design.

**Fix**: Use `itertools.islice` or `.take()` to iterate over known sizes:
```python
from itertools import islice
for sample in islice(dataset, 10):
    print(sample["transcription"])
```

---

## 4. CondaColab / Environment Bootstrap Failures

### Symptom: Kernel restarts and then `condacolab.check()` fails

**Cause**: The kernel restart did not pick up the Miniconda Python path.

**Fixes**:

- Run `condacolab.install()` again — it detects an existing installation and
  fixes the PATH.
- Manually ensure the conda Python is active:
  ```python
  import sys
  sys.executable = "/usr/local/conda/bin/python"
  ```
- As a fallback, install Miniconda directly (see Section 1, manual download).

### Symptom: `ModuleNotFoundError: No module named 'condacolab'` after restart

**Cause**: The kernel restarted but the new kernel does not have condacolab installed
(because it was installed in the old kernel's environment).

**Fix**: Reinstall condacolab on the first cell after restart:
```python
!pip install -q condacolab
import condacolab; condacolab.check()
```

### Symptom: `/usr/local/conda/bin/python` exists but `conda` command not found

**Fix**:
```python
!eval "$(/usr/local/conda/bin/conda shell.bash hook)"
```
Then verify: `!conda --version`

---

## 5. Conda Environment Issues

### Symptom: `conda create -n kaggle_env` fails with disk quota exceeded

**Cause**: Kaggle provides ~20 GB of writable disk. The conda environment +
cached packages can exceed this.

**Fixes**:

- Clean conda cache:
  ```python
  !conda clean -a -y
  ```
- Remove unused environments:
  ```python
  !conda env remove -n old_env_name
  ```
- Check disk usage:
  ```python
  !df -h /  # check /kaggle/working space
  !du -sh /usr/local/conda/
  ```

### Symptom: `source activate kaggle_env` fails (`activate: No such file`)

**Cause**: The conda environment was created but `source activate` is not available
in the shell.

**Fix**: Use `conda run -n kaggle_env` instead:
```python
!conda run -n kaggle_env python3 -c "import torch; print(torch.__version__)"
```

### Symptom: Conda create hangs at `Solving environment`

**Cause**: Conda's solver can be slow with the full pytorch + cuda stack.

**Fix**: Use `libmamba` solver (much faster):
```python
!conda install -n base conda-libmamba-solver -y
!conda create -n kaggle_env python=3.10 --solver=libmamba -y
```

---

## 6. CUDA / GPU Errors

### Symptom: `torch.cuda.is_available()` returns `False`

**Causes**: No GPU accelerator set, or wrong CUDA toolkit, or PyTorch compiled
without CUDA.

**Fixes**:

- **Kaggle**: Notebook Settings → Accelerator → **GPU T4 x2** or **GPU P100**.
- **Colab**: Runtime → Change runtime type → **T4 GPU** or **V100**.
- Verify CUDA version:
  ```python
  !source activate kaggle_env && python3 -c "import torch; print(torch.version.cuda)"
  ```
  Should be 11.8 or 12.x. If not, reinstall PyTorch with the correct CUDA:
  ```python
  !conda install -c pytorch -c nvidia -c conda-forge pytorch torchaudio pytorch-cuda=11.8 -y
  ```

### Symptom: CUDA out of memory during training

**Cause**: MMS-300M in 4-bit uses ~6 GB VRAM, but with gradients, activations,
and optimizer states the peak can reach 12-14 GB. A T4 (16 GB) should fit, but
background processes may reduce available memory.

**Fixes**:

1. Reduce `per_device_train_batch_size` from 8 → 4 or 2.
2. Increase `gradient_accumulation_steps` to compensate (4 instead of 2).
3. Enable `gradient_checkpointing` (already on by default).
4. Reduce `max_seq_length` if your processor supports it.
5. Free GPU memory:
   ```python
   import gc, torch; gc.collect(); torch.cuda.empty_cache()
   ```
6. Check what's using memory:
   ```python
   !nvidia-smi
   ```

### Symptom: `bitsandbytes` error: `CUDA SETUP: CUDA driver not found`

**Cause**: bitsandbytes needs a CUDA driver at runtime, or the installed version
does not match your PyTorch's CUDA version.

**Fixes**:

- Ensure PyTorch sees CUDA first (see above).
- Reinstall bitsandbytes matching your CUDA version:
  ```python
  !source activate kaggle_env && pip uninstall bitsandbytes -y
  !source activate kaggle_env && pip install bitsandbytes --no-binary bitsandbytes
  ```
- If using CUDA 12.x, install from source or use a pre-release:
  ```python
  !source activate kaggle_env && pip install bitsandbytes>=0.43.0
  ```

---

## 7. Package Installation Failures

### Symptom: `pip install bitsandbytes` fails on Kaggle (gcc error, missing headers)

**Cause**: bitsandbytes compiles a CUDA kernel at install time on some platforms.

**Fix**: Install via conda-forge (pre-compiled binary, no compilation needed):
```python
!conda install -c conda-forge bitsandbytes -y
```

### Symptom: `pip install kenlm` fails (missing `libboost` or `cmake`)

**Cause**: kenlm requires C++ compilation and Boost libraries.

**Fix**: Install via conda-forge/label/kenlm_dev (includes Python bindings + lmplz binary):
```python
!conda install -c conda-forge/label/kenlm_dev kenlm -y
```
Or use the pip wheel with a pre-installed compiler:
```python
!apt-get update && apt-get install -y libboost-all-dev cmake
!pip install kenlm
```

### Symptom: `pip install pyctcdecode` downgrades numpy

**Cause**: pyctcdecode depends on a specific numpy version range that conflicts
with Kaggle's pinned numpy.

**Fix**: Pin numpy before installing:
```python
!source activate kaggle_env && pip install numpy==1.26.4
!source activate kaggle_env && pip install pyctcdecode
```

### Symptom: `onnxruntime` import fails with `OSError: cannot load library`

**Cause**: The onnxruntime wheel may not match the system glibc or architecture.

**Fix**: Pin to a known-good version:
```python
!source activate kaggle_env && pip install onnxruntime==1.17.1
```

### Symptom: `audiomentations` fails to install or import

**Cause**: audiomentations depends on `librosa` which depends on `numba`, which
may conflict with the installed numpy.

**Fix**:
```python
!source activate kaggle_env && pip install numpy==1.26.4
!source activate kaggle_env && pip install audiomentations
```

---

## 8. Training Errors

### Symptom: `KeyError: 'input_values'` or `'labels'` in Trainer

**Cause**: The dataset mapping function did not produce the expected keys.

**Fix**: Verify your `prepare_dataset` function returns dicts with `input_values`,
`labels`, and (optionally) `attention_mask`. Run a debug check:
```python
sample = next(iter(dataset))
print(sample.keys())
```

### Symptom: Training loss is NaN

**Causes**: Learning rate too high, mixed precision instability, or corrupted data.

**Fixes**:

- Reduce `learning_rate` (e.g., 5e-5 → 2e-5).
- Disable `fp16` and use `bf16` instead (if supported).
- Check for empty or abnormally long audio files in the batch.
- Add gradient clipping:
  ```python
  training_args.max_grad_norm = 1.0
  ```

### Symptom: Training is very slow (~100 it/s or less)

**Causes**: Data loading bottleneck from streaming + audio decoding.

**Fixes**:

- Increase `dataloader_num_workers` (4-8, but Kaggle may limit this).
- Ensure `gradient_checkpointing=True` to trade compute for memory.
- Reduce `per_device_train_batch_size` if GPU is saturated.
- Check CPU usage with `!htop` (if available) to see if dataloader is the bottleneck.

### Symptom: `RuntimeError: CUDA error: device-side assert triggered`

**Cause**: Usually a label id out of range (e.g., CTC blank index mismatch).
The processor's CTC blank label id may not match the model's expectation.

**Fix**: Ensure you are using the same processor that matches the model:
```python
processor = AutoProcessor.from_pretrained("facebook/mms-300m-1024")
```
Verify labels are in range `[0, vocab_size-1]`.

---

## 9. ONNX / Quantization Errors

### Symptom: `torch.onnx.export` fails with `RuntimeError: Only tensors can be inputs`

**Cause**: The model still has LoRA adapter layers attached when exporting.

**Fix**: Merge the LoRA weights or export the base model without PEFT wrappers:
```python
from peft import PeftModel
base = AutoModelForCTC.from_pretrained("facebook/mms-300m-1024")
model = PeftModel.from_pretrained(base, "./mms-kikuyu/checkpoint-500")
model = model.merge_and_unload()  # merge LoRA into base weights
model.eval()
```

### Symptom: `quantize_dynamic` produces a broken ONNX model

**Cause**: Dynamic quantization may not support all operator types in the exported
graph.

**Fix**:
- Ensure the ONNX opset is 17 or higher (set `opset_version=17` in `torch.onnx.export`).
- Verify the ONNX model is valid:
  ```python
  import onnx
  model = onnx.load("mms_kikuyu.onnx")
  onnx.checker.check_model(model)
  ```

### Symptom: ONNX inference output is garbage (all same character repeated)

**Cause**: The ONNX model's output logits may need to be transposed or reshaped
compared to PyTorch's output.

**Fix**: Compare ONNX output against PyTorch output on the same input to debug:
```python
# PyTorch reference
with torch.no_grad():
    ref = model(torch_input).logits.numpy()
# ONNX
ort_out = sess.run(None, {"input_values": np_input})[0]
print("Shape match:", ref.shape == ort_out.shape)
print("Max diff:", np.abs(ref - ort_out).max())
```

---

## 10. Inference / Decoding Errors

### Symptom: `build_ctcdecoder` fails with `TypeError: expected str, bytes or os.PathLike`

**Cause**: The KenLM ARPA file path is incorrect or the file does not exist.

**Fix**: Verify the file:
```python
import os
print(os.path.abspath("kikuyu_3gram.arpa"))
print("Exists:", os.path.exists("kikuyu_3gram.arpa"))
```

### Symptom: Decoding produces empty strings for all samples

**Causes**:
- KenLM file is binary (`.klm`) instead of text (`.arpa`).
- Vocabulary mismatch between processor tokenizer and decoder.
- Logits are all close to zero (model not trained or ONNX broken).

**Fixes**:
- Ensure you built the LM with `--arpa kikuyu_3gram.arpa` (text format).
- Verify logits range: `print(logits.min(), logits.max())` — should be non-zero.
- Try decoding without LM first (greedy CTC):
  ```python
  import numpy as np
  ids = np.argmax(logits, axis=-1)
  print(processor.decode(ids[0]))
  ```

### Symptom: Inference is very slow (multiple seconds per sample)

**Cause**: ONNX running on CPU, or KenLM beam search with a very wide beam.

**Fixes**:
- Use ONNX Runtime with GPU provider (if available):
  ```python
  ort.InferenceSession("model.onnx", providers=["CUDAExecutionProvider"])
  ```
- Reduce beam width in `build_ctcdecoder` (default beam width is 100, try 10-30).
- Quantize to INT8 to reduce model size (already done).

### Symptom: `pyctcdecode` throws `IndexError: index out of range` during decode

**Cause**: The token ids in the logits exceed the decoder's vocabulary size.

**Fix**: Ensure the decoder vocabulary matches the model's vocab exactly:
```python
vocab = processor.tokenizer.get_vocab()
print(f"Vocab size: {len(vocab)}")
print(f"Logits last dim: {logits.shape[-1]}")
# These should match (minus the CTC blank if excluded)
```

---

> **Still stuck?** Open an issue at
> [github.com/meshackbahati/kikuyu-asr/issues](https://github.com/meshackbahati/kikuyu-asr/issues)
> with the full error trace and your environment details (Kaggle/Colab, GPU type,
> Python version).
