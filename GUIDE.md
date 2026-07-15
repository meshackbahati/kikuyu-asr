# Kikuyu ASR — Full Pipeline Guide

Copy-paste each cell into a notebook with a T4 GPU. Run top to bottom.

---

## Bootstrap — Isolated Conda Environment

Kaggle's global Python has pinned packages that break when you `pip install`
our dependencies. These cells bootstrap a **pristine Miniconda environment**
completely isolated from Kaggle's broken global packages.

**The kernel will restart once after Cell B1** — this is normal and expected.

### Cell B1 — Install CondaColab (kernel restarts)

```python
!pip install -q condacolab
import condacolab
condacolab.install()
# After kernel restart, continue from Cell B2.
```

### Cell B2 — Install all packages inside a named conda environment

After restart, the kernel is running inside Miniconda, isolated from Kaggle's global Python.

```python
import condacolab
condacolab.check()  # verify conda is active

# Choose your environment name — change "asr_env" to anything you like
ENV = "asr_env"

# Create clean environment with Python 3.10
!conda create -n $ENV python=3.10 -y

# Core ML stack — install INSIDE $ENV using -n flag
!conda install -n $ENV -c pytorch -c nvidia -c conda-forge 'pytorch>=2.6.0' torchvision torchaudio pytorch-cuda=11.8 -y
!conda install -n $ENV -c conda-forge transformers 'datasets>=3.0.0,<4.0.0' accelerate -y
!conda install -n $ENV -c conda-forge/label/kenlm_dev kenlm -y

# Pip-only packages — also inside $ENV
!conda run -n $ENV pip install peft bitsandbytes audiomentations pyctcdecode onnx onnxruntime pandas

# Force datasets <4 (conda may skip downgrade in existing envs)
!conda run -n $ENV pip install 'datasets>=3.0.0,<4.0.0' soundfile --force-reinstall -q
```

### Cell B3 — Verify environment

```python
import torch, transformers, datasets, bitsandbytes, kenlm, pyctcdecode, onnxruntime
print("All imports OK")
print(f"PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
```

### Cell B4 — Set Hugging Face token (gated dataset)

The dataset `Anv-ke/kikuyu` is **gated**. Get a read token at
https://huggingface.co/settings/tokens, then paste it below:

```python
import os
os.environ["HF_TOKEN"] = "hf_your_token_here"
```

All scripts (`build_lm.py`, `train.py`, `inference.py`) automatically pick
up `HF_TOKEN` from the environment — you only set it once per session.

---

## Pipeline

All cells run natively inside the isolated conda environment (the kernel is
already running inside `$ENV` after bootstrap).  

**If you run these steps as scripts** (not notebook cells), wrap commands with
`conda run -n $ENV`:
```bash
conda run -n $ENV python3 src/train.py
conda run -n $ENV python3 src/quantize.py
```

## Cell 1 — Load Training Data

The dataset `Anv-ke/kikuyu` has splits `train` (754 h), `validation`, and `test`.
Data is loaded with streaming to handle the 215 GB total size:

```python
from datasets import load_dataset, Audio

train_dataset = load_dataset("Anv-ke/kikuyu", split="train", streaming=True)

# Fine-grained control for large datasets:
# First 100 samples (quick testing):
# train_dataset = load_dataset("Anv-ke/kikuyu", split="train", streaming=True).take(100)
# Every 10th shard (sparse sampling):
# train_dataset = load_dataset("Anv-ke/kikuyu", split="train", streaming=True).shard(10, 0)
# Skip first 1000, take 500:
# train_dataset = load_dataset("Anv-ke/kikuyu", split="train", streaming=True).skip(1000).take(500)

train_dataset = train_dataset.cast_column("audio", Audio(sampling_rate=16000))

for i, s in enumerate(train_dataset):
    if i >= 3: break
    print(f"[{i}] {s['transcription']}")
```

## Cell 2 — Text Normalization

```python
import re

def normalize_text(text):
    text = text.lower()
    text = re.sub(r'[.,?!;:"(){}[\]]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text
```

## Cell 3 — Build KenLM Language Model

For best LM coverage, collect all transcripts from the training split.
We read just the `transcription` column from the raw parquet files using
`HfFileSystem` + pyarrow — no audio WAV data is downloaded or decoded.

```python
import os, re
from huggingface_hub import login, HfFileSystem
from pyarrow.parquet import ParquetFile

if token := os.environ.get("HF_TOKEN"):
    login(token=token)

def normalize_text(text):
    text = re.sub(r'[.,?!;:\"(){}[\]]', '', text.lower())
    text = re.sub(r'\s+', ' ', text).strip()
    return text

texts = []
fs = HfFileSystem()
parquet_files = sorted(fs.glob("datasets/Anv-ke/kikuyu/train/**/*.parquet"))
print(f"Found {len(parquet_files)} parquet files")
for i, parquet_path in enumerate(parquet_files):
    with fs.open(parquet_path) as f:
        pf = ParquetFile(f)
        for batch in pf.iter_batches(batch_size=4096, columns=["transcription"]):
            for t in batch["transcription"]:
                t = t.as_py()
                if t:
                    texts.append(normalize_text(t))
    if (i+1) % 20 == 0:
        print(f"  [{i+1}/{len(parquet_files)}] {len(texts)} texts")
print(f"Total: {len(texts)} texts from {len(parquet_files)} files")

with open("all_kikuyu_transcripts.txt", "w", encoding="utf-8") as f:
    for t in texts:
        f.write(t + "\n")

loanwords = ["school","teacher","computer","hospital","market","phone",
             "money","water","food","road","shule","pesa","maji","chakula","barabara"]
with open("all_kikuyu_transcripts.txt", "a", encoding="utf-8") as f:
    for w in loanwords:
        f.write(w + "\n")

print("Building 3-gram LM...")
!lmplz -o 3 --text all_kikuyu_transcripts.txt --arpa kikuyu_3gram.arpa
print("Done — kikuyu_3gram.arpa ready")
```

## Cell 4 — Load Model (QLoRA 4-bit)

```python
from transformers import AutoModelForCTC, AutoProcessor, BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")

model = AutoModelForCTC.from_pretrained(
    "facebook/mms-300m",
    quantization_config=bnb_config,
    ignore_mismatched_sizes=True,
)
processor = AutoProcessor.from_pretrained("facebook/mms-300m")
model = prepare_model_for_kbit_training(model)
print("Model loaded in 4-bit")
```

## Cell 5 — Attach LoRA

```python
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=64, lora_alpha=32, lora_dropout=0.1, bias="none",
    task_type="CTC", target_modules=["q_proj", "v_proj"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
```

## Cell 6 — Augmentation Pipeline

```python
from audiomentations import Compose, AddGaussianNoise, TimeStretch, ClippingDistortion

augment = Compose([
    TimeStretch(min_rate=0.9, max_rate=1.1, leave_length_unchanged=True, p=0.5),
    AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.3),
    ClippingDistortion(min_percentile_threshold=0, max_percentile_threshold=40, p=0.2),
])
print("Augmentation ready")
```

## Cell 7 — Preprocessing

```python
def prepare_dataset(batch):
    audio = batch["audio"]
    text = normalize_text(batch["transcription"])
    inputs = processor(audio["array"], sampling_rate=audio["sampling_rate"],
                       text=text, return_tensors="pt")
    batch["input_values"] = inputs.input_values.squeeze()
    batch["labels"] = inputs.labels.squeeze()
    batch["attention_mask"] = inputs.attention_mask.squeeze()
    return batch

train_dataset = train_dataset.map(prepare_dataset, remove_columns=train_dataset.column_names)
print("Preprocessing applied")
```

## Cell 8 — Training Config

```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./mms-kikuyu",
    per_device_train_batch_size=8,   # reduce to 4 if OOM
    gradient_accumulation_steps=2,   # increase to 4 if batch_size=4
    learning_rate=5e-5,
    fp16=True,
    bf16=False,
    gradient_checkpointing=True,
    max_grad_norm=1.0,
    num_train_epochs=2,
    logging_steps=50,
    save_steps=500,
    save_total_limit=3,
    warmup_steps=500,
    weight_decay=0.01,
    dataloader_num_workers=2,       # 2 for Colab stability
    report_to="none",
)
```

## Cell 9 — Train (~4 hours)

```python
from transformers import Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    tokenizer=processor.tokenizer,
)

trainer.train()
```

## Cell 10 — Export to ONNX (merge LoRA first)

```python
from peft import PeftModel
import glob

# Find latest checkpoint
checkpoints = sorted(glob.glob("./mms-kikuyu/checkpoint-*"))
ckpt = checkpoints[-1] if checkpoints else "./mms-kikuyu"
print(f"Using checkpoint: {ckpt}")

# Load base + LoRA and merge
base = AutoModelForCTC.from_pretrained("facebook/mms-300m")
model = PeftModel.from_pretrained(base, ckpt)
model = model.merge_and_unload()
model.eval()

dummy = torch.randn(1, 16000)
torch.onnx.export(
    model, dummy, "mms_kikuyu.onnx",
    input_names=["input_values"], output_names=["logits"],
    dynamic_axes={"input_values": {0:"batch",1:"sequence"}, "logits":{0:"batch",1:"sequence"}},
    opset_version=17,
)
print("ONNX exported")
```

## Cell 11 — INT8 Quantization + Verification

```python
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnx

quantize_dynamic("mms_kikuyu.onnx", "mms_kikuyu_int8.onnx", weight_type=QuantType.QUInt8)

fp32 = os.path.getsize("mms_kikuyu.onnx") / 1e6
int8 = os.path.getsize("mms_kikuyu_int8.onnx") / 1e6
print(f"FP32: {fp32:.0f} MB -> INT8: {int8:.0f} MB ({int8/fp32*100:.0f}%)")

# Validate ONNX model
onnx_model = onnx.load("mms_kikuyu_int8.onnx")
onnx.checker.check_model(onnx_model)
print("ONNX validation passed")
```

## Cell 12 — Benchmark

```python
import time, numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("mms_kikuyu_int8.onnx", providers=["CPUExecutionProvider"])
test_input = np.random.randn(1, 16000).astype(np.float32)

for _ in range(10): sess.run(None, {"input_values": test_input})

lats = []
for _ in range(100):
    t0 = time.perf_counter()
    sess.run(None, {"input_values": test_input})
    lats.append((time.perf_counter() - t0) * 1000)

print(f"Avg: {np.mean(lats):.1f}ms | P95: {np.percentile(lats, 95):.1f}ms")
```

## Cell 13 — Load Evaluation Data

```python
from datasets import load_dataset, Audio

eval_dataset = load_dataset("Anv-ke/kikuyu", split="validation", streaming=True)

# Alternative splits:
# eval_dataset = load_dataset("Anv-ke/kikuyu", split="test", streaming=True)
# eval_dataset = load_dataset("Anv-ke/kikuyu", split="validation", streaming=True).take(50)

eval_dataset = eval_dataset.cast_column("audio", Audio(sampling_rate=16000))
for i, s in enumerate(eval_dataset):
    if i >= 3: break
    print(f"[{i}] {s['transcription']}")
```

## Cell 14 — Run Inference with Multiple Decoding Configs

```python
from pyctcdecode import build_ctcdecoder
import pandas as pd

sess = ort.InferenceSession("mms_kikuyu_int8.onnx", providers=["CPUExecutionProvider"])
processor = AutoProcessor.from_pretrained("facebook/mms-300m")

configs = [
    {"alpha": 0.6, "beta": 1.0, "name": "balanced"},
    {"alpha": 0.9, "beta": 1.5, "name": "heavy_lm"},
    {"alpha": 0.5, "beta": 0.8, "name": "wide_beam"},
    {"alpha": 0.6, "beta": 1.0, "name": "postprocessed", "post": True},
]

for cfg in configs:
    print(f"\n--- {cfg['name']} ---")
    decoder = build_ctcdecoder(
        processor.tokenizer.get_vocab(),
        kenlm_model_path="kikuyu_3gram.arpa",
        alpha=cfg["alpha"], beta=cfg["beta"],
    )

    preds = []
    for i, s in enumerate(eval_dataset):
        inp = processor(s["audio"]["array"], sampling_rate=16000, return_tensors="pt")
        ort_inp = {"input_values": inp.input_values.numpy().astype(np.float32)}
        logits = sess.run(None, ort_inp)[0]
        text = decoder.decode(logits.squeeze())

        if cfg.get("post"):
            text = " ".join(w for w in text.split() if len(w) >= 3)

        preds.append({"id": s["filename"], "text": text})
        if (i+1) % 200 == 0:
            print(f"  {i+1}/{len(eval_dataset)}")

    pd.DataFrame(preds).to_csv(f"predictions_{cfg['name']}.csv", index=False)
    print(f"Saved predictions_{cfg['name']}.csv")

print("\nAll predictions generated!")
```

## Cell 15 — Summary

```python
for f in os.listdir("."):
    if f.startswith("predictions_"):
        print(f"  {f}  ({os.path.getsize(f)/1024:.0f} KB)")
print(f"  mms_kikuyu_int8.onnx  ({os.path.getsize('mms_kikuyu_int8.onnx')/1e6:.0f} MB)")
```
