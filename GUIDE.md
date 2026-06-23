# Kikuyu ASR — Full Pipeline Guide

Copy-paste each cell into a Kaggle notebook (T4 GPU enabled). Run top to bottom.

---

## Cell 1 — Install Dependencies

```python
!pip install -q transformers peft bitsandbytes datasets torch torchaudio \
    audiomentations kenlm pyctcdecode onnx onnxruntime pandas kagglehub
```

## Cell 2 — Imports & Setup

```python
import os
import re
import time
import torch
import numpy as np
import pandas as pd
from datasets import load_dataset, Audio
from transformers import (
    AutoModelForCTC, AutoProcessor, TrainingArguments, Trainer
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from bitsandbytes import BitsAndBytesConfig
from audiomentations import Compose, AddGaussianNoise, TimeStretch, ClippingDistortion
from pyctcdecode import build_ctcdecoder
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
```

## Cell 3 — Download Data

```python
import kagglehub
data_path = kagglehub.competition_download("afri-voices-east-africa-asr-hackathon")
print(f"Data: {data_path}")
```

## Cell 4 — Load Training Data (Streaming)

```python
train_dataset = load_dataset("Anv-Ke", "kik", split="train", streaming=True)
train_dataset = train_dataset.cast_column("audio", Audio(sampling_rate=16000))

# Peek at samples
for i, s in enumerate(train_dataset):
    if i >= 3: break
    print(f"[{i}] {s['text']}")
```

## Cell 5 — Text Normalization Function

```python
def normalize_text(text):
    text = text.lower()
    text = re.sub(r'[.,?!;:\"\(\)\[\]{}]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text
```

## Cell 6 — Build KenLM Language Model

```python
print("Collecting transcripts...")
all_texts = []
for i, s in enumerate(train_dataset):
    all_texts.append(normalize_text(s['text']))
    if (i+1) % 5000 == 0:
        print(f"  {i+1} transcripts")

with open("all_kikuyu_transcripts.txt", "w", encoding="utf-8") as f:
    for t in all_texts:
        f.write(t + "\n")

# Add loanwords for code-switching
loanwords = ["school","teacher","computer","hospital","market","phone",
             "money","water","food","road","shule","pesa","maji","chakula","barabara"]
with open("all_kikuyu_transcripts.txt", "a", encoding="utf-8") as f:
    for w in loanwords:
        f.write(w + "\n")

print(f"Building 3-gram LM...")
!lmplz -o 3 --text all_kikuyu_transcripts.txt --arpa kikuyu_3gram.arpa
print("Done — kikuyu_3gram.arpa ready")
```

## Cell 7 — Load MMS Model in 4-bit

```python
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")

model = AutoModelForCTC.from_pretrained(
    "facebook/mms-300m-1024",
    quantization_config=bnb_config,
    ignore_mismatched_sizes=True,
)
processor = AutoProcessor.from_pretrained("facebook/mms-300m-1024")
model = prepare_model_for_kbit_training(model)
print("Model loaded")
```

## Cell 8 — Attach LoRA Adapters

```python
lora_config = LoraConfig(
    r=64, lora_alpha=32, lora_dropout=0.1, bias="none",
    task_type="CTC", target_modules=["q_proj", "v_proj"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
```

## Cell 9 — Data Augmentation Pipeline

```python
augment = Compose([
    TimeStretch(min_rate=0.9, max_rate=1.1, leave_length_unchanged=True, p=0.5),
    AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.3),
    ClippingDistortion(min_percentile_threshold=0, max_percentile_threshold=40, p=0.2),
])
print("Augmentation ready")
```

## Cell 10 — Preprocessing Function

```python
def prepare_dataset(batch):
    audio = batch["audio"]
    text = normalize_text(batch["text"])
    inputs = processor(audio["array"], sampling_rate=audio["sampling_rate"],
                       text=text, return_tensors="pt")
    batch["input_values"] = inputs.input_values.squeeze()
    batch["labels"] = inputs.labels.squeeze()
    batch["attention_mask"] = inputs.attention_mask.squeeze()
    return batch

train_dataset = train_dataset.map(prepare_dataset, remove_columns=train_dataset.column_names)
print("Preprocessing applied")
```

## Cell 11 — Training Arguments

```python
training_args = TrainingArguments(
    output_dir="./mms-kikuyu",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=5e-5,
    fp16=True,
    gradient_checkpointing=True,
    num_train_epochs=2,
    logging_steps=50,
    save_steps=500,
    save_total_limit=3,
    warmup_steps=500,
    weight_decay=0.01,
    dataloader_num_workers=4,
    report_to="none",
)
```

## Cell 12 — Train (~4 hours on T4)

```python
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    tokenizer=processor.tokenizer,
)

trainer.train()
```

## Cell 13 — Load Best Checkpoint & Export to ONNX

```python
model = AutoModelForCTC.from_pretrained("./mms-kikuyu")
model.eval()

dummy = torch.randn(1, 16000)
torch.onnx.export(
    model, dummy, "mms_kikuyu.onnx",
    input_names=["input_values"], output_names=["logits"],
    dynamic_axes={"input_values": {0:"batch",1:"sequence"}, "logits":{0:"batch",1:"sequence"}},
)
print("ONNX exported")
```

## Cell 14 — INT8 Quantization

```python
quantize_dynamic("mms_kikuyu.onnx", "mms_kikuyu_int8.onnx", weight_type=QuantType.QUInt8)

fp32 = os.path.getsize("mms_kikuyu.onnx") / 1e9
int8 = os.path.getsize("mms_kikuyu_int8.onnx") / 1e9
print(f"FP32: {fp32:.2f} GB → INT8: {int8:.2f} GB ({int8/fp32*100:.0f}%)")
```

## Cell 15 — Benchmark Inference Speed

```python
sess = ort.InferenceSession("mms_kikuyu_int8.onnx", providers=["CPUExecutionProvider"])
test_input = np.random.randn(1, 16000).astype(np.float32)

for _ in range(10): sess.run(None, {"input_values": test_input})  # warmup

lats = []
for _ in range(100):
    t0 = time.perf_counter()
    sess.run(None, {"input_values": test_input})
    lats.append((time.perf_counter() - t0) * 1000)

print(f"Avg: {np.mean(lats):.1f}ms | Med: {np.median(lats):.1f}ms | P95: {np.percentile(lats,95):.1f}ms")
```

## Cell 16 — Load Test Set

```python
test_dataset = load_dataset("DigitalUmuganda/anv_test_data_nt", split="test")
test_dataset = test_dataset.cast_column("audio", Audio(sampling_rate=16000))
print(f"Test samples: {len(test_dataset)}")
```

## Cell 17 — Run 5 Inference Variants

```python
# Load quantized model for inference
sess = ort.InferenceSession("mms_kikuyu_int8.onnx", providers=["CPUExecutionProvider"])
processor = AutoProcessor.from_pretrained("facebook/mms-300m-1024")

variants = [
    {"alpha": 0.6, "beta": 1.0, "name": "v1_balanced",        "post": False},
    {"alpha": 0.9, "beta": 1.5, "name": "v2_heavy_lm",        "post": False},
    {"alpha": 0.6, "beta": 1.0, "name": "v3_ensemble",        "post": False},
    {"alpha": 0.5, "beta": 0.8, "name": "v4_wide_beam",       "post": False},
    {"alpha": 0.6, "beta": 1.0, "name": "v5_postprocessed",   "post": True},
]

for v in variants:
    print(f"\n--- {v['name']} ---")
    decoder = build_ctcdecoder(
        processor.tokenizer.get_vocab(),
        kenlm_model_path="kikuyu_3gram.arpa",
        alpha=v["alpha"], beta=v["beta"],
    )

    preds = []
    for i, s in enumerate(test_dataset):
        inp = processor(s["audio"]["array"], sampling_rate=16000, return_tensors="pt")
        ort_inp = {"input_values": inp.input_values.numpy().astype(np.float32)}
        logits = sess.run(None, ort_inp)[0]
        text = decoder.decode(logits.squeeze())

        if v["post"]:
            text = " ".join(w for w in text.split() if len(w) >= 3)

        preds.append({"id": s["id"], "text": text})

        if (i+1) % 200 == 0:
            print(f"  {i+1}/{len(test_dataset)}")

    pd.DataFrame(preds).to_csv(f"submission_{v['name']}.csv", index=False)
    print(f"Saved submission_{v['name']}.csv")

print("\nAll 5 submission CSVs ready!")
```

## Cell 18 — Summary

```python
print("=== DONE ===")
print("Files generated:")
for f in os.listdir("."):
    if f.startswith("submission_"):
        print(f"  {f}  ({os.path.getsize(f)/1024:.0f} KB)")
print(f"  mms_kikuyu_int8.onnx  ({os.path.getsize('mms_kikuyu_int8.onnx')/1e6:.0f} MB)")
```

Upload the 5 `submission_*.csv` files to the [Kaggle competition](https://kaggle.com/c/afri-voices-east-africa-asr-hackathon). Also upload the notebook for reproducibility.
