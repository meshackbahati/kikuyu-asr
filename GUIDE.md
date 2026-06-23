# Kikuyu ASR — Full Pipeline Guide

Copy-paste each cell into a Kaggle notebook with a T4 GPU. Run top to bottom.

---

## Cell 1 — Install Dependencies

```python
!pip install -q peft datasets audiomentations kenlm pyctcdecode onnx onnxruntime accelerate
```

## Cell 2 — Setup

```python
import os, torch
from datasets import load_dataset, Audio

print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
```

## Cell 3 — Load & Explore Data

```python
ds = load_dataset("Anv-Ke", "kik", split="train", streaming=True)
ds = ds.cast_column("audio", Audio(sampling_rate=16000))

for i, s in enumerate(ds):
    if i >= 3: break
    print(f"[{i}] {s['text']}")
```

## Cell 4 — Build KenLM

```python
import re

def norm(t):
    return re.sub(r'[.,?!;:\"\(\)\[\]{}]', '', t.lower()).strip()

texts = []
for i, s in enumerate(ds):
    texts.append(norm(s['text']))
    if (i+1) % 5000 == 0: print(f"  {i+1}")

with open("all_kikuyu_transcripts.txt", "w") as f:
    for t in texts: f.write(t + "\n")

# Loanwords for code-switching
for w in ["school","teacher","computer","hospital","market","phone",
          "money","water","food","road","shule","pesa","maji","chakula","barabara"]:
    with open("all_kikuyu_transcripts.txt", "a") as f: f.write(w + "\n")

!lmplz -o 3 --text all_kikuyu_transcripts.txt --arpa kikuyu_3gram.arpa
```

## Cell 5 — Train

```python
!python src/train.py
```

~4 hours on T4.

## Cell 6 — Export to ONNX & Quantize

```python
!python src/quantize.py
```

## Cell 7 — Benchmark

```python
import time, numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("mms_kikuyu_int8.onnx", providers=["CPUExecutionProvider"])
inp = np.random.randn(1, 16000).astype(np.float32)

for _ in range(10): sess.run(None, {"input_values": inp})

lats = []
for _ in range(100):
    t0 = time.perf_counter()
    sess.run(None, {"input_values": inp})
    lats.append((time.perf_counter() - t0) * 1000)

print(f"Avg: {np.mean(lats):.1f}ms | P95: {np.percentile(lats, 95):.1f}ms")
```

## Cell 8 — Load Evaluation Data

```python
eval_ds = load_dataset("DigitalUmuganda/anv_test_data_nt", split="test")
eval_ds = eval_ds.cast_column("audio", Audio(sampling_rate=16000))
print(f"Samples: {len(eval_ds)}")
```

## Cell 9 — Run Inference

```python
!python src/inference.py --alpha 0.6 --beta 1.0 --output predictions_balanced.csv
!python src/inference.py --alpha 0.9 --beta 1.5 --output predictions_heavy_lm.csv
!python src/inference.py --alpha 0.5 --beta 0.8 --output predictions_wide_beam.csv
```

## Cell 10 — Summary

```python
for f in os.listdir("."):
    if f.startswith("predictions_"):
        print(f"  {f}  ({os.path.getsize(f)/1024:.0f} KB)")
print(f"  mms_kikuyu_int8.onnx  ({os.path.getsize('mms_kikuyu_int8.onnx')/1e6:.0f} MB)")
```
