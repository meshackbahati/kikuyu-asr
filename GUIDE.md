# Kikuyu ASR — Full Pipeline Guide

Copy-paste each cell into a Kaggle notebook with a T4 GPU. Run top to bottom.

---

## Cell 1 — Install Dependencies

```python
!pip install -q peft datasets accelerate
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

## Cell 4 — Train

```python
!python src/train.py
```

~4 hours on T4.

## Cell 5 — Load Evaluation Data

```python
eval_ds = load_dataset("DigitalUmuganda/anv_test_data_nt", split="test")
eval_ds = eval_ds.cast_column("audio", Audio(sampling_rate=16000))
print(f"Samples: {len(eval_ds)}")
```

## Cell 6 — Run Inference

```python
!python src/inference.py --output predictions.csv
```

## Cell 7 — Summary

```python
for f in os.listdir("."):
    if f.endswith(".csv"):
        print(f"  {f}  ({os.path.getsize(f)/1024:.0f} KB)")
```
