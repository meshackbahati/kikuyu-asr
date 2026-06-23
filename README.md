# Kikuyu ASR — Automatic Speech Recognition for Kikuyu (Gikuyu)

Fine-tunes Meta AI's **MMS-300M-1024** on 754 hours of Kikuyu speech using **LoRA**, and targets edge deployment via **ONNX + INT8 quantization**. Designed to run on consumer GPUs (16 GB VRAM).

---

## Pipeline

```mermaid
flowchart LR
    A["Audio In<br/>(16 kHz mono)"] --> B["MMS-300M-1024<br/>wav2vec2 CTC"]
    B --> C["Greedy Decode<br/>(CTC)"]
    C --> D["Text Out<br/>(Kikuyu)"]
    B -.-> E["LoRA<br/>(rank 64)"]
    E -.-> F["ONNX INT8<br/>(~350 MB)"]
```

## Overview

| Component | Detail |
|-----------|--------|
| **Base Model** | `facebook/mms-300m-1024` (300M params, wav2vec2 CTC) |
| **Fine-Tuning** | LoRA (rank 64 on FP16 model) |
| **Training Data** | 754 h Kikuyu (183 h read + 571 h spontaneous) |
| **Augmentation** | Speed perturbation, additive noise, clipping distortion |
| **Decoding** | Greedy CTC via `processor.decode()` |
| **Edge Format** | ONNX with INT8 dynamic quantization (~350 MB) |
| **License** | MIT |

---

## Repository Structure

```
kikuyu-asr/
├── blueprint/              # Technical blueprint (research reference)
├── src/
│   ├── train.py            # Training script (LoRA)
│   ├── inference.py        # Inference on evaluation data
│   ├── quantize.py         # ONNX export + INT8 quantization
│   ├── preprocess.py       # Text normalization + audio preprocessing
│   └── augment.py          # Data augmentation pipeline
├── configs/
│   ├── lora_config.yaml    # LoRA hyperparameters
│   └── training_args.yaml  # Training arguments
├── reports/                # Benchmarking and technical reports
├── notebooks/
│   └── asr_pipeline.ipynb  # End-to-end pipeline notebook
├── requirements.txt        # Python dependencies
├── README.md
└── ROADMAP.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train

```bash
python src/train.py
```

Expected: ~4 h on a T4 GPU (16 GB VRAM), ~12-14 GB VRAM peak.

### 3. Export & Quantize

```bash
python src/quantize.py
```

Produces `mms_kikuyu_int8.onnx` (~350 MB).

### 4. Run Inference

```bash
python src/inference.py --output predictions.csv
```

---

## License

MIT — see [LICENSE](LICENSE).

---

## References

1. Meta AI MMS — *Scaling Speech Technology to 1,000+ Languages* (Pratap et al., 2023)
2. LoRA — *Low-Rank Adaptation of Large Language Models* (Hu et al., ICLR 2022)
3. SpecAugment — *A Simple Data Augmentation Method for ASR* (Park et al., Interspeech 2019)
