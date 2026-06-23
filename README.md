# Kikuyu ASR — Automatic Speech Recognition for Kikuyu (Gikuyu)

Fine-tunes Meta AI's **MMS-300M-1024** on 754 hours of Kikuyu speech using **QLoRA**, integrates a **KenLM 3-gram** language model for beam search rescoring, and targets edge deployment via **ONNX + INT8 quantization**. Designed to run on consumer GPUs (16 GB VRAM).

---

## Pipeline

```mermaid
flowchart LR
    A["Audio In<br/>(16 kHz mono)"] --> B["MMS-300M-1024<br/>wav2vec2 CTC"]
    B --> C["Beam Search<br/>+ KenLM 3-gram"]
    C --> D["Text Out<br/>(Kikuyu)"]
    B -.-> E["QLoRA<br/>(rank 64)"]
    E -.-> F["ONNX INT8<br/>(~350 MB)"]
```

## Overview

| Component | Detail |
|-----------|--------|
| **Base Model** | `facebook/mms-300m-1024` (300M params, wav2vec2 CTC) |
| **Fine-Tuning** | QLoRA (4-bit NF4, LoRA rank 64) |
| **Training Data** | 754 h Kikuyu (183 h read + 571 h spontaneous) |
| **Augmentation** | Speed perturbation, additive noise, clipping distortion, SpecAugment |
| **LM Decoding** | KenLM 3-gram + pyctcdecode beam search |
| **Edge Format** | ONNX with INT8 dynamic quantization (~350 MB) |
| **License** | MIT |

---

## Repository Structure

```
kikuyu-asr/
├── blueprint/              # Technical blueprint (research reference)
├── src/
│   ├── train.py            # Training script (QLoRA)
│   ├── inference.py        # Inference on evaluation data
│   ├── quantize.py         # ONNX export + INT8 quantization
│   ├── preprocess.py       # Text normalization + audio preprocessing
│   └── augment.py          # Data augmentation pipeline
├── lm/
│   ├── build_lm.sh         # KenLM build script
│   └── loanwords.txt       # Code-switching loanword list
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

### 2. Download Data

```python
from datasets import load_dataset
train = load_dataset("Anv-Ke", "kik", split="train", streaming=True)
eval  = load_dataset("DigitalUmuganda/anv_test_data_nt", split="test")
```

### 3. Build Language Model

```bash
bash lm/build_lm.sh
```

### 4. Train

```bash
python src/train.py --config configs/lora_config.yaml
```

Expected: ~4 h on a T4 GPU (16 GB VRAM), ~12-14 GB VRAM peak.

### 5. Export & Quantize

```bash
python src/quantize.py
```

Produces `mms_kikuyu_int8.onnx` (~350 MB).

### 6. Run Inference

```bash
python src/inference.py --model mms_kikuyu_int8.onnx --output predictions.csv
```

---

## License

MIT — see [LICENSE](LICENSE).

---

## References

1. Meta AI MMS — *Scaling Speech Technology to 1,000+ Languages* (Pratap et al., 2023)
2. QLoRA — *Efficient Finetuning of Quantized LLMs* (Dettmers et al., NeurIPS 2023)
3. LoRA — *Low-Rank Adaptation of Large Language Models* (Hu et al., ICLR 2022)
4. KenLM — *Faster and Smaller Language Model Queries* (Heafield, 2011)
5. SpecAugment — *A Simple Data Augmentation Method for ASR* (Park et al., Interspeech 2019)
