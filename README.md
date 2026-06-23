# Kikuyu ASR — Automatic Speech Recognition for Kikuyu (Gikuyu)

Kikuyu ASR system built for the **Afri-Voices East Africa ASR Hackathon** (Kikuyu Track). Fine-tunes Meta AI's **MMS-300M-1024** on 754 hours of Kikuyu speech using **QLoRA**, integrates a **KenLM 3-gram** language model for beam search rescoring, and targets edge deployment via **ONNX + INT8 quantization**. Designed to run on **Kaggle T4** or **Google Colab Free Tier (T4)** GPUs.

**Target**: WER < 12% · **Model**: < 1B parameters · **Device**: ≤ 8 GB RAM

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
│   ├── train.py            # Full training script (QLoRA)
│   ├── inference.py        # Inference on test set
│   ├── quantize.py         # ONNX export + INT8 quantization
│   ├── preprocess.py       # Text normalization + audio preprocessing
│   └── augment.py          # Data augmentation pipeline
├── lm/
│   ├── build_lm.sh         # KenLM build script
│   └── loanwords.txt       # Code-switching loanword list
├── configs/
│   ├── lora_config.yaml    # LoRA hyperparameters
│   └── training_args.yaml  # Training arguments
├── reports/                # Hardware validation + technical report
├── notebooks/
│   └── kaggle_notebook.ipynb  # End-to-end Kaggle notebook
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
import kagglehub
path = kagglehub.competition_download("afri-voices-east-africa-asr-hackathon")
```

Or via Hugging Face:

```python
from datasets import load_dataset
train = load_dataset("Anv-Ke", "kik", split="train", streaming=True)
test  = load_dataset("DigitalUmuganda/anv_test_data_nt", split="test")
```

### 3. Build Language Model

```bash
bash lm/build_lm.sh
```

### 4. Train

```bash
python src/train.py --config configs/lora_config.yaml
```

Expected: ~4 h on a Kaggle T4 or Google Colab T4 (16 GB VRAM), ~12-14 GB VRAM peak.

### 5. Export & Quantize

```bash
python src/quantize.py
```

Produces `mms_kikuyu_int8.onnx` (~350 MB).

### 6. Run Inference

```bash
python src/inference.py --model mms_kikuyu_int8.onnx --output submission.csv
```

### 7. Submit

Upload the 5 generated CSVs (`submission_v1.csv` – `submission_v5.csv`) to Kaggle.

---

## Submission Strategy

| Variant | Model | Beam Width | Alpha | Beta | Strategy |
|---------|-------|------------|-------|------|----------|
| **1** | MMS-LoRA (best) | 5 | 0.6 | 1.0 | Balanced baseline |
| **2** | MMS-LoRA (best) | 5 | 0.9 | 1.5 | Heavy LM bias |
| **3** | MMS + XLS-R (logit avg) | 5 | 0.6 | 1.0 | Ensemble |
| **4** | MMS-LoRA (best) | 10 | 0.5 | 0.8 | Wide beam |
| **5** | MMS-LoRA (best) | 5 | 0.6 | 1.0 | Post-processed |

---

## Constraints (Competition)

- **Model size** < 1 billion parameters
- **Edge deployment** on devices with ≤ 8 GB RAM
- **OSI-approved open-source license** (MIT)
- **Hardware validation report** with full test-set latency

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
