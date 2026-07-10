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
│   ├── kaggle_training_template.ipynb  # Master template with isolated env bootstrap
│   └── asr_pipeline.ipynb              # End-to-end pipeline notebook
├── setup.sh                # Isolated conda environment bootstrap script
├── run_kaggle.sh           # Isolated execution wrapper for all pipeline steps
├── requirements.txt        # Python dependencies
├── KAGGLE_GUIDE.md          # Kaggle-specific isolated environment guide
├── README.md
└── ROADMAP.md
```

---

## Kaggle Training (Isolated Environment)

Kaggle's global Python packages are pinned and cause version conflicts.
The entire pipeline runs inside a **pristine Miniconda environment** bootstrapped
via `condacolab`. See [`KAGGLE_GUIDE.md`](KAGGLE_GUIDE.md) for full instructions.

**Quick start — Notebook:**
```python
!pip install -q condacolab
import condacolab; condacolab.install()
# kernel restarts, then:
!conda install -c conda-forge pytorch torchvision torchaudio pytorch-cuda=11.8 -y
!conda install -c conda-forge transformers datasets accelerate -y
!pip install peft bitsandbytes audiomentations kenlm pyctcdecode onnx onnxruntime pandas
```

**Quick start — Bash:**
```bash
bash setup.sh                    # one-time env creation
bash run_kaggle.sh all           # full pipeline
```

## Local / Non-Kaggle

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Data

```python
from datasets import load_dataset
train = load_dataset("Anv-ke/kikuyu", split="train", streaming=True)
eval  = load_dataset("Anv-ke/kikuyu", "unscripted", split="dev_test", streaming=True)
```

**Ranging / subsets:**
```python
# First 100 samples for quick testing:
subset = load_dataset("Anv-ke/kikuyu", split="train[0:100]", streaming=True)

# Load scripted vs unscripted separately:
scripted   = load_dataset("Anv-ke/kikuyu", "scripted", split="train")
unscripted = load_dataset("Anv-ke/kikuyu", "unscripted", split="train")
```

### 3. Build Language Model

```bash
bash lm/build_lm.sh
```

### 3. Train

```bash
python src/train.py
```

Expected: ~4 h on a T4 GPU (16 GB VRAM), ~12-14 GB VRAM peak.

### 4. Export & Quantize

```bash
python src/quantize.py
```

Produces `mms_kikuyu_int8.onnx` (~350 MB).

### 5. Run Inference

```bash
python src/inference.py --output predictions.csv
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
