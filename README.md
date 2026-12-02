# Kikuyu ASR — Automatic Speech Recognition for Kikuyu (Gikuyu)

Fine-tunes **microsoft/Phi-4-multimodal-instruct** for Kikuyu transcription using **parameter-efficient LoRA**, integrates a **loanword-aware KenLM n-gram** rescorer for beam search, and evaluates **WER, CER and inverse real time factor**, matching the proposal. Designed for a single 16 GB graphics processor (molab provides 96 GB). Not MMS-300M / not `facebook/mms-300m`.

> **Pipeline status.** The notebook `notebooks/kikuyu_asr_molab.py` and `src/phi4_asr.py` implement the Phi-4-mm pipeline and are structurally correct against transformers 4.57, but have **not** been executed end to end offline; run the smoke test on a GPU. `requirements.txt` lists dependencies. A separately verified wav2vec2-CTC baseline on `facebook/mms-300m` remains in `src/train.py`; it is **not** part of the proposal.

---

The [model card](MODEL_CARD.md) records the base model, data, training procedure, evaluation status and known limitations.

## Pipeline

```mermaid
flowchart LR
    A["Audio In<br/>(16 kHz mono)"] --> B["Phi-4-multimodal-instruct<br/>+ LoRA"]
    B --> C["beam search + KenLM loanword rescoring (optional)"]
    C --> D["Kikuyu text out"]
    B -.-> E["PEFT LoRA adapter"]
```

## Overview

| Component | Detail |
|-----------|--------|
| **Base Model** | `microsoft/Phi-4-multimodal-instruct` (5.6B Phi-4-mm; not MMS-300M) |
| **Tokenizer** | `microsoft/Phi-4-multimodal-instruct` (`Phi4MMProcessor`, `trust_remote_code=True`, `<|audio_1|>`, `audios=`, `input_audio_embeds`); not `facebook/mms-1b-all`. |
| **Fine-Tuning** | PEFT LoRA (rank 320 audio-adapter scale; optional 4-bit QLoRA) |
| **Training Data** | Kikuyu ANV-KE 754 h + DigiGreen 44 h; harness streams `Anv-ke/kikuyu` `scripted`+`unscripted` (gated; `src/kikuyu_corpus.py`; not `evie-8`) |
| **LM Decoding** | beam search + loanword-aware KenLM n-gram rescoring |
| **Artifact** | PEFT adapter; small deployment artifact (ONNX optional, not required) |
| **Runtime** | molab.marimo.io, 1x16 GB GPU (96 GB available); no MMS |
| **Dependencies** | transformers>=4.46,<5.0.0, peft, datasets, accelerate, backoff, soundfile, soxr, audiomentations, jiwer, marimo; `trust_remote_code=True` + inert flash-attn stubs + eager attention; no MMS; `kenlm`/`pyctcdecode` optional |
| **License** | MIT |

---

## Repository Structure

```
kikuyu-asr/
├── src/
│   ├── train.py            # Training script (QLoRA)
│   ├── inference.py        # Inference on evaluation data
│   ├── quantize.py         # ONNX export + INT8 quantization
│   ├── preprocess.py       # Text normalization + audio preprocessing
│   └── augment.py          # Data augmentation pipeline
├── lm/
│   ├── build_lm.py         # KenLM build script
|   ├── build_lm.sh
│   └── loanwords.txt       # Code-switching loanword list
├── configs/
│   ├── lora_config.yaml    # LoRA hyperparameters
│   └── training_args.yaml  # Training arguments
├── blueprint/
│   └── README.md           # Technical blueprint
├── notebooks/
│   └── asr_pipeline.ipynb  # End-to-end pipeline notebook (Colab/Kaggle)
├── setup.sh                # Isolated conda environment bootstrap script
├── run_pipeline.sh         # Isolated execution wrapper for all pipeline steps
├── requirements.txt        # Python dependencies
├── NOTEBOOK_GUIDE.md       # Notebook platform guide
├── TROUBLESHOOTING.md      # Common errors and fixes
├── CONTRIBUTING.md
├── LICENSE
└── README.md
```

---

## Notebook Environment Setup (Isolated Environment)

Kaggle's and Colab's global Python packages are pinned and cause version conflicts.
The entire pipeline runs inside a **pristine Miniconda environment** bootstrapped
via `condacolab`. See [`NOTEBOOK_GUIDE.md`](NOTEBOOK_GUIDE.md) for full instructions.

**Quick start — Notebook:**
```python
!pip install -q condacolab
import condacolab; condacolab.install()
# kernel restarts, then:
!conda create -n asr_env python=3.10 -y
!conda run -n asr_env pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 torchaudio==2.6.0+cu118 --index-url https://download.pytorch.org/whl/cu118 -q
!conda run -n asr_env pip install numpy==1.26.4
!conda run -n asr_env pip install 'transformers>=4.46.0,<5.0.0' 'datasets>=3.2.0,<5.0.0' accelerate peft bitsandbytes audiomentations backoff onnx onnxruntime pandas soundfile
# Set your HF token (get one at https://huggingface.co/settings/tokens):
import os; os.environ["HF_TOKEN"] = "hf_your_token_here"
```

**Quick start — Bash:**
```bash
export ASR_ENV_NAME=my_env      # optional, defaults to "asr_env"
bash setup.sh                     # one-time env creation
bash run_pipeline.sh all            # full pipeline
```

## Local Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Data

The dataset `Anv-ke/kikuyu` has a single config (`default`) with splits
`train`, `validation`, and `test`. Both read (scripted) and spontaneous
(unscripted) speech are mixed within each split.

```python
from datasets import load_dataset

# Training:
train = load_dataset("Anv-ke/kikuyu", split="train", streaming=True)

# Evaluation:
eval = load_dataset("Anv-ke/kikuyu", split="validation", streaming=True)
test = load_dataset("Anv-ke/kikuyu", split="test", streaming=True)
```

**Fine-grained control over large datasets:**
```python
# First 100 samples only (quick testing):
subset = train.take(100)

# Evenly split into 10 shards, use shard 0:
shard0 = train.shard(num_shards=10, index=0)

# Skip first 2000, then take 500:
subset = train.skip(2000).take(500)

# Select specific indices (non-streaming):
# indices = load_dataset("Anv-ke/kikuyu", split="train[0:100]")
```

### 3. Build Language Model

```bash
bash lm/build_lm.sh
```

### 3. Train

```bash
# Colab / T4 (16 GB VRAM)
python src/train.py --batch-size 4 --num-workers 0 --max-steps 5000

# H100 / beefy machine
python src/train.py --batch-size 32 --num-workers 8 --max-steps 5000
```

| Flag | Default | Notes |
|------|---------|-------|
| `--batch-size` | 8 | Reduce to 4 if OOM |
| `--grad-accum` | 2 | Increase if batch size is small |
| `--num-workers` | 0 | 0 for Colab, 8+ for big machines |
| `--max-steps` | 5000 | ~4h on H100, ~24h on T4 |
| `--lr` | 5e-5 | Learning rate |

Expected training time:
- T4 (16 GB RAM): ~24 h for 5000 steps
- H100 (80 GB): ~3 h for 5000 steps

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
