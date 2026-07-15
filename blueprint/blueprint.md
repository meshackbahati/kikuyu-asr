# Kikuyu ASR — Technical Blueprint

---

**Author**: Meshack Bahati Ouma  
**License**: MIT

---

**Target Language**: Kikuyu (Gikuyu, ISO 639-3: `kik`)  
**Base Model**: `facebook/mms-300m` (300M params, wav2vec2 CTC)  
**Tokenizer**: Built from `facebook/mms-1b-all` vocab (MMS-300M has no tokenizer files)  
**Fine-Tuning**: QLoRA (4-bit NF4, LoRA rank 64)  
**LM Decoding**: KenLM 3-gram + pyctcdecode beam search  
**Edge Format**: ONNX INT8 (~350 MB)  
**Runtime**: Google Colab T4 GPU, Kaggle, or local JupyterHub

---

## 1. Overview

Build an ASR system for Kikuyu by fine-tuning Meta AI's MMS-300M on 754 hours of Kikuyu speech. The pipeline handles everything from raw audio to edge-deployable ONNX models.

```
Audio (16 kHz) → MMS-300M + QLoRA → CTC logits → KenLM beam search → Text
                                        ↓
                                   ONNX INT8 (~350 MB)
```

---

## 2. Base Model

### 2.1 `facebook/mms-300m`

A 300M parameter wav2vec2 CTC model pre-trained on 1,100+ languages including Kikuyu. The checkpoint on HuggingFace is a **pretraining-only** checkpoint — it has `config.json`, `preprocessor_config.json`, and `pytorch_model.bin`, but **no tokenizer files** (no `vocab.json`, no `tokenizer.json`).

This means `AutoProcessor.from_pretrained("facebook/mms-300m")` fails in any version of transformers.

### 2.2 Tokenizer from `facebook/mms-1b-all`

The vocab comes from `facebook/mms-1b-all/vocabs/eng.txt` — a text file with one token per line. We build the tokenizer manually:

```python
# Download vocab
vocab_path = hf_hub_download("facebook/mms-1b-all", "vocabs/eng.txt")

# Parse: each line is "token count"
vocab_dict = {}
with open(vocab_path) as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) == 2:
            vocab_dict[parts[0]] = int(parts[1])

# Build Wav2Vec2CTCTokenizer from vocab
tokenizer = Wav2Vec2CTCTokenizer(vocab_file, unk_token="|", pad_token="|")
processor = Wav2Vec2Processor(feature_extractor=fe, tokenizer=tokenizer)
```

### 2.3 transformers Version Pin

`transformers>=5.0.0` broke `AutoProcessor` for MMS models. We pin to `transformers>=4.36.0,<5.0.0`.

---

## 3. Training Data

| Source | Detail |
|--------|--------|
| Dataset | `Anv-ke/kikuyu` (HuggingFace, gated) |
| Splits | `train` (754h), `validation`, `test` |
| Read speech | 183h |
| Spontaneous speech | 571h |
| Audio | 16 kHz mono, resampled via `datasets.cast_column` |
| Streaming | Yes — dataset is ~215 GB, loaded via `streaming=True` |

---

## 4. Training Setup

### 4.1 Environment Isolation

All ML packages installed via pip (not conda) to avoid PyTorch version conflicts:

| Platform | Isolation |
|----------|-----------|
| Google Colab | Conda `asr_env` via condacolab |
| Kaggle | Conda `asr_env` via condacolab |
| Local / JupyterHub | `.venv` in working directory |

### 4.2 Key Packages

```
torch==2.6.0+cu118
torchvision==0.21.0+cu118
torchaudio==2.6.0+cu118
transformers>=4.36.0,<5.0.0
datasets>=3.0.0,<4.0.0
peft
bitsandbytes
numpy==1.26.4
kenlm (built from source)
pyctcdecode
onnx, onnxruntime
```

### 4.3 Why All Pip (No Conda ML Packages)

When you `conda install transformers`, conda pulls its own `pytorch` (CPU or wrong CUDA version). Later, `pip install torch` creates a version mismatch. Installing everything via pip with `--index-url cu118` avoids this entirely.

---

## 5. QLoRA Configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| Quantization | 4-bit NF4 | Via `BitsAndBytesConfig` |
| LoRA rank | 64 | High rank for 754h of data |
| LoRA alpha | 32 | alpha/r = 0.5, stable training |
| LoRA dropout | 0.1 | Light regularization |
| Target modules | `["q_proj", "v_proj"]` | Standard attention projections |
| task_type | `FEATURE_EXTRACTION` | peft >= 0.19 dropped "CTC" |
| Trainable params | ~6.3M (1.96% of total) | |

### 5.1 Why `FEATURE_EXTRACTION` Not `CTC`

peft >= 0.19 no longer accepts `task_type="CTC"`. Since Wav2Vec2ForCTC works on raw audio (not token embeddings), `FEATURE_EXTRACTION` is the correct task type.

### 5.2 Skipping `prepare_model_for_kbit_training`

`Wav2Vec2ForCTC` doesn't implement `get_input_embeddings()` — it works on raw audio waveforms, not token embeddings. Calling `prepare_model_for_kbit_training()` crashes because it tries to call this method. We replace it with:

```python
model.gradient_checkpointing_enable()
model.config.use_cache = False
```

---

## 6. Data Processing

### 6.1 Audio Processing

Audio and text are processed **separately** to avoid `input_ids` conflicts:

```python
# Audio → input_values
audio_inputs = processor.feature_extractor(audio["array"], sampling_rate=16000, return_tensors="pt")

# Text → labels
label_inputs = processor.tokenizer(text, return_tensors="pt")

batch["input_values"] = audio_inputs.input_values.squeeze()
batch["labels"] = label_inputs.input_ids.squeeze()
batch["attention_mask"] = audio_inputs.attention_mask.squeeze()
```

If we used `processor(audio, text=text)` it returns `input_ids` alongside `input_values`, which crashes `Wav2Vec2ForCTC.forward()`.

### 6.2 Custom Data Collator

The default Trainer data collator expects `input_ids`. Wav2Vec2 uses `input_values`. We use a custom collator:

```python
class DataCollatorCTC:
    def __call__(self, features):
        # Hard-filter to only allowed keys
        ALLOWED = {"input_values", "labels", "attention_mask"}
        features = [{k: v for k, v in f.items() if k in ALLOWED} for f in features]
        # Pad input_values and labels to max batch length
        ...
```

### 6.3 Streaming Dataset

The dataset doesn't implement `__len__`, so we use `max_steps` instead of `num_train_epochs`:

```python
TrainingArguments(
    max_steps=5000,        # instead of num_train_epochs=2
    dataloader_num_workers=0,  # avoid RAM OOM on Colab
)
```

---

## 7. KenLM Language Model

### 7.1 Building `lmplz` from Source

`pip install kenlm` does NOT include the `lmplz` binary. The conda kenlm package conflicts with PyTorch over zlib versions. We build from source:

```bash
apt-get update && apt-get install -y libboost-all-dev zlib1g-dev
git clone https://github.com/kpu/kenlm.git /tmp/kenlm
mkdir -p /tmp/kenlm/build && cd /tmp/kenlm/build
cmake .. -DCMAKE_BUILD_TYPE=Release && make -j4
```

### 7.2 Building the 3-gram Model

```bash
/tmp/kenlm/build/bin/lmplz -o 3 \
    --text data/all_kikuyu_transcripts.txt \
    --arpa data/kikuyu_3gram.arpa
```

### 7.3 Loanword Augmentation

Common loanwords from Swahili/English are appended to the training corpus to prevent the LM from penalizing code-switching:

```
school teacher computer hospital market phone money water food road
shule pesa maji chakula barabara
```

---

## 8. ONNX Export

### 8.1 LoRA Merge Before Export

The LoRA adapters must be merged into the base model before ONNX export:

```python
from peft import PeftModel
base = AutoModelForCTC.from_pretrained("facebook/mms-300m")
model = PeftModel.from_pretrained(base, checkpoint_path)
model = model.merge_and_unload()
```

### 8.2 Export + Quantize

```python
torch.onnx.export(model, dummy, "mms_kikuyu.onnx", opset_version=17)
quantize_dynamic("mms_kikuyu.onnx", "mms_kikuyu_int8.onnx", weight_type=QuantType.QUInt8)
```

---

## 9. Inference

### 9.1 ONNX Runtime + KenLM

```python
sess = ort.InferenceSession("mms_kikuyu_int8.onnx", providers=["CPUExecutionProvider"])
decoder = build_ctcdecoder(tokenizer.get_vocab(), kenlm_model_path="data/kikuyu_3gram.arpa")
```

### 9.2 Multiple Decoding Configs

| Config | Alpha | Beta | Strategy |
|--------|-------|------|----------|
| Balanced | 0.6 | 1.0 | Default baseline |
| Heavy LM | 0.9 | 1.5 | LM-heavy correction |
| Wide beam | 0.5 | 0.8 | More candidate sequences |

---

## 10. Platform Support

| Platform | Setup | Notes |
|----------|-------|-------|
| Google Colab | Conda + condacolab | Kernel restarts after Cell 1 |
| Kaggle | Conda + condacolab | Internet must be on |
| Local / JupyterHub | `.venv` | Auto-created in Cell 2 |

The notebook detects the platform via `sys.modules` and adjusts commands accordingly.

---

## 11. Deliverables

| Deliverable | Format | Size |
|-------------|--------|------|
| Training transcripts | `data/all_kikuyu_transcripts.txt` | 26 MB (LFS) |
| KenLM model | `data/kikuyu_3gram.arpa` | 137 MB (LFS) |
| INT8 ONNX model | `mms_kikuyu_int8.onnx` | ~350 MB |
| Predictions | `predictions_*.csv` | ~100 KB each |
| Trained checkpoints | `./mms-kikuyu/checkpoint-*` | ~1-2 GB each |

---

## 12. Known Issues and Fixes

| Issue | Cause | Fix |
|-------|-------|-----|
| `AutoProcessor` fails for MMS-300M | No tokenizer files in repo | Build processor from `facebook/mms-1b-all` vocab |
| `torchvision::nms` operator missing | conda PyTorch + pip torchvision mismatch | Install all torch packages from same pip index |
| `ValueError: Invalid task type: CTC` | peft >= 0.19 dropped CTC | Use `FEATURE_EXTRACTION` |
| `get_input_embeddings` not implemented | Wav2Vec2ForCTC works on audio, not tokens | Skip `prepare_model_for_kbit_training` |
| `input_ids` unexpected keyword | Processor returns input_ids alongside input_values | Process audio and text separately |
| DataLoader worker killed | System RAM exhausted | Set `dataloader_num_workers=0` |
| Streaming dataset no `__len__` | By design | Use `max_steps` instead of `num_train_epochs` |

---

## 13. References

1. Meta AI MMS — Pratap et al., "Scaling Speech Technology to 1,000+ Languages" (2023)
2. QLoRA — Dettmers et al., "Efficient Finetuning of Quantized LLMs" (NeurIPS 2023)
3. LoRA — Hu et al., "Low-Rank Adaptation of Large Language Models" (ICLR 2022)
4. KenLM — Heafield, "Faster and Smaller Language Model Queries" (EMNLP 2011)
5. pyctcdecode — CTC beam search decoder with KenLM integration
6. audiomentations — Audio data augmentation library
7. ONNX Runtime — Cross-platform inference engine
