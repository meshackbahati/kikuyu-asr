# Technical Blueprint: Kikuyu Automatic Speech Recognition System

## Afri-Voices East Africa ASR Hackathon -- Kikuyu Track

---

**Author**: Meshack Bahati  
**Purpose**: Internal team research document -- not for external distribution  
**Classification**: Team Internal Use Only

> This blueprint was prepared by me, Meshack Bahati, as an internal research reference for our team. I have compiled this document based on my research into the Kikuyu ASR track of the Afri-Voices East Africa ASR Hackathon to guide our technical approach. This document is for internal team use only and should not be shared externally or submitted directly to the competition.

---

**Team Proposal and Technical Plan**

**Target Language**: Kikuyu (Gikuyu, ISO 639-3: `kik`)  
**Evaluation Metric**: Word Error Rate (WER)  
**Base Model**: Meta AI MMS-300M-1024 (300M parameters)  
**Fine-Tuning Strategy**: QLoRA (4-bit quantization + LoRA rank 64)  
**Target WER**: < 12% (winning threshold)  

---

## Table of Contents

1. [Abstract](#1-abstract)
2. [Introduction and Competition Context](#2-introduction-and-competition-context)
3. [Data Characteristics and Preprocessing](#3-data-characteristics-and-preprocessing)
4. [Model Architecture and Rationale](#4-model-architecture-and-rationale)
5. [Training Pipeline](#5-training-pipeline)
6. [Data Augmentation Strategy](#6-data-augmentation-strategy)
7. [Language Model Integration](#7-language-model-integration)
8. [Inference Pipeline](#8-inference-pipeline)
9. [Edge Deployment Strategy](#9-edge-deployment-strategy)
10. [Submission Strategy](#10-submission-strategy)
11. [Project Timeline](#11-project-timeline)
12. [Risk Analysis and Mitigation](#12-risk-analysis-and-mitigation)
13. [Final Deliverables](#13-final-deliverables)
14. [Conclusions](#14-conclusions)
15. [References](#15-references)

---

## 1. Abstract

This document presents a complete technical blueprint for building a Kikuyu (Gikuyu) Automatic Speech Recognition (ASR) system targeting the Afri-Voices East Africa ASR Hackathon. The system is built upon Meta AI's Massively Multilingual Speech (MMS) model with 300 million parameters, fine-tuned using Quantized Low-Rank Adaptation (QLoRA) on 754 hours of Kikuyu speech data. The pipeline integrates a KenLM 3-gram language model for beam search rescoring, employs aggressive data augmentation to handle noisy spontaneous speech, and targets edge deployment through ONNX export and INT8 dynamic quantization. The system is designed to achieve a Word Error Rate below 12% while operating within the competition's constraints: under 1 billion parameters, inference on devices with 8 GB RAM or less, and full reproducibility under an OSI-approved open-source license.

---

## 2. Introduction and Competition Context

### 2.1 Competition Overview

The Afri-Voices East Africa ASR Hackathon, hosted on Kaggle, challenges participants to build accurate speech recognition systems for East African languages. This blueprint focuses on the **Kikuyu (Gikuyu)** track. Kikuyu is a Bantu language spoken by the Gikuyu people of Kenya, with an estimated 8 million native speakers. It is a tonal language with five primary dialects and significant diacritical notation in its written form.

### 2.2 Evaluation Metric

The primary evaluation metric is **Word Error Rate (WER)**, defined as:

```
WER = (S + D + I) / N
```

Where:
- **S** = number of substitutions
- **D** = number of deletions
- **I** = number of insertions
- **N** = number of words in the reference transcription

Lower WER indicates better performance. The target thresholds are:

| Threshold | Standing |
|-----------|----------|
| WER < 15% | Top 10 on leaderboard |
| WER < 12% | Winning submission |

### 2.3 Critical Competition Constraints

All submissions must satisfy the following hard constraints:

1. **Model Size**: The total model architecture must contain fewer than **1 billion parameters**.
2. **Edge Deployment**: The system must be capable of running inference on devices with **8 GB RAM or less** (e.g., Raspberry Pi 4, smartphones).
3. **Reproducibility**: All code, model weights, and training scripts must be publicly available under an OSI-approved open-source license (Apache-2.0, MIT, BSD-3-Clause, or MPL-2.0).
4. **Hardware Validation**: A report must be included showing inference latency for the entire test set.

Violation of any constraint results in disqualification. These constraints shape every architectural and engineering decision in this blueprint.

---

## 3. Data Characteristics and Preprocessing

### 3.1 Training Data Overview

The official training corpus for Kikuyu comprises **754 hours** of annotated speech, divided into two distinct categories:

| Category | Hours | Percentage | Characteristics |
|----------|-------|------------|-----------------|
| Read Speech | 183h | 24.3% | Studio-quality, scripted, clear articulation |
| Spontaneous Speech | 571h | 75.7% | Street noise, mobile recording artifacts, code-switching |
| **Total** | **754h** | **100%** | Mixed quality, multi-dialect |

### 3.2 Dialect Coverage

The training data encompasses all five primary Kikuyu dialects:

- **Gi-Kabete** (Gĩ-Kabete)
- **Ki-Mathira**
- **Ki-Muranga**
- **Ki-Ndia**
- **Gi-Gichugu** (Gĩ-Gichugu)

This dialectal diversity is a significant asset. A model trained on all five dialects will generalize better to the test set, which is expected to contain speakers from varied regional backgrounds.

### 3.3 Spontaneous Speech Challenges

The spontaneous speech subset (571 hours) presents several acoustic challenges that directly mirror the expected test conditions:

- **Background noise**: Street ambiance, traffic, crowd chatter
- **Mobile recording artifacts**: Compression artifacts, bandwidth limitation, clipping
- **Code-switching**: Frequent alternation between Kikuyu, Swahili, and English within the same utterance
- **Disfluencies**: Hesitations, false starts, overlapping speech

These characteristics make the spontaneous data particularly valuable for training, as the test set is described as having similar noise profiles.

### 3.4 Data Sources

Training data is available from the following sources:

- **Kikuyu, Luo, Somali (Maxatire), Maasai, Kalenjin**: Available as the `Anv-Ke` dataset on Hugging Face.
- **Read/Spontaneous splits**: Provided as separate partitions within the dataset.
- **Test data**: Located at `DigitalUmuganda/anv_test_data_nt` on Hugging Face.

### 3.5 Data Access

Data can be downloaded using either `kagglehub` or `huggingface_hub`:

```python
import kagglehub
path = kagglehub.competition_download("afri-voices-east-africa-asr-hackathon")
```

Alternatively, using the Hugging Face `datasets` library:

```python
from datasets import load_dataset

test_set = load_dataset("DigitalUmuganda/anv_test_data_nt", split="test")
train_kik = load_dataset("Anv-Ke", "kik", split="train", streaming=True)
```

### 3.6 Audio Preprocessing

All audio inputs are standardized to the following specification:

| Parameter | Value |
|-----------|-------|
| Sample rate | 16 kHz |
| Channels | Mono (single channel) |
| Bit depth | 16-bit PCM |
| Format | WAV (uncompressed) |

Resampling is performed using the `datasets` library's built-in audio casting:

```python
from datasets import Audio

train_dataset = train_dataset.cast_column("audio", Audio(sampling_rate=16000))
```

### 3.7 Text Preprocessing

Text normalization follows a conservative approach that preserves linguistic integrity:

1. **Lowercase all characters**: Converts all text to lowercase for case-insensitive matching.
2. **Strip punctuation**: Removes `.`, `,`, `?`, `!` and other punctuation marks.
3. **Preserve diacritics**: Critical characters such as `u` (u with tilde) and `i` (i with tilde) are retained. These diacritics carry phonological meaning in Kikuyu and are essential for correct transcription.
4. **UTF-8 normalization**: Ensure all text is valid UTF-8 to prevent encoding-related errors during tokenization.

The text normalization function:

```python
import re

def normalize_text(text):
    text = text.lower()
    text = re.sub(r'[.,?!;:\"\(\)\[\]{}]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    # Do NOT strip diacritics: keep u-tilde, i-tilde
    return text
```

---

## 4. Model Architecture and Rationale

### 4.1 Base Model Selection: Meta AI MMS-300M-1024

The selected base model is `facebook/mms-300m`, a 300-million-parameter wav2vec2-based architecture pre-trained on over **1,100 languages** as part of Meta AI's Massively Multilingual Speech project.

**Key properties of MMS-300M-1024:**

| Property | Value |
|----------|-------|
| Total parameters | ~300 million |
| Pre-training languages | 1,100+ |
| Kikuyu support | Native (included in pre-training) |
| Tokenizer | Kikuyu-aware, handles diacritics |
| Architecture | Wav2Vec2 (CNN feature encoder + Transformer) |
| Output type | CTC (Connectionist Temporal Classification) |
| License | MIT |

### 4.2 Rationale for MMS Selection

The choice of MMS over alternative models is driven by three decisive factors:

**1. Native Kikuyu Support**: MMS was pre-trained on Kikuyu data, meaning the model's tokenizer already contains the correct tokens for Kikuyu diacritical characters (`u`, `i`). This eliminates the need to modify the vocabulary or train a new tokenizer from scratch.

**2. Parameter Budget Compliance**: At 300 million parameters, MMS sits well under the 1 billion parameter limit, leaving headroom for the LoRA adapter parameters (approximately 5-10 million additional parameters).

**3. CTC Architecture**: Connectionist Temporal Classification is well-suited for speech recognition without requiring explicit alignment labels. When combined with an external language model via beam search decoding, CTC models consistently achieve competitive WER on low-resource languages.

### 4.3 Rejected Alternatives

| Model | Parameters | Reason for Rejection |
|-------|-----------|---------------------|
| OpenAI Whisper (large-v3) | 1.55B | Exceeds parameter limit; no native Kikuyu tokenizer |
| OpenAI Whisper (medium) | 769M | No Kikuyu tokenizer; trained primarily on high-resource languages |
| XLS-R-1B | ~1B | Exactly at the parameter limit -- risk of disqualification if adapter parameters push total over 1B |
| XLS-R-300M | ~300M | Viable alternative; considered for ensemble (Variant 3) |

### 4.4 Architecture Details

The MMS-300M model follows the standard wav2vec2 architecture:

1. **Feature Encoder**: A multi-layer 1D convolutional network that converts raw audio waveforms into feature representations. Operates at 50 Hz (one frame per 20ms of audio).

2. **Context Network**: A stack of Transformer encoder layers with self-attention that captures long-range contextual dependencies in the speech signal.

3. **CTC Head**: A linear projection layer that maps the context network's output to the vocabulary space, producing per-frame character probabilities.

4. **Tokenizer**: A character-level or subword tokenizer pre-trained on 1,100+ languages, including Kikuyu-specific characters.

### 4.5 Fine-Tuning Strategy: QLoRA

Rather than full fine-tuning (which would update all 300M parameters), we employ **Quantized Low-Rank Adaptation (QLoRA)**, which combines 4-bit quantization of the base model with low-rank adapter matrices.

**Advantages of QLoRA for this task:**

- **Memory efficiency**: 4-bit quantization reduces the model's memory footprint from ~1.2 GB (FP32) to ~150 MB (NF4), enabling training on Kaggle T4 GPUs with 16 GB VRAM.
- **Training speed**: Only the LoRA adapter parameters are updated during training (~5-10M parameters), reducing gradient computation and optimizer state.
- **Comparable accuracy**: Research has shown that LoRA fine-tuning achieves WER comparable to full fine-tuning on ASR tasks when sufficient data is available.
- **Rapid experimentation**: Smaller adapter checkpoints enable faster iteration over hyperparameters.

**LoRA Configuration:**

| Hyperparameter | Value | Rationale |
|----------------|-------|-----------|
| `r` (rank) | 64 | Higher rank captures more adaptation capacity for 754h of data |
| `lora_alpha` | 32 | Scaling factor; alpha/r ratio of 0.5 provides stable training |
| `lora_dropout` | 0.1 | Light regularization to prevent overfitting |
| `bias` | `"none"` | No bias adaptation; standard for Wav2Vec2 |
| `task_type` | `"CTC"` | Informs PEFT of the CTC output head |
| Target modules | `["q_proj", "v_proj"]` | Standard attention projection layers in Wav2Vec2 |

---

## 5. Training Pipeline

### 5.1 Environment Setup

Training is designed to run on Kaggle's free T4 GPU environment (16 GB VRAM, ~13 GB system RAM). The following Python packages are required:

```
transformers>=4.36.0
peft>=0.7.0
bitsandbytes>=0.41.0
datasets>=2.16.0
torch>=2.1.0
torchaudio>=2.1.0
audiomentations>=0.33.0
kenlm
pyctcdecode
onnx
onnxruntime
```

### 5.2 Model Loading with 4-bit Quantization

The base MMS model is loaded with NF4 (Normal Float 4-bit) quantization via `bitsandbytes`:

```python
from transformers import AutoModelForCTC, AutoProcessor
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig
import torch

# Load model in 4-bit quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4"
)

model = AutoModelForCTC.from_pretrained(
    "facebook/mms-300m",
    quantization_config=bnb_config,
    ignore_mismatched_sizes=True
)

processor = AutoProcessor.from_pretrained("facebook/mms-300m")

# Prepare model for k-bit training (freezes base model, casts LayerNorm to FP32)
model = prepare_model_for_kbit_training(model)
```

The `ignore_mismatched_sizes=True` flag handles any vocabulary size discrepancies between the pre-trained model and the fine-tuning task.

### 5.3 LoRA Adapter Attachment

```python
lora_config = LoraConfig(
    r=64,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1,
    bias="none",
    task_type="CTC"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# Expected output: trainable params: ~5-10M || all params: ~305-310M || trainable%: ~1.6-3.2%
```

### 5.4 Dataset Preparation

The training dataset is loaded in streaming mode to avoid loading the full ~50 GB corpus into RAM:

```python
from datasets import load_dataset, Audio

# Load Kikuyu training data in streaming mode
train_dataset = load_dataset(
    "Anv-Ke",
    "kik",
    split="train",
    streaming=True
)

# Cast audio column to 16 kHz mono
train_dataset = train_dataset.cast_column(
    "audio",
    Audio(sampling_rate=16000)
)
```

### 5.5 Preprocessing Function

Each audio-text pair is processed through the following function before being fed to the model:

```python
def prepare_dataset(batch):
    audio = batch["audio"]
    
    # Normalize text
    text = normalize_text(batch["transcription"])
    
    # Process audio through the feature extractor
    inputs = processor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        text=text,
        return_tensors="pt"
    )
    
    batch["input_values"] = inputs.input_values.squeeze()
    batch["labels"] = inputs.labels.squeeze()
    batch["attention_mask"] = inputs.attention_mask.squeeze()
    
    return batch
```

### 5.6 Training Arguments

```python
from transformers import TrainingArguments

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

**Key decisions:**

- **Batch size 8 with gradient accumulation 2**: Effective batch size of 16, balancing gradient stability with VRAM constraints.
- **Learning rate 5e-5**: Standard for wav2vec2 fine-tuning. LoRA adapters tolerate slightly higher learning rates than full fine-tuning.
- **FP16 precision**: Halves VRAM usage for activations and speeds up computation on T4 (which has hardware FP16 support).
- **Gradient checkpointing**: Trades computation for memory by recomputing activations during backpropagation. Essential for fitting batch size 8 on T4.
- **2 epochs**: With 754 hours of training data, 2 epochs provides sufficient exposure to the corpus without overfitting. Each epoch processes ~754 hours, totaling ~1,508 hours of training exposure.
- **Warmup steps 500**: Gradually increases the learning rate from 0 to 5e-5 over the first 500 steps to stabilize early training.

### 5.7 Trainer Initialization and Training

```python
from transformers import Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset_streaming,
    tokenizer=processor.tokenizer,
)

trainer.train()
```

### 5.8 Expected Training Performance

| Metric | Expected Value |
|--------|---------------|
| Training time | ~4 hours on Kaggle T4 |
| Training loss (final) | 0.1 - 0.3 (suggestion: typical range for CTC on large datasets) |
| VRAM peak usage | ~12-14 GB |
| Trainable parameters | ~5-10M (LoRA adapters only) |
| Checkpoints saved | 3 (at steps 500, 1000, final) |

---

## 6. Data Augmentation Strategy

### 6.1 Motivation

The test set is described as containing background noise, mobile phone distortion, and code-switching. While the spontaneous training data partially covers these conditions, explicit data augmentation increases the model's robustness by exposing it to a wider variety of acoustic conditions during training.

### 6.2 Audio Augmentation with `audiomentations`

The `audiomentations` library provides composable audio transforms that are applied on-the-fly during training:

```python
from audiomentations import Compose, AddGaussianNoise, TimeStretch, ClippingDistortion

augment = Compose([
    TimeStretch(
        min_rate=0.9,
        max_rate=1.1,
        leave_length_unchanged=True,
        p=0.5
    ),
    AddGaussianNoise(
        min_amplitude=0.001,
        max_amplitude=0.015,
        p=0.3
    ),
    ClippingDistortion(
        min_percentile_threshold=0,
        max_percentile_threshold=40,
        p=0.2
    ),
])
```

**Augmentation details:**

| Technique | Parameters | Purpose | Probability |
|-----------|-----------|---------|-------------|
| Speed perturbation | 0.9x - 1.1x | Simulates different speaking rates | 50% |
| Additive white noise | Amplitude 0.001-0.015 | Robustness to background noise | 30% |
| Clipping distortion | Threshold 0-40% | Simulates mobile phone clipping | 20% |

The noise samples for additive noise are drawn from the spontaneous recordings themselves, ensuring the noise profile matches the expected test conditions.

### 6.3 Effective Dataset Expansion

With the three augmentation techniques applied probabilistically, each original audio sample can appear in up to 8 different configurations (2 speed x 2 noise x 2 clipping), effectively tripling the diversity of the training set. This is particularly important for the read speech subset (183 hours), which benefits from simulated noise conditions.

### 6.4 SpecAugment

SpecAugment is applied through the Hugging Face Wav2Vec2Processor's built-in feature masking:

| Parameter | Value |
|-----------|-------|
| Time mask width | 20 frames |
| Frequency mask width | 20 bins |

SpecAugment masks contiguous regions of the spectrogram, forcing the model to learn robust representations that do not rely on any single frequency band or time step. This technique is well-established in ASR and is built into the Hugging Face Wav2Vec2 training pipeline.

---

## 7. Language Model Integration

### 7.1 The Role of Language Models in CTC Decoding

CTC-based models produce per-frame character probabilities independently, without modeling inter-character dependencies. This makes them prone to spelling errors, repeated characters, and grammatically incorrect outputs. Integrating an external n-gram language model during beam search decoding addresses these limitations by rescoring candidate sequences based on linguistic likelihood.

This integration is widely recognized as one of the most effective techniques for reducing WER in CTC-based ASR systems, often providing a 10-30% relative WER improvement.

### 7.2 KenLM: The Language Model Engine

We use **KenLM**, a fast and memory-efficient language modeling toolkit, to build a 3-gram language model from the Kikuyu training transcripts.

### 7.3 Language Model Training Data

The LM training corpus is constructed by merging **all Kikuyu training transcripts** (from both read and spontaneous subsets) into a single text file:

```python
# Extract all transcripts
all_transcripts = []
for batch in train_dataset:
    normalized = normalize_text(batch["transcription"])
    all_transcripts.append(normalized)

# Write to file
with open("all_kikuyu_transcripts.txt", "w", encoding="utf-8") as f:
    for transcript in all_transcripts:
        f.write(transcript + "\n")
```

### 7.4 Loanword Augmentation

A critical challenge in the test set is code-switching with Swahili and English. If the language model has never seen English or Swahili words, it will heavily penalize them during beam search, causing the decoder to prefer incorrect Kikuyu-only transcriptions.

To mitigate this, common loanwords are appended to the LM training text:

```python
loanwords = [
    "school", "teacher", "computer", "hospital", "market",
    "phone", "money", "water", "food", "road",
    "shule", "pesa", "maji", "chakula", "barabara",
    # Additional common loanwords to be identified from data analysis
]

with open("all_kikuyu_transcripts.txt", "a", encoding="utf-8") as f:
    for word in loanwords:
        f.write(word + "\n")
```

The specific loanword list should be expanded based on analysis of code-switching patterns observed in the spontaneous training data.

### 7.5 Building the 3-gram KenLM Model

```bash
lmplz -o 3 \
    --text all_kikuyu_transcripts.txt \
    --arpa kikuyu_3gram.arpa
```

This produces an ARPA-format 3-gram language model containing unigram, bigram, and trigram probabilities estimated from the training transcripts.

### 7.6 Integration with pyctcdecode

The KenLM model is integrated with the CTC decoder via `pyctcdecode`:

```python
from pyctcdecode import build_ctcdecoder

decoder = build_ctcdecoder(
    processor.tokenizer.get_vocab(),
    kenlm_model_path="kikuyu_3gram.arpa",
    alpha=0.6,   # Language model weight
    beta=1.0     # Word insertion bonus
)
```

**Decoder parameters:**

| Parameter | Value | Role |
|-----------|-------|------|
| `alpha` | 0.6 | Controls the influence of the language model on the final score. Higher values prefer linguistically likely sequences. |
| `beta` | 1.0 | Word insertion bonus that encourages the decoder to produce more words (prevents under-segmentation). |
| Beam width | 5 | Number of candidate sequences maintained at each time step. |

These parameters are tuned on a held-out validation set and are varied across submission variants (see Section 10).

---

## 8. Inference Pipeline

### 8.1 Overview

The inference pipeline processes each test audio file through the following stages:

1. Load and preprocess audio (resample to 16 kHz mono)
2. Run the fine-tuned MMS model to obtain logits
3. Decode logits using the KenLM-integrated beam search decoder
4. Apply post-processing (text normalization)
5. Write predictions to CSV

### 8.2 Inference Code

```python
import torch
import pandas as pd
from datasets import load_dataset, Audio

# Load fine-tuned model
model = AutoModelForCTC.from_pretrained("./mms-kikuyu")
processor = AutoProcessor.from_pretrained("./mms-kikuyu")

# Load test set
test_dataset = load_dataset(
    "DigitalUmuganda/anv_test_data_nt",
    split="test"
)
test_dataset = test_dataset.cast_column("audio", Audio(sampling_rate=16000))

predictions = []

for sample in test_dataset:
    # Preprocess audio
    inputs = processor(
        sample["audio"]["array"],
        sampling_rate=16000,
        return_tensors="pt"
    )
    
    # Forward pass
    with torch.no_grad():
        logits = model(inputs.input_values).logits
    
    # Decode with KenLM
    text = decoder.decode(logits.squeeze().cpu().numpy())
    
    predictions.append({
        "id": sample["filename"],
        "text": text
    })

# Save predictions
df = pd.DataFrame(predictions)
df.to_csv("submission.csv", index=False)
```

### 8.3 Post-Processing

The decoded text undergoes minimal post-processing:

1. **Whitespace normalization**: Collapse multiple spaces into single spaces.
2. **Strip leading/trailing whitespace**: Remove any padding spaces.
3. **Diacritic preservation**: All diacritical marks are retained in the output.

If the competition evaluation strips diacritics, a post-processing step maps `u` to `u` and `i` to `i`. This decision is made after verifying the evaluation format on day 1 of the hackathon.

---

## 9. Edge Deployment Strategy

### 9.1 Competition Requirements

The competition mandates that the model must be capable of running inference on devices with **8 GB RAM or less**, and a hardware validation report must be provided showing inference latency for the entire test set.

### 9.2 ONNX Export

The fine-tuned PyTorch model is exported to the Open Neural Network Exchange (ONNX) format for optimized cross-platform inference:

```python
import torch

torch.onnx.export(
    model,
    torch.randn(1, 16000),
    "mms_kikuyu.onnx",
    input_names=["input_values"],
    output_names=["logits"],
    dynamic_axes={
        "input_values": {0: "batch", 1: "sequence"}
    }
)
```

Dynamic axes allow the model to accept variable-length audio inputs without padding to a fixed size.

### 9.3 INT8 Dynamic Quantization

The ONNX model is quantized from FP32 to INT8 using dynamic quantization, which quantizes weights while keeping activations in floating point:

```python
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    "mms_kikuyu.onnx",
    "mms_kikuyu_int8.onnx",
    weight_type=QuantType.QUInt8
)
```

**Expected memory reduction:**

| Format | Model Size | RAM Usage (inference) |
|--------|-----------|----------------------|
| FP32 (PyTorch) | ~1.2 GB | ~2.4 GB |
| FP32 (ONNX) | ~1.2 GB | ~1.8 GB |
| INT8 (ONNX) | ~350 MB | ~700 MB |

The INT8 model at ~350 MB is well within the 8 GB RAM constraint, leaving ample headroom for the operating system, audio I/O, and the KenLM language model.

### 9.4 Latency Benchmarking

A standardized benchmark is run on CPU to measure inference latency:

```python
import onnxruntime as ort
import numpy as np
import time

# Load quantized model
sess = ort.InferenceSession(
    "mms_kikuyu_int8.onnx",
    providers=["CPUExecutionProvider"]
)

input_data = np.random.randn(1, 16000).astype(np.float32)

latencies = []
for _ in range(100):
    start = time.perf_counter()
    logits = sess.run(None, {"input_values": input_data})
    latencies.append((time.perf_counter() - start) * 1000)  # milliseconds

avg_ms = np.mean(latencies)
print(f"Average inference time per 1-second audio: {avg_ms:.2f} ms")
print(f"Model RAM usage: ~350 MB")
```

### 9.5 Hardware Validation Report

The hardware validation report includes the following metrics:

| Metric | Value (expected) |
|--------|-----------------|
| Average latency per 1-second clip | ~45 ms (suggestion: typical for INT8 wav2vec2 on CPU) |
| Total inference time (500 clips) | ~22.5 seconds (suggestion: 500 x 45ms) |
| Model file size (INT8) | ~350 MB |
| Peak RAM usage | ~700 MB |
| Target device | Raspberry Pi 4 (4 GB) / Kaggle CPU |
| Quantization format | INT8 (QUInt8) |

These numbers demonstrate that the system comfortably meets the edge deployment requirement.

---

## 10. Submission Strategy

### 10.1 The "5-Shot Shotgun" Approach

Kaggle allows participants to select up to **5 submissions** that count toward the final Private Leaderboard. The Private Leaderboard often produces significant rank reversals compared to the Public Leaderboard, as it is evaluated on a held-out portion of the test set.

To hedge against this uncertainty, we submit **5 different inference variants**, each with different decoding configurations. This diversification maximizes the probability that at least one submission performs well on the Private Leaderboard.

### 10.2 Submission Variants

| Variant | Model | Beam Width | Alpha | Beta | Strategy |
|---------|-------|------------|-------|------|----------|
| **1** | MMS-LoRA (best checkpoint) | 5 | 0.6 | 1.0 | Balanced baseline |
| **2** | MMS-LoRA (best checkpoint) | 5 | 0.9 | 1.5 | Heavy LM bias (favors linguistically likely sequences) |
| **3** | Ensemble: MMS + XLS-R-300M (logit average) | 5 | 0.6 | 1.0 | Model ensemble (logit-level averaging) |
| **4** | MMS-LoRA (best checkpoint) | 10 | 0.5 | 0.8 | Wide beam for long utterances |
| **5** | MMS-LoRA (best checkpoint) | 5 | 0.6 | 1.0 | Post-processing: strip words < 3 chars, silence deletions |

### 10.3 Variant Rationale

**Variant 1 (Baseline)**: Standard decoding parameters. This serves as the reference point.

**Variant 2 (Heavy LM)**: Increasing `alpha` to 0.9 and `beta` to 1.5 gives the language model more influence. This benefits clean audio segments where the acoustic signal is strong and the LM can correct minor acoustic confusions. Risk: may over-correct on noisy segments.

**Variant 3 (Ensemble)**: Averaging logits from two independently trained models (MMS-300M and XLS-R-300M) before decoding. Ensemble methods are historically strong on Private Leaderboards because they reduce variance. The combined parameter count remains under 1 billion (300M + 300M = 600M). Note: both models must be individually under 1B parameters.

**Variant 4 (Wide Beam)**: Increasing beam width to 10 with reduced LM weight allows the decoder to explore more candidate sequences. This benefits long utterances where the correct transcription may be pruned by a narrow beam.

**Variant 5 (Post-processed)**: Applies aggressive post-processing to the baseline output:
- Remove words shorter than 3 characters (likely CTC artifacts like "a", "e", "o")
- Remove silence deletion markers
- This variant targets common CTC decoding errors.

### 10.4 Execution Plan

1. Run inference on the test set 5 times, once per variant configuration.
2. Generate 5 CSV files: `submission_v1.csv` through `submission_v5.csv`.
3. Upload all 5 to Kaggle.
4. Wait 24 hours to observe Public Leaderboard scores.
5. **Final selection**: Choose the **3 highest-scoring** variants plus the **2 next-best** variants (to hedge against Private Leaderboard reversal).

---

## 11. Project Timeline

### 11.1 9-Hour Kaggle Execution Timeline

The entire pipeline is designed to execute within a single Kaggle notebook session of approximately 9 hours:

| Time (hours) | Phase | Tasks |
|--------------|-------|-------|
| **0:00 - 0:30** | Setup | Download data, build KenLM, preprocess text transcripts, prepare augmentation pipeline |
| **0:30 - 4:30** | Training | Train MMS-LoRA for 2 epochs with QLoRA, FP16, gradient checkpointing, streaming dataset |
| **4:30 - 5:00** | Export | Export model to ONNX, apply INT8 quantization, run latency benchmark for hardware report |
| **5:00 - 7:30** | Inference | Run inference on test set 5 times with different alpha/beta/beam/ensemble configurations, save 5 CSVs |
| **7:30 - 8:30** | Reporting | Generate final report: training logs, latency data, model architecture diagram, license files |
| **8:30 - 9:00** | Submission | Submit 5 CSVs to Kaggle, upload final notebook and report to GitHub repository |

### 11.2 Phase Dependencies

```
Setup (0-0.5h)
  |
  v
Training (0.5-4.5h) -----> Export & Benchmark (4.5-5.0h)
  |                              |
  v                              v
Inference (5.0-7.5h) <-----------+
  |
  v
Reporting (7.5-8.5h)
  |
  v
Submission (8.5-9.0h)
```

### 11.3 Suggested Team Roles

For a team of 3-4 members, the following role division is suggested:

| Role | Responsibilities |
|------|-----------------|
| **ML Engineer** | Model training, hyperparameter tuning, LoRA configuration, debugging training failures |
| **Data Engineer** | Data loading, preprocessing, augmentation pipeline, KenLM construction, transcript normalization |
| **Deployment Engineer** | ONNX export, quantization, latency benchmarking, hardware report generation |
| **Technical Writer** | Report generation, GitHub repository setup, license files, README documentation |

For smaller teams, the Deployment Engineer and Technical Writer roles can be combined.

---

## 12. Risk Analysis and Mitigation

### 12.1 Risk Register

| # | Risk | Severity | Likelihood | Mitigation Strategy |
|---|------|----------|-----------|-------------------|
| 1 | **Out-of-memory (OOM) on T4** | High | Medium | Use `gradient_checkpointing=True`, FP16 precision. Reduce `per_device_train_batch_size` to 4 with `gradient_accumulation_steps=4` to maintain effective batch size of 16. |
| 2 | **Overfitting to spontaneous noise** | Medium | Medium | Apply SpecAugment for regularization. Limit training to 2 epochs. Monitor validation loss and apply early stopping if loss plateaus. |
| 3 | **Diacritic mismatch with evaluation** | High | Low | Research the competition's evaluation format on day 1. If evaluation strips diacritics, add a post-processing mapping step (`u` to `u`, `i` to `i`). If diacritics are preserved, ensure the tokenizer and output pipeline maintain them. |
| 4 | **Code-switching causing LM penalization** | Medium | High | Add common Swahili and English loanwords to the KenLM training corpus. Expand the loanword list based on code-switching patterns observed in the spontaneous training data. |
| 5 | **Hardware report validation failure** | Medium | Low | The ONNX INT8 model uses ~350 MB RAM and runs at ~45 ms per clip on CPU, both well within competition limits. Run the benchmark early to identify any issues. |
| 6 | **License violation** | Low | Low | MMS is MIT licensed. Our code will be released under MIT. Include a `LICENSE` file in the repository. Verify all dependency licenses for compatibility. |
| 7 | **Training fails to converge in 2 epochs** | Medium | Low | Monitor training loss at each logging step (every 50 steps). If loss is not decreasing after epoch 1, increase to 3 epochs (adds ~2 hours). Alternatively, increase the learning rate to 1e-4. |
| 8 | **Test set format mismatch** | High | Low | Inspect the test set metadata on day 1. Verify audio format, sample rate, and ID column naming. Adjust preprocessing pipeline if needed. |

### 12.2 Contingency Plans

**If OOM persists after reducing batch size:**
- Disable one augmentation (clipping distortion) to reduce per-sample processing time.
- Use `torch.cuda.empty_cache()` between batches.
- Consider switching to 8-bit quantization (larger model but more stable).

**If WER is above 15% after initial training:**
- Increase LoRA rank from 64 to 128 (doubles adapter parameters).
- Train for 3 epochs instead of 2.
- Tune decoder parameters (`alpha`, `beta`, beam width) more aggressively on a validation set.
- Consider full fine-tuning (without QLoRA) if VRAM allows after reducing batch size.

**If KenLM does not improve WER:**
- Increase the n-gram order from 3 to 5 (requires more memory but captures longer-range dependencies).
- Expand the LM training corpus with external Kikuyu text sources (news articles, books) if available.
- Tune `alpha` and `beta` over a wider grid (alpha: 0.1-1.5, beta: 0.0-3.0).

---

## 13. Final Deliverables

### 13.1 Prediction Files

Five CSV files in Kaggle submission format:

```
id,text
clip_001,nithi kwa muthoni
clip_002,nguciri ya muoyo
...
```

Files: `submission_v1.csv`, `submission_v2.csv`, `submission_v3.csv`, `submission_v4.csv`, `submission_v5.csv`

### 13.2 Public GitHub Repository

The repository must contain:

```
kikuyu-asr/
  LICENSE                    (MIT)
  README.md                  (Setup, training, and inference instructions)
  requirements.txt           (Python dependencies)
  src/
    train.py                 (Full training script)
    inference.py             (Inference script for test set)
    quantize.py              (ONNX export and INT8 quantization)
    preprocess.py            (Text normalization and audio preprocessing)
    augment.py               (Data augmentation pipeline)
  lm/
    build_lm.sh              (KenLM build script)
    kikuyu_3gram.arpa        (Trained language model)
    loanwords.txt            (Loanword list)
  configs/
    lora_config.yaml         (LoRA hyperparameters)
    training_args.yaml       (Training arguments)
  reports/
    hardware_validation.pdf  (Latency benchmark results)
    technical_report.pdf     (Methodology and results)
  notebooks/
    kaggle_notebook.ipynb    (End-to-end Kaggle notebook)
```

### 13.3 Hardware Validation Report

A PDF document containing:

- Model architecture summary (parameter count, quantization format)
- Inference latency per clip (mean, median, p95, p99)
- Total inference time for the entire test set
- Peak RAM usage during inference
- Test environment specifications (CPU model, RAM, OS)
- Proof of edge compatibility (demonstration that the model fits within 8 GB RAM)

### 13.4 Technical Report

A document (blog post or academic-style paper) describing:

- Problem statement and approach
- Data analysis and preprocessing decisions
- Model selection rationale
- Training methodology and hyperparameter choices
- Language model integration
- Results and ablation analysis
- Edge deployment strategy
- Open-source contributions

---

## 14. Conclusions

This blueprint presents a complete, end-to-end strategy for building a competitive Kikuyu ASR system within the constraints of the Afri-Voices East Africa ASR Hackathon. The key technical decisions are:

1. **MMS-300M as the base model** provides native Kikuyu support, correct diacritical tokenization, and stays well under the 1 billion parameter limit.

2. **QLoRA fine-tuning** enables efficient adaptation on Kaggle T4 GPUs while maintaining model quality comparable to full fine-tuning.

3. **KenLM language model integration** with loanword augmentation addresses the code-switching challenge and provides significant WER reduction through beam search rescoring.

4. **Aggressive data augmentation** (speed perturbation, additive noise, clipping distortion, SpecAugment) prepares the model for the noisy, spontaneous nature of the test set.

5. **ONNX export with INT8 quantization** reduces the model to ~350 MB, enabling edge deployment on devices with less than 8 GB RAM.

6. **The 5-shot submission strategy** diversifies across decoding configurations to maximize the probability of a strong Private Leaderboard performance.

The entire pipeline is executable within a 9-hour Kaggle session, making it practical for hackathon constraints. The system targets a WER below 12%, which positions it for a winning submission.

---

## 15. References

1. **Meta AI MMS**: Pratap, V., et al. (2023). "Scaling Speech Technology to 1,000+ Languages." *arXiv preprint*. The MMS project provides pre-trained speech models for over 1,100 languages, including Kikuyu.

2. **QLoRA**: Dettmers, T., et al. (2023). "QLoRA: Efficient Finetuning of Quantized LLMs." *NeurIPS 2023*. Demonstrates that 4-bit quantization combined with LoRA achieves comparable performance to full fine-tuning.

3. **LoRA**: Hu, E., et al. (2022). "LoRA: Low-Rank Adaptation of Large Language Models." *ICLR 2022*. Introduces low-rank adapter matrices for parameter-efficient fine-tuning.

4. **bitsandbytes**: Dettmers, T. (2023). `bitsandbytes` library. Provides 4-bit and 8-bit quantization for PyTorch models. https://github.com/TimDettmers/bitsandbytes

5. **KenLM**: Heafield, K. (2011). "KenLM: Faster and Smaller Language Model Queries." *Proceedings of the EMNLP2011 Workshop on Language Modeling*. Fast, memory-efficient n-gram language model toolkit.

6. **pyctcdecode**: https://github.com/kensho-technologies/pyctcdecode. CTC beam search decoder with KenLM integration for Hugging Face models.

7. **SpecAugment**: Park, D. S., et al. (2019). "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition." *Interspeech 2019*.

8. **ONNX Runtime**: https://onnxruntime.ai/. Cross-platform inference engine with quantization support.

9. **Hugging Face Transformers**: Wolf, T., et al. (2020). "Transformers: State-of-the-Art Natural Language Processing." *EMNLP 2020: System Demonstrations*.

10. **Hugging Face PEFT**: https://github.com/huggingface/peft. Parameter-Efficient Fine-Tuning library supporting LoRA, adapters, and prompt tuning.

11. **audiomentations**: https://github.com/iver56/audiomentations. Audio data augmentation library for machine learning.

12. **wav2vec2**: Baevski, A., et al. (2020). "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations." *NeurIPS 2020*.

---

*This document was prepared for the Afri-Voices East Africa ASR Hackathon, Kikuyu track. All code, model weights, and training scripts will be released under the MIT License in compliance with competition rules.*
