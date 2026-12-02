---
license: mit
base_model: microsoft/Phi-4-multimodal-instruct
datasets:
- Anv-ke/kikuyu
language:
- ki
tags:
- automatic-speech-recognition
- kikuyu
- gikuyu
- peft
- lora
- speech-transcription
---

# Model Card: Kikuyu ASR with Phi-4-Multimodal-Instruct

## Model summary

This repository trains a parameter-efficient adapter for Kikuyu (Gikuyu, ISO 639-3 `kik`) automatic speech recognition on top of `microsoft/Phi-4-multimodal-instruct`. The base checkpoint is a multimodal Transformer which combines a frozen Phi-4-mini language backbone with an audio encoder, image encoder and mixture-of-adapters. The training pipeline adapts speech-related parameters with low rank adapters so that the procedure remains feasible on a single 16 GB graphics processor, while molab provides 96 GB of VRAM for faster experimentation.

The system accepts audio resampled to 16 kHz mono and returns written Kikuyu. Orthographic tilde vowels, namely `ĩ` and `ũ`, are preserved because they distinguish lexical meaning. Swahili and English loanwords are retained as spoken rather than translated. These behaviours follow the written project specification and the normalization rules in `src/text.py`.

## Model details

| Field | Value |
|-------|-------|
| Base model | `microsoft/Phi-4-multimodal-instruct`, loaded with `trust_remote_code=True` |
| Adapter type | PEFT LoRA, `task_type="CAUSAL_LM"` |
| Default LoRA rank | 16, alpha 32, targets `q_proj` and `v_proj` |
| Legacy adapter | Rank 320 over `q_proj`, `k_proj`, `v_proj`, `o_proj`; present in older checkpoints and requiring `--lora-rank 320` |
| Precision | bfloat16 autocast on CUDA; fp32 fallback on CPU |
| Attention | Eager attention by default in the current script, because Microsoft's remote modeling code defaults to FlashAttention2 and the environment does not provide the `flash_attn` package |
| Gradient checkpointing | Enabled by default; controlled by the training script |
| Training objective | Cross-entropy on Kikuyu target tokens; prompt tokens are masked with `-100` |
| Output | PEFT adapter weights and a processor directory; ONNX export is not part of the proposal pipeline |

## Intended use

The adapter is intended for transcription of Kikuyu speech in research and community applications such as agricultural extension, education and health information. It is not intended for surveillance, discrimination, exploitation or unethical profiling. The source corpus is published under CC BY 4.0 and its ethical restrictions apply to this adapter.

The adapter is not yet a production model. The training run recorded in this repository reached step 37,000 with training loss values around 0.2 to 0.5, but no corpus word error rate, character error rate or inverse real time factor has been reported for the Phi-4-mm adapter. Those metrics are required by the specification and remain outstanding.

## Training data

Training uses the gated Hugging Face dataset `Anv-ke/kikuyu`, which is the African Next Voices Kenya collection of Kikuyu speech. `src/kikuyu_corpus.py` streams sharded audio parquet files and joins them to `transcripts.csv` by normalized `mediaPathId`. The two subsets are:

1. Scripted read speech, whose `transcripts.csv` is comma separated and whose `actualSentence` field preserves diacritics.
2. Unscripted spontaneous speech, whose `transcripts.csv` is tab separated. Both `actualSentence` and `transcript` contain question marks in place of diacritics for many rows; those rows are dropped rather than trained on corrupted text.

The loader resamples audio to 16 kHz mono using `soundfile` and `soxr`, discards examples whose transcript is empty or heavily corrupted, and skips audio blobs which the decoder cannot open. Training audio receives additive Gaussian noise and random gain when `--augment` is set. Evaluation audio is not augmented.

The specification also names DigiGreen Kikuyu, Mozilla Common Voice Swahili and Google FLEURS as corpus sources. Those sources are documented but are not yet wired into the current streaming loader.

## Training procedure

Evolutionary prototyping governs the work. The baseline pipeline curates the corpus, fine tunes a Phi model with low rank adapters and reports word error rate on held out material. Later increments add acoustic augmentation, loanword-aware KenLM rescoring, character error rate and inverse real time factor. Each increment is evaluated before the next is introduced.

`src/phi4_asr.py` currently implements corpus streaming, normalization, audio augmentation, masked-target construction, bf16 training with gradient accumulation, gradient checkpointing, OneCycleLR, periodic adapter checkpoints and upload to a Hugging Face model repository. Checkpoints are written every 500 micro-steps by default, and the step count is derived from a `checkpoint-N` directory so resumed runs do not overwrite earlier checkpoints. The optimizer and scheduler restart on resume, which is why a lower learning rate is advised.

## Evaluation

The specification requires word error rate, character error rate and inverse real time factor on held out `dev` and `dev_test` partitions, with controlled ablations over augmentation, adapter configuration and rescoring. `src/metrics.py` implements corpus word error rate and character error rate. `src/evaluate.py` belongs to the earlier wav2vec2 CTC baseline and does not evaluate the Phi-4-mm adapter. Therefore no evaluation result is asserted for this adapter.

## Limitations

1. The Phi-4-mm training pipeline has been exercised on a GPU by the project owner, but it has not been independently verified in the development environment used to prepare this card.
2. The repository contains 74 legacy checkpoints from `checkpoint-500` to `checkpoint-37000`, each about 3.81 GB, because the earlier LoRA rank produced roughly 953 million trainable parameters. New runs use rank 16 and produce much smaller adapters.
3. The Hugging Face model repository is public because the account reached its private storage limit. No private data is stored there, only adapter weights and configuration files.
4. KenLM loanword-aware rescoring, inverse real time factor measurement, the ablation ledger, hashed partitions and native-speaker verification are specified but not yet implemented in the Phi-4-mm pipeline.
5. Much of the unscripted corpus is skipped because of diacritic loss in the source CSV. This biases the trained model towards read speech until the source encoding is repaired.
6. Inference depends on Microsoft's remote modeling code, which imports an audio attention package by default. `src/phi4_asr.py` installs inert stubs and forces eager attention to avoid that dependency; the long-term fix is a compatible `flash_attn` installation or a native transformers implementation of the exact checkpoint architecture.

## How to use

Install the dependencies from `requirements.txt`, accept the gated dataset terms and set `HF_TOKEN`. Train with:

```bash
python src/phi4_asr.py train \
  --dataset Anv-ke/kikuyu --config all \
  --max-steps 35000 --batch-size 4 --grad-accum 2 --lr 0.0002 \
  --augment --save-every 500 \
  --hub-repo meshackbahati/kikuyu-phi4
```

Transcribe one utterance with:

```bash
python src/phi4_asr.py transcribe \
  --model-dir ./phi4-kikuyu/final --audio utterance.wav
```

`notebooks/kikuyu_asr_molab.py` provides the molab version and `notebooks/kikuyu_asr_colab.ipynb` provides the Colab version. `NOTEBOOK_GUIDE.md` documents the complete workflow.

## Licence and attribution

The code is MIT licensed. The base model remains subject to Microsoft's terms for `microsoft/Phi-4-multimodal-instruct`. The speech corpus is published under CC BY 4.0 by African Next Voices Kenya. Users must preserve attribution and observe the corpus restrictions on misuse.
