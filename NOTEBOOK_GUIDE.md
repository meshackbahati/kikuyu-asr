# Notebook Guide

Complete guide to running the Kikuyu ASR pipeline as a notebook. All prose
uses complete sentences and no contractions. 

## 1. Platforms

| Platform | Setup |
|----------|-------|
| **molab** (recommended) | `notebooks/kikuyu_asr_molab.py`, a marimo notebook. Open from the molab homepage with *New notebook* and a GitHub URL, or fork a synced copy. Attach a GPU with the *notebook specs* button in the header. |
| **Google Colab** | `notebooks/kikuyu_asr_colab.ipynb`, the same Phi-4-mm pipeline; Runtime, then *Change runtime type*, then GPU. The legacy `notebooks/asr_pipeline.ipynb` is not used. |
| **Kaggle** | Legacy `notebooks/asr_pipeline.ipynb`. Settings, then *Accelerator*, then GPU. |
| **Local** | `notebooks/kikuyu_asr_molab.py` with `marimo edit`, or run `python src/phi4_asr.py`. Install `requirements.txt`. |

## 2. Prerequisites

1. **GPU.** A CUDA device is required in practice. The proposal's resource
   constraint is a single 16 GB graphics processor; batch size 2 with gradient
   accumulation 4 is safe. molab's 96 GB GPU can raise batch size. `--qlora`
   (4-bit NF4) is optional for 16 GB.
2. **Model.** `microsoft/Phi-4-multimodal-instruct`. Not MMS-300M, not
   `facebook/*`, not Whisper. Accept any conditions on Hugging Face.
3. **Hugging Face token.** `https://huggingface.co/settings/tokens`. Read
   access. Add it as a molab secret named `HF_TOKEN`, or paste it into the
   password field in the authentication cell. Otherwise
   `os.environ["HF_TOKEN"]`. Never commit a token. Nothing is written to disk.
4. **Dataset access.** `Anv-ke/kikuyu`, gated, accept once. NOT `Anv-ke/kikuyu`. See *Dataset*.
5. **Packages.** `pip install -r requirements.txt`. `transformers<5`,
   `peft`, `accelerate`, `datasets`, `soundfile`, `soxr`, `audiomentations`,
   `jiwer`, `pandas`, `librosa`, `marimo`. `torch`
   is preinstalled on molab; not reinstalled. No `condacolab`, no `conda run`,
   no `!` Jupyter shell syntax; shell work uses `subprocess`.
6. **Repository.** The notebook finds `src/`, or `git clone`s
   `https://github.com/meshackbahati/kikuyu-asr`. Push changes to GitHub for a
   synced molab notebook, because molab mirrors GitHub as source of truth.

### molab facts

Verified against molab docs: 4 CPUs, 32 GB RAM by default; NVIDIA RTX Pro
6000 Blackwell, 96 GB VRAM, attached via the *notebook specs* button; 12-hour
session limit; 90-minute idle shutdown; marimo package manager installs on
import or from the package sidebar; persistent storage is limited, only files
uploaded through the sidebar or cached with `mo.persistent_cache` are persisted;
remote storage (Google Drive, Hugging Face, S3) is available. **Set a
Hub repo** because persistence is limited. The account has reached its private
storage limit, so the repo is created public. Treat the Hub repository as durable.

## 3. Model

* Base: `microsoft/Phi-4-multimodal-instruct`, `Phi4MultimodalForCausalLM`,
  `Phi4MMProcessor`, **`trust_remote_code=True`** (`config.json` has
  `model_type="phi4mm"`, which native `Phi4MultimodalConfig` cannot parse:
  `AttributeError: 'NoneType' object has no attribute 'items'`), loaded via
  `AutoModelForCausalLM`/`AutoProcessor`, bf16, **`attn_implementation="eager"`,
  no flash-attn** (`_flash_compat()` installs inert `flash_attn` stubs and
  forces `is_flash_attn_2_available()` false; `_flash_attn_2_can_dispatch ->
  False`; `backoff>=2.2`). Remote processor uses `audios=` and
  `input_audio_embeds`, which the remote model consumes. Frozen backbone. Not MMS-300M / wav2vec2 CTC.
* Adapter: `peft.LoraConfig`, `task_type="CAUSAL_LM"`, rank `r=320`
  (`LORA_RANK`; Phi-4-mm's own audio adapter is rank 320), `lora_alpha=2*r`,
  `lora_dropout=0.05`, `bias="none"`, `target_modules=["q_proj","k_proj","v_proj","o_proj"]`.
  PEFT + optional `prepare_model_for_kbit_training` for QLoRA. Gradient
  checkpointing + accumulation + mixed precision. Seeds fixed. Adapter weights
  checkpointed.
* Loss: cross-entropy on Kikuyu target tokens; prompt tokens masked `-100`.
* **STATUS.** `src/phi4_asr.py` is structurally correct against
  transformers 4.57 (`Phi4MultimodalForCausalLM.forward` accepts
  `audio_input_features`, `audio_embed_sizes`, `audio_attention_mask`,
  `labels`) but has NOT been executed end to end offline (no GPU, no token, no
  offline copy, insufficient disk). Run the smoke test on a 16 GB GPU before
  trusting results. `requirements.txt` lists the packages. This honesty note
  must be removed only after a real GPU run.

## 4. Dataset

* `Anv-ke/kikuyu`, gated. `src/kikuyu_corpus.py` streams sharded audio parquet + `transcripts.csv`; splits train/dev/dev_test + held-out test; `scripted`+`unscripted`. NOT a `datasets` parquet dataset.
* Original `Anv-ke/kikuyu`: 215 GB sharded audio + `transcripts.csv`, gated,
  splits train/dev/dev_test + held-out test; 754 h; same recordings; not the
  supported streaming source. 
* **Corpus per proposal.** ANV-KE 754 h dialect-tagged Kikuyu; DigiGreen
  KikuyuASR 44 h farmer-query; Swahili Common Voice + FLEURS where
  code-switching is studied. 16 kHz mono PCM. train/validation/test splits by
  recorded checksum, dialectal composition reported. Reject audio-transcript
  mismatch. 
* **Normalization.** Unicode NFC, case folding, punctuation standardization,
  **preserve tilde ĩ/ũ**, curly apostrophe -> ASCII, en/em dash -> hyphen,
  collapse whitespace. Tag Swahili/English loanwords against `lm/loanwords.txt`;
  keep code-switched words as spoken. Do not map Kikuyu to another script. 
* **Augmentation** (training only, per proposal): additive noise, time
  stretching, clipping, spectral masking. `src/phi4_asr.py --augment` applies
  additive Gaussian noise + random gain; `audiomentations` is a listed
  dependency; SpecAugment inside the audio encoder where supported. Evaluation
  is unaugmented. 
* **Streaming.** `datasets` `IterableDataset`, 16 kHz `Audio`, `num_workers=0`
  on molab. 

## 5. Decoding and metrics

* **Beam search + loanword-aware KenLM rescoring** per proposal. KenLM 3-gram
  (`lm/build_lm.py`, `lm/build_lm.sh`, `lm/loanwords.txt`); tuned
  interpolation `alpha`/`beta` on disjoint validation; rescorer must not
  penalize legitimate code switches. Compare with/without rescoring. 
* **Metrics.** `metrics.word_error_rate`, `metrics.character_error_rate`
  (corpus Levenshtein), **inverse real time factor** (audio seconds / inference
  seconds > 1). Record WER, CER, IRTF, configuration, seed, data composition in
  an **ablation ledger**. Compare adapter settings, augmentation, rescoring one
  at a time (evolutionary prototyping). `src/metrics.py`. 
* **Reproducibility.** versioned `configs/`, fixed seeds, hashed partitions,
  `checkpoints`. 

## 6. molab quick start

1. Push repo to GitHub; molab *Mirror from GitHub*; open
   `notebooks/kikuyu_asr_molab.py`. 
2. Attach GPU. 
3. `HF_TOKEN` secret + accept `microsoft/Phi-4-multimodal-instruct` and
   `Anv-ke/kikuyu`. 
4. Run cells in order: install -> auth -> dataset check -> smoke -> train ->
   transcribe. Training runs in a `subprocess` (`subprocess.Popen` streaming
   stdout); `mo.stop`, `mo.ui.run_button`, `mo.ui.dropdown`, `mo.ui.number`,
   `mo.ui.text`, `mo.ui.checkbox`. 
5. Session <=12 h; `--max-steps`, save + Hub-upload checkpoints. 

## 7. Cell reference

| Cell | Purpose |
|------|---------|
| Header | Title, order, persistence. |
| Environment | torch, CUDA, GPU name, `uv`. |
| Install | `importlib.util.find_spec`; `uv pip install --system` / `pip install` only missing. |
| Auth | `mo.ui.text(kind="password")`; `login`; `whoami`; `mo.stop`. |
| Repository | find/clone; `sys.path`. |
| Dataset check | stream 4; `id`, `duration`, `text`, shape, sr. |
| Configuration | `mo.ui.*`. |
| Smoke | build model + processor; `p.audio_token`. |
| Train | `src/phi4_asr.py train`. |
| Transcribe | `src/phi4_asr.py transcribe`. |
| Artifacts | `Path.rglob`. |

## 8. Outputs

`phi4-kikuyu/final/`: `adapter_config.json`, `adapter_model.safetensors`,
processor. Optional Hub upload. (Legacy MMS outputs are not part of the
proposal pipeline.) 

## 9. Troubleshooting

* **Not MMS.** Use `microsoft/Phi-4-multimodal-instruct`. 
* **`<|audio_1|>` / audio token.** `processor.audio_token`. 
* **CUDA OOM on 16 GB.** batch 1, `--grad-accum`, `--qlora`, checkpointing. 
* **`NotImplementedError`.** older repo enabling gradient checkpointing on
  wav2vec2; not applicable to Phi-4-mm. 
* **Gated.** 401/403 -> token + accept terms. 
* **`transformers` v5.** pinned `<5`. 
* **Persistence.** set `--hub-repo`. 

`notebooks/kikuyu_asr_colab.ipynb` provides the Colab version; `notebooks/kikuyu_asr_molab.py` provides the molab version. See [TROUBLESHOOTING.md](TROUBLESHOOTING.md).
