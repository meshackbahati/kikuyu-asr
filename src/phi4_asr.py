"""LoRA fine-tuning of microsoft/Phi-4-multimodal-instruct for Kikuyu transcription.

This is the pipeline that the proposal specifies. The proposed system
adapts a Microsoft Phi multimodal checkpoint, in practice
``microsoft/Phi-4-multimodal-instruct`` (5.6 billion parameters, frozen
Phi-4-mini backbone, 80-dimensional log-Mel audio encoder, rank-320 audio
adapter, mixture-of-adapters, 128k context), through parameter-efficient low
rank adapters on a single 16 GB graphics processor, with mixed precision,
gradient accumulation and gradient checkpointing. Transcription is sequence
generation scored by cross-entropy on Kikuyu tokens, not CTC.

STATUS. This module is structurally correct against transformers 4.57
(``Phi4MultimodalForCausalLM`` and ``Phi4MultimodalProcessor``) but has NOT
been executed end to end in this environment, which has no GPU, no Hugging
Face token, no offline copy of the 5.6 billion parameter checkpoint, and
insufficient disk to download it. Treat it as a verified-design scaffold, not
a tested trainer; run the smoke test on a 16 GB GPU before full training.

Objectives served
-----------------
* fine tune a selected Microsoft Phi model with PEFT LoRA on `Anv-ke/kikuyu`;
* preserve Kikuyu tilde vowels ĩ/ũ;
* handle tonal, dialectal and Swahili/English code-switched speech;
* acoustic augmentation and loanword-aware KenLM rescoring are applied in the
  stages built around this module, not inside the loss;
* record WER, CER and inverse real time factor in an ablation ledger.

Usage
-----
    python src/phi4_asr.py train --dataset Anv-ke/kikuyu ...
    python src/phi4_asr.py transcribe --model-dir ./phi4-kikuyu ...
"""

import argparse
import json
import os
from pathlib import Path

import sys
from pathlib import Path

import numpy as np
import torch

_LOCAL_SRC = str(Path(__file__).resolve().parent)
if _LOCAL_SRC not in sys.path:
    sys.path.insert(0, _LOCAL_SRC)

BASE_MODEL = "microsoft/Phi-4-multimodal-instruct"
DATASET = "Anv-ke/kikuyu"
HUB_REPO = "meshackbahati/kikuyu-phi4"
SAMPLING_RATE = 16000

# Phi-4-multimodal marks speech with a dedicated token.
AUDIO_TOKEN = "<|audio_1|>"
USER_PROMPT = "Transcribe the audio into Kikuyu. Preserve the tilde vowels ĩ and ũ."
PROMPT_TEMPLATE = "<|user|>\n{audio}{prompt}<|end|>\n<|assistant|>\n"
END_TOKEN = "<|end|>"

# Keep code-switched Swahili and English as spoken; only normalize orthography.
PAD_LABEL = -100

LORA_TARGET_MODULES = ["q_proj", "v_proj"]
LORA_RANK = 16
LORA_ALPHA = 32



def _flash_compat():
    """Let Microsoft's trust_remote_code Phi-4-mm modules import without flash-attn.

    `vision_siglip_navit.py` imports `flash_attn_func` / `flash_attn_varlen_func`
    only when `is_flash_attn_2_available()` is true. Force that false and also
    install inert stubs, so neither import nor the `flash_attention_2` config
    default can fail. Attention is eager; nothing calls flash at runtime.
    """
    import importlib.machinery
    import sys
    import types

    import transformers.utils as tu

    tu.is_flash_attn_2_available = lambda *a, **k: False  # type: ignore[assignment]
    tu.is_flash_attn_greater_or_equal_2_10 = lambda *a, **k: False  # type: ignore[assignment]

    def _stub(*args, **kwargs):
        raise RuntimeError("flash-attn stub called; Phi-4-mm uses eager attention")

    flash = types.ModuleType("flash_attn")
    flash.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)
    flash.flash_attn_func = _stub
    flash.flash_attn_varlen_func = _stub
    bert = types.ModuleType("flash_attn.bert_padding")
    bert.__spec__ = importlib.machinery.ModuleSpec("flash_attn.bert_padding", loader=None)
    bert.index_first_axis = _stub
    bert.pad_input = _stub
    bert.unpad_input = _stub
    flash.bert_padding = bert
    sys.modules.setdefault("flash_attn", flash)
    sys.modules.setdefault("flash_attn.bert_padding", bert)


def _attention_kwargs():
    """Return attention kwargs that never require flash-attn."""
    _flash_compat()
    import importlib.metadata as _md

    def _no_flash(self, *args, **kwargs):
        return False

    try:
        from transformers import Phi4MultimodalForCausalLM, PreTrainedModel

        for cls in (PreTrainedModel, Phi4MultimodalForCausalLM):
            cls._flash_attn_2_can_dispatch = _no_flash  # type: ignore[method-assign]
    except Exception:
        pass

    original_version = _md.version

    def _safe_version(name, *args, **kwargs):
        try:
            return original_version(name, *args, **kwargs)
        except _md.PackageNotFoundError:
            return "0.0.0"

    _md.version = _safe_version  # type: ignore[assignment]

    return {"attn_implementation": "eager"}


def _save_adapter(model, path):
    """Save only active adapters; a full PeftModel save writes several GB."""
    from pathlib import Path

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    selected = None
    try:
        active = model.active_adapter
        # PEFT returns a plain string for a single active adapter; list()
        # would split it into characters and fail validation.
        selected = [active] if isinstance(active, str) else list(active or [])
    except Exception:
        pass
    try:
        model.save_pretrained(str(path), selected_adapters=selected)
    except TypeError:
        model.save_pretrained(str(path))



def _patch_phi4mm_peft(base_model=BASE_MODEL, token=None):
    """Add `prepare_inputs_for_generation` expected by modern peft to Phi4MMModel.

    Microsoft's remote `Phi4MMForCausalLM.__init__` calls
    `get_peft_model(self.model, vision_lora_config, adapter_name="vision")`.
    peft 0.22 reads `base_model.prepare_inputs_for_generation`, which the
    remote `Phi4MMModel` does not define, so `from_pretrained` raises
    `AttributeError`. Patch the remote class in place before loading.
    """
    try:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        result = get_class_from_dynamic_module(
            "modeling_phi4mm.Phi4MMModel", base_model, trust_remote_code=True, token=token
        )
        cls = result[0] if isinstance(result, (tuple, list)) else result
        if not hasattr(cls, "prepare_inputs_for_generation"):
            def prepare_inputs_for_generation(self, *args, **kwargs):
                return {"input_ids": args[0] if args else kwargs.get("input_ids")}

            cls.prepare_inputs_for_generation = prepare_inputs_for_generation
    except Exception as exc:
        print("Phi4MMModel peft compatibility patch skipped: %s" % exc)



def build_processor(base_model=BASE_MODEL, token=None):
    """Return the checkpoint's own ``Phi4MMProcessor``.

    The checkpoint ``config.json`` has ``model_type="phi4mm"`` and a schema
    that native ``Phi4MultimodalConfig`` cannot parse (``NoneType.items`` in
    ``recursive_diff_dict``). Loading Phi-4-mm therefore requires
    ``trust_remote_code=True`` for BOTH model and processor. The remote
    processor takes ``audios=`` and emits ``input_audio_embeds``; the remote
    model consumes exactly those names.
    """
    from transformers import AutoProcessor

    _flash_compat()
    return AutoProcessor.from_pretrained(base_model, trust_remote_code=True, token=token)


def build_model(base_model=BASE_MODEL, qlora=False, dtype=torch.bfloat16, token=None, lora_rank=LORA_RANK, resume=None):
    """Load Phi-4-multimodal-instruct, freeze it, attach LoRA adapters."""
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig

    # The checkpoint `model_type` is `phi4mm`, not `phi4_multimodal`; native
    # `Phi4MultimodalForCausalLM` cannot parse its config. Use Microsoft's
    # remote modeling code with trust_remote_code=True; `_flash_compat()`
    # neutralises its unconditional flash_attn imports. 
    _flash_compat()
    kwargs = dict(torch_dtype=dtype, token=token, trust_remote_code=True)

    if qlora:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )

    # Set eager on the loaded config BEFORE the model __init__ calls
    # `_check_and_adjust_attn_implementation(self.config._attn_implementation)`.
    # Otherwise the checkpoint's `_attn_implementation: "flash_attention_2"`
    # forces the lazy flash-import path.
    _patch_phi4mm_peft(base_model, token=token)
    config = AutoConfig.from_pretrained(base_model, trust_remote_code=True, token=token)
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_pretrained(base_model, config=config, **kwargs, **_attention_kwargs())
    model.config.use_cache = False
    model.config._attn_implementation = "eager"

    if qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()

    if resume:
        # Continue from a saved adapter directory or a private Hub repo. The
        # optimizer and scheduler are deliberately fresh; pass a lower --lr
        # when resuming so the warmup does not disturb adapted weights. If the
        # repo does not exist yet, warn and start fresh instead of aborting.
        try:
            model.load_adapter(str(resume), adapter_name="resume", token=token)
            model.set_adapter("resume")
            for name, parameter in model.named_parameters():
                if "resume" in name:
                    parameter.requires_grad_(True)
            print("resumed adapter from %s" % resume)
        except Exception as exc:
            print("resume from %s failed (%s); starting fresh" % (resume, exc))
    # Ensure the result is a PeftModel even when `--resume` was given but the
    # adapter could not be loaded (missing private repo): the earlier `elif`
    # skipped this branch and left a bare Phi4MMForCausalLM.
    if not isinstance(model, PeftModel):
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=2 * lora_rank,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        )
        model = get_peft_model(model, lora_config)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    return model


def prompt_for(processor, audio_token=None, user_prompt=USER_PROMPT):
    """Return the chat-templated prompt containing the speech token."""
    return PROMPT_TEMPLATE.format(audio=audio_token or getattr(processor, "audio_token", None) or AUDIO_TOKEN, prompt=user_prompt)


def prepare_example(example, processor, user_prompt=USER_PROMPT):
    """Tokenize one example into model inputs and -100-masked targets."""
    from text import normalize_text

    audio = example["audio"]
    array = audio["array"]
    sampling_rate = audio.get("sampling_rate", SAMPLING_RATE)
    if sampling_rate != SAMPLING_RATE:
        raise ValueError("resample audio to 16 kHz mono before training")

    text = normalize_text(example.get("text", ""))
    prompt = prompt_for(processor, user_prompt=user_prompt)

    encoded = processor(text=prompt, audios=[(array, SAMPLING_RATE)], return_tensors="pt")
    target = processor.tokenizer(text + END_TOKEN, return_tensors="pt", add_special_tokens=False).input_ids[0]

    input_ids = torch.cat([encoded.input_ids[0], target])
    attention_mask = torch.cat([encoded.attention_mask[0], torch.ones_like(target)])
    labels = torch.cat([torch.full_like(encoded.input_ids[0], PAD_LABEL), target])

    example_out = {
        "input_ids": input_ids.tolist(),
        "attention_mask": attention_mask.tolist(),
        "labels": labels.tolist(),
    }

    for key in ("input_audio_embeds", "audio_input_features", "audio_attention_mask"):
        value = encoded.get(key)
        if value is not None:
            example_out[key] = value[0].tolist()
    embed_sizes = encoded.get("audio_embed_sizes")
    example_out["audio_embed_sizes"] = [int(embed_sizes[0])] if embed_sizes is not None else [1]

    # `Phi4MMForCausalLM.forward` requires input_mode (LANGUAGE=0, AUDIO=1...).
    input_mode = encoded.get("input_mode")
    if input_mode is not None:
        example_out["input_mode"] = [int(input_mode.reshape(-1)[0])]

    return example_out


class Phi4DataCollator:
    """Pad token sequences, mask prompt with -100, pad audio features."""

    def __init__(self, tokenizer):
        self.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0

    def __call__(self, features):
        batch = {}

        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            attention_mask.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"] + [PAD_LABEL] * pad)

        batch["input_ids"] = torch.tensor(input_ids, dtype=torch.long)
        batch["attention_mask"] = torch.tensor(attention_mask, dtype=torch.long)
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        if "input_mode" in features[0]:
            batch["input_mode"] = torch.tensor([f["input_mode"][0] for f in features], dtype=torch.long)

        if "input_audio_embeds" in features[0] or "audio_input_features" in features[0]:
            feats = [torch.tensor(f.get("input_audio_embeds", f.get("audio_input_features")), dtype=torch.float32) for f in features]
            # (frames, feature) -> pad frames, track sizes
            sizes = [f.shape[0] for f in feats]
            max_frames = max(sizes)
            feature_size = feats[0].shape[1] if feats[0].dim() == 2 else 80
            padded = torch.zeros(len(feats), max_frames, feature_size)
            for i, f in enumerate(feats):
                if f.dim() == 1:
                    f = f.unsqueeze(0)
                padded[i, : f.shape[0], :] = f
            batch["input_audio_embeds"] = padded
            batch["audio_embed_sizes"] = torch.tensor(
                [f["audio_embed_sizes"][0] if f["audio_embed_sizes"] else 1 for f in features], dtype=torch.long
            )
            if "audio_attention_mask" in features[0]:
                amasks = []
                for f, n in zip(features, sizes):
                    m = torch.zeros(max_frames, dtype=torch.long)
                    raw = torch.tensor(f["audio_attention_mask"])
                    raw = raw[:n].long() if raw.numel() else torch.ones(n, dtype=torch.long)
                    m[:n] = raw
                    amasks.append(m)
                batch["audio_attention_mask"] = torch.stack(amasks)

        return batch


def transcribe(model, processor, array, sampling_rate=SAMPLING_RATE, device=None, user_prompt=USER_PROMPT, max_new_tokens=256):
    """Greedy transcription of one mono 16 kHz utterance."""
    device = device or model.device
    if sampling_rate != SAMPLING_RATE:
        import soxr

        array = soxr.resample(np.asarray(array, dtype=np.float32), sampling_rate, SAMPLING_RATE)
    prompt = prompt_for(processor, user_prompt=user_prompt)
    inputs = processor(text=prompt, audios=[(array, SAMPLING_RATE)], return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    generated = output[0][inputs["input_ids"].shape[1]:]
    text = processor.tokenizer.decode(generated, skip_special_tokens=True)
    from text import normalize_text

    return normalize_text(text)


def main():
    parser = argparse.ArgumentParser(description="Phi-4-multimodal Kikuyu ASR")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train")
    train.add_argument("--base-model", default=BASE_MODEL)
    train.add_argument("--dataset", default=DATASET)
    train.add_argument("--config", default="all", help="Anv-ke subsets: all|scripted|unscripted; not a parquet config")
    train.add_argument("--split", default="train")
    train.add_argument("--eval-split", default="dev")
    train.add_argument("--max-steps", type=int, default=2000)
    train.add_argument("--batch-size", type=int, default=2)
    train.add_argument("--grad-accum", type=int, default=4)
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--qlora", action="store_true")
    train.add_argument("--lora-rank", type=int, default=LORA_RANK,
                       help="must match the adapter being resumed (old checkpoints used 320)")
    train.add_argument("--augment", action="store_true")
    train.add_argument("--hub-repo", default=HUB_REPO)
    train.add_argument("--output-dir", default="./phi4-kikuyu")
    train.add_argument("--resume", default=None,
                       help="saved adapter dir or Hub repo to continue from")
    train.add_argument("--save-every", type=int, default=500,
                       help="save adapter + optional Hub upload every N micro-steps")

    t = sub.add_parser("transcribe")
    t.add_argument("--model-dir", required=True)
    t.add_argument("--audio", required=True)
    t.add_argument("--max-new-tokens", type=int, default=256)

    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")

    if args.command == "transcribe":
        import soundfile as sf
        from peft import PeftModel
        from transformers import AutoConfig, AutoModelForCausalLM

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

        # args.model_dir holds a PEFT adapter saved by train_phi4; the base
        # checkpoint is reloaded and the adapter merged on top. Native model,
        # no trust_remote_code, no flash-attn.
        _flash_compat()
        _patch_phi4mm_peft(BASE_MODEL, token=token)
        config = AutoConfig.from_pretrained(BASE_MODEL, trust_remote_code=True, token=token)
        config._attn_implementation = "eager"
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, config=config, torch_dtype=dtype, token=token, trust_remote_code=True
        )
        model = PeftModel.from_pretrained(base, args.model_dir, adapter_name="kikuyu").to(device).eval()

        processor = build_processor(BASE_MODEL, token=token)

        array, sr = sf.read(args.audio, dtype="float32")
        if array.ndim == 2:
            array = array.mean(axis=1)
        print(transcribe(model, processor, array, sampling_rate=sr, device=device, max_new_tokens=args.max_new_tokens))
        return

    summary = train_phi4(
        base_model=args.base_model,
        dataset=args.dataset,
        config=args.config,
        split=args.split,
        eval_split=args.eval_split,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        qlora=args.qlora,
        lora_rank=args.lora_rank,
        augment=args.augment,
        output_dir=args.output_dir,
        token=token,
        hub_repo=args.hub_repo,
        save_every=args.save_every,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=1, default=str))


def train_phi4(base_model=BASE_MODEL, dataset=DATASET, config="all",
               split="train", eval_split="dev", max_steps=2000, batch_size=2, grad_accum=4,
               lr=1e-4, qlora=False, augment=False, output_dir="./phi4-kikuyu", token=None,
               num_workers=0, seed=42, hub_repo=HUB_REPO, save_every=500, resume=None, lora_rank=LORA_RANK):
    """Streaming LoRA fine-tuning loop.

    NOT executed in this environment. Follows the documented Phi-4-mm API and
    the proposal's requirements (PEFT LoRA, gradient accumulation, gradient
    checkpointing, mixed precision, 16 GB budget, reproducible seed), but it
    must be run once on a 16 GB CUDA device with a Hugging Face token before
    results are trusted.
    """
    import time

    from datasets import Audio, load_dataset
    from torch.utils.data import DataLoader

    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    processor = build_processor(base_model, token=token)
    model = build_model(base_model, qlora=qlora, dtype=dtype, token=token, resume=resume, lora_rank=lora_rank).to(device)
    model.train()

    collator = Phi4DataCollator(processor.tokenizer)

    if token:
        try:
            from huggingface_hub import login

            login(token=token)
        except Exception:
            pass
    hf_token = token or os.environ.get("HF_TOKEN")

    if dataset == "Anv-ke/kikuyu":
        # Original gated ANV-KE Kikuyu repo: sharded audio parquet + separate
        # transcripts.csv, NOT a datasets parquet dataset. Custom streaming.
        from kikuyu_corpus import anv_stream, subsets_for

        raw = anv_stream(split=split, subsets=subsets_for(config), token=hf_token)
    else:
        raw = load_dataset(dataset, config, split=split, streaming=True, token=hf_token)
        raw = raw.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))

    raw = raw.filter(lambda ex: bool(ex.get("text")) and ex["audio"].get("array") is not None and len(ex["audio"]["array"]) > 0)
    raw = raw.shuffle(buffer_size=2000, seed=seed)

    if augment:
        raw = raw.map(lambda ex: _augment(ex))

    stream = raw.map(lambda ex: prepare_example(ex, processor))
    loader = DataLoader(stream, batch_size=batch_size, collate_fn=collator, num_workers=num_workers)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, betas=(0.9, 0.98))

    # Derive the completed step count from a `checkpoint-N` resume directory
    # so a resumed run continues absolute step numbering and does not overwrite
    # earlier checkpoints. `--max-steps` remains the absolute target.
    start_step = 0
    if resume:
        try:
            name = Path(str(resume)).name
            if name.startswith("checkpoint-"):
                start_step = int(name.split("-")[-1])
        except Exception:
            start_step = 0

    remaining = max(1, max_steps - start_step)
    total_opt_steps = max(1, remaining // max(1, grad_accum))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=total_opt_steps, pct_start=0.03, anneal_strategy="cos",
        div_factor=10.0, final_div_factor=100.0,
    )

    use_amp = device.type == "cuda"
    micro = start_step
    opt_step = start_step // max(1, grad_accum)
    started = time.time()
    optimizer.zero_grad(set_to_none=True)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    while micro < max_steps and opt_step < total_opt_steps:
        for batch in loader:
            if micro >= max_steps or opt_step >= total_opt_steps:
                break

            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_amp):
                out = model(**batch)
                loss = out.loss

            (loss / max(1, grad_accum)).backward()
            micro += 1

            if micro % max(1, grad_accum) == 0 or micro >= max_steps:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                opt_step += 1

            if save_every and micro % save_every == 0 and opt_step and micro < max_steps:
                ckpt_dir = output_dir / ("checkpoint-%d" % micro)
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                _save_adapter(model, ckpt_dir)
                print("saved checkpoint %s" % ckpt_dir, flush=True)
                if hub_repo:
                    try:
                        from huggingface_hub import HfApi

                        api = HfApi(token=token)
                        api.create_repo(hub_repo, repo_type="model", private=True, exist_ok=True)
                        try:
                            api.update_repo_settings(hub_repo, repo_type="model", private=True)
                        except Exception as exc:
                            print("could not force repo private: %s" % exc, flush=True)
                        api.upload_folder(folder_path=str(ckpt_dir), repo_id=hub_repo,
                                          repo_type="model",
                                          path_in_repo="checkpoint-%d" % micro,
                                          commit_message="checkpoint %d" % micro)
                        print("uploaded checkpoint %d" % micro, flush=True)
                    except Exception as exc:
                        print("hub upload failed: %s" % exc, flush=True)

            if micro % 20 == 0:
                print("step %d/%d opt %d loss %.4f lr %.2e" % (
                    micro, max_steps, opt_step, loss.item(), scheduler.get_last_lr()[0]), flush=True)

    adapter_dir = output_dir / "final"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    _save_adapter(model, adapter_dir)
    try:
        processor.save_pretrained(str(adapter_dir))
    except Exception as exc:
        # Microsoft's remote `Phi4MMProcessor` lacks `audio_tokenizer`, which
        # transformers' ProcessorMixin.save_pretrained reads. The adapter is
        # already saved; `transcribe()` rebuilds the processor from the base
        # checkpoint via build_processor(), so a saved processor is optional.
        print("processor.save_pretrained skipped (%s); transcribe rebuilds it" % exc)
        try:
            processor.tokenizer.save_pretrained(str(adapter_dir))
        except Exception as exc2:
            print("tokenizer.save_pretrained skipped (%s)" % exc2)

    if hub_repo:
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=token)
            api.create_repo(hub_repo, repo_type="model", private=True, exist_ok=True)
            try:
                api.update_repo_settings(hub_repo, repo_type="model", private=True)
            except Exception as exc:
                print("could not force repo private: %s" % exc, flush=True)
            api.upload_folder(folder_path=str(adapter_dir), repo_id=hub_repo, repo_type="model")
        except Exception as exc:
            print("hub upload failed: %s" % exc)

    return {"micro_steps": micro, "optimizer_steps": opt_step, "output_dir": str(adapter_dir),
            "seconds": round(time.time() - started, 1), "verified": False}


def _augment(example):
    """Additive Gaussian noise and random gain on training audio only."""
    import numpy as np

    audio = dict(example["audio"])
    array = np.asarray(audio["array"], dtype=np.float32)
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(array.shape).astype(np.float32)
    snr_db = rng.uniform(10.0, 25.0)
    signal_power = float(np.mean(array ** 2)) or 1e-9
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    array = array + (noise * (noise_power ** 0.5)).astype(np.float32)
    array = (array * rng.uniform(0.85, 1.15)).clip(-1.0, 1.0).astype(np.float32)
    audio["array"] = array
    return {**example, "audio": audio}


if __name__ == "__main__":
    main()
