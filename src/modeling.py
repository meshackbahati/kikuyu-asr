"""Model construction, checkpointing and reloading for Kikuyu CTC.

The base checkpoint ``facebook/mms-300m`` ships a randomly initialised 32-way
CTC head. Training needs a 35-class head matching the Kikuyu vocabulary, so
``build_model`` replaces ``lm_head`` with a new ``nn.Linear(hidden_size,
vocab_size)``, updates ``config.vocab_size`` and ``config.ctc_vocab_size``,
freezes the convolutional feature encoder and, finally, injects LoRA adapters.

``peft.PeftModel`` does not forward audio keyword arguments in every version,
so all calls in this project reach the underlying ``Wav2Vec2ForCTC`` at
``model.base_model.model``; LoRA layers are injected in place, so that is
sufficient to run the adapted network.
"""

import json
from pathlib import Path

import torch
from torch import nn

from vocab import BASE_MODEL, BLANK

LORA_RANK = 64
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "v_proj"]


def build_model(vocab_size, base_model=BASE_MODEL, qlora=False, dtype=torch.bfloat16):
    """Load the base model, resize the CTC head, and attach LoRA adapters."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCTC, BitsAndBytesConfig

    if qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCTC.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map={"": 0},
        )
    else:
        model = AutoModelForCTC.from_pretrained(base_model, torch_dtype=dtype)

    model = _resize_ctc_head(model, vocab_size)

    model.freeze_feature_encoder()

    # Gradient checkpointing is not used. Wav2Vec2Model raises
    # NotImplementedError for get_input_embeddings, which breaks
    # enable_input_require_grads, and the encoder applies an in-place mask on
    # its input; on a 96 GB device checkpointing is unnecessary. Memory is
    # instead controlled by batch size and gradient accumulation.
    model.config.use_cache = False

    if qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="FEATURE_EXTRACTION",
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)

    net = unwrap(model)
    net.lm_head.requires_grad_(True)
    net.config.vocab_size = vocab_size
    net.config.ctc_vocab_size = vocab_size
    net.config.pad_token_id = 0
    if not qlora:
        model.to("cuda" if torch.cuda.is_available() else "cpu")
    return model


def _resize_ctc_head(model, vocab_size):
    hidden_size = model.config.hidden_size
    model.lm_head = nn.Linear(hidden_size, vocab_size)
    model.config.vocab_size = vocab_size
    model.config.ctc_vocab_size = vocab_size
    model.config.pad_token_id = 0
    return model


def unwrap(peft_model):
    """Return the underlying ``Wav2Vec2ForCTC`` network from a PEFT wrapper."""
    if hasattr(peft_model, "base_model"):
        base = peft_model.base_model
        if hasattr(base, "model"):
            return base.model
    return peft_model


def trainable_parameters(peft_model):
    """Return every parameter with ``requires_grad`` for the optimizer."""
    return [parameter for parameter in peft_model.parameters() if parameter.requires_grad]


def save_checkpoint(peft_model, processor, path, step, base_model=BASE_MODEL):
    """Save a LoRA adapter, the resized CTC head, the processor and metadata."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    net = unwrap(peft_model)
    peft_model.save_pretrained(str(path))
    torch.save(net.lm_head.state_dict(), str(path / "lm_head.pt"))
    processor.save_pretrained(str(path))
    metadata = {
        "base_model": base_model,
        "vocab_size": int(net.config.vocab_size),
        "hidden_size": int(net.config.hidden_size),
        "step": int(step),
        "blank_token": BLANK,
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
    }
    (path / "adapter_meta.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    return path


def merge_and_save(peft_model, processor, path, base_model=BASE_MODEL):
    """Merge LoRA weights into the base model and save a standalone checkpoint."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    try:
        merged = peft_model.merge_and_unload()
    except Exception as exc:  # quantized bases cannot be merged in place
        print("merge_and_unload failed (%s); saving adapter only" % exc)
        return save_checkpoint(peft_model, processor, path, step=-1, base_model=base_model)

    merged.save_pretrained(str(path))
    processor.save_pretrained(str(path))
    return path


def load_for_inference(model_dir, base_model=BASE_MODEL, device=None, dtype=torch.float32):
    """Return ``(model, processor)`` for a saved checkpoint.

    Supports both a standalone ``AutoModelForCTC`` directory and a saved LoRA
    adapter directory containing ``adapter_config.json``, ``lm_head.pt`` and
    ``adapter_meta.json``. Adapter weights are merged for inference.
    """
    from peft import PeftModel
    from transformers import AutoModelForCTC, Wav2Vec2Processor

    model_dir = Path(model_dir)
    processor = Wav2Vec2Processor.from_pretrained(str(model_dir))

    if (model_dir / "adapter_config.json").exists():
        metadata = json.loads((model_dir / "adapter_meta.json").read_text(encoding="utf-8"))
        vocab_size = int(metadata.get("vocab_size", processor.tokenizer.vocab_size + 1))
        model = AutoModelForCTC.from_pretrained(base_model, torch_dtype=dtype)
        model = _resize_ctc_head(model, vocab_size)
        model = PeftModel.from_pretrained(model, str(model_dir))
        head_state = torch.load(str(model_dir / "lm_head.pt"), map_location="cpu")
        unwrap(model).lm_head.load_state_dict(head_state)
        model = model.merge_and_unload()
    else:
        model = AutoModelForCTC.from_pretrained(str(model_dir), torch_dtype=dtype)

    model.eval()
    model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return model, processor
