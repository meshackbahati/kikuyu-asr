"""
QLoRA fine-tuning of MMS-300M for Kikuyu ASR.

Usage:
    python src/train.py                                # full training set
    python src/train.py --max-samples 500               # first 500 samples only
    python src/train.py --batch-size 4                  # smaller batch for low VRAM
"""

import argparse
import os
import json
import tempfile
from huggingface_hub import login, hf_hub_download
import torch
from transformers import (
    AutoModelForCTC,
    AutoFeatureExtractor,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2Processor,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model
from transformers import BitsAndBytesConfig
from datasets import load_dataset, Audio

from preprocess import normalize_text, prepare_dataset


class DataCollatorCTC:
    """Pads input_values and labels for Wav2Vec2 CTC training.
    Strips input_ids — Wav2Vec2ForCTC only accepts input_values."""
    def __call__(self, features):
        # Strip any keys the model doesn't accept
        ALLOWED = {"input_values", "labels", "attention_mask"}
        features = [{k: v for k, v in f.items() if k in ALLOWED} for f in features]

        input_values = [f["input_values"] for f in features]
        labels = [f["labels"] for f in features]

        # Pad input_values to max length in batch
        max_audio = max(v.shape[0] for v in input_values)
        padded_inputs = torch.zeros(len(input_values), max_audio)
        for i, v in enumerate(input_values):
            padded_inputs[i, :v.shape[0]] = v

        # Pad labels to max length in batch (-100 for CTC)
        max_label = max(l.shape[0] for l in labels)
        padded_labels = torch.full((len(labels), max_label), -100, dtype=torch.long)
        for i, l in enumerate(labels):
            padded_labels[i, :l.shape[0]] = l

        attention_mask = (padded_inputs != 0).long()

        return {
            "input_values": padded_inputs,
            "labels": padded_labels,
            "attention_mask": attention_mask,
        }


def build_processor():
    """Build Wav2Vec2Processor from MMS vocab + feature extractor config.

    facebook/mms-300m has no tokenizer files — it's a pretraining checkpoint.
    We download the vocab from facebook/mms-1b-all and build the tokenizer
    and processor manually.
    """
    feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/mms-300m")

    # Download vocab from facebook/mms-1b-all
    vocab_path = hf_hub_download("facebook/mms-1b-all", "vocabs/eng.txt")

    # Parse vocab: each line is "token count"
    vocab_dict = {}
    with open(vocab_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                token, count = parts
                vocab_dict[token] = int(count)
            elif len(parts) == 1:
                vocab_dict[parts[0]] = 0

    # Wav2Vec2CTCTokenizer expects {token: id} — assign sequential ids
    # keeping "|" (blank) at index 0
    vocab_list = sorted(vocab_dict.keys(), key=lambda t: vocab_dict[t], reverse=True)
    if "|" in vocab_list:
        vocab_list.remove("|")
    vocab_list = ["|"] + vocab_list  # blank token first
    vocab = {token: idx for idx, token in enumerate(vocab_list)}

    # Write temp vocab.json for the tokenizer
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(vocab, f)
        tmp_vocab_path = f.name

    tokenizer = Wav2Vec2CTCTokenizer(
        vocab_file=tmp_vocab_path,
        unk_token="|",
        pad_token="|",
        word_delimiter_token="|",
    )

    os.unlink(tmp_vocab_path)

    processor = Wav2Vec2Processor(
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
    )

    print(f"Processor built: vocab_size={len(vocab)}, feature_extractor=speech")
    return processor


def load_model():
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2ForCTC

    # Save the original forward method
    _original_forward = Wav2Vec2ForCTC.forward

    def _safe_forward(self, *args, **kwargs):
        """Strip unexpected kwargs and compute CTC loss manually."""
        ALLOWED = {"input_values", "labels", "attention_mask",
                   "output_attentions", "output_hidden_states", "return_dict"}
        kwargs = {k: v for k, v in kwargs.items() if k in ALLOWED}

        labels = kwargs.pop("labels", None)
        kwargs["return_dict"] = True

        # Forward without labels to get logits
        outputs = _original_forward(self, *args, **kwargs)
        logits = outputs.logits

        # Compute CTC loss manually if labels provided
        loss = None
        if labels is not None and labels.numel() > 0:
            import torch.nn.functional as F
            input_lengths = torch.full(
                (logits.shape[0],), logits.shape[1], dtype=torch.long, device=logits.device
            )
            # Replace -100 with 0 for CTC (ignore_index not supported by ctc_loss)
            clean_labels = labels.clone()
            clean_labels[clean_labels == -100] = 0
            label_lengths = (clean_labels != 0).sum(dim=1)
            label_lengths = torch.clamp(label_lengths, min=1)
            loss = F.ctc_loss(
                logits.log_softmax(dim=-1).permute(1, 0, 2),
                clean_labels,
                input_lengths,
                label_lengths,
                blank=0,
                zero_infinity=True,
            )

        from transformers.modeling_outputs import CausalLMOutput
        return CausalLMOutput(loss=loss, logits=logits)

    Wav2Vec2ForCTC.forward = _safe_forward

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
    )

    model = AutoModelForCTC.from_pretrained(
        "facebook/mms-300m",
        quantization_config=bnb_config,
        ignore_mismatched_sizes=True,
    )

    # MMS-300M config has vocab_size=32, but our tokenizer has more tokens.
    # Resize the CTC head to match — called after processor is built.
    # (handled in train() after build_processor)

    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=64,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type="FEATURE_EXTRACTION",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def load_data(processor, streaming=True, max_samples=None):
    dataset = load_dataset("Anv-ke/kikuyu", split="train", streaming=streaming)

    if max_samples is not None:
        dataset = dataset.take(max_samples)

    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    if streaming:
        dataset = dataset.shuffle(buffer_size=1000, seed=42)

    dataset = dataset.map(
        lambda b: prepare_dataset(b, processor),
        remove_columns=dataset.column_names,
    )

    # PEFT wraps model with **kwargs — Trainer won't auto-drop columns.
    # Force-remove input_ids if it leaked in during mapping.
    cols = dataset.column_names
    if cols and "input_ids" in cols:
        dataset = dataset.remove_columns("input_ids")

    return dataset


def train():
    os.environ["OMP_NUM_THREADS"] = "1"

    if token := os.environ.get("HF_TOKEN"):
        login(token=token)
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit to first N samples (useful for testing)")
    parser.add_argument("--streaming", action="store_true", default=True)
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Per-device batch size (reduce to 4 if OOM)")
    parser.add_argument("--grad-accum", type=int, default=2,
                        help="Gradient accumulation steps")
    parser.add_argument("--max-steps", type=int, default=5000,
                        help="Max training steps (streaming datasets have no __len__)")
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="Learning rate")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="DataLoader workers (0 for Colab, 8+ for beefy machines)")
    args = parser.parse_args()

    model = load_model()
    processor = build_processor()

    # Resize CTC head to match our tokenizer's vocab size
    vocab_size = len(processor.tokenizer.get_vocab())
    old_dim = model.config.vocab_size
    model.lm_head = torch.nn.Linear(model.config.hidden_size, vocab_size)
    model.config.vocab_size = vocab_size
    model.config.ctc_vocab_size = vocab_size
    print(f"Resized CTC head: {old_dim} -> {vocab_size}")

    dataset = load_data(processor, streaming=args.streaming, max_samples=args.max_samples)

    training_args = TrainingArguments(
        output_dir="./mms-kikuyu",
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        max_grad_norm=1.0,
        max_steps=args.max_steps,
        logging_steps=50,
        save_steps=500,
        save_total_limit=3,
        warmup_steps=500,
        weight_decay=0.01,
        dataloader_num_workers=args.num_workers,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorCTC(),
    )

    trainer.train()


if __name__ == "__main__":
    train()
