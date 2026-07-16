"""
QLoRA fine-tuning of MMS-300M for Kikuyu ASR.
Custom training loop — no Trainer dependency issues.

Usage:
    python src/train.py                                # full training set
    python src/train.py --max-samples 500               # first 500 samples only
    python src/train.py --batch-size 4                  # smaller batch for low VRAM
"""

import argparse
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from huggingface_hub import login, hf_hub_download
from transformers import (
    AutoModelForCTC,
    AutoFeatureExtractor,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2Processor,
)
from peft import LoraConfig, get_peft_model
from transformers import BitsAndBytesConfig
from datasets import load_dataset, Audio

from preprocess import normalize_text, prepare_dataset


class DataCollatorCTC:
    """Pads input_values and labels for Wav2Vec2 CTC training."""
    def __call__(self, features):
        ALLOWED = {"input_values", "labels", "attention_mask"}
        features = [{k: v for k, v in f.items() if k in ALLOWED} for f in features]

        input_values = [f["input_values"] for f in features]
        labels = [f["labels"] for f in features]

        max_audio = max(v.shape[0] for v in input_values)
        padded_inputs = torch.zeros(len(input_values), max_audio)
        for i, v in enumerate(input_values):
            padded_inputs[i, :v.shape[0]] = v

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
    """Build Wav2Vec2Processor from MMS vocab + feature extractor config."""
    feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/mms-300m")

    vocab_path = hf_hub_download("facebook/mms-1b-all", "vocabs/eng.txt")
    vocab_dict = {}
    with open(vocab_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                vocab_dict[parts[0]] = int(parts[1])
            elif len(parts) == 1:
                vocab_dict[parts[0]] = 0

    vocab_list = sorted(vocab_dict.keys(), key=lambda t: vocab_dict[t], reverse=True)
    if "|" in vocab_list:
        vocab_list.remove("|")
    vocab_list = ["|"] + vocab_list
    vocab = {token: idx for idx, token in enumerate(vocab_list)}

    import json, tempfile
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
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
    )

    model = AutoModelForCTC.from_pretrained(
        "facebook/mms-300m",
        quantization_config=bnb_config,
        ignore_mismatched_sizes=True,
    )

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

    return dataset


def compute_ctc_loss(model, batch):
    """Forward pass + CTC loss — bypasses Trainer entirely."""
    input_values = batch["input_values"].to(model.device)
    labels = batch["labels"].to(model.device)
    attention_mask = batch["attention_mask"].to(model.device)

    # Forward pass
    outputs = model.base_model.model(input_values, attention_mask=attention_mask)
    logits = outputs.logits

    # Compute CTC loss
    input_lengths = torch.full(
        (logits.shape[0],), logits.shape[1], dtype=torch.long, device=logits.device
    )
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

    return loss, logits


def train():
    os.environ["OMP_NUM_THREADS"] = "1"

    if token := os.environ.get("HF_TOKEN"):
        try:
            login(token=token)
        except Exception:
            print("HF login failed (network issue) — continuing anyway")

    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--streaming", action="store_true", default=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    model = load_model()
    processor = build_processor()

    vocab_size = len(processor.tokenizer.get_vocab())
    old_dim = model.config.vocab_size
    model.lm_head = torch.nn.Linear(model.config.hidden_size, vocab_size)
    model.config.vocab_size = vocab_size
    model.config.ctc_vocab_size = vocab_size
    print(f"Resized CTC head: {old_dim} -> {vocab_size}")

    dataset = load_data(processor, streaming=args.streaming, max_samples=args.max_samples)
    collator = DataCollatorCTC()
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, collate_fn=collator,
        num_workers=args.num_workers, pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, steps_per_epoch=args.max_steps, epochs=1,
        pct_start=0.1, anneal_strategy="linear",
    )
    scaler = torch.cuda.amp.GradScaler()
    grad_accum = args.grad_accum
    global_step = 0

    model.train()
    print(f"Starting training: {args.max_steps} steps, batch_size={args.batch_size}, grad_accum={grad_accum}")

    while global_step < args.max_steps:
        for batch in dataloader:
            if global_step >= args.max_steps:
                break

            with torch.cuda.amp.autocast():
                loss, logits = compute_ctc_loss(model, batch)
                loss = loss / grad_accum

            scaler.scale(loss).backward()

            if (global_step + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            global_step += 1

            if global_step % 50 == 0:
                lr = scheduler.get_last_lr()[0]
                print(f"step {global_step}/{args.max_steps} | loss {loss.item()*grad_accum:.4f} | lr {lr:.2e}")

            if global_step % 500 == 0:
                save_path = f"./mms-kikuyu/checkpoint-{global_step}"
                os.makedirs(save_path, exist_ok=True)
                model.save_pretrained(save_path)
                processor.save_pretrained(save_path)
                print(f"Saved checkpoint: {save_path}")

    # Save final model
    model.save_pretrained("./mms-kikuyu/final")
    processor.save_pretrained("./mms-kikuyu/final")
    print("Training complete. Saved to ./mms-kikuyu/final")


if __name__ == "__main__":
    train()
