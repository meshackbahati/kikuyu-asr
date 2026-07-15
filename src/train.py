"""
QLoRA fine-tuning of MMS-300M for Kikuyu ASR.

Usage:
    python src/train.py                                # full training set
    python src/train.py --max-samples 500               # first 500 samples only
    python src/train.py --batch-size 4                  # smaller batch for low VRAM
"""

import argparse
import os
from huggingface_hub import login
import torch
from transformers import (
    AutoModelForCTC,
    AutoProcessor,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig
from datasets import load_dataset, Audio

from preprocess import normalize_text, prepare_dataset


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

    # Skip prepare_model_for_kbit_training — Wav2Vec2ForCTC doesn't
    # expose get_input_embeddings() since it works on raw audio waveforms.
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


def train():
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
    parser.add_argument("--epochs", type=int, default=2,
                        help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="Learning rate")
    args = parser.parse_args()

    model = load_model()
    processor = AutoProcessor.from_pretrained("facebook/mms-300m")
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
        num_train_epochs=args.epochs,
        logging_steps=50,
        save_steps=500,
        save_total_limit=3,
        warmup_steps=500,
        weight_decay=0.01,
        dataloader_num_workers=2,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=processor.tokenizer,
    )

    trainer.train()


if __name__ == "__main__":
    train()
