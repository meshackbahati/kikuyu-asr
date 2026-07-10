"""
QLoRA fine-tuning of MMS-300M for Kikuyu ASR.

Usage:
    python src/train.py                                # interleave scripted + unscripted
    python src/train.py --config scripted               # scripted only
    python src/train.py --config unscripted             # unscripted only
    python src/train.py --config scripted --max-samples 500  # first 500 scripted samples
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
from bitsandbytes import BitsAndBytesConfig
from datasets import load_dataset, Audio, interleave_datasets

from preprocess import normalize_text, prepare_dataset


def load_model():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
    )

    model = AutoModelForCTC.from_pretrained(
        "facebook/mms-300m-1024",
        quantization_config=bnb_config,
        ignore_mismatched_sizes=True,
    )

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=64,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type="CTC",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def load_data(processor, config="all", streaming=True, max_samples=None):
    if config == "all":
        scripted = load_dataset("Anv-ke/kikuyu", "scripted", split="train", streaming=streaming)
        unscripted = load_dataset("Anv-ke/kikuyu", "unscripted", split="train", streaming=streaming)
        dataset = interleave_datasets(
            [scripted, unscripted],
            probabilities=[0.5, 0.5],
            seed=42,
        )
    else:
        dataset = load_dataset("Anv-ke/kikuyu", config, split="train", streaming=streaming)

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
    parser.add_argument("--config", choices=["scripted", "unscripted", "all"], default="all")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit to first N samples (useful for testing)")
    parser.add_argument("--streaming", action="store_true", default=True)
    args = parser.parse_args()

    model = load_model()
    processor = AutoProcessor.from_pretrained("facebook/mms-300m-1024")
    dataset = load_data(processor, config=args.config, streaming=args.streaming, max_samples=args.max_samples)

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

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=processor.tokenizer,
    )

    trainer.train()


if __name__ == "__main__":
    train()
