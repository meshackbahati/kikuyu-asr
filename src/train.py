"""
LoRA/QLoRA fine-tuning of MMS-300M for Kikuyu ASR.
Auto-detects bitsandbytes: uses QLoRA if available, standard LoRA otherwise.
"""

import torch
from transformers import (
    AutoModelForCTC,
    AutoProcessor,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model
from datasets import load_dataset, Audio

from preprocess import normalize_text, prepare_dataset

HAS_BNB = False
try:
    from bitsandbytes import BitsAndBytesConfig
    from peft import prepare_model_for_kbit_training
    HAS_BNB = True
except ImportError:
    pass


def load_model():
    if HAS_BNB:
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
        print("Loaded in 4-bit (QLoRA)")
    else:
        model = AutoModelForCTC.from_pretrained(
            "facebook/mms-300m-1024",
            torch_dtype=torch.float16,
            ignore_mismatched_sizes=True,
        )
        print("Loaded in FP16 (standard LoRA)")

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


def load_data(processor, streaming=True):
    dataset = load_dataset("Anv-Ke", "kik", split="train", streaming=streaming)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    if streaming:
        dataset = dataset.shuffle(buffer_size=1000, seed=42)

    dataset = dataset.map(
        lambda b: prepare_dataset(b, processor),
        remove_columns=dataset.column_names,
    )
    return dataset


def train():
    model = load_model()
    processor = AutoProcessor.from_pretrained("facebook/mms-300m-1024")
    dataset = load_data(processor, streaming=True)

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
