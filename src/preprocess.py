"""
Text normalization and audio preprocessing for Kikuyu ASR.
"""

import re
from datasets import Audio


def normalize_text(text):
    text = text.lower()
    text = re.sub(r'[.,?!;:\"\(\)\[\]{}]', "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def prepare_dataset(batch, processor):
    audio = batch["audio"]
    text = normalize_text(batch["text"])

    inputs = processor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        text=text,
        return_tensors="pt",
    )

    batch["input_values"] = inputs.input_values.squeeze()
    batch["labels"] = inputs.labels.squeeze()
    batch["attention_mask"] = inputs.attention_mask.squeeze()

    return batch
