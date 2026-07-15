"""
Text normalization and audio preprocessing for Kikuyu ASR.
"""

import re


def normalize_text(text):
    text = text.lower()
    text = re.sub(r'[.,?!;:\"\(\)\[\]{}]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def prepare_dataset(batch, feature_extractor, tokenizer=None):
    audio = batch["audio"]
    text = normalize_text(batch["transcription"])

    # Extract audio features
    inputs = feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_tensors="pt",
    )

    # Tokenize text labels
    if tokenizer is not None:
        labels = tokenizer(text, return_tensors="pt")
        batch["labels"] = labels.input_ids.squeeze()
    else:
        # Fallback: let caller handle labels
        batch["labels"] = None

    batch["input_values"] = inputs.input_values.squeeze()
    if hasattr(inputs, "attention_mask"):
        batch["attention_mask"] = inputs.attention_mask.squeeze()

    return batch
