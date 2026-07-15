"""
Text normalization and audio preprocessing for Kikuyu ASR.
"""

import re


def normalize_text(text):
    text = text.lower()
    text = re.sub(r'[.,?!;:\"\(\)\[\]{}]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def prepare_dataset(batch, processor):
    audio = batch["audio"]
    text = normalize_text(batch["transcription"])

    inputs = processor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        text=text,
        return_tensors="pt",
    )

    # Wav2Vec2ForCTC only accepts input_values, labels, attention_mask.
    # The processor may also return input_ids — strip it to avoid TypeError.
    batch["input_values"] = inputs.input_values.squeeze()
    batch["labels"] = inputs.labels.squeeze()
    batch["attention_mask"] = inputs.attention_mask.squeeze()

    # Explicitly remove any other keys the processor added
    for key in list(batch.keys()):
        if key not in ("input_values", "labels", "attention_mask"):
            del batch[key]

    return batch
