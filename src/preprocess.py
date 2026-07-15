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

    # Process audio separately — Wav2Vec2ForCTC only needs input_values
    audio_inputs = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_tensors="pt",
    )

    # Tokenize text separately for labels
    label_inputs = processor.tokenizer(text, return_tensors="pt")

    # Clear batch and set ONLY what the model accepts
    batch.clear()
    batch["input_values"] = audio_inputs.input_values.squeeze()
    batch["labels"] = label_inputs.input_ids.squeeze()
    batch["attention_mask"] = audio_inputs.attention_mask.squeeze()

    return batch
