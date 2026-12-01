"""Evaluation of a fine-tuned Kikuyu CTC checkpoint with corpus WER and CER.

    python src/evaluate.py --model-dir ./mms-kikuyu/final_merged --max-samples 200

The evaluation uses greedy CTC decoding. Beam search with a KenLM rescorer is
provided by ``src/inference.py`` and is applied after this baseline is met, as
the blueprint's chapter on testing requires the raw model WER to be recorded
first.
"""

import argparse
import json
from pathlib import Path

import torch

from data import CONFIGS, EVAL_SPLIT, prepare_example, usable_stream
from metrics import character_error_rate, word_error_rate
from modeling import load_for_inference
from train import DataCollatorCTC, decode_batch
from text import normalize_text


def evaluate_model(model_dir, config=CONFIGS[0], split=EVAL_SPLIT, max_samples=200,
                   max_duration=None, token=None, device=None, batch_size=8,
                   output_json=None, output_csv=None, base_model=None):
    """Return corpus WER/CER and, optionally, write per-utterance outputs."""
    kwargs = {} if base_model is None else {"base_model": base_model}
    model, processor = load_for_inference(model_dir, device=device, **kwargs)
    device = model.device
    dtype = next(model.parameters()).dtype

    # The vocabulary is read back from the saved checkpoint, not rebuilt, so a
    # model cannot be evaluated against a different tokenizer.
    vocab = set(processor.tokenizer.get_vocab())

    stream = usable_stream(config=config, split=split, token=token, vocab=vocab, max_duration=max_duration)
    stream = stream.map(lambda example: prepare_example(example, processor))
    examples = list(stream.take(max_samples)) if max_samples else list(stream)

    collator = DataCollatorCTC()
    references, hypotheses, ids = [], [], []
    autocast_dtype = dtype if dtype in (torch.bfloat16, torch.float16) else None

    model.eval()
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            chunk = examples[start : start + batch_size]
            batch = collator(chunk)
            input_values = batch["input_values"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            with torch.autocast(device_type="cuda", dtype=autocast_dtype or torch.float32,
                                enabled=device.type == "cuda" and autocast_dtype is not None):
                outputs = model(input_values=input_values, attention_mask=attention_mask)

            hypotheses.extend(decode_batch(processor, outputs.logits))
            references.extend(normalize_text(e["text"]) for e in chunk)

    wer = word_error_rate(references, hypotheses)
    cer = character_error_rate(references, hypotheses)

    result = {
        "model_dir": str(model_dir),
        "dataset": "evie-8/kikuyu-data",
        "config": config,
        "split": split,
        "n": len(references),
        "wer": wer,
        "cer": cer,
    }

    if output_json:
        Path(output_json).write_text(json.dumps(result, indent=1), encoding="utf-8")
    if output_csv:
        import csv

        with open(output_csv, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "reference", "hypothesis"])
            for index, (reference, hypothesis) in enumerate(zip(references, hypotheses)):
                writer.writerow([index, reference, hypothesis])

    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate a Kikuyu CTC checkpoint")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--dataset", default=CONFIGS[0], choices=list(CONFIGS))
    parser.add_argument("--split", default=EVAL_SPLIT)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-csv", default=None)
    args = parser.parse_args()

    import os

    token = os.environ.get("HF_TOKEN")

    result = evaluate_model(
        args.model_dir,
        config=args.dataset,
        split=args.split,
        max_samples=args.max_samples,
        max_duration=args.max_duration,
        token=token,
        batch_size=args.batch_size,
        output_json=args.output_json,
        output_csv=args.output_csv,
        base_model=args.base_model,
    )
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
