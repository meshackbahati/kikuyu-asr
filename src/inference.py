"""
Run inference on evaluation data with LM beam search decoding.

Usage:
    python src/inference.py                            # validation split (default)
    python src/inference.py --split test                # test split
    python src/inference.py --max-samples 50            # first 50 samples only
    python src/inference.py --alpha 0.6 --beta 1.0      # custom LM weights
"""

import argparse
import os
from huggingface_hub import login
import pandas as pd
import onnxruntime as ort
import numpy as np
from datasets import load_dataset, Audio
from transformers import AutoTokenizer, AutoFeatureExtractor
from pyctcdecode import build_ctcdecoder


def get_decoder(tokenizer, kenlm_path, alpha=0.6, beta=1.0):
    return build_ctcdecoder(
        tokenizer.get_vocab(),
        kenlm_model_path=kenlm_path,
        alpha=alpha,
        beta=beta,
    )


def run_inference(args):
    feature_extractor = AutoFeatureExtractor.from_pretrained(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)

    sess = ort.InferenceSession(
        args.onnx_path,
        providers=["CPUExecutionProvider"],
    )

    decoder = get_decoder(tokenizer, args.kenlm_path, args.alpha, args.beta)

    eval_dataset = load_dataset(
        "Anv-ke/kikuyu", split=args.split, streaming=True
    )
    if args.max_samples is not None:
        eval_dataset = eval_dataset.take(args.max_samples)
    eval_dataset = eval_dataset.cast_column("audio", Audio(sampling_rate=16000))

    # Detect ID column name — dataset may use "filename" or "id"
    sample_first = next(iter(eval_dataset))
    id_col = "filename" if "filename" in sample_first else "id" if "id" in sample_first else None

    predictions = []
    all_samples = list(eval_dataset) if args.max_samples else eval_dataset
    total = len(all_samples) if isinstance(all_samples, list) else "?"
    for i, sample in enumerate(all_samples):
        inputs = feature_extractor(
            sample["audio"]["array"],
            sampling_rate=sample["audio"]["sampling_rate"],
            return_tensors="pt",
        )

        ort_inputs = {
            "input_values": inputs.input_values.numpy().astype(np.float32)
        }
        logits = sess.run(None, ort_inputs)[0]

        text = decoder.decode(logits.squeeze())
        sample_id = sample[id_col] if id_col else str(i)
        predictions.append({"id": sample_id, "text": text})

        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{total} processed")

    df = pd.DataFrame(predictions)
    df.to_csv(args.output, index=False)
    print(f"Saved {len(predictions)} predictions to {args.output}")


def main():
    if token := os.environ.get("HF_TOKEN"):
        login(token=token)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="./mms-kikuyu")
    parser.add_argument("--onnx-path", default="mms_kikuyu_int8.onnx")
    parser.add_argument("--kenlm-path", default="kikuyu_3gram.arpa")
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--output", default="predictions.csv")
    parser.add_argument("--split", default="validation",
                        help="Dataset split: train, validation, or test")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    run_inference(args)


if __name__ == "__main__":
    main()
