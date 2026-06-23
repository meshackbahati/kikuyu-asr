"""
Run inference on the test set with configurable decoding parameters.
Generates submission CSVs for Kaggle.
"""

import argparse
import torch
import pandas as pd
import onnxruntime as ort
import numpy as np
from datasets import load_dataset, Audio
from transformers import AutoProcessor
from pyctcdecode import build_ctcdecoder


def get_decoder(processor, kenlm_path, alpha=0.6, beta=1.0):
    return build_ctcdecoder(
        processor.tokenizer.get_vocab(),
        kenlm_model_path=kenlm_path,
        alpha=alpha,
        beta=beta,
    )


def run_inference(args):
    processor = AutoProcessor.from_pretrained(args.model_dir)

    sess = ort.InferenceSession(
        args.onnx_path,
        providers=["CPUExecutionProvider"],
    )

    decoder = get_decoder(processor, args.kenlm_path, args.alpha, args.beta)

    test_dataset = load_dataset(
        "DigitalUmuganda/anv_test_data_nt", split="test"
    )
    test_dataset = test_dataset.cast_column("audio", Audio(sampling_rate=16000))

    predictions = []
    for sample in test_dataset:
        inputs = processor(
            sample["audio"]["array"],
            sampling_rate=16000,
            return_tensors="pt",
        )

        ort_inputs = {
            "input_values": inputs.input_values.numpy().astype(np.float32)
        }
        logits = sess.run(None, ort_inputs)[0]

        text = decoder.decode(logits.squeeze())
        predictions.append({"id": sample["id"], "text": text})

    df = pd.DataFrame(predictions)
    df.to_csv(args.output, index=False)
    print(f"Saved predictions to {args.output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="./mms-kikuyu")
    parser.add_argument("--onnx-path", default="mms_kikuyu_int8.onnx")
    parser.add_argument("--kenlm-path", default="lm/kikuyu_3gram.arpa")
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--output", default="submission.csv")
    args = parser.parse_args()

    run_inference(args)


if __name__ == "__main__":
    main()
