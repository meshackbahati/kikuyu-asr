"""
Run inference on evaluation data using PyTorch — no onnxruntime needed.
"""

import argparse
import torch
import pandas as pd
from datasets import load_dataset, Audio
from transformers import AutoModelForCTC, AutoProcessor


def run_inference(args):
    model = AutoModelForCTC.from_pretrained(args.model_dir)
    processor = AutoProcessor.from_pretrained(args.model_dir)

    model.eval()

    eval_dataset = load_dataset(
        "DigitalUmuganda/anv_test_data_nt", split="test"
    )
    eval_dataset = eval_dataset.cast_column("audio", Audio(sampling_rate=16000))

    predictions = []
    for sample in eval_dataset:
        inputs = processor(
            sample["audio"]["array"],
            sampling_rate=16000,
            return_tensors="pt",
        )

        with torch.no_grad():
            logits = model(inputs.input_values).logits

        predicted_ids = torch.argmax(logits, dim=-1)
        text = processor.decode(predicted_ids[0])

        predictions.append({"id": sample["id"], "text": text})

    df = pd.DataFrame(predictions)
    df.to_csv(args.output, index=False)
    print(f"Saved predictions to {args.output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="./mms-kikuyu")
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()

    run_inference(args)


if __name__ == "__main__":
    main()
