"""
Export fine-tuned model to ONNX and apply INT8 dynamic quantization.

Usage:
    python src/quantize.py                                    # auto-detect checkpoint
    python src/quantize.py --checkpoint ./mms-kikuyu/checkpoint-500
"""

import argparse
import os
import glob
import torch
import onnxruntime as ort
import numpy as np
import time
from transformers import AutoModelForCTC, AutoFeatureExtractor, Wav2Vec2CTCTokenizer, Wav2Vec2Processor
from peft import PeftModel
from onnxruntime.quantization import quantize_dynamic, QuantType
import json, tempfile
from huggingface_hub import hf_hub_download


def build_processor(model_dir="facebook/mms-300m"):
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_dir)
    vocab_path = hf_hub_download("facebook/mms-1b-all", "vocabs/eng.txt")
    vocab_dict = {}
    with open(vocab_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                vocab_dict[parts[0]] = int(parts[1])
            elif len(parts) == 1:
                vocab_dict[parts[0]] = 0
    vocab_list = sorted(vocab_dict.keys(), key=lambda t: vocab_dict[t], reverse=True)
    if "|" in vocab_list:
        vocab_list.remove("|")
    vocab_list = ["|"] + vocab_list
    vocab = {token: idx for idx, token in enumerate(vocab_list)}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(vocab, f)
        tmp = f.name
    tokenizer = Wav2Vec2CTCTokenizer(tmp, unk_token="|", pad_token="|", word_delimiter_token="|")
    os.unlink(tmp)
    return Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)


def find_checkpoint(checkpoint_dir="./mms-kikuyu"):
    if os.path.isdir(checkpoint_dir) and not any(
        f.startswith("checkpoint-") for f in os.listdir(checkpoint_dir)
        if os.path.isdir(os.path.join(checkpoint_dir, f))
    ):
        # directory is the saved model directly (no checkpoints subdirs)
        return checkpoint_dir
    checkpoints = sorted(glob.glob(os.path.join(checkpoint_dir, "checkpoint-*")))
    if not checkpoints:
        return checkpoint_dir
    return checkpoints[-1]


def load_merged_model(checkpoint_dir="./mms-300m"):
    checkpoint_path = find_checkpoint(checkpoint_dir)
    print(f"Loading base model from facebook/mms-300m...")
    base_model = AutoModelForCTC.from_pretrained("facebook/mms-300m")

    print(f"Loading LoRA adapters from {checkpoint_path}...")
    model = PeftModel.from_pretrained(base_model, checkpoint_path)

    print("Merging LoRA weights into base model...")
    model = model.merge_and_unload()
    model.eval()
    return model


def export_to_onnx(model, output_path="mms_kikuyu.onnx"):
    dummy_input = torch.randn(1, 16000)
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["input_values"],
        output_names=["logits"],
        dynamic_axes={
            "input_values": {0: "batch", 1: "sequence"},
            "logits": {0: "batch", 1: "sequence"},
        },
        opset_version=17,
    )
    print(f"Exported to {output_path}")


def quantize(input_path, output_path="mms_kikuyu_int8.onnx"):
    quantize_dynamic(input_path, output_path, weight_type=QuantType.QUInt8)
    size_fp32 = os.path.getsize(input_path) / 1e6
    size_int8 = os.path.getsize(output_path) / 1e6
    print(f"Quantized: {size_fp32:.0f} MB -> {size_int8:.0f} MB ({size_int8/size_fp32*100:.0f}%)")


def benchmark(model_path, num_iterations=100):
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_data = np.random.randn(1, 16000).astype(np.float32)

    for _ in range(10):
        sess.run(None, {"input_values": input_data})

    latencies = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        sess.run(None, {"input_values": input_data})
        latencies.append((time.perf_counter() - start) * 1000)

    avg_ms = np.mean(latencies)
    p95_ms = np.percentile(latencies, 95)
    print(f"Latency: avg {avg_ms:.1f}ms | p95 {p95_ms:.1f}ms")
    return avg_ms


def verify_onnx(onnx_path, processor):
    import onnx
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    print("ONNX model validation passed")

    # Compare ONNX output against PyTorch reference
    base = AutoModelForCTC.from_pretrained("facebook/mms-300m")
    base.eval()
    dummy = torch.randn(1, 16000)
    with torch.no_grad():
        ref = base(dummy).logits.numpy()

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input_values": dummy.numpy()})[0]

    print(f"Shape match: {ref.shape == ort_out.shape} (ref={ref.shape}, onnx={ort_out.shape})")
    print(f"Max diff: {np.abs(ref - ort_out).max():.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="./mms-kikuyu",
                        help="Path to checkpoint directory or final saved model")
    parser.add_argument("--skip-verify", action="store_true",
                        help="Skip ONNX verification step")
    args = parser.parse_args()

    model = load_merged_model(args.checkpoint)
    export_to_onnx(model)
    quantize("mms_kikuyu.onnx")
    benchmark("mms_kikuyu_int8.onnx")
    if not args.skip_verify:
        processor = build_processor("facebook/mms-300m")
        verify_onnx("mms_kikuyu_int8.onnx", processor)
