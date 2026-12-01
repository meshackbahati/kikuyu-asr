"""Export a fine-tuned Kikuyu CTC checkpoint to ONNX and INT8 quantize it.

    python src/quantize.py --checkpoint ./mms-kikuyu/final_merged

The verification step compares ONNX output against the *fine-tuned* PyTorch
model on deterministic input; an earlier version compared against the base
``facebook/mms-300m`` checkpoint with its random CTC head, which validates the
exporter rather than the trained model. The exported graph takes ``input_values``
of shape ``(batch, samples)`` at 16 kHz and returns ``logits`` of shape
``(batch, frames, vocab)``.
"""

import argparse
import os
import time

import numpy as np
import torch
from torch import nn

from modeling import load_for_inference
from vocab import BASE_MODEL, SAMPLING_RATE


class LogitsOnly(nn.Module):
    """Wrap a model so ONNX export exposes only ``logits``."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_values):
        return self.model(input_values=input_values).logits


def find_checkpoint(checkpoint_dir="./mms-kikuyu"):
    """Return the best available model directory for ONNX export."""
    candidates = [
        checkpoint_dir,
        os.path.join(checkpoint_dir, "final_merged"),
        os.path.join(checkpoint_dir, "final"),
    ]
    checkpoint_dir = os.path.abspath(checkpoint_dir)
    checkpoints = sorted(
        (p for p in _glob(os.path.join(checkpoint_dir, "checkpoint-*"))),
        key=lambda p: int(os.path.basename(p).split("-")[-1]) if os.path.basename(p).split("-")[-1].isdigit() else 0,
    )
    if checkpoints:
        candidates.insert(0, checkpoints[-1])

    for candidate in candidates:
        if os.path.exists(os.path.join(candidate, "adapter_config.json")) or \
           os.path.exists(os.path.join(candidate, "model.safetensors")) or \
           os.path.exists(os.path.join(candidate, "pytorch_model.bin")):
            return candidate

    raise FileNotFoundError(
        "no saved checkpoint found in %s; expected adapter_config.json or model.safetensors" % checkpoint_dir
    )


def _glob(pattern):
    import glob

    return glob.glob(pattern)


def export_to_onnx(model, output_path="mms_kikuyu.onnx", sampling_rate=SAMPLING_RATE):
    """Export a Wav2Vec2 CTC model with dynamic batch and sequence axes."""
    model = model.eval().to("cpu", dtype=torch.float32)
    wrapper = LogitsOnly(model)
    dummy = torch.zeros(1, sampling_rate, dtype=torch.float32)  # one second of silence

    torch.onnx.export(
        wrapper,
        (dummy,),
        output_path,
        input_names=["input_values"],
        output_names=["logits"],
        dynamic_axes={
            "input_values": {0: "batch", 1: "sequence"},
            "logits": {0: "batch", 1: "sequence"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    print("exported %s" % output_path)
    return output_path


def quantize(input_path, output_path="mms_kikuyu_int8.onnx"):
    """Apply dynamic INT8 quantization to an ONNX model."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(input_path, output_path, weight_type=QuantType.QUInt8)
    size_fp32 = os.path.getsize(input_path) / 1e6
    size_int8 = os.path.getsize(output_path) / 1e6
    print("quantized: %.0f MB -> %.0f MB (%.0f%%)" % (size_fp32, size_int8, size_int8 / size_fp32 * 100))
    return output_path


def benchmark(model_path, num_iterations=50, sampling_rate=SAMPLING_RATE):
    """Report mean and p95 latency for one second of silence."""
    import onnxruntime as ort

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_data = np.random.randn(1, sampling_rate).astype(np.float32)

    for _ in range(10):
        session.run(None, {"input_values": input_data})

    latencies = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        session.run(None, {"input_values": input_data})
        latencies.append((time.perf_counter() - start) * 1000)

    avg = float(np.mean(latencies))
    p95 = float(np.percentile(latencies, 95))
    print("latency: avg %.1f ms | p95 %.1f ms" % (avg, p95))
    return avg, p95


def verify_onnx(onnx_path, torch_model, processor, sampling_rate=SAMPLING_RATE):
    """Check the ONNX graph and compare it against the PyTorch reference."""
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(onnx.load(onnx_path))

    rng = np.random.default_rng(0)
    dummy = torch.from_numpy(rng.standard_normal(sampling_rate).astype(np.float32)).unsqueeze(0)

    torch_model = torch_model.eval().to("cpu", dtype=torch.float32)
    with torch.no_grad():
        reference = torch_model(input_values=dummy).logits.numpy()

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"input_values": dummy.numpy()})[0]

    print("onnx model validation passed")
    print("shape match: %s (torch=%s, onnx=%s)" % (reference.shape == ort_out.shape, reference.shape, ort_out.shape))
    print("max diff: %.6f" % float(np.abs(reference - ort_out).max()))
    return reference.shape == ort_out.shape


def main():
    parser = argparse.ArgumentParser(description="ONNX export + INT8 quantization")
    parser.add_argument("--checkpoint", default="./mms-kikuyu",
                        help="saved adapter or merged model directory")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--output", default="mms_kikuyu.onnx")
    parser.add_argument("--quantized-output", default="mms_kikuyu_int8.onnx")
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import login

        login(token=token)

    checkpoint = find_checkpoint(args.checkpoint)
    print("using checkpoint %s" % checkpoint)

    model, processor = load_for_inference(checkpoint, base_model=args.base_model, device="cpu")
    export_to_onnx(model, args.output)
    quantize(args.output, args.quantized_output)
    benchmark(args.quantized_output)
    if not args.skip_verify:
        verify_onnx(args.output, model, processor)

    print("wrote %s" % args.quantized_output)


if __name__ == "__main__":
    main()
