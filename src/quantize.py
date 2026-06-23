"""
Export fine-tuned MMS model to ONNX and apply INT8 dynamic quantization.
"""

import torch
import onnxruntime as ort
import numpy as np
import time
from transformers import AutoModelForCTC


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
    )
    print(f"Exported ONNX model to {output_path}")


def quantize_onnx(input_path, output_path="mms_kikuyu_int8.onnx"):
    from onnxruntime.quantization import quantize_dynamic, QuantType

    quantize_dynamic(
        input_path,
        output_path,
        weight_type=QuantType.QUInt8,
    )
    print(f"Quantized model saved to {output_path}")


def benchmark(model_path, num_iterations=100):
    sess = ort.InferenceSession(
        model_path, providers=["CPUExecutionProvider"]
    )
    input_data = np.random.randn(1, 16000).astype(np.float32)

    latencies = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        sess.run(None, {"input_values": input_data})
        latencies.append((time.perf_counter() - start) * 1000)

    avg_ms = np.mean(latencies)
    print(f"Average inference time per 1-second audio: {avg_ms:.2f} ms")
    return avg_ms


if __name__ == "__main__":
    model = AutoModelForCTC.from_pretrained("./mms-kikuyu")

    export_to_onnx(model, "mms_kikuyu.onnx")
    quantize_onnx("mms_kikuyu.onnx", "mms_kikuyu_int8.onnx")
    benchmark("mms_kikuyu_int8.onnx")
