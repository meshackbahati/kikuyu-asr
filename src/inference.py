"""Inference for Kikuyu CTC speech recognition.

Single utterance:
    python src/inference.py --model-dir ./mms-kikuyu/final_merged --audio file.wav

Batch with corpus scoring is in ``src/evaluate.py``. KenLM rescoring is
optional: pass ``--kenlm-path`` to a KenLM ``.arpa`` or ``.bin`` model built by
``lm/build_lm.sh``. ONNX is optional: pass ``--onnx-path`` to a model exported
by ``src/quantize.py``; audio still goes through the same processor.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from modeling import load_for_inference
from text import normalize_text
from vocab import SAMPLING_RATE

try:
    import soundfile as sf
except ImportError:  # pragma: no cover - soundfile is a declared dependency
    sf = None


def load_audio_file(path, target_sr=SAMPLING_RATE):
    """Read an audio file as mono float32 at ``target_sr``."""
    if sf is None:
        raise RuntimeError("soundfile is required to read audio files: pip install soundfile")
    array, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if array.ndim == 2:
        array = array.mean(axis=1)
    if sr != target_sr:
        array = resample(array, sr, target_sr)
    return array, target_sr


def resample(array, source_sr, target_sr):
    """High-quality resampling via soxr when available, otherwise linear."""
    try:
        import soxr

        return soxr.resample(array, source_sr, target_sr)
    except ImportError:
        import torch.nn.functional as F

        tensor = torch.from_numpy(np.asarray(array, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
        ratio = target_sr / source_sr
        out = F.interpolate(tensor, size=max(1, int(round(len(array) * ratio))), mode="linear", align_corners=False)
        return out.squeeze().numpy()


def build_lm_decoder(processor, kenlm_path, alpha=0.6, beta=1.0):
    """Return a pyctcdecode beam-search decoder backed by KenLM."""
    from pyctcdecode import build_ctcdecoder

    vocab = sorted(processor.tokenizer.get_vocab(), key=processor.tokenizer.get_vocab().get)
    return build_ctcdecoder(vocab, kenlm_model_path=kenlm_path, alpha=alpha, beta=beta)


def transcribe(model, processor, array, sampling_rate=SAMPLING_RATE, device=None, lm_decoder=None, session=None, dtype=None):
    """Return normalized Kikuyu text for one mono 16 kHz utterance."""
    array = np.asarray(array, dtype=np.float32)
    if array.ndim > 1:
        array = array.mean(axis=1)
    if sampling_rate != SAMPLING_RATE:
        array = resample(array, sampling_rate, SAMPLING_RATE)

    features = processor.feature_extractor(array, sampling_rate=SAMPLING_RATE, return_tensors="pt")

    if session is not None:
        logits = session.run(None, {"input_values": features.input_values.numpy().astype(np.float32)})[0]
        logits = torch.from_numpy(logits)
    else:
        device = device or model.device
        autocast = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype or torch.float32, enabled=autocast):
            outputs = model(input_values=features.input_values.to(device))
        logits = outputs.logits

    if lm_decoder is not None:
        text = lm_decoder.decode(logits.squeeze(0).float().cpu().numpy())
    else:
        text = processor.tokenizer.batch_decode(logits.argmax(dim=-1).cpu())[0]

    return normalize_text(text)


def main():
    parser = argparse.ArgumentParser(description="Kikuyu ASR inference")
    parser.add_argument("--model-dir", default="./mms-kikuyu/final_merged")
    parser.add_argument("--audio", required=True, help="path to a 16 kHz mono-compatible audio file")
    parser.add_argument("--kenlm-path", default=None)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--onnx-path", default=None, help="exported INT8 ONNX model")
    parser.add_argument("--base-model", default=None)
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import login

        login(token=token)

    session = None
    model = None
    dtype = None

    if args.onnx_path:
        import onnxruntime as ort

        session = ort.InferenceSession(args.onnx_path, providers=["CPUExecutionProvider"])
        from transformers import Wav2Vec2Processor

        processor = Wav2Vec2Processor.from_pretrained(args.model_dir)
    else:
        kwargs = {} if args.base_model is None else {"base_model": args.base_model}
        model, processor = load_for_inference(args.model_dir, **kwargs)
        dtype = next(model.parameters()).dtype

    lm_decoder = None
    if args.kenlm_path:
        lm_decoder = build_lm_decoder(processor, args.kenlm_path, alpha=args.alpha, beta=args.beta)

    array, sr = load_audio_file(args.audio)
    text = transcribe(model, processor, array, sr, device=None, lm_decoder=lm_decoder, session=session, dtype=dtype)
    print(text)


if __name__ == "__main__":
    main()
