"""Evaluate a Phi-4-multimodal Kikuyu adapter: WER, CER, inverse real time factor.

No local WAV is required. Audio is streamed from the gated `Anv-ke/kikuyu`
dataset via `src/kikuyu_corpus.py`. Pass `--model-dir` as a local adapter
directory or a Hugging Face repo id. 

`src/evaluate.py` belongs to the earlier wav2vec2 CTC baseline and does NOT
evaluate this adapter; this is the Phi-4-mm evaluator.
"""

import argparse
import json
import time

import torch

from kikuyu_corpus import SAMPLING_RATE, anv_examples, subsets_for
from metrics import character_error_rate, inverse_real_time_factor, word_error_rate
from text import normalize_text


def evaluate_phi4(model_dir, split="dev", config="scripted", max_samples=50,
                  max_new_tokens=256, token=None, device=None, output_json=None,
                  output_csv=None, base_model=None):
    from phi4_asr import build_processor, transcribe
    from transformers import AutoConfig, AutoModelForCausalLM
    from peft import PeftModel

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    kwargs = {} if base_model is None else {"base_model": base_model}
    from phi4_asr import BASE_MODEL, _flash_compat, _patch_phi4mm_peft

    _flash_compat()
    _patch_phi4mm_peft(base_name, token=token)
    base_name = base_model or BASE_MODEL
    config_obj = AutoConfig.from_pretrained(base_name, trust_remote_code=True, token=token)
    config_obj._attn_implementation = "eager"
    base = AutoModelForCausalLM.from_pretrained(base_name, config=config_obj, torch_dtype=dtype, token=token, trust_remote_code=True)
    model = PeftModel.from_pretrained(base, str(model_dir), adapter_name="kikuyu").to(device).eval()
    processor = build_processor(base_name, token=token)

    references, hypotheses, audio_seconds_total, inference_seconds_total = [], [], 0.0, 0.0
    rows = []

    stream = anv_examples(split=split, subsets=subsets_for(config), token=token)
    for i, example in enumerate(stream):
        if max_samples is not None and i >= max_samples:
            break
        array = example["audio"]["array"]
        reference = normalize_text(example["text"])
        duration = len(array) / SAMPLING_RATE

        start = time.perf_counter()
        hypothesis = transcribe(model, processor, array, sampling_rate=SAMPLING_RATE,
                                device=device, max_new_tokens=max_new_tokens)
        elapsed = time.perf_counter() - start

        references.append(reference)
        hypotheses.append(hypothesis)
        audio_seconds_total += duration
        inference_seconds_total += elapsed
        rows.append({"id": example.get("id"), "reference": reference, "hypothesis": hypothesis,
                     "audio_seconds": round(duration, 3), "inference_seconds": round(elapsed, 3),
                     "irtf": round(inverse_real_time_factor(duration, max(elapsed, 1e-9)), 3)})

    wer = word_error_rate(references, hypotheses)
    cer = character_error_rate(references, hypotheses)
    irtf = inverse_real_time_factor(audio_seconds_total, max(inference_seconds_total, 1e-9))

    result = {
        "model_dir": str(model_dir),
        "base_model": base_name,
        "dataset": "Anv-ke/kikuyu",
        "split": split,
        "config": config,
        "n": len(references),
        "wer": wer,
        "cer": cer,
        "inverse_real_time_factor": irtf,
        "audio_seconds_total": round(audio_seconds_total, 3),
        "inference_seconds_total": round(inference_seconds_total, 3),
        "note": "No local WAV required; audio streamed from Anv-ke/kikuyu. Greedy generation.",
    }

    if output_json:
        with open(output_json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1, ensure_ascii=False)
    if output_csv:
        import csv

        with open(output_csv, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "reference", "hypothesis", "audio_seconds", "inference_seconds", "irtf"])
            writer.writeheader()
            writer.writerows(rows)

    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate Phi-4-mm Kikuyu adapter: WER/CER/IRTF")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--config", default="scripted", help="all|scripted|unscripted")
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-csv", default=None)
    args = parser.parse_args()

    import os

    token = os.environ.get("HF_TOKEN")
    result = evaluate_phi4(args.model_dir, split=args.split, config=args.config,
                           max_samples=args.max_samples, max_new_tokens=args.max_new_tokens,
                           token=token, base_model=args.base_model,
                           output_json=args.output_json, output_csv=args.output_csv)
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
