"""QLoRA/LoRA fine-tuning of MMS-300M for Kikuyu ASR.

Correctness notes
-----------------
An earlier version of this script built its tokenizer from the English
vocabulary ``facebook/mms-1b-all/vocabs/eng.txt`` while the base model has a
32-way CTC head, producing target identifiers outside the head. It then
replaced ``model.lm_head`` on the PEFT wrapper, a module that the base model's
forward pass does not read, and called ``model.base_model.model(...)``, so the
new head was never used in the loss and was saved untrained.

This version builds the tokenizer from the Kikuyu vocabulary
(``vocabs/kik.txt``, 35 tokens), replaces ``lm_head`` on the underlying
``Wav2Vec2ForCTC`` *before* attaching PEFT, marks the resized head as
trainable, and calls the underlying network for the forward pass.

Collator corrections: ``attention_mask`` is built from true sample lengths
rather than ``padded != 0``, because audio samples may legitimately be zero;
``input_lengths`` are tracked separately and converted with
``model._get_feat_extract_output_lengths``; ``label_lengths`` count non-``-100``
padding rather than non-zero, because zero is the CTC blank token and a
word-delimiter. The learning-rate schedule is stepped once per optimizer step,
not once per micro-step, and its length is the number of optimizer steps.

Usage
-----
    python src/train.py                                 # full run on molab
    python src/train.py --max-steps 50 --eval-samples 32 # smoke test
    python src/train.py --qlora                         # 4-bit QLoRA
    python src/train.py --dataset all                   # long-form unscripted
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import (
    CONFIGS,
    EVAL_SPLIT,
    TRAIN_SPLIT,
    prepare_example,
    usable_stream,
)
from metrics import character_error_rate, word_error_rate
from modeling import (
    build_model,
    merge_and_save,
    save_checkpoint,
    trainable_parameters,
    unwrap,
)
from text import normalize_text
from vocab import BASE_MODEL, SAMPLING_RATE, build_processor

PAD_LABEL = -100

# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------


def _to_1d(value, dtype):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    return torch.tensor(value, dtype=dtype)


class DataCollatorCTC:
    """Pad audio and labels and derive attention masks from true lengths."""

    def __call__(self, features):
        input_values = [_to_1d(f["input_values"], torch.float32) for f in features]
        labels = [_to_1d(f["labels"], torch.long) for f in features]

        lengths = torch.tensor([v.shape[0] for v in input_values], dtype=torch.long)
        max_audio = int(lengths.max())

        padded_inputs = torch.zeros(len(input_values), max_audio, dtype=torch.float32)
        attention_mask = torch.zeros(len(input_values), max_audio, dtype=torch.long)
        for index, values in enumerate(input_values):
            n = values.shape[0]
            padded_inputs[index, :n] = values
            attention_mask[index, :n] = 1

        max_label = max(l.shape[0] for l in labels) if labels else 1
        padded_labels = torch.full((len(labels), max_label), PAD_LABEL, dtype=torch.long)
        for index, value in enumerate(labels):
            padded_labels[index, : value.shape[0]] = value

        return {
            "input_values": padded_inputs,
            "attention_mask": attention_mask,
            "labels": padded_labels,
            "lengths": lengths,
        }


# ---------------------------------------------------------------------------
# Loss and decoding
# ---------------------------------------------------------------------------


def ctc_step(net, batch, device, dtype=None, autocast=False, scaler=None):
    """Forward pass and CTC loss for one micro-batch; returns loss and logits."""
    input_values = batch["input_values"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    lengths = batch["lengths"].to(device)
    labels = batch["labels"].to(device)

    with torch.autocast(device_type="cuda", dtype=dtype, enabled=autocast and torch.cuda.is_available()):
        outputs = net(input_values=input_values, attention_mask=attention_mask)
        logits = outputs.logits

        # Convolutional subsampling shortens sequences; padded frames are
        # excluded from the CTC objective by input_lengths.
        input_lengths = net._get_feat_extract_output_lengths(lengths)
        input_lengths = input_lengths.clamp(max=logits.shape[1]).clamp(min=1).to(torch.long)

        label_lengths = (labels != PAD_LABEL).sum(dim=1).clamp(min=1)
        clean_labels = labels.masked_fill(labels == PAD_LABEL, 0)

        loss = F.ctc_loss(
            logits.log_softmax(dim=-1).transpose(0, 1).contiguous(),
            clean_labels,
            input_lengths,
            label_lengths,
            blank=0,
            zero_infinity=True,
        )

    return loss, logits


def decode_batch(processor, logits):
    """Greedy CTC decoding; returns normalized text for each example."""
    predicted_ids = logits.argmax(dim=-1).cpu()
    raw = processor.tokenizer.batch_decode(predicted_ids)
    return [normalize_text(t) for t in raw]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_evaluation(net, processor, examples, device, batch_size=8, dtype=None):
    """Return corpus WER and CER over ``examples`` with greedy decoding."""
    was_training = net.training
    net.eval()

    collator = DataCollatorCTC()
    references, hypotheses = [], []

    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        batch = collator(chunk)
        input_values = batch["input_values"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        with torch.autocast(device_type="cuda", dtype=dtype or torch.float32,
                            enabled=torch.cuda.is_available() and dtype is not None):
            outputs = net(input_values=input_values, attention_mask=attention_mask)
        hypotheses.extend(decode_batch(processor, outputs.logits))
        references.extend(normalize_text(e["text"]) for e in chunk)

    if was_training:
        net.train()

    return {
        "wer": word_error_rate(references, hypotheses),
        "cer": character_error_rate(references, hypotheses),
        "n": len(examples),
    }


def build_eval_set(config, processor, vocab, token, max_duration, max_samples, device):
    """Materialize a fixed evaluation set once, so every eval sees the same rows."""
    stream = usable_stream(
        config=config,
        split=EVAL_SPLIT,
        token=token,
        vocab=vocab,
        max_duration=max_duration,
        shuffle=False,
    )
    stream = stream.map(lambda example: prepare_example(example, processor))
    examples = list(stream.take(max_samples)) if max_samples else list(stream)
    return examples


# ---------------------------------------------------------------------------
# Hub persistence
# ---------------------------------------------------------------------------


def push_to_hub(path, repo_id, token, message):
    """Upload a directory to a private Hub model repository; never fatal."""
    if not repo_id:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(path),
            repo_id=repo_id,
            repo_type="model",
            commit_message=message,
        )
        print("uploaded %s -> %s" % (path, repo_id))
    except Exception as exc:
        print("hub upload failed (%s); local checkpoint kept at %s" % (exc, path))


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="LoRA fine-tuning of MMS-300M for Kikuyu ASR")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--dataset", default=CONFIGS[0], choices=list(CONFIGS),
                        help="evie-8/kikuyu-data configuration")
    parser.add_argument("--split", default=TRAIN_SPLIT)
    parser.add_argument("--eval-split", default=EVAL_SPLIT)
    parser.add_argument("--max-duration", type=float, default=None,
                        help="drop utterances longer than this many seconds")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="cap the number of training examples (smoke tests)")
    parser.add_argument("--max-steps", type=int, default=2000,
                        help="number of micro-steps (batches), not optimizer steps")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--qlora", action="store_true", help="4-bit NF4 QLoRA")
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--output-dir", default="./mms-kikuyu")
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hub-repo", default=None, help="private Hub repo for checkpoint uploads")
    return parser.parse_args(argv)


def dtype_for(args):
    if args.precision == "bf16":
        return torch.bfloat16
    if args.precision == "fp16":
        return torch.float16
    return torch.float32


def train(argv=None):
    args = parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    torch.manual_seed(args.seed)

    token = os.environ.get("HF_TOKEN")
    if token:
        try:
            from huggingface_hub import login

            login(token=token)
        except Exception:
            print("HF login failed; continuing unauthenticated")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype_for(args)
    autocast = device.type == "cuda" and args.precision in ("bf16", "fp16")

    if args.precision == "fp16" and not autocast:
        raise SystemExit("fp16 requires a CUDA device; use --precision bf16 or fp32")

    # ---------------------------------------------------------------- model
    processor, vocab = build_processor(model_id=args.base_model)
    n_vocab = len(processor.tokenizer)
    print("processor built: vocab_size=%d, sampling_rate=%d" % (n_vocab, SAMPLING_RATE))

    model = build_model(
        n_vocab,
        base_model=args.base_model,
        qlora=args.qlora,
        dtype=dtype,
    )
    net = unwrap(model)
    trainable = trainable_parameters(model)
    print("trainable parameters: %d (head trainable: %s)"
          % (sum(p.numel() for p in trainable), net.lm_head.weight.requires_grad))

    # ---------------------------------------------------------------- data
    stream = usable_stream(
        config=args.dataset,
        split=args.split,
        token=token,
        vocab=vocab,
        max_duration=args.max_duration,
        shuffle=True,
        seed=args.seed,
    )
    if args.max_samples is not None:
        stream = stream.take(args.max_samples)

    stream = stream.map(lambda example: prepare_example(example, processor))

    collator = DataCollatorCTC()
    dataloader = DataLoader(
        stream,
        batch_size=args.batch_size,
        collate_fn=collator,
        num_workers=args.num_workers,
    )

    eval_examples = build_eval_set(
        config=args.dataset,
        processor=processor,
        vocab=vocab,
        token=token,
        max_duration=args.max_duration,
        max_samples=args.eval_samples,
        device=device,
    )
    print("evaluation set: %d examples" % len(eval_examples))

    # ------------------------------------------------------------ optimizer
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))

    grad_accum = max(1, args.grad_accum)
    micro_steps = max(1, args.max_steps)
    optimizer_steps = max(1, micro_steps // grad_accum)

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=optimizer_steps,
        pct_start=args.warmup_ratio,
        anneal_strategy="cos",
        div_factor=10.0,
        final_div_factor=100.0,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=args.precision == "fp16" and device.type == "cuda")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    global_step = 0
    opt_step = 0
    started = time.time()

    print(
        "starting training: %d micro-steps, %d optimizer steps, batch_size=%d, grad_accum=%d, lr=%.2e, precision=%s, device=%s"
        % (micro_steps, optimizer_steps, args.batch_size, grad_accum, args.lr, args.precision, device)
    )

    while global_step < micro_steps and opt_step < optimizer_steps:
        for batch in dataloader:
            if global_step >= micro_steps or opt_step >= optimizer_steps:
                break

            loss, _ = ctc_step(net, batch, device, dtype=dtype, autocast=autocast)
            scaled_loss = loss / grad_accum

            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            global_step += 1

            is_boundary = (global_step % grad_accum == 0) or (global_step >= micro_steps)

            if is_boundary:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                opt_step += 1

            if global_step % args.log_every == 0 or global_step == micro_steps:
                elapsed = max(time.time() - started, 1e-6)
                lr_now = scheduler.get_last_lr()[0] if opt_step else args.lr
                print(
                    "step %d/%d (opt %d) | loss %.4f | lr %.2e | %.1f samples/s"
                    % (
                        global_step,
                        micro_steps,
                        opt_step,
                        loss.item(),
                        lr_now,
                        global_step * args.batch_size / elapsed,
                    ),
                    flush=True,
                )

            if args.eval_every and opt_step and global_step % args.eval_every == 0 and is_boundary:
                metrics = run_evaluation(net, processor, eval_examples, device, dtype=dtype if autocast else None)
                print(
                    "eval at step %d | WER %.4f | CER %.4f (n=%d)"
                    % (global_step, metrics["wer"], metrics["cer"], metrics["n"]),
                    flush=True,
                )
                model.train()

            if args.save_every and global_step % args.save_every == 0 and is_boundary:
                path = save_checkpoint(
                    model, processor, output_dir / ("checkpoint-%d" % global_step),
                    step=global_step, base_model=args.base_model,
                )
                print("saved checkpoint %s" % path, flush=True)
                push_to_hub(path, args.hub_repo, token, "checkpoint %d" % global_step)

    # -------------------------------------------------------------- finish
    final_adapter = save_checkpoint(model, processor, output_dir / "final", step=global_step, base_model=args.base_model)
    merged_dir = merge_and_save(model, processor, output_dir / "final_merged", base_model=args.base_model)
    print("saved adapter %s" % final_adapter)
    print("saved merged model %s" % merged_dir)

    push_to_hub(final_adapter, args.hub_repo, token, "final adapter")

    metrics = run_evaluation(net, processor, eval_examples, device, dtype=dtype if autocast else None)
    print("final eval | WER %.4f | CER %.4f (n=%d)" % (metrics["wer"], metrics["cer"], metrics["n"]))

    summary = {
        "global_step": global_step,
        "optimizer_steps": opt_step,
        "final_wer": metrics["wer"],
        "final_cer": metrics["cer"],
        "eval_samples": metrics["n"],
        "args": vars(args),
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print("training complete in %.1f minutes" % ((time.time() - started) / 60.0))
    return summary


if __name__ == "__main__":
    train()
