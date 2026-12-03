"""Streaming loader for the original gated ``Anv-ke/kikuyu`` dataset.

``Anv-ke/kikuyu`` is NOT a ``datasets`` parquet dataset, so
``datasets.load_dataset("Anv-ke/kikuyu", ..., streaming=True)`` cannot work.
It is a 215 GB Hugging Face repository of sharded audio parquet files with
transcripts in separate CSV files:

    Anv-ke/kikuyu/
      train/{scripted,unscripted}/audios/*.parquet
      train/{scripted,unscripted}/files/{meta.csv,transcripts.csv}
      dev/{scripted,unscripted}/audios/*.parquet
      dev/{scripted,unscripted}/files/{meta.csv,transcripts.csv}
      dev_test/... ; test (held out)

Splits are ``train``, ``dev``, ``dev_test``, and a held-out ``test``. NOT
``validation``. Both scripted (read) and unscripted (spontaneous) subsets are
included; ``subsets`` selects which. The dataset is gated; a valid ``HF_TOKEN``
for an approved account is required. 

Transcripts. ``transcripts.csv`` is read and joined by normalized
``mediaPathId`` / filename. Column names are discovered (``mediaPathId``,
``actualSentence`` for scripted, ``transcript`` for unscripted, ``text`` ...).
If the audio parquet already carries a text column it is preferred. 

Audio. Audio parquet fields are discovered (``audio`` struct with ``bytes``,
``array``, ``path``, or raw binary). ``soundfile`` decodes; stereo is mixed to
mono; ``soxr`` resamples to 16 kHz. Output examples match what
``src/phi4_asr.py`` expects: ``{"audio": {"array", "sampling_rate", "path"},
"text", ...}``. 

STATUS. Written against the repository layout and dataset card; not executed
here (gated, no token, no offline shard). Verify column names on first run; a
clear error lists observed columns.
"""

import csv
import io
from pathlib import Path

import numpy as np

SAMPLING_RATE = 16000
DATASET = "Anv-ke/kikuyu"

ID_COLUMNS = ["mediapathid", "media_path_id", "id", "filename", "file", "audio_id", "name", "key"]
TEXT_COLUMNS = ["actualsentence", "actual_sentence", "transcript", "transcription", "text", "sentence", "kikuyu", "target", "label"]
AUDIO_COLUMNS = ["audio", "audio_bytes", "bytes", "wav", "audio_data"]

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".parquet")


def _norm_id(value):
    if value is None:
        return ""
    text = str(value).strip().lower().replace("\\", "/").rsplit("/", 1)[-1]
    for ext in AUDIO_EXTENSIONS:
        if text.endswith(ext):
            text = text[: -len(ext)]
    return text


def _pick(fields, candidates):
    lowered = {f.strip().lower(): f for f in fields}
    for cand in candidates:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    return None


def read_transcripts(path, subset=None):
    """Return {normalized_id: text} from a transcripts CSV; discover columns.

    The scripted CSV uses `actualSentence`; the unscripted CSV uses
    `transcript` with a tab delimiter, and its `actualSentence` field is
    mojibake. Unscripted rows whose `transcript` contains `?` in place of
    diacritics are dropped rather than trained on corrupted text.
    """
    with open(path, encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(8192)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(handle, dialect=dialect)
        fields = [h.strip() for h in (reader.fieldnames or []) if h]
        id_col = _pick(fields, ID_COLUMNS)
        if subset == "unscripted":
            text_col = _pick(fields, ["transcript", "audio_transcript", "actualSentence"])
        else:
            text_col = _pick(fields, ["actualSentence", "actual_sentence", "transcript", "text"])
        if id_col is None or text_col is None:
            raise ValueError(
                "could not find id/text columns in %s; observed columns: %s" % (path, fields)
            )
        out = {}
        for row in reader:
            key = _norm_id(row.get(id_col))
            text = (row.get(text_col) or "").strip()
            if not key or not text:
                continue
            if text.count("?") > 1:
                # Encoding loss has replaced diacritics with `?`; do not train
                # on a transcript whose orthography cannot be recovered.
                continue
            out[key] = text
        return out


def _resample(array, sr, target=SAMPLING_RATE):
    if sr == target:
        return array
    try:
        import soxr

        return soxr.resample(array, sr, target).astype(np.float32)
    except ImportError:
        import torch.nn.functional as F
        import torch

        t = torch.from_numpy(np.asarray(array, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
        n = max(1, int(round(len(array) * target / sr)))
        return F.interpolate(t, size=n, mode="linear", align_corners=False).squeeze().numpy().astype(np.float32)


def _decode_audio(field):
    """Return (mono float32 array at 16 kHz, original_sr, raw_path)."""
    import soundfile as sf

    array = None
    sr = SAMPLING_RATE
    raw_path = None

    if isinstance(field, dict):
        raw_path = field.get("path")
        if field.get("bytes") is not None:
            array, sr = sf.read(io.BytesIO(field["bytes"]), dtype="float32", always_2d=False)
        elif field.get("array") is not None:
            array = np.asarray(field["array"], dtype=np.float32)
            sr = field.get("sampling_rate", SAMPLING_RATE) or SAMPLING_RATE
        elif raw_path and Path(raw_path).exists():
            array, sr = sf.read(raw_path, dtype="float32", always_2d=False)
    elif isinstance(field, (bytes, bytearray)):
        array, sr = sf.read(io.BytesIO(bytes(field)), dtype="float32", always_2d=False)
    elif isinstance(field, (list, tuple, np.ndarray)):
        array = np.asarray(field, dtype=np.float32)
    else:
        raise ValueError("unsupported audio field type %r" % type(field))

    if array is None:
        raise ValueError("could not decode audio")

    if array.ndim == 2:
        array = array.mean(axis=1)
    array = np.asarray(array, dtype=np.float32)
    array = _resample(array, int(sr), SAMPLING_RATE)
    return array, int(sr), raw_path


def anv_stream(split="train", subsets=("scripted", "unscripted"), token=None, shuffle=False, seed=42):
    """Return a ``datasets.IterableDataset`` of Kikuyu examples at 16 kHz."""
    import pyarrow.parquet as pq
    from datasets import IterableDataset
    from huggingface_hub import HfFileSystem, hf_hub_download

    token = token
    fs = HfFileSystem(token=token)

    def generate():
        bad_audio = 0

        for subset in subsets:
            transcripts = {}
            try:
                csv_local = hf_hub_download(
                    DATASET, "%s/%s/files/transcripts.csv" % (split, subset),
                    repo_type="dataset", token=token,
                )
                transcripts = read_transcripts(csv_local, subset=subset)
            except Exception as exc:
                print("no transcripts.csv for %s/%s: %s" % (split, subset, exc))

            root = "datasets/%s/%s/%s/audios" % (DATASET, split, subset)
            shards = sorted(fs.glob(root + "/*.parquet"))
            if not shards:
                print("no audio shards at %s" % root)

            for shard in shards:
                with fs.open(shard, "rb") as handle:
                    pf = pq.ParquetFile(handle)
                    schema_names = list(pf.schema_arrow.names)
                    audio_col = _pick(schema_names, AUDIO_COLUMNS)
                    id_col = _pick(schema_names, ID_COLUMNS)
                    text_col = _pick(schema_names, TEXT_COLUMNS)

                    for batch in pf.iter_batches(batch_size=32):
                        for row in batch.to_pylist():
                            if audio_col is None:
                                raise ValueError(
                                    "no audio column in shard %s; observed: %s" % (shard, schema_names)
                                )
                            try:
                                array, orig_sr, raw_path = _decode_audio(row[audio_col])
                            except Exception as exc:
                                # Some shards contain audio encoded in a codec
                                # libsndfile cannot open. Skip them rather than
                                # aborting a multi-hour training run.
                                bad_audio += 1
                                if bad_audio <= 10 or bad_audio % 100 == 0:
                                    print("skipping undecodable audio (%d): %s" % (bad_audio, exc), flush=True)
                                continue

                            ident = _norm_id(row.get(id_col)) if id_col else ""
                            if not ident and raw_path:
                                ident = _norm_id(raw_path)

                            text = None
                            if text_col and row.get(text_col):
                                text = str(row[text_col]).strip()
                            if not text:
                                text = transcripts.get(ident) or transcripts.get(_norm_id(ident))
                            if not text:
                                continue

                            yield {
                                "id": ident or None,
                                "audio": {"array": array, "sampling_rate": SAMPLING_RATE, "path": raw_path},
                                "text": text,
                                "type": subset,
                                "duration": float(len(array)) / SAMPLING_RATE,
                                "source": shard,
                            }

    dataset = IterableDataset.from_generator(generate)
    if shuffle:
        dataset = dataset.shuffle(buffer_size=2000, seed=seed)
    return dataset


def subsets_for(config):
    """Map a --config value to Anv-ke subsets."""
    c = (config or "all").lower()
    if c in ("all", "", None):
        return ("scripted", "unscripted")
    if c in ("scripted", "unscripted"):
        return (c,)
    if c in ("new_duration_30s",):  # tolerate evie-8 style config on Anv-ke
        return ("scripted", "unscripted")
    return tuple(p.strip() for p in c.split(",") if p.strip())

# ---------------------------------------------------------------------------
# Corpus audit: count raw transcripts, usable transcripts, emitted examples
# ---------------------------------------------------------------------------

def _read_raw_csv(path, subset):
    """Return (fields, rows) without any filtering."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(8192)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(handle, dialect=dialect)
        fields = [h.strip() for h in (reader.fieldnames or []) if h]
        rows = list(reader)
    return fields, rows


def audit_transcripts(split="train", subsets=("scripted", "unscripted"), token=None):
    """Count raw and usable transcript rows without downloading audio."""
    from huggingface_hub import hf_hub_download

    report = {"split": split, "subsets": {}, "totals": {}}
    totals = {"raw_rows": 0, "kept": 0, "dropped_empty": 0, "dropped_question_mark": 0, "unique_ids": set()}

    for subset in subsets:
        try:
            csv_local = hf_hub_download(
                DATASET, "%s/%s/files/transcripts.csv" % (split, subset),
                repo_type="dataset", token=token,
            )
        except Exception as exc:
            report["subsets"][subset] = {"error": str(exc)}
            continue

        fields, rows = _read_raw_csv(csv_local, subset)
        id_col = _pick(fields, ID_COLUMNS)
        if subset == "unscripted":
            text_col = _pick(fields, ["transcript", "audio_transcript", "actualSentence"])
        else:
            text_col = _pick(fields, ["actualSentence", "actual_sentence", "transcript", "text"])

        sub = {"raw_rows": len(rows), "kept": 0, "dropped_empty": 0,
               "dropped_question_mark": 0, "unique_ids": set(),
               "id_column": id_col, "text_column": text_col}

        for row in rows:
            key = _norm_id(row.get(id_col)) if id_col else ""
            text = (row.get(text_col) or "").strip() if text_col else ""
            if key:
                sub["unique_ids"].add(key)
            if not text:
                sub["dropped_empty"] += 1
                continue
            if text.count("?") > 1:
                sub["dropped_question_mark"] += 1
                continue
            sub["kept"] += 1

        for k in ("raw_rows", "kept", "dropped_empty", "dropped_question_mark"):
            totals[k] += sub[k]
        totals["unique_ids"] |= sub["unique_ids"]
        sub["unique_ids"] = len(sub["unique_ids"])
        report["subsets"][subset] = sub

    totals["unique_ids"] = len(totals["unique_ids"])
    totals["kept_minus_unique_ids"] = totals["kept"] - totals["unique_ids"]
    report["totals"] = totals
    return report


def count_emitted(split="train", subsets=("scripted", "unscripted"), token=None):
    """Stream `anv_stream` and count examples actually emitted."""
    emitted = 0
    for _ in anv_stream(split=split, subsets=subsets, token=token):
        emitted += 1
    return emitted


def audit_corpus(split="train", subsets=("scripted", "unscripted"), token=None,
                 scan_audio=False, micro_steps=None, batch_size=None, output_path=None):
    """Return a corpus audit and optionally write JSON."""
    import json

    report = audit_transcripts(split=split, subsets=subsets, token=token)
    report["scan_audio"] = scan_audio
    report["emitted_examples"] = None
    if scan_audio:
        report["emitted_examples"] = count_emitted(split=split, subsets=subsets, token=token)

    if micro_steps is not None and batch_size is not None:
        report["run"] = {
            "micro_steps": micro_steps,
            "batch_size": batch_size,
            "utterance_slots": micro_steps * batch_size,
            "covers_kept_transcripts": (micro_steps * batch_size) >= report["totals"].get("kept", 0),
            "covers_emitted": (report["emitted_examples"] is not None
                               and (micro_steps * batch_size) >= report["emitted_examples"]),
        }

    if output_path:
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1, ensure_ascii=False, default=str)
    return report


def _audit_cli():
    parser = argparse.ArgumentParser(description="Audit Anv-ke/kikuyu corpus coverage")
    parser.add_argument("--split", default="train")
    parser.add_argument("--config", default="all", help="all|scripted|unscripted")
    parser.add_argument("--scan-audio", action="store_true", help="stream audio parquet and count emitted examples (slow)")
    parser.add_argument("--micro-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--output", default="corpus_audit.json")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    subsets = subsets_for(args.config)
    report = audit_corpus(split=args.split, subsets=subsets, token=token,
                          scan_audio=args.scan_audio, micro_steps=args.micro_steps,
                          batch_size=args.batch_size, output_path=args.output)
    print(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    print("wrote %s" % args.output)


if __name__ == "__main__":
    import argparse
    import json
    import os

    _audit_cli()
