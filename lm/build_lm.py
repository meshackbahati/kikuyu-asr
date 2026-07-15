#!/usr/bin/env python3
"""
build_lm.py — Extract transcriptions from the dataset for KenLM training.

Reads the 'transcription' column directly from parquet files on Hugging Face.
No WAV audio is downloaded. Output is one normalized transcript per line.

Usage:
    python lm/build_lm.py                          # writes all_kikuyu_transcripts.txt
    python lm/build_lm.py --max 50000              # limit to 50k texts
    python lm/build_lm.py --output my_corpus.txt   # custom output path
"""

import argparse
import os
import re
from huggingface_hub import login, HfFileSystem
from pyarrow.parquet import ParquetFile


def normalize(text: str) -> str:
    return re.sub(r"[.,?!;:\"(){}[\]]", "", text.lower()).strip()


def main():
    parser = argparse.ArgumentParser(description="Extract LM training texts")
    parser.add_argument("--output", default="data/all_kikuyu_transcripts.txt")
    parser.add_argument("--max", type=int, default=None)
    args = parser.parse_args()

    if token := os.environ.get("HF_TOKEN"):
        login(token=token)

    texts = []
    fs = HfFileSystem()
    parquet_files = sorted(fs.glob("datasets/Anv-ke/kikuyu/train/**/*.parquet"))
    print(f"Found {len(parquet_files)} parquet files")

    for i, parquet_path in enumerate(parquet_files):
        with fs.open(parquet_path) as f:
            pf = ParquetFile(f)
            for batch in pf.iter_batches(batch_size=4096, columns=["transcription"]):
                for t in batch["transcription"]:
                    t = t.as_py()
                    if t:
                        texts.append(normalize(t))
                        if args.max and len(texts) >= args.max:
                            break
                if args.max and len(texts) >= args.max:
                    break
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(parquet_files)}] {len(texts)} texts")
        if args.max and len(texts) >= args.max:
            break

    print(f"Total: {len(texts)} texts from {i+1} files")

    with open(args.output, "w") as f:
        for t in texts:
            f.write(t + "\n")
    print(f"Written to {args.output}")


if __name__ == "__main__":
    main()
