#!/usr/bin/env bash
set -euo pipefail

# Build a KenLM 3-gram language model from Kikuyu training transcripts.

TEXT_FILE="all_kikuyu_transcripts.txt"
ARPA_FILE="kikuyu_3gram.arpa"

if [ ! -f "$TEXT_FILE" ]; then
    echo "Error: $TEXT_FILE not found. Generate it first:"
    echo "  python -c \"from datasets import load_dataset; ...\" > $TEXT_FILE"
    exit 1
fi

lmplz -o 3 --text "$TEXT_FILE" --arpa "$ARPA_FILE"
echo "Language model saved to $ARPA_FILE"
