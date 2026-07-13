#!/usr/bin/env bash
# ============================================================
# build_lm.sh — Build KenLM 3-gram language model
#
# Requires: lmplz (from conda-forge/label/kenlm_dev)
# Input:    all_kikuyu_transcripts.txt (one transcript per line)
# Output:   kikuyu_3gram.arpa
#
# Usage:
#   bash lm/build_lm.sh
# ============================================================
set -euo pipefail

INPUT="${1:-all_kikuyu_transcripts.txt}"
OUTPUT="${2:-kikuyu_3gram.arpa}"

if [ ! -f "$INPUT" ]; then
    echo "[error] Input file not found: $INPUT"
    echo "        Run 'python lm/build_lm.py' first to generate transcripts."
    exit 1
fi

if ! command -v lmplz &>/dev/null; then
    echo "[error] lmplz not found. Install kenlm:"
    echo "        conda install -c conda-forge/label/kenlm_dev kenlm"
    exit 1
fi

echo "[lm] Building 3-gram model from $INPUT..."
lmplz -o 3 --text "$INPUT" --arpa "$OUTPUT"
echo "[lm] Saved $OUTPUT"
