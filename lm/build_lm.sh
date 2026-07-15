#!/usr/bin/env bash
# ============================================================
# build_lm.sh — Build KenLM 3-gram language model
#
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

# Find lmplz — check common locations
LMPLZ=""
if command -v lmplz &>/dev/null; then
    LMPLZ="lmplz"
elif [ -f /tmp/kenlm/build/bin/lmplz ]; then
    LMPLZ="/tmp/kenlm/build/bin/lmplz"
elif [ -f "$HOME/kenlm/build/bin/lmplz" ]; then
    LMPLZ="$HOME/kenlm/build/bin/lmplz"
else
    echo "[error] lmplz not found. Build from source:"
    echo "        apt-get install -y libboost-all-dev zlib1g-dev"
    echo "        git clone https://github.com/kpu/kenlm.git /tmp/kenlm"
    echo "        mkdir -p /tmp/kenlm/build && cd /tmp/kenlm/build && cmake .. && make -j4"
    exit 1
fi

echo "[lm] Building 3-gram model from $INPUT using $LMPLZ..."
$LMPLZ -o 3 --text "$INPUT" --arpa "$OUTPUT"
echo "[lm] Saved $OUTPUT"
