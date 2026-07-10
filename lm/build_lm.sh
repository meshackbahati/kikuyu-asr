#!/usr/bin/env bash
set -euo pipefail

python3 -m kenlm.lmplz -o 3 --text all_kikuyu_transcripts.txt --arpa kikuyu_3gram.arpa
echo "Saved kikuyu_3gram.arpa"
