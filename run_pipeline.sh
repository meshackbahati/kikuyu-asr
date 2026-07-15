#!/usr/bin/env bash
# ==============================================================
# run_pipeline.sh — Isolated execution wrapper for notebook platforms
#
# All training, export, and inference commands are wrapped with
# `conda run -n $ENV_NAME` to prevent leaking into the broken
# global pip environment.
#
# Usage:
#   bash run_pipeline.sh train          # run training
#   bash run_pipeline.sh export         # ONNX export + quantize
#   bash run_pipeline.sh inference      # run inference
#   bash run_pipeline.sh all            # full pipeline
# ==============================================================
set -euo pipefail

ENV_NAME="${ASR_ENV_NAME:-asr_env}"
CONDA_CMD="conda run -n ${ENV_NAME}"

# ---- Color helpers ----
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

info()  { echo -e "${BLUE}[info]${NC} $1"; }
ok()    { echo -e "${GREEN}[ok]${NC}   $1"; }

# ---- Guard: ensure env exists ----
check_env() {
    if ! conda env list | grep -q "^${ENV_NAME} "; then
        echo "[error] Environment '${ENV_NAME}' not found."
        echo "        Run 'bash setup.sh' first or 'source setup.sh'."
        exit 1
    fi
}

# ---- Steps ----
step_build_lm() {
    info "Building KenLM 3-gram language model..."
    mkdir -p data

    # Write Python script to a file to avoid bash quoting issues with regex
    cat > /tmp/_build_lm.py << 'PYEOF'
import os, re
from huggingface_hub import login, HfFileSystem
from pyarrow.parquet import ParquetFile

if token := os.environ.get("HF_TOKEN"):
    login(token=token)

def norm(t):
    return re.sub(r"[.,?!;:\"(){}[\]]", "", t.lower()).strip()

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
                    texts.append(norm(t))
    if (i+1) % 20 == 0:
        print(f"  [{i+1}/{len(parquet_files)}] {len(texts)} texts")
print(f"Total: {len(texts)} texts from {len(parquet_files)} files")

with open("data/all_kikuyu_transcripts.txt", "w") as f:
    for t in texts: f.write(t + "\n")
PYEOF
    ${CONDA_CMD} python3 /tmp/_build_lm.py
    rm -f /tmp/_build_lm.py
    # Append loanwords
    for w in school teacher computer hospital market phone money water food road \
             shule pesa maji chakula barabara; do
        echo "$w" >> data/all_kikuyu_transcripts.txt
    done
    ${CONDA_CMD} lmplz -o 3 --text data/all_kikuyu_transcripts.txt --arpa data/kikuyu_3gram.arpa
    ok "Language model saved to data/kikuyu_3gram.arpa"
}

step_train() {
    info "Starting QLoRA training (~4 hours on T4)..."
    ${CONDA_CMD} python3 src/train.py "${TRAIN_ARGS[@]:---batch-size 8 --grad-accum 2}"
    ok "Training complete — checkpoints in ./mms-kikuyu/"
}

step_export() {
    info "Exporting to ONNX and applying INT8 quantization..."
    ${CONDA_CMD} python3 src/quantize.py --skip-verify
    ok "ONNX model: mms_kikuyu.onnx"
    ok "INT8 model: mms_kikuyu_int8.onnx"
}

step_benchmark() {
    info "Running inference benchmark..."
    ${CONDA_CMD} python3 -c "
import time, numpy as np
import onnxruntime as ort

sess = ort.InferenceSession('mms_kikuyu_int8.onnx', providers=['CPUExecutionProvider'])
inp = np.random.randn(1, 16000).astype(np.float32)
for _ in range(10): sess.run(None, {'input_values': inp})
lats = []
for _ in range(100):
    t0 = time.perf_counter()
    sess.run(None, {'input_values': inp})
    lats.append((time.perf_counter() - t0) * 1000)
print(f'Avg: {np.mean(lats):.1f}ms | P95: {np.percentile(lats, 95):.1f}ms')
"
    ok "Benchmark complete"
}

step_inference() {
    info "Running inference with multiple decoding configs..."
    ${CONDA_CMD} python3 src/inference.py --alpha 0.6 --beta 1.0 --output predictions_balanced.csv
    ${CONDA_CMD} python3 src/inference.py --alpha 0.9 --beta 1.5 --output predictions_heavy_lm.csv
    ${CONDA_CMD} python3 src/inference.py --alpha 0.5 --beta 0.8 --output predictions_wide_beam.csv
    ok "Predictions saved to predictions_*.csv"
}

step_summary() {
    echo ""
    info "Generated files:"
    ls -lh predictions_*.csv 2>/dev/null || true
    ls -lh mms_kikuyu_int8.onnx 2>/dev/null || true
}

# ---- Main ----
check_env

case "${1:-help}" in
    lm|build_lm)
        step_build_lm
        ;;
    train)
        step_train
        ;;
    export)
        step_export
        ;;
    benchmark)
        step_benchmark
        ;;
    inference)
        step_inference
        ;;
    all)
        step_build_lm
        step_train
        step_export
        step_benchmark
        step_inference
        step_summary
        ;;
    help|--help|-h)
        echo "Usage: bash run_pipeline.sh <command>"
        echo ""
        echo "Commands:"
        echo "  lm|build_lm    Build KenLM 3-gram language model"
        echo "  train          Run QLoRA training"
        echo "  export         Export to ONNX + INT8 quantize"
        echo "  benchmark      Run inference latency benchmark"
        echo "  inference      Run inference on evaluation data"
        echo "  all            Run full pipeline (lm → train → export → inference)"
        ;;
    *)
        echo "Unknown command: $1"
        echo "Usage: bash run_pipeline.sh {train|export|inference|all}"
        exit 1
        ;;
esac
