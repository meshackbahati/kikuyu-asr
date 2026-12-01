#!/usr/bin/env bash
# ==============================================================
# setup.sh — Bootstrap isolated Conda environment
#
# Creates a pristine Python 3.10 environment with all ML deps
# installed via pip (avoids conda/pip PyTorch version conflicts).
#
# Usage:
#   source setup.sh              # interactive setup
#   bash setup.sh --ci           # non-interactive (for automated runs)
# ==============================================================
set -euo pipefail

ENV_NAME="${ASR_ENV_NAME:-asr_env}"
PYTHON_VERSION="${ASR_PYTHON_VERSION:-3.10}"

echo "=== Kikuyu ASR — Isolated Environment Setup ==="
echo "Environment: ${ENV_NAME}"
echo "Python:      ${PYTHON_VERSION}"
echo ""

# ---- Step 1: Check if we are on Kaggle ----
if [[ -d /kaggle/working ]]; then
    echo "[detect] Kaggle environment detected"
fi

# ---- Step 2: Detect or bootstrap Miniconda ----
if ! command -v conda &>/dev/null; then
    echo "[setup] Miniconda not found — downloading..."
    MINICONDA_DIR="${HOME}/miniconda3"
    if [[ ! -d "${MINICONDA_DIR}" ]]; then
        wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
            -O /tmp/miniconda.sh
        bash /tmp/miniconda.sh -b -p "${MINICONDA_DIR}"
        rm /tmp/miniconda.sh
    fi
    eval "$("${MINICONDA_DIR}/bin/conda" shell.bash hook)"
    conda init
fi

echo "[setup] conda version: $(conda --version)"

# ---- Step 3: Create or reuse environment ----
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "[setup] Environment '${ENV_NAME}' already exists — updating"
else
    echo "[setup] Creating environment '${ENV_NAME}' with Python ${PYTHON_VERSION}"
    conda create -n "${ENV_NAME}" python="${PYTHON_VERSION}" -y
fi

# ---- Step 4: Install ALL packages via pip ----
# Using pip for ML packages avoids conda/pip PyTorch version conflicts.
echo "[install] Installing PyTorch + CUDA 11.8 via pip..."
conda run -n "${ENV_NAME}" pip install \
    torch==2.6.0+cu118 torchvision==0.21.0+cu118 torchaudio==2.6.0+cu118 \
    --index-url https://download.pytorch.org/whl/cu118 -q

echo "[install] Installing all Python packages via pip..."
conda run -n "${ENV_NAME}" pip install numpy==1.26.4
conda run -n "${ENV_NAME}" pip install \
    'transformers>=4.46.0,<5.0.0' 'datasets>=3.2.0,<5.0.0' accelerate \
    peft bitsandbytes audiomentations backoff \
    onnx onnxruntime pandas soundfile

# ---- Step 5: Verify ----
echo ""
echo "[verify] Environment '${ENV_NAME}' ready:"
conda run -n "${ENV_NAME}" python3 --version
conda run -n "${ENV_NAME}" python3 -c "
import torch, transformers, bitsandbytes, onnxruntime  # kenlm/pyctcdecode optional; no flash-attn; native Phi-4-mm
print('All imports OK')
print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')
"

echo ""
echo "=== Setup complete ==="
echo "Activate with:  conda activate ${ENV_NAME}"
echo "Or use:         conda run -n ${ENV_NAME} python3 <script>"
