#!/usr/bin/env bash
# ==============================================================
# setup.sh — Bootstrap isolated Conda environment for Kaggle/Colab
#
# Creates a pristine Python 3.10 environment with all ML deps
# installed via conda-forge (binary-compatible, no version conflicts).
#
# Usage:
#   source setup.sh              # interactive setup
#   bash setup.sh --ci           # non-interactive (for automated runs)
# ==============================================================
set -euo pipefail

ENV_NAME="${KAGGLE_ENV_NAME:-kaggle_env}"
PYTHON_VERSION="${KAGGLE_PYTHON_VERSION:-3.10}"

echo "=== Kikuyu ASR — Isolated Environment Setup ==="
echo "Environment: ${ENV_NAME}"
echo "Python:      ${PYTHON_VERSION}"
echo ""

# ---- Step 1: Check if we are on Kaggle ----
if [[ -d /kaggle/working ]]; then
    echo "[detect] Kaggle environment detected"
    # condacolab should be used inside notebooks; this script
    # is provided for parity / advanced users who execute bash cells.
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

# ---- Step 4: Install core ML stack via conda-forge ----
echo "[install] Installing PyTorch + CUDA 11.8..."
conda install -n "${ENV_NAME}" -c pytorch -c nvidia -c conda-forge \
    pytorch torchvision torchaudio pytorch-cuda=11.8 -y

echo "[install] Installing Hugging Face stack from conda-forge..."
conda install -n "${ENV_NAME}" -c conda-forge \
    transformers 'datasets>=3.0.0,<4.0.0' accelerate -y

echo "[install] Installing kenlm (with lmplz binary)..."
conda install -n "${ENV_NAME}" -c conda-forge/label/kenlm_dev kenlm -y

# ---- Step 5: Install pip-only packages INSIDE the env ----
echo "[install] Installing pip-only packages inside ${ENV_NAME}..."
conda run -n "${ENV_NAME}" pip install \
    peft bitsandbytes audiomentations pyctcdecode onnx onnxruntime pandas

# ---- Step 5b: Force datasets <4 and install soundfile ----
conda run -n "${ENV_NAME}" pip install 'datasets>=3.0.0,<4.0.0' soundfile --force-reinstall -q
conda run -n "${ENV_NAME}" pip uninstall torchcodec -y 2>/dev/null || true

# ---- Step 6: Verify ----
echo ""
echo "[verify] Environment '${ENV_NAME}' ready:"
conda run -n "${ENV_NAME}" python3 --version
conda run -n "${ENV_NAME}" python3 -c "
import torch, transformers, bitsandbytes, kenlm, pyctcdecode, onnxruntime
print('All imports OK')
print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')
"

echo ""
echo "=== Setup complete ==="
echo "Activate with:  conda activate ${ENV_NAME}"
echo "Or use:        conda run -n ${ENV_NAME} python3 <script>"
