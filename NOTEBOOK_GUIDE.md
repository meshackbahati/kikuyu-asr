# Notebook Guide

The notebook `notebooks/asr_pipeline.ipynb` is self-contained. Run cells top to bottom.

## Platforms

| Platform | Setup |
|----------|-------|
| **Google Colab** | Runtime → T4 GPU. Cell 1 installs Miniconda (kernel restarts). |
| **Kaggle** | Settings → GPU T4. Same conda bootstrap. |
| **JupyterHub / Local** | Cell 1 skips conda. Cell 2 creates a `.venv` automatically. |

## Prerequisites

1. **GPU**: T4 or better (Runtime → Change runtime type)
2. **Hugging Face token**: https://huggingface.co/settings/tokens
3. **Accept dataset terms**: https://huggingface.co/datasets/Anv-ke/kikuyu

## What each cell does

| Cell | Purpose |
|------|---------|
| 1 | Bootstrap conda (Colab only) |
| 2 | Create isolated environment, install all packages |
| 3 | Verify PyTorch + CUDA |
| 4 | Set HF token |
| 5 | Collect training transcripts |
| 6 | Build KenLM 3-gram language model |
| 7 | Train (~4h on T4) |
| 8 | Export to ONNX + INT8 quantize |
| 9 | Check output files |
| 10 | Run inference (3 decoding configs) |
| 11 | Preview predictions |
| 12 | Summary |

## Troubleshooting

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for common errors.
