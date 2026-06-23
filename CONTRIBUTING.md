# Contributing

Contributions to the Kikuyu ASR project are welcome.

## Areas of Contribution

| Area | Focus |
|------|-------|
| **ML** | Model training, hyperparameter tuning, LoRA config, debugging |
| **Data** | Data loading, preprocessing, augmentation, KenLM, text normalization |
| **Deployment** | ONNX export, quantization, latency benchmarking, edge optimization |
| **Docs** | Reports, GitHub management, license compliance, README |

## Process

1. Open an issue to discuss changes before PRs
2. Ensure code runs on a T4 GPU (16 GB VRAM)
3. Keep dependencies in `requirements.txt`
4. All code must be MIT-licensed

## Guidelines

- Follow existing code style
- Test on a sample of the dataset before full training
- Update `ROADMAP.md` status as phases complete
