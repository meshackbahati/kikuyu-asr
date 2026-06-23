# Contributing

Contributions to the Kikuyu ASR project are welcome.

## Roles (Hackathon Team)

| Role | Responsibilities |
|------|-----------------|
| **ML Engineer** | Model training, hyperparameter tuning, LoRA config, debugging |
| **Data Engineer** | Data loading, preprocessing, augmentation, KenLM, normalization |
| **Deployment Engineer** | ONNX export, quantization, latency benchmarking, hardware report |
| **Technical Writer** | Reports, GitHub setup, license files, README documentation |

## Process

1. Open an issue to discuss changes before PRs
2. Ensure code runs on Kaggle T4 or Colab Free T4 (16 GB VRAM)
3. Keep dependencies in `requirements.txt`
4. All code must be MIT-licensed

## Guidelines

- Follow existing code style (no comments in source unless necessary)
- Test on a sample of the dataset before full training
- Update `ROADMAP.md` status as phases complete
