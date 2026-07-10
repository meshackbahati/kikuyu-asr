# Kikuyu ASR — Project Roadmap

> Development roadmap for building and deploying a Kikuyu speech recognition system.

---

## Phase 0: Foundation

| Task | Status |
|------|--------|
| Repository setup (README, ROADMAP, LICENSE, `.gitignore`) | Done |
| Data access — Hugging Face `Anv-ke/kikuyu` | Info known |
| Environment validation (T4 GPU) | Pending |
| Loanword list from data analysis | Pending |

---

## Phase 1: Data & Language Model

- [ ] Download training data
- [ ] Build KenLM 3-gram from all transcripts
- [ ] Prepare augmentation pipeline
- [ ] Verify streaming dataset

**Deliverable**: Preprocessed data + KenLM `.arpa` file

---

## Phase 2: Training

- [ ] Load MMS-300M-1024 with 4-bit NF4 quantization
- [ ] Attach LoRA adapters (rank 64, target `q_proj`/`v_proj`)
- [ ] Train for 2 epochs (FP16, gradient checkpointing)
- [ ] Monitor loss — target 0.1–0.3
- [ ] Save checkpoints

**Deliverable**: Trained LoRA adapter weights

### Fallbacks

| Issue | Action |
|-------|--------|
| OOM | Reduce batch size to 4, increase grad accumulation to 4 |
| Loss not dropping | Extend to 3 epochs, raise LR to 1e-4 |
| Overfitting | Increase SpecAugment masking |

---

## Phase 3: Export & Benchmarking

- [ ] Export PyTorch model → ONNX (dynamic axes)
- [ ] Apply INT8 dynamic quantization
- [ ] Run latency benchmark (100 iterations)
- [ ] Record peak RAM usage

**Deliverable**: `mms_kikuyu_int8.onnx` (~350 MB) + benchmark numbers

| Metric | Target |
|--------|--------|
| Model file size | ~350 MB |
| Per-clip latency | ~45 ms on CPU |
| Peak RAM | ~700 MB |

---

## Phase 4: Inference

- [ ] Run inference on evaluation data
- [ ] Generate predictions
- [ ] Evaluate WER

**Deliverable**: Predictions CSV + WER report

---

## Phase 5: Release

- [ ] Compile training logs and metrics
- [ ] Write hardware benchmark report
- [ ] Write technical report
- [ ] Push to GitHub

**Deliverable**: `reports/hardware_validation.md` + `reports/technical_report.md`

---

## Phase 6: Post-Release

| Task | Priority |
|------|----------|
| Release model weights on Hugging Face | High |
| Write blog post / community write-up | Medium |
| Containerize with Docker | Low |
| Explore ONNX Runtime mobile deployment | Low |

---

## Pipeline Flow

```mermaid
flowchart LR
    A[Foundation<br/>Repo + Data] --> B[Setup<br/>Data + KenLM]
    B --> C[Training<br/>MMS + QLoRA]
    C --> D[Export<br/>ONNX + INT8]
    D --> E[Inference<br/>Predictions]
    E --> F[Release<br/>GitHub + HF Hub]
    C -.->|Fallback| C
```

## Key Milestones

```mermaid
flowchart TD
    subgraph Foundation
        A[Repo Live] --> B[Data Ready]
        A --> C[KenLM Built]
    end
    subgraph Development
        D[Model Trained] --> E[WER &lt; 12%]
        E --> F[ONNX Exported<br/>~350 MB]
    end
    subgraph Release
        F --> G[Predictions Generated]
        G --> H[Model Weights Released]
    end
```
