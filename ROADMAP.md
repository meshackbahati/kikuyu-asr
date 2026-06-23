# Kikuyu ASR — Project Roadmap

> Phased execution plan for the Afri-Voices East Africa ASR Hackathon (Kikuyu Track).
> **Total window**: ~9 hours per full pipeline run.

---

## Phase 0: Foundation (Pre-Hackathon)

| Task | Owner | Status |
|------|-------|--------|
| Set up GitHub repo with README, ROADMAP, LICENSE, `.gitignore` | Tech Writer | Done |
| Verify data access — download sample from Hugging Face `Anv-Ke` | Data Engineer | Pending |
| Install & test environment (Kaggle T4 / Colab Free T4) | ML Engineer | Pending |
| Review evaluation format — diacritics stripped or preserved? | All | Pending |
| Expand loanword list from spontaneous data analysis | Data Engineer | Pending |

---

## Phase 1: Setup (0:00 – 0:30)

- [ ] Download full training data via `kagglehub` or Hugging Face
- [ ] Build KenLM 3-gram from all transcripts
- [ ] Write preprocessed text corpus to disk
- [ ] Prepare `audiomentations` augmentation pipeline
- [ ] Verify streaming dataset loads correctly

**Deliverable**: Preprocessed data + KenLM `.arpa` file

---

## Phase 2: Training (0:30 – 4:30)

- [ ] Load MMS-300M-1024 with 4-bit NFQ quantization
- [ ] Attach LoRA adapters (rank 64, target `q_proj`/`v_proj`)
- [ ] Train for 2 epochs (FP16, gradient checkpointing)
- [ ] Monitor loss — target final loss 0.1–0.3
- [ ] Save checkpoints at steps 500, 1000, and final

**Deliverable**: Trained LoRA adapter weights + base model

### Fallbacks
| Issue | Action |
|-------|--------|
| OOM | Reduce batch size to 4, increase grad accumulation to 4 |
| Loss not dropping | Extend to 3 epochs, raise LR to 1e-4 |
| Overfitting | Increase SpecAugment masking, reduce epochs |

---

## Phase 3: Export & Benchmark (4:30 – 5:00)

- [ ] Export PyTorch model → ONNX (dynamic axes for variable-length audio)
- [ ] Apply INT8 dynamic quantization
- [ ] Run latency benchmark (100 iterations, average per 1 s clip)
- [ ] Record peak RAM usage

**Deliverable**: `mms_kikuyu_int8.onnx` (~350 MB) + hardware validation numbers

| Metric | Target |
|--------|--------|
| Model file size | ~350 MB |
| Per-clip latency | ~45 ms on CPU |
| Peak RAM | ~700 MB |
| Total (500 clips) | ~22.5 s |

---

## Phase 4: Inference (5:00 – 7:30)

- [ ] Run inference 5 times with variant configurations
- [ ] Variant 1: baseline (alpha=0.6, beta=1.0, beam=5)
- [ ] Variant 2: heavy LM (alpha=0.9, beta=1.5, beam=5)
- [ ] Variant 3: ensemble (MMS + XLS-R logit average)
- [ ] Variant 4: wide beam (alpha=0.5, beta=0.8, beam=10)
- [ ] Variant 5: post-processed (strip short words, silence)

**Deliverable**: `submission_v1.csv` – `submission_v5.csv`

---

## Phase 5: Reporting (7:30 – 8:30)

- [ ] Compile training logs (loss curves, hyperparameter summary)
- [ ] Write hardware validation report (latency, RAM, device specs)
- [ ] Write technical report with methodology & results
- [ ] Verify all outputs under MIT license
- [ ] Push final notebook, reports, and code to GitHub

**Deliverable**: `reports/hardware_validation.pdf` + `reports/technical_report.pdf`

---

## Phase 6: Submission (8:30 – 9:00)

- [ ] Upload 5 CSV files to Kaggle
- [ ] Submit final Kaggle notebook
- [ ] Upload code + reports to GitHub
- [ ] Wait 24 h for Public Leaderboard
- [ ] Select top 3 + 2 next-best for Private Leaderboard hedge

---

## Post-Hackathon

| Task | Priority |
|------|----------|
| Release model weights on Hugging Face | High |
| Write blog post / community write-up | Medium |
| Containerize with Docker for reproducibility | Low |
| Explore ONNX Runtime mobile deployment (Android/iOS) | Low |

---

## Pipeline Flow

```mermaid
flowchart LR
    A[Foundation<br/>Repo + Data Access] --> B[Setup<br/>Data + KenLM]
    B --> C[Training<br/>MMS + QLoRA]
    C --> D[Export<br/>ONNX + INT8]
    D --> E[Inference<br/>5 Variants]
    E --> F[Submission<br/>Kaggle CSVs]
    F --> G[Leaderboard]

    C -.->|Fallback| C
    E -.->|Tune α/β/beam| E
```

## Key Milestones

```mermaid
flowchart TD
    subgraph Pre-Hackathon
        A[Foundation] --> B[Data Access Verified]
        A --> C[KenLM Built]
    end

    subgraph Hackathon Day
        D[Model Trained] --> E[WER &lt; 12%]
        E --> F[ONNX Exported<br/>~350 MB]
        F --> G[5 CSVs Submitted]
    end

    subgraph Post-Hackathon
        G --> H[Public Leaderboard]
        H --> I[Private Leaderboard]
        I --> J[Model Release]
    end
```
