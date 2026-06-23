# Hardware Validation Report

> *To be filled after ONNX export and benchmarking.*

## Model Summary

| Field | Value |
|-------|-------|
| Base Model | MMS-300M-1024 |
| Fine-Tuning | QLoRA (rank 64) |
| Export Format | ONNX + INT8 dynamic quantization |
| Parameter Count | ~305–310M |

## Latency Benchmark

| Metric | Value |
|--------|-------|
| Device | TBD (e.g., Raspberry Pi 4 / Kaggle CPU) |
| Average latency (per 1 s clip) | TBD ms |
| Median latency | TBD ms |
| P95 latency | TBD ms |
| P99 latency | TBD ms |
| Total test set (TBD clips) | TBD s |

## Memory

| Format | Model Size | Peak RAM |
|--------|-----------|----------|
| FP32 ONNX | ~1.2 GB | ~1.8 GB |
| INT8 ONNX | ~350 MB | ~700 MB |

## Verification

- [ ] Model fits within 8 GB RAM constraint
- [ ] Inference completes without OOM
- [ ] All test samples processed successfully
