# TSR-X Benchmark Report: EfficientNet-B0 on Tiny-ImageNet-200

## 3-Way Triangulation: Reference Baseline vs Dynamic Plasticity vs Matched Control

### 1. Executive Summary Table

| Metric | Arm 1 (Static Ref) | Arm 3 (C2 Matched Control) | Arm 2 (TSR-X Plasticity) |
| :--- | :---: | :---: | :---: |
| **Active Parameters** | 4,263,748 | 3,604,306 | 3,604,306 |
| **Parameter Reduction** | 0.0% (Baseline) | -15.47% | -15.47% |
| **Forward FLOPs** | 252.5 M | 263.0 M | 263.0 M |
| **FLOP Reduction** | 0.0% (Baseline) | --4.17% | --4.17% |
| **Top-1 Test Accuracy** | 51.49% | 50.71% | **51.13%** |
| **Top-5 Test Accuracy** | 77.38% | 76.92% | **77.01%** |
| **Dual Dominance Top-1 Δ**| — | — | **-0.36%** |
| **Plasticity Benefit Δ** | — | — | **+0.42%** |
