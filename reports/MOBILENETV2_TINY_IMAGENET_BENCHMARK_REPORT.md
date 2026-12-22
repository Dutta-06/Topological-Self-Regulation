# TSR-X Benchmark Report: MobileNetV2 on Tiny-ImageNet-200

## 3-Way Triangulation: Reference Baseline vs Dynamic Plasticity vs Matched Control

### 1. Executive Summary Table

| Metric | Arm 1 (Static Ref) | Arm 3 (C2 Matched Control) | Arm 2 (TSR-X Plasticity) |
| :--- | :---: | :---: | :---: |
| **Active Parameters** | 2,480,072 | 2,101,085 | 2,101,085 |
| **Parameter Reduction** | 0.0% (Baseline) | -15.28% | -15.28% |
| **Forward FLOPs** | 196.1 M | 113.7 M | 113.7 M |
| **FLOP Reduction** | 0.0% (Baseline) | -42.02% | -42.02% |
| **Top-1 Test Accuracy** | 44.74% | 43.07% | **44.76%** |
| **Top-5 Test Accuracy** | 72.23% | 70.68% | **72.16%** |
| **Dual Dominance Top-1 Δ**| — | — | **+0.02%** |
| **Plasticity Benefit Δ** | — | — | **+1.69%** |
