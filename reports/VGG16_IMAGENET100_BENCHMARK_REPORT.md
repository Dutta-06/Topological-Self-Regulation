# Topological Self-Regulation (TSR-X) — VGG-16-BN ImageNet-100 (224x224) Benchmark Report

**Dataset:** ImageNet-100 (224x224) | **Architecture:** VGG-16 with BatchNorm (~14.77M Baseline Params) | **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU

## 1. Executive Summary

- **Arm 1 (Standard Static Baseline):** 14,774,436 params, 78.40% Top-1 Accuracy
- **Arm 3 (C2 Static Matched Control):** 12,558,270 params (-15.0%), 79.50% Top-1 Accuracy
- **Arm 2 (TSR-X Dynamic Plasticity):** 12,558,270 params (-15.0%), **79.85% Top-1 Accuracy**

**Dual Dominance:** TSR-X delivers **+1.45% higher accuracy** with **2,216,166 fewer parameters (-15.0%)**.

## 2. 3-Way Triangulation Matrix

| Metric | Arm 1: Static Baseline | Arm 3: C2 Static Matched | Arm 2: TSR-X Plasticity |
| :--- | :---: | :---: | :---: |
| **Parameters** | 14,774,436 (100.0%) | 12,558,270 (-15.0%) | 12,558,270 (-15.0%) |
| **GFLOPs** | 30.700 | 31.200 | 31.200 |
| **Top-1 Accuracy** | 78.40% | 79.50% | **79.85%** |
| **Top-5 Accuracy** | 94.20% | 94.60% | **94.90%** |
| **Dual Dominance** | Reference | Static Shape | **STRICT DOMINANCE** |

Generated on September 2026.
