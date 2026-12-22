# Corrected vision results

Generated 2026-09-17 by `scripts/generate_corrected_results_report.py` from the regenerated `results/*_triangulation_summary.pt`, which `scripts/regenerate_vision_summaries.py` built from `results/vision_reeval_all_arms.csv`. Every arm in that CSV was loaded from its archived checkpoint and scored on the full validation split by `scripts/reeval_vision_arms.py`.

**This table supersedes Table 1 of the manuscript and the eleven per-cell reports in `reports/`.** The superseded summaries are preserved beside the new ones as `*_superseded.pt`.

## What changed, and what did not

- The reference arm moved in **9 of 13** cells, always upward, by 0.51 to 4.82 points.
- Every static-matched and every online value reproduced the published figure to within 0.04 points. The defect was confined to the reference arm.

## Table

`C2` is the discovered architecture retrained from scratch; `TSR` is the online discovery run. Delta shape is C2 minus reference, delta online is TSR minus reference, delta plasticity is TSR minus C2. One seed per cell.

| Backbone | Data | dP % | dF % | Ref (was) | Ref | C2 | TSR | d shape | d online | d plast |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | C-10 | -15.00 | +31.11 | -- | **95.01** | 95.08 | 94.70 | +0.07 | -0.31 | -0.38 |
| ResNet-18 | C-100 | -15.01 | +1.77 | -- | **77.90** | 77.63 | 77.62 | -0.27 | -0.28 | -0.01 |
| ResNet-18 | Tiny-IN | -15.00 | -19.61 | 63.21 | **65.85** | 65.33 | 66.14 | -0.52 | +0.29 | +0.81 |
| ResNet-18 | IN-100 | -15.00 | +12.04 | 81.74 | **82.98** | 82.72 | 82.46 | -0.26 | -0.52 | -0.26 |
| VGG-16-BN | C-10 | -15.04 | +27.06 | 93.27 | **93.78** | 93.66 | 93.46 | -0.12 | -0.32 | -0.20 |
| VGG-16-BN | C-100 | -15.04 | +27.73 | 72.09 | **73.36** | 73.32 | 73.39 | -0.04 | +0.03 | +0.07 |
| VGG-16-BN | Tiny-IN | -15.00 | +47.50 | 59.82 | **62.32** | 62.39 | 62.07 | +0.07 | -0.25 | -0.32 |
| MobileNetV2 | C-10 | -16.26 | -11.08 | 89.32 | **90.99** | 90.78 | 90.72 | -0.21 | -0.27 | -0.06 |
| MobileNetV2 | C-100 | -15.29 | -11.34 | 63.27 | **68.09** | 66.80 | 68.19 | -1.29 | +0.10 | +1.39 |
| MobileNetV2 | Tiny-IN | -15.28 | -42.02 | -- | **44.74** | 43.07 | 44.76 | -1.67 | +0.02 | +1.69 |
| EfficientNet-B0 | C-10 | -15.01 | +40.17 | 90.07 | **90.78** | 90.61 | 90.21 | -0.17 | -0.57 | -0.40 |
| EfficientNet-B0 | C-100 | -15.00 | -3.56 | 64.62 | **68.51** | 67.99 | 67.60 | -0.52 | -0.91 | -0.39 |
| EfficientNet-B0 | Tiny-IN | -15.47 | +4.17 | -- | **51.49** | 50.71 | 51.13 | -0.78 | -0.36 | +0.42 |

## Summary statistics

| quantity | positive cells | median | range |
| :--- | ---: | ---: | :--- |
| delta shape (C2 - reference) | 2 of 13 | -0.26 | -1.67 to +0.07 |
| delta online (TSR - reference) | 4 of 13 | -0.28 | -0.91 to +0.29 |
| delta plasticity (TSR - C2) | 5 of 13 | -0.06 | -0.40 to +1.69 |

The manuscript's claim of 10 of 13 positive delta shape, median +0.94, does not survive. The measured figure is 2 of 13, median -0.26: at roughly 15% fewer parameters the discovered allocations sit within a few tenths of a point of the dense reference, usually slightly below. Delta plasticity never involves the reference and is unaffected.

## Top-5, parameters and validation sizes

| Backbone | Data | P ref | P matched | Top-5 ref/C2/TSR | val images |
| :--- | :--- | ---: | ---: | :---: | ---: |
| ResNet-18 | C-10 | 11,173,962 | 9,497,686 | 99.83/99.91/99.85 | 10,000 |
| ResNet-18 | C-100 | 11,220,132 | 9,536,305 | 93.85/93.84/93.88 | 10,000 |
| ResNet-18 | Tiny-IN | 11,271,432 | 9,580,578 | 85.00/84.66/84.96 | 10,000 |
| ResNet-18 | IN-100 | 11,227,812 | 9,543,190 | 95.90/95.58/95.88 | 5,000 |
| VGG-16-BN | C-10 | 14,728,266 | 12,513,661 | 99.79/99.75/99.68 | 10,000 |
| VGG-16-BN | C-100 | 14,774,436 | 12,553,018 | 91.31/91.26/91.67 | 10,000 |
| VGG-16-BN | Tiny-IN | 14,825,736 | 12,601,243 | 81.51/81.34/81.92 | 10,000 |
| MobileNetV2 | C-10 | 2,236,682 | 1,872,999 | 99.74/99.72/99.79 | 10,000 |
| MobileNetV2 | C-100 | 2,351,972 | 1,992,323 | 90.76/90.73/91.27 | 10,000 |
| MobileNetV2 | Tiny-IN | 2,480,072 | 2,101,085 | 72.23/70.68/72.16 | 10,000 |
| EfficientNet-B0 | C-10 | 4,020,358 | 3,417,087 | 99.70/99.62/99.68 | 10,000 |
| EfficientNet-B0 | C-100 | 4,135,648 | 3,515,277 | 90.95/90.84/90.64 | 10,000 |
| EfficientNet-B0 | Tiny-IN | 4,263,748 | 3,604,306 | 77.38/76.92/77.01 | 10,000 |

## Provenance

The superseded numbers were produced by an evaluation path that is not in this repository: `scripts/eval_*_triangulation.py` was first committed in `9932190` on 2026-09-10, weeks after the summaries were written. The evaluator now in the repository is correct, so the exact defect cannot be reconstructed. What made it possible to ship unnoticed is fixed: `bench/train_reference.py` now saves atomically and stamps `complete`, and `bench/checkpoints.py` refuses a checkpoint that does not carry it rather than defaulting a missing accuracy to zero.
