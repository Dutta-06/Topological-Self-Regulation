# Growth ablations (final-epoch top-1, %)

## mobilenetv2_cifar100  (seeds present: [42, 43, 44])

| arm | kind | n | top-1 | Δ vs same-seed Ref | params |
|---|---|---|---|---|---|
| ref | ref | 3 | 68.08 ± 0.25 | -- | 2,351,972 |
| released | online | 3 | 68.62 ± 0.12 | 0.54 ± 0.36 | 1,984,488 |
| released | c2 | 3 | 67.59 ± 0.21 | -0.49 ± 0.45 | 1,984,488 |
| off | online | 3 | 68.57 ± 0.11 | 0.49 ± 0.14 | 1,989,613 |
| off | c2 | 3 | 67.24 ± 0.38 | -0.84 ± 0.54 | 1,989,613 |
| nobank | online | 3 | 67.92 ± 0.21 | -0.16 ± 0.44 | 1,991,844 |

Paired same-seed differences, a − b (points); `wins` = seeds where a > b.

| a − b | kind | n | mean ± s.d. | wins | question |
|---|---|---|---|---|---|
| released − off | online | 3 | 0.05 ± 0.22 | 2/3 | does growth help, as published? |
| released − off | c2 | 3 | 0.36 ± 0.30 | 3/3 | does growth help, as published? |
| nobank − off | online | 3 | -0.66 ± 0.30 | 0/3 | does dropping the dormant bank change removal-only TSR? |

Growth mechanics (online arms, from decision logs).

| arm | seed | births | share in top group | groups grown | births' ports | actions |
|---|---|---|---|---|---|---|

## resnet18_cifar100  (seeds present: [42, 43, 44])

| arm | kind | n | top-1 | Δ vs same-seed Ref | params |
|---|---|---|---|---|---|
| ref | ref | 3 | 77.63 ± 0.20 | -- | 11,220,132 |
| released | online | 3 | 77.55 ± 0.17 | -0.08 ± 0.36 | 9,536,707 |
| released | c2 | 3 | 77.42 ± 0.46 | -0.20 ± 0.58 | 9,536,707 |
| fixed | online | 3 | 77.30 ± 0.17 | -0.33 ± 0.32 | 9,536,825 |
| fixed | c2 | 3 | 77.25 ± 0.25 | -0.37 ± 0.44 | 9,536,825 |
| off | online | 3 | 77.18 ± 0.26 | -0.45 ± 0.43 | 9,533,186 |
| off | c2 | 3 | 77.41 ± 0.25 | -0.22 ± 0.40 | 9,533,186 |
| random | online | 3 | 77.41 ± 0.13 | -0.22 ± 0.33 | 9,536,231 |
| cost | online | 3 | 77.24 ± 0.19 | -0.39 ± 0.38 | 9,536,823 |
| nobank | online | 3 | 77.35 ± 0.16 | -0.28 ± 0.15 | 9,532,772 |
| nobank | c2 | 3 | 76.98 ± 0.20 | -0.64 ± 0.38 | 9,532,772 |
| oto | online | 3 | 77.20 ± 0.26 | -0.42 ± 0.11 | 9,533,098 |
| oto | c2 | 3 | 76.99 ± 0.11 | -0.64 ± 0.26 | 9,533,098 |
| misalloc_static | c2 | 3 | 74.98 ± 0.18 | -2.65 ± 0.24 | 11,243,805 |
| misalloc_released | online | 3 | 74.77 ± 0.62 | -2.86 ± 0.49 | 9,536,867 |
| misalloc_released | c2 | 3 | 75.21 ± 0.18 | -2.42 ± 0.11 | 9,536,867 |
| misalloc_off | online | 3 | 74.96 ± 0.44 | -2.67 ± 0.39 | 9,532,735 |
| misalloc_off | c2 | 3 | 75.06 ± 0.26 | -2.57 ± 0.45 | 9,532,735 |

Paired same-seed differences, a − b (points); `wins` = seeds where a > b.

| a − b | kind | n | mean ± s.d. | wins | question |
|---|---|---|---|---|---|
| released − off | online | 3 | 0.37 ± 0.15 | 3/3 | does growth help, as published? |
| released − off | c2 | 3 | 0.01 ± 0.59 | 1/3 | does growth help, as published? |
| fixed − off | online | 3 | 0.12 ± 0.12 | 2/3 | does growth help, with measured-direction births? |
| fixed − off | c2 | 3 | -0.16 ± 0.27 | 1/3 | does growth help, with measured-direction births? |
| fixed − released | online | 3 | -0.25 ± 0.15 | 0/3 | does keeping the measured birth direction help? |
| fixed − released | c2 | 3 | -0.17 ± 0.34 | 1/3 | does keeping the measured birth direction help? |
| fixed − random | online | 3 | -0.11 ± 0.17 | 1/3 | does the gradient choose the growth site better than chance? |
| fixed − cost | online | 3 | 0.06 ± 0.10 | 1/3 | does the gradient beat 'grow the cheapest group'? |
| released − oto | online | 3 | 0.34 ± 0.41 | 2/3 | TSR vs OTOv2 (one run from scratch, same count) |
| released − oto | c2 | 3 | 0.44 ± 0.53 | 2/3 | TSR vs OTOv2 (one run from scratch, same count) |
| off − oto | online | 3 | -0.02 ± 0.44 | 1/3 | removal-only TSR vs OTOv2 (one run from scratch, same count) |
| off − oto | c2 | 3 | 0.42 ± 0.14 | 3/3 | removal-only TSR vs OTOv2 (one run from scratch, same count) |
| nobank − oto | online | 3 | 0.14 ± 0.26 | 2/3 | bank-free removal-only TSR vs OTOv2 (same count) |
| nobank − oto | c2 | 3 | -0.00 ± 0.25 | 2/3 | bank-free removal-only TSR vs OTOv2 (same count) |
| nobank − off | online | 3 | 0.17 ± 0.42 | 2/3 | does dropping the dormant bank change removal-only TSR? |
| nobank − off | c2 | 3 | -0.43 ± 0.31 | 0/3 | does dropping the dormant bank change removal-only TSR? |
| misalloc_released − misalloc_off | online | 3 | -0.19 ± 0.25 | 1/3 | from a mis-allocated start: does growth repair it? |
| misalloc_released − misalloc_off | c2 | 3 | 0.15 ± 0.43 | 1/3 | from a mis-allocated start: does growth repair it? |
| misalloc_released − misalloc_static | c2 | 3 | 0.23 ± 0.13 | 3/3 | TSR at 85% vs the mis-allocated start at 100% (both retrained) |
| misalloc_off − misalloc_static | c2 | 3 | 0.08 ± 0.38 | 2/3 | removal-only at 85% vs the mis-allocated start at 100% (both retrained) |

Growth mechanics (online arms, from decision logs).

| arm | seed | births | share in top group | groups grown | births' ports | actions |
|---|---|---|---|---|---|---|
| released | 42 | 261 | 100% | 1 | {'grad': 155, 'random': 106} | {'pure_prune': 188, 'pure_grow': 131, 'exchange': 130} |
| released | 43 | 247 | 100% | 1 | {'grad': 126, 'random': 121} | {'pure_prune': 188, 'pure_grow': 105, 'none': 1, 'exchange': 142} |
| released | 44 | 251 | 100% | 1 | {'grad': 120, 'random': 131} | {'pure_prune': 190, 'pure_grow': 100, 'exchange': 151} |
| fixed | 42 | 254 | 100% | 1 | {'grad': 254} | {'pure_prune': 178, 'pure_grow': 119, 'exchange': 135} |
| fixed | 43 | 247 | 100% | 1 | {'grad': 247} | {'pure_prune': 188, 'pure_grow': 105, 'none': 1, 'exchange': 142} |
| fixed | 44 | 261 | 100% | 1 | {'grad': 261} | {'pure_prune': 187, 'pure_grow': 118, 'exchange': 143} |
| off | 42 | 0 | 0% | 0 | {} | {'pure_prune': 159, 'none': 254} |
| off | 43 | 0 | 0% | 0 | {} | {'pure_prune': 171, 'none': 244} |
| off | 44 | 0 | 0% | 0 | {} | {'pure_prune': 170, 'none': 248} |
| random | 42 | 238 | 34% | 11 | {'grad': 238} | {'pure_prune': 204, 'pure_grow': 119, 'exchange': 119, 'none': 3} |
| random | 43 | 220 | 30% | 10 | {'grad': 220} | {'pure_prune': 213, 'pure_grow': 114, 'none': 6, 'exchange': 106} |
| random | 44 | 237 | 37% | 9 | {'grad': 237} | {'pure_prune': 206, 'pure_grow': 121, 'none': 4, 'exchange': 116} |
| cost | 42 | 262 | 100% | 1 | {'grad': 262} | {'pure_prune': 186, 'pure_grow': 105, 'exchange': 157, 'none': 1} |
| cost | 43 | 247 | 100% | 1 | {'grad': 247} | {'pure_prune': 188, 'pure_grow': 105, 'none': 1, 'exchange': 142} |
| cost | 44 | 261 | 100% | 1 | {'grad': 261} | {'pure_prune': 187, 'pure_grow': 118, 'exchange': 143} |
| nobank | 42 | 0 | 0% | 0 | {} | {'pure_prune': 162, 'none': 252} |
| nobank | 43 | 0 | 0% | 0 | {} | {'pure_prune': 170, 'none': 240} |
| nobank | 44 | 0 | 0% | 0 | {} | {'pure_prune': 167, 'none': 245} |

Discovery stability across seeds: cosine similarity of log2(width/ref) vectors (final widths), raw and modulo cost-free swaps between interchangeable groups ([[1, 3]]), and the most-grown group per seed.

| arm | seeds | mean pairwise cosine | modulo swaps | most-grown group |
|---|---|---|---|---|
| released | 3 | 0.364 (min 0.038) | 0.993 (min 0.991) | differs: [3, 1, 1] |
| fixed | 3 | 0.362 (min 0.046) | 0.995 (min 0.994) | differs: [3, 1, 1] |
| off | 3 | 0.984 (min 0.982) | 0.984 (min 0.982) | differs: [5, 5, 1] |
| random | 3 | 0.975 (min 0.963) | 0.983 (min 0.979) | differs: [3, 1, 3] |
| cost | 3 | 0.996 (min 0.994) | 0.996 (min 0.994) | same: [1, 1, 1] |

## vgg16bn_cifar100  (seeds present: [42, 43, 44])

| arm | kind | n | top-1 | Δ vs same-seed Ref | params |
|---|---|---|---|---|---|
| ref | ref | 3 | 73.46 ± 0.26 | -- | 14,774,436 |
| released | online | 3 | 73.27 ± 0.58 | -0.19 ± 0.47 | 12,554,172 |
| released | c2 | 3 | 73.18 ± 0.02 | -0.28 ± 0.25 | 12,554,172 |
| fixed | online | 3 | 73.19 ± 0.72 | -0.28 ± 0.63 | 12,554,433 |
| fixed | c2 | 3 | 73.17 ± 0.04 | -0.30 ± 0.25 | 12,554,433 |
| off | online | 3 | 73.27 ± 0.39 | -0.19 ± 0.36 | 12,555,150 |
| off | c2 | 3 | 73.28 ± 0.21 | -0.19 ± 0.07 | 12,555,150 |
| random | online | 3 | 73.14 ± 0.53 | -0.32 ± 0.41 | 12,557,139 |
| cost | online | 3 | 73.19 ± 0.72 | -0.28 ± 0.63 | 12,554,433 |
| nobank | online | 3 | 73.46 ± 0.61 | -0.00 ± 0.87 | 12,554,724 |
| nobank | c2 | 3 | 73.09 ± 0.54 | -0.38 ± 0.75 | 12,554,724 |
| oto | online | 3 | 73.18 ± 0.37 | -0.29 ± 0.25 | 12,554,891 |
| oto | c2 | 3 | 73.03 ± 0.31 | -0.43 ± 0.55 | 12,554,891 |

Paired same-seed differences, a − b (points); `wins` = seeds where a > b.

| a − b | kind | n | mean ± s.d. | wins | question |
|---|---|---|---|---|---|
| released − off | online | 3 | 0.00 ± 0.20 | 1/3 | does growth help, as published? |
| released − off | c2 | 3 | -0.10 ± 0.19 | 1/3 | does growth help, as published? |
| fixed − off | online | 3 | -0.09 ± 0.33 | 1/3 | does growth help, with measured-direction births? |
| fixed − off | c2 | 3 | -0.11 ± 0.19 | 1/3 | does growth help, with measured-direction births? |
| fixed − released | online | 3 | -0.09 ± 0.16 | 1/3 | does keeping the measured birth direction help? |
| fixed − released | c2 | 3 | -0.01 ± 0.02 | 0/3 | does keeping the measured birth direction help? |
| fixed − random | online | 3 | 0.05 ± 0.21 | 2/3 | does the gradient choose the growth site better than chance? |
| fixed − cost | online | 3 | 0.00 ± 0.00 | 0/3 | does the gradient beat 'grow the cheapest group'? |
| released − oto | online | 3 | 0.10 ± 0.71 | 2/3 | TSR vs OTOv2 (one run from scratch, same count) |
| released − oto | c2 | 3 | 0.15 ± 0.33 | 2/3 | TSR vs OTOv2 (one run from scratch, same count) |
| off − oto | online | 3 | 0.10 ± 0.60 | 2/3 | removal-only TSR vs OTOv2 (one run from scratch, same count) |
| off − oto | c2 | 3 | 0.25 ± 0.48 | 2/3 | removal-only TSR vs OTOv2 (one run from scratch, same count) |
| nobank − oto | online | 3 | 0.28 ± 0.86 | 2/3 | bank-free removal-only TSR vs OTOv2 (same count) |
| nobank − oto | c2 | 3 | 0.06 ± 0.55 | 2/3 | bank-free removal-only TSR vs OTOv2 (same count) |
| nobank − off | online | 3 | 0.19 ± 0.94 | 2/3 | does dropping the dormant bank change removal-only TSR? |
| nobank − off | c2 | 3 | -0.19 ± 0.72 | 1/3 | does dropping the dormant bank change removal-only TSR? |

Growth mechanics (online arms, from decision logs).

| arm | seed | births | share in top group | groups grown | births' ports | actions |
|---|---|---|---|---|---|---|
| released | 42 | 190 | 100% | 1 | {'grad': 190} | {'pure_prune': 302, 'pure_grow': 176, 'exchange': 14} |
| released | 43 | 113 | 100% | 1 | {'grad': 112, 'random': 1} | {'pure_prune': 297, 'none': 79, 'pure_grow': 103, 'exchange': 10} |
| released | 44 | 193 | 100% | 1 | {'grad': 190, 'random': 3} | {'pure_prune': 312, 'pure_grow': 176, 'exchange': 17} |
| fixed | 42 | 190 | 100% | 1 | {'grad': 190} | {'pure_prune': 302, 'pure_grow': 176, 'exchange': 14} |
| fixed | 43 | 113 | 100% | 1 | {'grad': 113} | {'pure_prune': 297, 'none': 79, 'pure_grow': 103, 'exchange': 10} |
| fixed | 44 | 193 | 100% | 1 | {'grad': 193} | {'pure_prune': 312, 'pure_grow': 176, 'exchange': 17} |
| off | 42 | 0 | 0% | 0 | {} | {'pure_prune': 302, 'none': 190} |
| off | 43 | 0 | 0% | 0 | {} | {'pure_prune': 296, 'none': 193} |
| off | 44 | 0 | 0% | 0 | {} | {'pure_prune': 311, 'none': 194} |
| random | 42 | 176 | 36% | 13 | {'grad': 176} | {'pure_prune': 316, 'pure_grow': 121, 'exchange': 55} |
| random | 43 | 100 | 47% | 10 | {'grad': 100} | {'pure_prune': 308, 'none': 81, 'pure_grow': 75, 'exchange': 25} |
| random | 44 | 177 | 44% | 12 | {'grad': 177} | {'pure_prune': 328, 'pure_grow': 135, 'exchange': 42} |
| cost | 42 | 190 | 100% | 1 | {'grad': 190} | {'pure_prune': 302, 'pure_grow': 176, 'exchange': 14} |
| cost | 43 | 113 | 100% | 1 | {'grad': 113} | {'pure_prune': 297, 'none': 79, 'pure_grow': 103, 'exchange': 10} |
| cost | 44 | 193 | 100% | 1 | {'grad': 193} | {'pure_prune': 312, 'pure_grow': 176, 'exchange': 17} |
| nobank | 42 | 0 | 0% | 0 | {} | {'pure_prune': 312, 'none': 194} |
| nobank | 43 | 0 | 0% | 0 | {} | {'pure_prune': 287, 'none': 192} |
| nobank | 44 | 0 | 0% | 0 | {} | {'pure_prune': 287, 'none': 190} |

Discovery stability across seeds: cosine similarity of log2(width/ref) vectors (final widths), raw and modulo cost-free swaps between interchangeable groups (none in this architecture), and the most-grown group per seed.

| arm | seeds | mean pairwise cosine | modulo swaps | most-grown group |
|---|---|---|---|---|
| released | 3 | 0.994 (min 0.990) | 0.994 (min 0.990) | same: [0, 0, 0] |
| fixed | 3 | 0.993 (min 0.990) | 0.993 (min 0.990) | same: [0, 0, 0] |
| off | 3 | 0.939 (min 0.911) | 0.939 (min 0.911) | same: [1, 1, 1] |
| random | 3 | 0.974 (min 0.965) | 0.974 (min 0.965) | same: [0, 0, 0] |
| cost | 3 | 0.993 (min 0.990) | 0.993 (min 0.990) | same: [0, 0, 0] |


## Notes (not generated by eval_ablations.py)

- **MobileNetV2/CIFAR-100.** Its decision logs and checkpoints are kept outside the repo, so the growth-mechanics and stability tables are absent for it. Computed from those logs:
  - discovery stability (mean pairwise cosine of log2 width ratios; this architecture has no cost-free swaps): released 0.968 (min 0.956), off 0.986 (min 0.985), nobank 0.949 (min 0.921);
  - nobank vs off at the same seed: 0.97–0.99, so the bank-free online gap (−0.66) is not an allocation difference;
  - growth fired 1–2 times per released run, against ~1,250 removals.
- **C2 of the OTOv2 and bank-free widths** was retrained from the width specs in `results/c2_specs/` (`scripts/make_c2_specs.py`, then `scripts/run_c2_from.py --specs`). On ResNet-18, bank-free and growth-off discover nearly the same widths (same-seed cosine 0.98–0.996), yet their C2 differ by −0.43 ± 0.31. Paired C2 differences of that size are within run-to-run noise.
- **Mis-allocated start (ResNet-18).**
  - Setup: the start widths come from `scripts/make_misalloc_widths.py`: stage 1 at 16, stage 2 at 32, stage 3 unchanged and stage 4 at 541 channels, for 11,243,805 params (dense: 11,220,132). The target is 85% of the dense count. `misalloc_static` is the start trained as is.
  - Growth: in every growth run, all births (242–245) went to group 1 (`layer1.0.conv1`, 290 params per channel at the start, one of the two cheapest groups), which ended at 177–188 channels.
  - Every arm kept the stage-1 trunk (group 4) at 16 and stage 2 at 32. Removals fell almost entirely on groups 18 and 19 (`layer4.1.conv1` and the stage-4 trunk).
  - Widths, births and removals per run are in `results/misalloc/summary_resnet18_cifar100.json`; the logs and checkpoints are kept outside the repo.
