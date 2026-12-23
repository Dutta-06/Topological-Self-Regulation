# Topological Self-Regulation (TSR-X)

**Budgeted in-training channel-width reallocation on a fixed neural architecture skeleton.**

TSR-X keeps the operators and connectivity of a standard PyTorch model fixed and revises the width of each editable coupling group during training under a parameter (or additive cost) budget:

- **Coupling calculus (`tsrx/graph/`, `tsrx/edit/`):** Traces models with `torch.fx`, recovers coupled channel axes via union–find, applies exact by-index growth/removal across residual trunks, depthwise stacks, BatchNorm/InstanceNorm buffers, and optimizer moments, and counts deployed parameters directly from tensor shapes.
- **Silent candidate sensing & saliency (`tsrx/sense/`):** Attaches zero-port dormant candidate channels (`k` per group) so their incoming gradient leaves the current function unchanged while revealing outgoing sensitivity, paired with Taylor + activation-energy removal saliency on incumbents.
- **Two-regime budget controller (`tsrx/alloc/`):** Enforces feasibility when deployed parameters exceed an annealed ceiling `B(t)` and performs equimarginal grow/prune/exchange updates below it.

---

## Summary of Findings

This repository archives the manuscript, evaluation harnesses, corrected re-evaluations, and ICLR rebuttal ablations.

### Vision (85% parameter budget)
Across four architecture archetypes (`ResNet-18`, `VGG-16-BN`, `MobileNetV2`, `EfficientNet-B0`) and four datasets (`CIFAR-10`, `CIFAR-100`, `Tiny-ImageNet-200`, `ImageNet-100`):
- **11 complete cells** (`paper/main.tex`, Table 1): retraining the discovered widths from scratch (`C2`) sits at a median of **-0.21** top-1 points vs. the dense reference (**-0.28** online), beating $\ell_1$ pruning trained from scratch by **+0.49** points on average over the 10 pruned cells.
- **All 13 re-evaluated checkpoints** ([reports/CORRECTED_VISION_RESULTS.md](reports/CORRECTED_VISION_RESULTS.md)): median `C2 − Ref` is **-0.26** (2/13 positive), `TSR − Ref` is **-0.28** (4/13 positive), and `TSR − C2` is **-0.06** (5/13 positive).

### Time-Series Forecasting (horizon 96)
Across `TCN`, `PatchTST`, `iTransformer`, and `TSMixer` on `Weather`, `Electricity`, and `Traffic`:
- Sweeping the budget down to each model's **knee** (tightest budget whose retrained `C2` stays within 3% test MSE of dense) yields **17%–86%** parameter reductions.
- The discovered allocation beats a matched random-width control in **8/8** Electricity and Traffic cells.

### Rebuttal Ablations & Negative Result on Growth
From 3-seed discovery reruns on `CIFAR-100` ([reports/ABLATIONS.md](reports/ABLATIONS.md), [reports/SENSITIVITY.md](reports/SENSITIVITY.md), [reports/TRAINING_COMPUTE.md](reports/TRAINING_COMPUTE.md)):
- **Reproducible allocation:** mean pairwise cosine similarity of exported log-width vectors across seeds is **0.993** (`ResNet-18`, modulo cost-free block swaps), **0.994** (`VGG-16-BN`), and **0.968** (`MobileNetV2`).
- **Hyperparameter robustness:** eight one-at-a-time changes to `H_max`, `k`, `K`, and `alpha` move online top-1 on `ResNet-18 / CIFAR-100` by **-0.12 to +0.22** points; seven of eight export the same allocation (similarity ≥ 0.94).
- **Parity with OTOv2 (ICLR 2023) & bank-free wall-clock:** at the matched parameter count, bank-free removal-only TSR (`--growth off --k 0`) matches OTOv2 (`+0.14 ± 0.26` `ResNet-18`, `+0.28 ± 0.86` `VGG-16-BN`) at lower T4 wall-clock (**1.14× / 1.17×** vs. **1.17× / 1.24×** dense). In forward FLOPs, online TSR uses **0.90–1.22×** dense vs. **1.23–1.35×** for prune + fine-tune and **1.70–2.70×** for `C2`.
- **Gradient-directed growth does not improve the allocation under a shrinking budget:** disabling growth matches the published controller (`released − off` `C2`: `+0.01 ± 0.59` `ResNet-18`, `-0.10 ± 0.19` `VGG-16-BN`). Gradient-chosen growth performs no better than random or cheapest-group growth (`fixed − random`: `-0.11 ± 0.17` `ResNet-18`, `+0.05 ± 0.21` `VGG-16-BN`). Dividing by marginal parameter cost concentrates all births in a single cheapest group, and growth does not repair a deliberately mis-allocated start. (The published `prune_first` exchange order also dropped `.grad` on 40% of archived births; `--exchange-order grow_first` fixes this and does not raise accuracy.)

---

## Repository Structure

```text
tsrx/                # Core TSR-X engine
  graph/             # FX tracing, union-find coupling groups, bundles, admissibility
  edit/              # By-index pruning/materialization, optimizer-state reindexing, DepGraph
  sense/             # Silent candidate bank, port derivatives, Taylor + curvature saliency
  alloc/             # Parameter cost accounting, budget schedule, exchange controller
bench/               # Vision & forecasting training, C2/C3 controls, pruning & OTOv2 baselines
scripts/             # Re-evaluation, ablations, sensitivity, case studies, report generators
paper/               # Manuscript source (main.tex, bib) and rebuttal drafts
reports/             # Corrected results, ablation, sensitivity, and compute reports
results/             # Tracked JSON/JSONL/CSV results (checkpoints & raw logs ignored)
tests_tsrx/          # Invariant, architecture, transformer, time-series, and ablation tests
tests/               # Pipeline, edit, exchange, pruning-baseline, and legacy tests
tsr/                 # Archived early prototype (pre-TSR-X)
```

---

## Installation & Quick Start

```bash
pip install -e ".[dev]"
```

Run the three-arm vision protocol (`CIFAR-100`, `ResNet-18`, 85% parameter budget):

```bash
# 1. Dense static reference
python -m bench.train_reference --arch resnet18 --dataset cifar100 \
    --epochs 100 --out results/reference/resnet18_cifar100.pt

# 2. Online TSR-X discovery (default controller with candidate bank)
python -m bench.train_tsrx --arch resnet18 --dataset cifar100 \
    --epochs 100 --budget-ratio 0.85 --out results/tsrx/resnet18_cifar100.pt

# 2b. Bank-free removal-only TSR-X (no dormant candidate overhead)
python -m bench.train_tsrx --arch resnet18 --dataset cifar100 \
    --epochs 100 --budget-ratio 0.85 --growth off --k 0 \
    --out results/tsrx/resnet18_cifar100_nobank.pt

# 3. C2 static-matched control (retrain discovered widths from scratch)
python -m bench.train_static_matched \
    --tsrx-checkpoint results/tsrx/resnet18_cifar100.pt \
    --epochs 100 --out results/static_matched/resnet18_cifar100.pt
```

Run tests:

```bash
pytest
```

### Controls, budget sweep and calibrated growth (post-review experiments)

None of these change the released controller; each is opt-in.

```bash
# Uniform- and random-width controls at a matched count (specs are committed under results/sweep/specs)
python scripts/run_c2_from.py --specs results/sweep/specs/b85/*/*.json          # 85%, into results/ablations
python scripts/eval_ablations.py

# Budget sweep at 70 / 50 / 30%: bank-free TSR, OTOv2, l1 / Taylor from scratch, uniform, random
python scripts/run_budget_sweep.py --dry-run
python scripts/run_budget_sweep.py --gpus 0 1
python scripts/eval_budget_sweep.py --markdown reports/BUDGET_SWEEP.md

# Calibrated growth: births certified by loss changes measured on held-out batches,
# trained candidate features, newborn protection (tsrx/alloc/calibrated.py)
python -m bench.train_tsrx --arch resnet18 --dataset cifar100 --growth calibrated \
    --budget-ratio 0.85 --epochs 100 --out results/tsrx/resnet18_cifar100_calibrated.pt
python scripts/run_ablations.py --arms calibrated misalloc_calibrated --c2-arms calibrated misalloc_calibrated

# Budget-free: no parameter target. A unit is added when it confidently lowers loss on
# held-out training data and removed when the network is confidently no worse without it;
# the final size is an outcome. --price (loss per parameter) is optional and 0 by default.
python -m bench.train_tsrx --arch resnet18 --dataset cifar100 --growth free \
    --epochs 100 --out results/tsrx/resnet18_cifar100_free.pt
python scripts/make_width_controls.py --match results/ablations/*/free_s*.json   # controls at that size

# Recent baselines at a matched count: HESSO (2024; only_train_once 3.x, kept in third_party/oto3)
# and Isomorphic Pruning (ECCV 2024; torch-pruning), both through the sweep runner
pip install --target third_party/oto3 --no-deps only_train_once==3.0.1 && pip install onnx pydot graphviz
python scripts/run_budget_sweep.py --arms ref hesso isotaylor_scratch

# Before the long runs: one epoch of every driver, table and report on this machine (about 15 short jobs)
python scripts/preflight.py

# Everything above, in order, on one GPU (resumable)
CONC=4 bash scripts/run_resubmission.sh

# Forecasting: knees chosen on validation instead of test MSE
python -m analysis.paper_tables --knee-report
python -m analysis.paper_tables --knee-on val
```

---

## Key Documents & Reports

- Manuscript: [paper/main.tex](paper/main.tex)
- Rebuttal drafts: [paper/rebuttal_draft.md](paper/rebuttal_draft.md), [paper/rebuttal_short.md](paper/rebuttal_short.md)
- Corrected vision re-evaluation: [reports/CORRECTED_VISION_RESULTS.md](reports/CORRECTED_VISION_RESULTS.md)
- Growth ablations, OTOv2 & stability: [reports/ABLATIONS.md](reports/ABLATIONS.md)
- Hyperparameter sensitivity: [reports/SENSITIVITY.md](reports/SENSITIVITY.md)
- Training compute (FLOPs): [reports/TRAINING_COMPUTE.md](reports/TRAINING_COMPUTE.md)
- Decision gate for the resubmission, fixed before the results: [reports/GATE_CRITERIA.md](reports/GATE_CRITERIA.md) (`python scripts/gate_report.py`)
- ICML 2027 draft: [paper/icml2027/main.tex](paper/icml2027/main.tex)
