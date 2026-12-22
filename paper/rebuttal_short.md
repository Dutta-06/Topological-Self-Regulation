## General response

Thank you all. A revised PDF is uploaded with the presentation fixes. The new experiments are below.

**What holds up**

- **Stable.** We reran discovery with 3 seeds on ResNet-18, VGG-16-BN and MobileNetV2. The discovered widths agree across seeds (cosine 0.99 / 0.99 / 0.97).
- **Robust.** Eight hyperparameter changes move accuracy by −0.12 to +0.22, about the dense model's own seed noise.
- **Competitive.** At the same parameter count, TSR is level with OTOv2 (ICLR 2023): +0.34 / +0.10. Retrained from scratch, our widths do at least as well.
- **Allocation matters.** A ResNet-18 mis-allocated at full size loses 2.6 points. TSR's allocation beats ℓ1 pruning retrained from scratch (+0.49 on average, 7 of 10 cells).

**Growth**

We ran the ablation Reviewer ARtm asked for, with 3 seeds. It confirmed the concern that growth adds little, so we now present growth as optional. Growth on minus growth off, last-epoch top-1:

| | Online | Retrained (C2) |
|---|---|---|
| ResNet-18 | +0.37 (3/3) | +0.01 |
| VGG-16-BN | 0.00 | −0.10 |
| MobileNetV2 | +0.05 | +0.36 |

This does not weaken the method:

- The allocation's value comes from the budgeted controller. With growth off, it retrains just as well.
- Growth still improves the online ResNet-18 model (+0.37, 3/3).
- Without growth, TSR drops its candidate bank and becomes cheaper (see Cost).

**Cost**

- In FLOPs, online TSR is cheaper than prune + fine-tune: 0.90–1.22× vs 1.23–1.35× the dense model.
- Wall-clock is slower (1.52–1.60× vs 1.39×). The reason is kernel tiling from the 4 dormant candidate channels at each layer, not the controller's computation: going from 64 to 68 channels costs +67% time for +13% FLOPs.
- With growth optional, the bank can go. TSR then costs 1.14–1.17×, below fine-tuned pruning and OTOv2 (1.17–1.24×).

**Disclosure.** The released controller prunes before it grows in an exchange, so 40% of births opened in a random direction. Fixing the order does not raise accuracy.

**Corrections.** Five incomplete vision cells are removed, and every statistic is recomputed over the 11 complete ones. The forecasting mean row, the candidate-bank cost (5–10% of compute, not 2%) and the seed-spread statements are corrected.

---

## Response to Reviewer pqTd

Thank you. First, four corrections.

- **TSR is not NAS.** The skeleton is fixed. Only channel counts change, under a parameter budget.
- **It is not limited to the first T steps.** Edits run every 100 steps for the whole run; the last is at step 38,900 (Fig. 2c). Only the budget ceiling is annealed early.
- **Condition (N) works the other way.** It forbids editing axes that LayerNorm or GroupNorm normalize, because a new channel would shift their statistics. Your reading of (R) is right.
- **Fig. 2 is real data:** one measured run at four moments.

**Novelty.** We agree Taylor saliency and GradMax-style growth signals are known. The paper cites both and does not claim them, and growth is now optional (general response). The contribution is:

1. **A coupling calculus.** Exact edits in both directions across residual, depthwise, normalization and optimizer state. DepGraph covers removal only.
2. **A budgeted controller.** Its allocation is stable (cosine 0.97–0.99) and matches OTOv2.
3. **A protocol.** Retraining from scratch and random widths separate the allocation from the training path.

Reviewer ARtm lists (1) and (3) as the paper's critical strengths.

**[1]** is now cited, thank you. It decides edits by Monte Carlo tree search; TSR reads them from the gradient under one budget.

**Recent work.** We added OTOv2 (and ran it), Isomorphic Pruning (ECCV 2024), Yuan et al. (NeurIPS 2023) and [1].

**Clarity.** Most of these terms are defined where they are used:

- **Section 3's opening** is a roadmap. Fig. 1's caption, beside it, names the groups, the tests and the two signals.
- **Conditions (N) and (R)** are defined in the sentences right after they are introduced.
- **Sensitivity** is the loss gradient at a channel's outgoing weights, its port (Sec. 1). Eq. 4, the first equation of Sec. 4, formalizes it.
- **The port and 𝒰_s** are defined in the sentence that uses them. 𝒰_s is every place one port weight is used.
- **b, ρ_b and m_b** are defined where they appear. b is each place a group's index appears (layer input or output, norm buffer, optimizer state). m_b > 1 when one channel spans several positions. M in Fig. 1 is the number of groups.

Two points are fair, and the revision fixes them. **B**, the budget (a parameter count), is now named right after Eq. 1. **Admissible widths** get a sentence: 𝒮 indexes the editable groups, n holds their current widths, and 𝒩 is the set of allowed width vectors. The duplicate (N)/(R) paragraph is removed.

---

## Response to Reviewer ARtm

Thank you. Every analysis you asked for is now run.

**Q1: growth off and random growth.** Done, with the same schedule, budget and framework, over 3 seeds. The table is in the general response.

- **Growth.** The ablation confirmed your concern, and we now present growth as optional. This does not weaken the method: the allocation retrains just as well with growth off, growth still helps the online ResNet-18 model (+0.37, 3/3), and dropping it removes the candidate bank, which makes TSR cheaper (Q2).
- **It is not compression.** At the same size, a different allocation gives a different accuracy:
  - The submission already separates the two: matched-count pruning includes a from-scratch arm, and forecasting has a random-width control.
  - A ResNet-18 mis-allocated at full size loses 2.6 points.
  - At 85%, growth-off TSR retrains to −0.22 / −0.19 from dense. ℓ1 pruning from scratch reaches −1.48 / −0.37.
  - In forecasting it beats random widths in 8 of 8 cells.

**Q2: cost.** Measured separately, as a multiple of the dense model:

| | FLOPs | Wall-clock (T4), ResNet-18 / VGG |
|---|---|---|
| Online TSR | 0.90–1.22 | 1.60 / 1.52 |
| Prune + fine-tune | 1.23–1.35 | 1.39 / 1.39 |
| C2 (retrain) | 1.70–2.70 | |
| TSR without the bank | | 1.14 / 1.17 |
| OTOv2 | | 1.17 / 1.24 |

- In FLOPs, online TSR beats fine-tuned pruning in all 6 measured cells.
- Wall-clock is slower. The reason is kernel tiling from the 4 dormant candidate channels, not the controller's computation: they make every width irregular, and 64→68 channels costs +67% time for +13% FLOPs.
- With growth optional, the bank can go, and TSR is then the cheapest. On MobileNetV2 that costs 0.66 points.
- We drop the epoch-count framing. If a trained dense model already exists, fine-tuned pruning is cheaper.

**W2, appendix.** We respectfully see this differently. The appendix opens with a table of contents, and every section is cited from the main-text claim it supports. It holds proofs and per-cell detail; each claim and its evidence are stated in the main text.

**W3, theory gap.** The main text already states it, in Secs. 1, 4, 5 and 9. Reviewer JeBm lists this as a strength.

**W4, sensitivity.** The method is robust to its settings. We changed one setting at a time from the published values (H̃ = 1, k = 4, K = 100, α = 0.5) on ResNet-18 / CIFAR-100. Similarity is the cosine between each run's widths and the centre run's.

| Setting | Top-1 | Δ | Births | Similarity |
|---|---|---|---|---|
| centre | 77.40 | | 261 | 1.00 |
| H̃ = 0.1 | 77.28 | −0.12 | 250 | 0.94 |
| H̃ = 10 | 77.62 | +0.22 | 199 | 0.98 |
| k = 2 | 77.59 | +0.19 | 265 | 0.99 |
| k = 8 | 77.46 | +0.06 | 257 | 1.00 |
| K = 50 | 77.55 | +0.15 | 611 | 1.00 |
| K = 200 | 77.55 | +0.15 | 0 | 0.30 |
| α = 0.3 | 77.31 | −0.09 | 271 | 0.99 |
| α = 0.7 | 77.44 | +0.04 | 223 | 0.98 |

- Every change stays within −0.12 to +0.22, the size of the dense model's own seed noise (0.20).
- Seven of the eight give the same allocation.
- At K = 200 no growth cleared its cost, so the run was removal-only, at the same accuracy.

**W5, LayerNorm.** This is a real limit, stated in the paper, and it is a theorem, not a bug: a new channel under LayerNorm cannot stay silent. d_model is one width shared by every block, so it sets overall size, not allocation. The per-block FFN widths (½ to ⅔ of each block's weights) are editable.

**W6, seeds.** The submission had repeats: MobileNetV2 Ref and C2, and the full Weather pipeline. New: discovery rerun, 3 seeds per arm.

**W7, recent methods.** The paper already had 5 pruning baselines, including DepGraph. New: OTOv2 (ICLR 2023) at the same count, 3 seeds:

| | TSR | TSR without the bank | OTOv2 |
|---|---|---|---|
| ResNet-18 | 77.55 | 77.35 | 77.20 |
| VGG-16-BN | 73.27 | 73.46 | 73.18 |

The three are level within noise. Retrained, TSR's widths do at least as well.

---

## Response to Reviewer JeBm

Thank you.

**Do the seed repeats rerun discovery?** In the submission, vision did not (it retrained fixed widths) and forecasting did. The paper now says so.

New: discovery rerun with 3 seeds.

| | Similarity across seeds | Retrained (C2) | Dense |
|---|---|---|---|
| ResNet-18 | 0.993 | 77.42 | 77.63 |
| VGG-16-BN | 0.994 | 73.18 | 73.46 |
| MobileNetV2 | 0.968 | 67.59 | 68.08 |

- The same layers change in every seed. For example, VGG widens its first convolution 2.6–3.8× and shrinks the same five late ones.
- The allocation is stable across hyperparameters too (≥ 0.94 in 7 of 8 settings).

**Advantage over other allocations.** It is clear against ℓ1 pruning (+0.49, 7 of 10 cells) and random widths (8 of 8). Against OTOv2 it is level, and we now claim parity there.

**Growth.** With growth off, the allocation retrains just as well, so we credit the budgeted controller and now present growth as optional.
