# ICLR 2027 rebuttal: draft (slots filled, version B)

**Notes for the authors (delete this block before posting).**

- Every number below comes from a finished run:
  - ablation: `reports/ABLATIONS.md` (`scripts/eval_ablations.py --metric final`);
  - sensitivity: `reports/SENSITIVITY.md`;
  - compute: `reports/TRAINING_COMPUTE.md`;
  - wall-clock: `results/bench/bench_*_t4.json` (`scripts/bench_step_time.py`, one T4), plus the end-to-end epoch times (`train_seconds`) of the T4 runs in `results/ablations/*/*.json`.
- Accuracies are last-epoch top-1 on CIFAR-100. CIFAR's validation split is its test split, so the last epoch is the selection-free figure.
- **Where the new results live (your rule): experiments that change the work are presented in the rebuttal only.** The paper (`paper/main.tex`) is the first rebuttal revision with the **submitted abstract verbatim**, plus neutral related-work citations (OTOv2, Isomorphic Pruning, Yuan et al. 2023) and a sentence stating what the vision seed repeats cover. The growth ablation, stability, sensitivity, wall-clock, OTOv2 (online and C2), bank-free, dense-budget, MobileNetV2 and mis-allocated-start results appear only below, and nothing below claims the PDF contains them. Mis-allocated start: `results/misalloc/summary_resnet18_cifar100.json`; MobileNetV2 stability was computed from logs kept outside the repo.
- Upload the revised PDF (corrections and presentation fixes) before posting.
- **Removed because nothing backs them:** SRigL (not run), the appendix map (not built), "further 2024–26 related work" (not added). Re-add any of them only if it gets done.
- OpenReview caps a comment at 5,000 characters. Each `##` section is one comment; R1 and R2 are each split in two.

---

## General response (to all reviewers)

We thank the reviewers for careful and specific reviews. They led to new experiments, a measured account of training cost, several corrections, and a **revised PDF, now uploaded**.

**1. What the new experiments support** (JeBm, ARtm W4, ARtm W6)

We reran discovery itself, not only retraining, with 3 seeds on ResNet-18, VGG-16-BN and MobileNetV2, CIFAR-100, at 85% of the dense count.

- **The allocation is reproducible.** Across seeds, the exported width vectors have a mean pairwise cosine similarity of 0.99 (ResNet-18, VGG-16-BN) and 0.97 (MobileNetV2). The same groups change every time (for ResNet-18, counting its two cost-identical stage-1 blocks as one).
- **It is robust to the controller's settings.** Eight one-at-a-time changes of H̃, k, K and α move online top-1 by −0.12 to +0.22 points. Seven of the eight export the same allocation (similarity ≥ 0.94).
- **It matches the closest one-run method.** OTOv2 (ICLR 2023), run at the same count: TSR leads by +0.34 / +0.10 points, its bank-free form (item 3) by +0.14 / +0.28, within noise. Retrained from scratch, TSR's widths do at least as well as OTOv2's (ARtm, W7).
- **It retrains close to the dense model at 85% of its parameters.** C2 − Ref is −0.20 ± 0.58 (ResNet-18), −0.28 ± 0.25 (VGG-16-BN) and −0.49 ± 0.45 (MobileNetV2) over three seeds. Over the 11 vision cells the median is −0.21.

**2. What they do not support: gradient-directed growth** (ARtm Q1, pqTd, JeBm)

We ran the ablation Reviewer ARtm asked for, on the same 3 seeds, with the same schedule, budget and candidate bank. The arms are:

- (a) the published controller;
- (b) growth disabled;
- (c) growth in a random group;
- (d) growth in the cheapest group;
- (e) growth before removal (item 4).

Paired same-seed differences, last-epoch top-1 (seeds where the first arm wins):

| | R18 online | R18 C2 | VGG online | VGG C2 |
|---|---|---|---|---|
| (a)−(b) | +0.37 ± 0.15 (3/3) | +0.01 ± 0.59 | 0.00 ± 0.20 | −0.10 ± 0.19 |
| (e)−(c) | −0.11 ± 0.17 | | +0.05 ± 0.21 | |
| (e)−(d) | +0.06 ± 0.10 | | identical runs | |
| (e)−(a) | −0.25 ± 0.15 (0/3) | −0.17 ± 0.34 | −0.09 ± 0.16 | −0.01 ± 0.02 |

**What this shows.** Growth does not produce a better allocation, and the gradient picks growth sites no better than chance or cost. Growth's one effect is online, on ResNet-18: +0.37, on all three seeds. Even at a budget equal to the dense count, where only growth can move capacity, the reallocated network retrains no better than the dense widths (ResNet-18 −0.21 ± 0.30, VGG-16-BN −0.07 ± 0.18), and growth does not repair a deliberately mis-allocated start (ARtm, Q1).

**Why TSR is still reallocation, not compression.** At the same count, TSR's allocation retrains better than magnitude pruning from scratch (+0.49 on average over 10 cells), and on both ablation cells so does the growth-off allocation. In forecasting it beats random widths in 8/8 cells. What matters is where the remaining capacity sits, not whether capacity is also added.

**3. Training cost** (ARtm Q2)

FLOPs (replayed from every run's log, dormant candidates included), as a multiple of the dense reference: online 0.90–1.22; prune + 40-epoch fine-tune 1.23–1.35; C2 1.70–2.70. Online uses the fewest FLOPs of the pipelines that deliver the smaller model (six measured cells).

In wall-clock the order changes; we report it as measured (each arm's step timed on one T4):

| | ResNet-18 | VGG-16-BN |
|---|---|---|
| Online TSR | 1.60 | 1.52 |
| Prune + fine-tune | 1.39 | 1.39 |
| Prune + retrain from scratch | 1.97 | 1.97 |
| OTOv2 | 1.17 | 1.24 |
| **Bank-free TSR** | **1.14** | **1.17** |

The gap to FLOPs is kernel tiling at irregular widths (64→68 channels: +67% time for +13% FLOPs), and most of it comes from the dormant candidate bank, which serves growth alone. Since growth does not pay when the budget shrinks (item 2), TSR can run without it there: bank-free TSR is cheaper than fine-tuned pruning and OTOv2, at OTOv2's accuracy (ARtm, W7). On MobileNetV2 it trails TSR with its bank by 0.66, so it is an option, not the default.

**4. A defect we found and disclose.** The published controller applies an exchange's removal before its growth; the removal drops the gradients a birth needs, so 40% of archived births (1,512/3,801, mostly ResNet-18) opened in a random direction instead of along the measured gradient. Arm (e) grows first and does not raise accuracy (row (e)−(a)), so the published results do not depend on it.

**5. Corrections and presentation**

- **Five incomplete vision cells are removed**, and every statistic is recomputed over the 11 complete ones.
- **Forecasting mean row** (wrongly included TSMixer/Electricity), **candidate-bank cost** (5–10% of compute, not 2%) and **seed-spread statements** are corrected.
- **Presentation.** Section 3 and Related Work are rewritten, and B and the admissible widths are now named where first used.

---

## Response to Reviewer pqTd (1/2)

Thank you for the detailed reading. Most terms you ask about are defined at or just after their first use, but tersely; the revised PDF defines each before use (part 2). First, three points where the review's reading differs from the text; then the novelty concern, which you rightly call the most important.

**What TSR is, and is not.**

- **It is not NAS.** The skeleton, operators and connectivity are fixed. TSR changes only how many channels each existing coupling group has, under a parameter budget. It is closer to resource-constrained width allocation, such as MorphNet, than to architecture search.
- **It is not limited to the first T steps.** Edits happen throughout training, every 100 steps. Only the budget ceiling B(t) is annealed, over the first half of training; in the case study the last edit is at step 38,900 of 39,000 (Fig. 2c).
- **Condition (N) works the opposite way.** It forbids editing any axis that LayerNorm or GroupNorm normalizes jointly: appending a channel there shifts the shared statistics, so a silent candidate cannot stay silent. Per-channel BatchNorm and InstanceNorm satisfy it. Your reading of Condition (R) is right: the width must fit hard-coded reshapes such as attention-head splits.

**Novelty.** We agree that neither signal is new, and the paper cites both: Taylor saliency (Molchanov et al., 2017) and the gradient at a silent unit (GradMax, Evci et al., 2022). We do not claim them. Our new ablation tests the remaining claim, and on these backbones reading growth from the gradient does not improve the allocation either (general response, item 2), so we now present growth as optional. The contribution is what makes budgeted width changes exact and testable on real backbones:

1. **A coupling calculus.** It edits whole coupled channel groups in both directions across residual trunks, depthwise stacks, normalization state and optimizer moments, and counts the deployed parameters exactly. DepGraph (CVPR 2023) covers removal only.
2. **A budgeted in-training controller.** Its allocation is reproducible across seeds (cosine 0.97–0.99) and settings, retrains to within 0.2–0.5 points of the dense model at 85% of the count, and matches OTOv2 (ICLR 2023) at the same count.
3. **A controlled protocol.** Retraining the discovered widths from scratch (C2) and random-width controls separate the value of an allocation from the run that found it. This is what exposed the growth result; evaluating only the final model cannot.

Reviewer ARtm lists (1) and (3) as the paper's critical strengths. The protocol also shows that the allocation is not incidental: a ResNet-18 mis-allocated at the full dense count loses 2.6 points, while TSR's allocation at 85% of the count stays within 0.2–0.3 of dense. The new experiments also add a controlled negative result for gradient-read growth at matched budgets, with its mechanism: the per-parameter score favours the cheapest groups, so growth cannot repair a starved trunk (ARtm, Q1).

**[1] Świderski & Jastrzębska (2025)** is now cited; thank you for the pointer. It grows and shrinks networks during training, with structural decisions guided by Monte Carlo tree search. TSR reads its edits from the task gradient under one shared budget, and edits coupled channel groups in residual, depthwise and transformer feed-forward blocks, including optimizer state.

**Recent work.** The related work already covered SRigL and BilevelPruning (2024) and DepGraph (2023), which we run as a baseline at the matched count. It now adds OTOv2 (ICLR 2023), which we also ran at our count (TSR is level with it; ARtm, W7), Isomorphic Pruning (ECCV 2024), incremental growth with variance transfer (NeurIPS 2023), and [1].

---

## Response to Reviewer pqTd (2/2)

**Presentation, point by point.** Each item you raise is changed in the revised PDF.

- **Section 3's opening sentence** was a roadmap whose terms Figure 1's caption names; it is replaced by a paragraph that defines them before use: the coupling group (channels whose indices must change together); the four admissibility tests (a producer and a consumer, Condition (N), Condition (R), not task-fixed); candidates and incumbents; the two signals; and the per-channel cost κ.
- **𝒮 and admissible widths.** In Figure 1, M counts all coupling groups G₁…G_M. 𝒮 indexes the editable ones, and **n** holds their current widths, which change during training. 𝒩 is the set of width vectors the architecture accepts: each width at or above its floor and consistent with the admissibility tests.
- **B** is the budget, a prescribed parameter count, now defined right after Eq. (1).
- **b, ρ_b and m_b** are unrelated to M. ρ_b and m_b were defined in the sentence that uses them, and the revision now names b explicitly: b indexes each place a group's channel index occurs: a producer's output axis, a consumer's input axis, a normalization buffer, an optimizer moment. ρ_b maps the index to positions on that axis, and m_b > 1 covers a channel that occupies several positions, such as a flattened spatial block.
- **Conditions (N) and (R)** are this paper's names (for normalization and reshape), defined in the sentences that follow their introduction, with full treatment in the admissibility appendix; part 1 gives their meaning.
- **"Sensitivity"** is the loss gradient at a channel's outgoing weights, its port: introduced in Section 1 and formalized as Eq. (4), which opens Section 4. The revision now states it as Section 4's first sentence. 𝒰_s is defined in the sentence that uses it: the set of places one port coordinate is used; for a convolution, every spatial position.

**Figure 2 is not a schematic.** It draws one measured ResNet-18/CIFAR-100 run at four moments, each coupling group at its actual width: the stage-1 trunk loses 17 channels, one stage-1 inner convolution gains 101, and layer 4 gives up the most channels. The new 3-seed runs reproduce this allocation (cosine 0.99; JeBm response).

**Methodology.** The duplicated paragraph you point out is removed, replaced by the concrete list of layers left editable in each backbone. The bank size k and the averaging window K stay in the main text because they are the controller's settings; the new sensitivity sweep shows they move accuracy by at most 0.22 points (ARtm, W4).

**On soundness.** Since you rated it low, here is the new reliability evidence in one place: discovery rerun with 3 seeds on three backbones; an allocation stable across seeds and settings; parity with OTOv2 at the same count; cost measured in FLOPs and wall-clock; and an edit-order defect, disclosed and measured, whose fix does not raise accuracy (general response).

---

## Response to Reviewer ARtm (1/2)

Thank you for a precise review. In brief: on Q1 your concern about growth holds and we concede it, but the data reject the compression reading; Q2 is now measured in FLOPs and wall-clock. In part 2, W2 and W3 are addressed in the revised PDF, W4, W6 and W7 are answered with new runs, and W5 is a limitation we state and bound.

**Q1 / W1: reallocation vs compression.** We ran exactly the ablation you describe: schedule, budget and editing framework fixed; CIFAR-100; 3 seeds; discovery rerun per seed. Growth on minus growth off, last-epoch top-1:

| | Online | C2 (retrained) |
|---|---|---|
| ResNet-18 | +0.37 ± 0.15 (3/3) | +0.01 ± 0.59 |
| VGG-16-BN | 0.00 ± 0.20 | −0.10 ± 0.19 |
| MobileNetV2 | +0.05 ± 0.22 | +0.36 ± 0.30 (3/3) |

MobileNetV2 grows only 1–2 times per run, so its row is run-to-run variation. Gradient-chosen vs random growth site: −0.11 ± 0.17 (ResNet-18), +0.05 ± 0.21 (VGG-16-BN).

**On growth, you are right.** It does not produce a better allocation, and the gradient picks its site no better than chance: every gradient-directed run puts all of its births in one group, while random growth spreads them over 9–13 groups at the same accuracy. Even at a budget equal to the dense count, where only growth can move capacity, the reallocated network retrains no better than the dense widths (ResNet-18 −0.21 ± 0.30, VGG-16-BN −0.07 ± 0.18). Its one benefit is online, +0.37 on ResNet-18, and it vanishes when the widths are retrained; the online/C2 separation you list as a strength is what exposed this. We now present growth as optional. The coupling calculus you also list stays essential, since every removal edit relies on it.

**On compression, the data say otherwise.** If size alone mattered, allocations of equal size would retrain alike. They do not:

- ResNet-18 mis-allocated at the full dense count (stages 1–2 cut to 16 and 32 channels, stage 4 widened to 541) reaches 75.0 against 77.6: 2.6 points lost to allocation alone, with no reduction in size.
- At 85% of the count, the growth-off TSR allocation retrains to −0.22 / −0.19 from dense (ResNet-18 / VGG-16-BN), where ℓ1 pruning retrained from scratch reaches −1.48 / −0.37 (single-seed pruning runs). Over 10 cells, TSR's allocation leads ℓ1-from-scratch by +0.49 (7/10).
- In forecasting, it beats random widths of the same count in all 8 Electricity/Traffic cells.

So the gain is where the remaining capacity sits, chosen by budgeted removal; adding capacity contributes little.

**A limitation the ablation exposed.** Growth does not repair a bad allocation. From the mis-allocated start, TSR at 85% reaches 74.8–75.2 with or without growth (growth − off: −0.19 online, +0.15 retrained): the start's accuracy with 15% fewer parameters. Growth ranks groups by gradient per parameter, which favours cheap groups: all ≈245 births per run went to one of the two cheapest, a stage-1 inner convolution (16 → 177–188 channels); the 16-channel trunk that bounds it got none.

**Q2 / W8: training cost.** Online TSR and C2 are now costed separately, step by step, at the FLOPs actually computed, including the dormant candidates (5–10% of compute). As a multiple of the dense reference: online 0.90–1.22; prune + fine-tune 1.23–1.35; C2 1.70–2.70. **In FLOPs, online TSR is cheaper than fine-tuned pruning in all six measured cells**, by 1–27%. C2 is the costliest arm: it isolates the allocation and is not the economical route. We withdraw the epoch-count framing.

**In wall-clock, with its candidate bank, the order changes** (each arm's step timed on one T4): online TSR 1.60× (ResNet-18) and 1.52× (VGG-16-BN); fine-tuned pruning 1.39×; prune and retrain from scratch 1.97×. The cause is measured, and removable:

- **Kernel tiling, not controller arithmetic.** Faster sensing (bit-identical) saves only 3–5%. The 4 dormant candidates make every editable width irregular: widening a 64-channel convolution to 68 costs 67% more time for 13% more FLOPs. Pruned networks pay it too: 14–21% fewer FLOPs save 3% of the time.
- **The candidates serve growth alone**, which does not pay when the budget shrinks (Q1). **Bank-free TSR costs 1.14× / 1.17×**, below fine-tuned pruning (1.39×) and OTOv2 (1.17× / 1.24×) at the same accuracy (W7). End to end on ResNet-18, including sensing and every edit, it takes 0.87 h against 0.92 h for OTOv2. On MobileNetV2 it trails TSR with its bank by 0.66 ± 0.30, so it is an option, not the default.

If a trained dense model already exists, fine-tuned pruning is the cheaper route, and we say so.

---

## Response to Reviewer ARtm (2/2)

**W2: fragmented appendix.** We respectfully see this differently. The appendix opens with a table of contents, and every section is cited from the main-text claim it supports. It holds proofs and per-cell detail; each claim and its evidence are stated in the main text.

**W3: theory–practice gap.** The main text already said that the descent certificate belongs only to the calibrated variant (Secs. 1, 4, 5). What the controller relies on holds for it exactly: the silent embedding, the port derivative, and the consistency and exact accounting of coupled edits. Checking this exposed an edit-order defect, disclosed and measured (general response, item 4); fixing it does not raise accuracy.

**W4: hyperparameter sensitivity.** The method is robust to its settings. ResNet-18 / CIFAR-100, seed 42, online arm, one setting changed at a time from the published values (H̃ = 1, k = 4, K = 100, α = 0.5). Similarity compares each exported width vector with the centre's (cosine of log-width ratios, treating the two cost-identical stage-1 blocks as one).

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

Every setting lies within −0.12 to +0.22, the size of the dense model's own seed s.d. (0.20), and seven of eight export essentially the same allocation. At K = 200 no exchange cleared its cost, so the run was removal-only, at the same accuracy, consistent with Q1. The budget itself is swept in forecasting, from 0.95 down to each architecture's floor.

**W5: LayerNorm and attention.** A real limitation, stated in the paper, but narrower than it looks. First, it is a theorem, not an implementation gap: Condition (N) shows that a channel on an axis LayerNorm normalizes jointly cannot be grown silently. Second, that axis, d_model, is one coupling group spanning every block, because each residual addition ties it; it sets overall size, not how capacity is divided between blocks. The per-block choice lives in the feed-forward widths, which TSR edits: two-thirds (PatchTST) and half (iTransformer) of each block's weights in our configurations, with knees at 25–35% fewer parameters. Attention projections are excluded by head arithmetic; whole-head edits and a masked LayerNorm are future work.

**W6: single seed.** The submission already had repeats, poorly presented, and the revision states their scope: MobileNetV2 on both CIFARs (Ref and C2, 3 seeds) and all four Weather knees (full discovery, 3 seeds). The new experiments rerun discovery with 3 seeds per arm on ResNet-18 and VGG-16-BN, and for three arms on MobileNetV2. On ResNet-18 the seed s.d. is 0.13–0.26 online and 0.20–0.46 for C2. We no longer apply one backbone's noise floor to other cells.

**W7: recent pruning methods.** At the exact matched count, the paper runs five structured-pruning arms from released implementations: magnitude, BN scaling, first-order Taylor, DepGraph (CVPR 2023), and magnitude pruning retrained from scratch. **New: OTOv2 (ICLR 2023)**, the closest one-run relative, run from its official implementation (DHSPG) with the official CIFAR settings and our recipe, 3 seeds on both ablation backbones. DHSPG targets a fraction of groups, so at its partition step we set that fraction by exact counting (84.92–85.00% of the dense count; TSR 84.99%). Last-epoch top-1:

| | TSR | bank-free TSR | OTOv2 | TSR − OTOv2 | bank-free − OTOv2 |
|---|---|---|---|---|---|
| ResNet-18 | 77.55 | 77.35 | 77.20 | +0.34 ± 0.41 | +0.14 ± 0.26 |
| VGG-16-BN | 73.27 | 73.46 | 73.18 | +0.10 ± 0.71 | +0.28 ± 0.86 |

TSR matches it, slightly ahead on average but within the seed spread (2/3 seeds each). Retrained from scratch, TSR's widths do at least as well as OTOv2's: +0.44 / +0.42 (with / without growth) on ResNet-18, +0.15 / +0.25 on VGG-16-BN; the bank-free widths tie (0.00 / +0.06). OTOv2 is cheaper than TSR with its bank (0.92 vs 1.17 h on ResNet-18), but bank-free TSR is cheaper than OTOv2 (0.87 vs 0.92 h; 0.76 vs 0.82 h on VGG-16-BN). Isomorphic Pruning (ECCV 2024) is now discussed.

---

## Response to Reviewer JeBm

Thank you for the positive assessment and the precise question.

**Do the seed repetitions repeat discovery, or only retrain a fixed architecture?** In the submission it depended on the domain, and the paper did not say so clearly. The revision states it:

- **Vision:** the repeats retrained Ref and C2 at the seed-42 discovered widths. Discovery was not rerun, so that spread is training noise only.
- **Forecasting:** at each Weather knee the whole pipeline was rerun per seed, and each C2 was retrained from its own run's widths.

**To close the gap in vision, we reran discovery itself**, 3 seeds each, on ResNet-18, VGG-16-BN and MobileNetV2 (CIFAR-100, 85% of the dense count). Stability is the mean pairwise cosine similarity of the discovered log-width vectors (1 = identical):

| | Similarity across seeds | C2 top-1 | Dense Ref |
|---|---|---|---|
| ResNet-18 | 0.993 (min 0.991) | 77.42 ± 0.46 | 77.63 ± 0.20 |
| VGG-16-BN | 0.994 (min 0.990) | 73.18 ± 0.02 | 73.46 ± 0.26 |
| MobileNetV2 | 0.968 (min 0.956) | 67.59 ± 0.21 | 68.08 ± 0.25 |

- **What moves is nearly the same every time.** VGG-16-BN widens its first convolution 2.6–3.8× and shrinks the same five late convolutions in every seed.
- **ResNet-18** widens the inner convolution of one of its two stage-1 blocks by 2.4–2.8× and shrinks the stage-1 trunk and layer 4. Which block is widened varies with the seed; the two cost the same, so the measure treats them as interchangeable (without that, the cosine is 0.36).
- **MobileNetV2** is slightly less stable (0.968). Its online model, at 85% of the count, beats the dense reference by +0.54 ± 0.36 (3/3 seeds), while its C2 retrain trails it by 0.49.
- **The allocation is also stable across controller settings** (ARtm, W4: similarity ≥ 0.94 in seven of eight).

**On the advantage over other allocations**, which your summary rightly calls less clearly established, the new controls sharpen the picture:

- **Clear over magnitude pruning and random widths.** At the same count, TSR's allocation retrains better than ℓ1 pruning trained from scratch (+0.49 over 10 cells, ahead in 7), and in forecasting it beats random widths in all 8 Electricity/Traffic cells. Allocation is not a detail: a ResNet-18 mis-allocated at the full dense count loses 2.6 points.
- **Level with the strongest one-run method.** Against OTOv2 (ICLR 2023) at the same count, TSR is level online (+0.34 / +0.10, within the seed spread), and its widths retrain at least as well (ARtm, W7). We now claim parity there, not superiority.

**The ablation also qualifies the paper's claims**, in the spirit of the online/C2 separation you highlight. The same allocation quality is reached with growth disabled, so we credit it to the budgeted controller rather than to gradient-directed growth (general response, item 2). Checking the calibrated/released distinction you note exposed an edit-order defect, which we disclose and measure (general response, item 4).

---

## Confidential comment to the Area Chair: Reviewer pqTd (readers: ACs, SACs, PCs only)

Dear Area Chair,

We write privately about Reviewer pqTd's assessment. We take the presentation feedback seriously and have acted on it in the revised PDF, but we ask that the review's weight reflect what it contains. Line numbers and appendix letters refer to the submitted version.

Six of the nine "critical weaknesses" ask for the meaning of a term, and most are answered at or beside the line in question:

- Section 3's opening sentence (l.101–103) is a roadmap that ends "the rest of this section and Section 4 define its quantities in order"; Figure 1's caption beside it names all three (coupling groups found by union–find, the four admissibility tests, the two signals).
- Conditions (N) and (R) are defined in the sentences immediately following their introduction (l.152–157), with full treatment in §K.2–K.3. The reviewer's paraphrase ("the added channels can only affect LayerNorm or GroupNorm") inverts Condition (N): it excludes those normalizers precisely because a candidate would perturb them.
- "Sensitivity" is introduced as the loss gradient at a candidate's outgoing weights (l.37–40) and formalized as Eq. (4) directly under the Section 4 heading. The port v_c is defined at l.147–148, and U_s inside the sentence that uses it (l.166).
- ρ_b and m_b are defined where they appear (l.136–138; §H).

We concede that B in Eq. (1) was named only implicitly, that "admissible width" needed one more sentence, and that l.257–260 restated Conditions (N) and (R). The revised PDF fixes all three.

The review does not engage with the results. Every line reference stops at l.260. The experimental design (§6), the matched-count structured-pruning and random-allocation controls (Tables 1–2, §O–S), and the replay of a full discovery run from its archived decision log (Figure 2, §T) are not discussed. Figure 2 is described as "simply showing how networks are modified in common", but its caption states that it is replayed from one actual run and checked against the exported checkpoint (l.248–249). The review also calls TSR a NAS method applied during "the first T runs", whereas the paper holds the skeleton fixed (Secs. 1 and 3) and edits every 100 steps throughout training (Figure 1 caption; Figure 2c, step 38,900). It nonetheless assigns Soundness 1 ("significant concerns about soundness") without naming any proof, experiment or result it believes is wrong, at a self-reported confidence of 2 ("little or no direct research experience on this topic").

On novelty, the paper does not claim Taylor removal or gradient-guided growth as new. It cites Molchanov et al. and states that the incumbent signal recovers it (l.40, l.187), and it cites GradMax as the work it extends (l.66, §M). The summary reduces the removal rule to a first-order Taylor score; Eq. (6) and §D argue the opposite, that this term vanishes at stationarity and underestimates deletion damage, with an explicit counterexample. The stated contribution (l.41–43) is a common description of growth and removal under one budget, coupled to an index calculus that keeps edits valid across residual, depthwise, normalization and optimizer state; Reviewer ARtm independently lists that machinery as a critical strength. We thank the reviewer for [1] (Świderski & Jastrzębska, J. Comput. Sci., 2025), which the revision now cites; it selects edits by Monte Carlo tree search rather than from a gradient read at a silent embedding.

On recency, the point is fair, and the revision adds OTOv2 (ICLR 2023), which we also ran at our matched count, Isomorphic Pruning (ECCV 2024) and [1]. The review names no other recent method the evaluation omits.

We would be grateful if the AC weighed this review accordingly.

---

## Confidential comment to the Area Chair: Reviewer ARtm (readers: ACs, SACs, PCs only)

Dear Area Chair,

We found Reviewer ARtm's review constructive, and the rebuttal answers its substantive requests with new experiments: the growth-disabled and random-growth ablation it asks for, a hyperparameter sensitivity sweep, three-seed reruns of discovery, OTOv2 at the matched count, and training cost in FLOPs and wall-clock. We write privately about three items listed as critical weaknesses, and about the overall rating. Line numbers and appendix letters refer to the submitted version.

"The gap between theory and implementation … should be discussed in the main text rather than left to the appendix." The main text discusses it in five places:

- the introduction states that "that certificate belongs to the calibrated variant rather than to every practical edit" (l.43–46);
- §4 states that "the released controller does not evaluate this test" and that the three calibrated results do not transfer to the heuristic (l.201–211);
- §5 calls the removal score a ranking proxy, not a Hessian bound (l.277–279), and the exchange "a controller rule rather than a predicted loss change" (l.296–300);
- the Discussion restates it (l.461–463).

Reviewer JeBm lists this explicit separation as a critical strength.

"Appendix excessively fragmented." The appendix has a table of contents (p.15), and each section is referenced from the main-text claim it supports. This is a presentation preference, not a flaw in the work.

"Reallocation not disentangled from compression." The submission's design separates them: the vision table's right block prunes the same reference to the identical deployed count, including a from-scratch arm that §Q identifies as the one isolating allocation from size (l.2066–2069), and Table R.1 adds a random-allocation control at the same count in forecasting. The reviewer's second strength credits the retrain-from-scratch arm this comparison rests on. The rebuttal adds the growth ablation the reviewer requested: the allocation, not growth, carries the effect, and a deliberately mis-allocated network of the same size loses 2.6 points, so the effect is not reducible to size.

Rating. The review scores Soundness 2 ("minor or fixable concerns") and Informativeness 2, and lists two critical strengths, yet recommends clear rejection. By the reviewer's own scoring the concerns are fixable, and the analyses it asks for are now done; we believe the rating should reflect that.
