# Appendix case studies — ResNet-18 / CIFAR-100, VGG-16-BN / CIFAR-100

Ten appendix figures built from a single well-instrumented ResNet-18 discovery
run — eight charts and two worked diagrams of one edit — plus the five chart
figures repeated for a second baseline, VGG-16-BN on the same dataset (a plain
chain with no residual coupling). They **illustrate the mechanism** of those
runs. They are single-run artefacts and are not evidence of generality; every
caption below says so, and the figures should not be presented without that
qualification.

Both runs export the *best-validation* epoch, not the last one, so the
extractor verifies the checkpoint's widths against the replay at the last
update inside that epoch and records the export step in `case_summary.json`.
Figures that tally edits stop at the export step and say so; the width
trajectories show the whole log.

If space forces a cut, the four that carry the most per page are the budget
timeline, the architecture trajectory, the edit distribution, and the
representation chart: the controller over time, the architecture change reduced
to its one real degree of freedom, where the capacity went, and whether the
widths were being used.

The ResNet run: `--arch resnet18 --dataset cifar100 --budget-ratio 0.85 --k 4
--update-interval 100 --budget-end-frac 0.5 --seed 42`, 100 epochs, 39,000 steps,
389 structural updates carrying 447 decisions (192 pure removals, 122 pure
growths, 132 exchanges, 1 no-op); exported at epoch 95 (step 37,400), after
which the 15 remaining decisions net to no width change.

The VGG run: the same settings with `--arch vgg16_bn`, 389 structural updates
carrying 486 decisions (293 pure removals, 179 pure growths, 14 exchanges);
exported at epoch 94 (step 37,000), after which 19 decisions add 19 channels
to conv1.1 and remove one from conv5.2 without changing the exported model.

## Running

The case is chosen with `--case resnet18_cifar100` (default) or
`--case vgg16bn_cifar100`; the registry is `case_specs.py`. Each case's
products live in their own directory (`results/case_study/` for ResNet,
`results/case_study/vgg16bn_cifar100/` for VGG) and figures carry the case in
their filename.

```bash
python scripts/case_study/extract_case.py --case resnet18_cifar100   # must run first
python scripts/case_study/extract_case.py --case vgg16bn_cifar100    # (or the two
                                                                     #  extract_*_case.py wrappers)

# main-paper figure (Figure 1): layers as bars at four moments, changes in red/blue
python scripts/case_study/plot_case_network_phases.py

# appendix charts, available for both cases
python scripts/case_study/plot_case_architecture_trajectory.py     [--case NAME]
python scripts/case_study/plot_case_edit_distribution.py           [--case NAME]
python scripts/case_study/plot_case_signal_dynamics.py             [--case NAME]
python scripts/case_study/plot_case_score_cost_relationship.py     [--case NAME]
python scripts/case_study/plot_case_representation_similarity.py   [--case NAME]  # 3 forward passes

# the paper's appendix figures: one panel per figure, ResNet left, VGG right
python scripts/case_study/plot_case_pairs.py                       # 11 figures, appendix_pair_*.jpg

# ResNet only
python scripts/case_study/plot_case_budget_timeline.py
python scripts/case_study/plot_case_width_trajectories.py
python scripts/case_study/plot_case_width_evolution.py            # heatmap view
python scripts/case_study/plot_case_exchange_anatomy.py           # worked single-edit diagrams
python scripts/case_study/render_case_coupling_footprint.py
```

`plot_case_pairs.py` is what `paper/main.tex` includes (`app:case-studies`):
each of the five charts is split into its panels (trajectory into three,
representation into two, the rest into two) and each panel is drawn for both
baselines in one figure, sharing the y-scale where a shared scale is meaningful
(scores, CKA, dimensionality). The single-case scripts above are the drawing
code it imports, and remain useful for proofreading one run at full size.

`plot_case_representation_similarity.py` caches its measurements to the case's
`case_representation.json`; re-run it with `--recompute` to redo the forward
passes. It checks each rebuilt arm's top-1 against the accuracy its own
checkpoint records and aborts on a mismatch, so a mis-stripped candidate bank
cannot quietly produce plausible-looking features. The probe points per case
are `probe_stages` in `case_specs.py`.

Set `TSRX_FIG_PREVIEW=<dir>` to also emit PNGs for proofreading. Figures are
written to `paper/figures/` as 300 dpi JPGs.

## Inputs

| file | role |
|---|---|
| `results/tsrx/resnet18_cifar100_two_regime.pt` | discovered widths, run args, online top-1 |
| `results/tsrx/resnet18_cifar100_two_regime_decisions.jsonl` | the 447 decisions |
| `results/reference/resnet18_cifar100_stem.pt` | dense reference arm, 77.90% |
| `results/static_matched/resnet18_cifar100_two_regime.pt` | C2 arm, 77.62% |

`results/reference/resnet18_cifar100.pt` is **not** used: it is a stale epoch-1
abort with an ImageNet 7×7 stem at 22.31% top-1. The extractor selects the
reference by inspecting `conv1.weight`'s kernel size against the run's
`cifar_stem` argument and raises if neither candidate matches, rather than
trusting a filename.

VGG-16-BN / CIFAR-100:

| file | role |
|---|---|
| `results/tsrx/vgg16bn_cifar100_two_regime.pt` | discovered widths, run args, online top-1 (73.39%) |
| `results/tsrx/vgg16bn_cifar100_two_regime_decisions.jsonl` | the 486 decisions |
| `results/reference/vgg16bn_cifar100.pt` | dense reference arm, 73.36%, accepted only if stamped `complete` |
| `results/static_matched/vgg16bn_cifar100_two_regime.pt` | C2 arm, 73.34% |

## What the extractor guarantees

`extract_case.py` refuses to emit anything unless all of the following hold,
and every figure reads only its outputs:

- tap ids rediscovered from a freshly built ResNet-18 match the checkpoint's;
- every parameter tensor is covered by some coupling group;
- an exact analytic `C(n)` (Eq. 26) reproduces the logged `deployed_before`
  **and** `deployed_after` at all 389 updates;
- `budget_at(...)` reproduces all 447 logged `budget_at_t` values;
- every logged `details.size` equals the replayed width, and every removal index
  is inside its group;
- replayed widths at the last update inside the exported (best-validation)
  epoch equal `discovered_widths`, and the checkpoint's tensor shapes equal
  those widths plus `k=4` dormant candidates.

Full numbers land in each case's `case_audit.txt`.

## Draft captions

Trim to taste; the qualifier in each first or last sentence should stay.

**`appendix_resnet_cifar100_budget_timeline.jpg`**
> Budget tracking and structural events for one TSR discovery run (ResNet-18,
> CIFAR-100, single seed). (A) The deployed parameter count follows the annealed
> ceiling $B(t)$ down to the 85% target; the inset shows that it does so by
> overshooting and repairing within a few thousand parameters, not monotonically.
> Shaded spans are updates that entered the feasibility regime. (B) Every one of
> the 447 logged decisions. (C) Cumulative counts. Forced feasibility removals
> dominate the anneal; after the ceiling settles at step 19,500 the controller
> makes only growths and exchanges. This figure illustrates the controller's
> behaviour on one run and is not evidence about other runs or architectures.

**`appendix_resnet_cifar100_width_evolution.jpg`**
> Capacity migration across ResNet-18 during the same run, reconstructed by
> replaying the accepted edits and verified against the exported architecture.
> Colour is each coupling group's width relative to the dense reference, on a
> log-spaced diverging ramp capped at $\pm$0.5 in $\log_2$; the one group beyond
> the cap carries its value. Capacity leaves the stem/layer1 trunk ($64
> \rightarrow 47$) and the layer4 groups, and accumulates in layer1.1's inner
> width ($64 \rightarrow 165$). Six of the twelve editable groups end at their
> reference width. Single run; the allocation shown is this run's outcome, not a
> general prescription.

**`appendix_resnet_cifar100_exchange_example.jpg`**
> One accepted exchange, at step 3,000. (A) The promoted candidate at layer1.1's
> inner width and the incumbent removed from the layer4 trunk, with the scores
> the released controller actually compared. These are surrogate scores, not
> loss changes: the field the log calls `delta_loss_bound` is a surrogate
> difference and is not a certified bound for the released controller
> (App.~\ref{app:certified-exchange}). (B) The edit's parameter arithmetic. The
> controller projected $-12{,}856$ from pre-edit marginals while the exact
> deployed change was $-12{,}816$; the 40-parameter gap is dormant-candidate
> extent inside those marginals, as \cref{app:coupling-accounting} describes.

**`appendix_resnet_cifar100_edit_distribution.jpg`**
> Where the edits happened, by count (A) and by exact parameter movement (B),
> for the 432 decisions up to the exported checkpoint (step 37,400).
> The two panels disagree, which is the point: at the widths of the step-3,000
> exchange one channel costs 1,154 parameters at layer1.1 and 13,970 at the
> layer4 trunk, so event counts are not a proxy for capacity moved. All 239
> growth events target a single group, which is also its most-pruned site (138
> removals) — the controller repeatedly grows and re-prunes the same width,
> consistent with the absence of any newborn-protection interval in the
> released controller (App.~\ref{app:materialization}). Single run.

**`appendix_resnet_cifar100_coupling_footprint.jpg`**
> The tensors actually touched by the step-3,000 exchange, read from a rebuilt
> ResNet-18 at the widths the replay puts it at. Growing layer1.1's inner width
> moves three slots; removing one index from the layer4 trunk moves eleven,
> because a residual add has identified two block outputs and the downsample
> projection into one index set, and the classifier reads that same set. A
> count-only resize would keep every shape legal while pairing surviving
> activations with the wrong affine parameters and running statistics.

**`appendix_resnet_cifar100_width_trajectories.jpg`**
> Each editable coupling group's width over the discovery run, relative to the
> dense reference, on a shared log axis. Six of the twelve groups end where they
> started. The growth at layer1.1 is not monotone: it stalls and partly reverses
> between roughly steps 10,000 and 17,000, while the budget ceiling is still
> falling, and resumes once the ceiling settles. Single run.

**`appendix_resnet_cifar100_architecture_trajectory.jpg`**
> The architecture's own latent trajectory. Treating each structural update's
> width vector, in $\log_2$ relative to the dense reference, as a point in a
> 12-dimensional space and taking its principal components, 93.8% of the
> structural variance of this run lies along a single axis that loads
> $+0.94$ on layer1.1's inner width against $-0.30$ on the stem/layer1 trunk and
> $-0.13$ on the layer4 trunk. The discovery is, to first order, one transfer.
> (A) is the path in the first two components on equal axes, coloured by step;
> (C) shows the same dominant coordinate against time. The components describe
> this run's trajectory and are not a general basis.

**`appendix_resnet_cifar100_signal_dynamics.jpg`**
> The controller's surrogate signals over training, for accepted edits.
> The removal score falls about four orders of magnitude as the inner problem
> converges, which is why the released controller's pure-removal test is
> relative to each group's own median rather than an absolute floor: any fixed
> threshold is eventually crossed by every channel
> (\cref{eq:relativeprune}). The accepted growth-to-removal density ratio has a
> median of roughly 650 and widens rather than narrowing, so this run never
> approaches the equimarginal stability condition of
> \cref{thm:equimarginal} — it stops because training ends. Accepted edits
> only; single run.

**`appendix_resnet_cifar100_representation.jpg`**
> What the three arms represent, measured on 2,048 CIFAR-100 test images with
> spatial locations treated as samples. (A) Linear CKA, which is invariant to
> the width of the representations compared. (B) Effective dimensionality
> (participation ratio of the feature covariance spectrum) against the channels
> each arm allocates. Every stage uses far fewer dimensions than it is given —
> layer4.1's inner width spans about 20 dimensions across 512 channels — which
> is the empirical form of the redundancy the reduction exploits. The site this
> run grew is the exception in the other direction: tripling layer1.1's inner
> width added roughly one effective dimension. One seed per arm; the two matched
> arms share widths but not an initialisation, so CKA below 1 between them
> includes ordinary seed-to-seed variation.

**`appendix_resnet_cifar100_score_cost.jpg`**
> Surrogate score against exact parameter cost for the accepted edits of one
> run, raw (A) and per parameter (B). Each point is a window's selected
> candidate or incumbent — the argmax and argmin the log records — so this is
> not the distribution over the candidates and incumbents the controller
> considered. The two score types share an axis because Case C compares them
> directly; they remain surrogates in different units, not commensurable loss
> changes.

### VGG-16-BN / CIFAR-100

**`appendix_vgg16bn_cifar100_architecture_trajectory.jpg`**
> The architecture's latent trajectory for a plain chain. Treating each
> structural update's width vector (13 editable groups, $\log_2$ relative to
> the dense reference) as a point and taking its principal components, 97.9%
> of this run's structural variance lies on one axis that loads $+0.99$ on
> conv1.1 against small negative weights on the layer-5 and layer-4 convs. The
> path is two segments: while the ceiling falls the deep convs shed capacity
> with the first conv nearly still, and once the ceiling settles (step
> 19,500) the run moves in a straight line along conv1.1 alone. The filled
> marker is the exported (best-validation) architecture at step 37,000; the
> open one is the last logged update. Single run; the components describe this
> trajectory, not a general basis.

**`appendix_vgg16bn_cifar100_edit_distribution.jpg`**
> Where the edits happened, by count (A) and by exact parameter movement (B),
> for the 467 decisions up to the exported checkpoint. All 174 growth events
> target conv1.1, the cheapest site in the network — one channel there costs
> 606 parameters against 9,201 at conv5.1 — and it is the only site the
> controller ever grew. Removals concentrate in the five 512-wide convs of
> blocks 4 and 5 (conv5.1 alone loses 82 channels, 712k parameters), so the
> reduction is paid almost entirely at the deep end while the early width
> grows by 167 channels for 101k parameters. Single run.

**`appendix_vgg16bn_cifar100_signal_dynamics.jpg`**
> The controller's surrogate signals over training, for accepted edits. The
> removal score falls two decades while the ceiling is falling and then holds,
> which again is why the released controller's pure-removal test is relative
> to each group's own median rather than an absolute floor
> (\cref{eq:relativeprune}). Only 14 exchanges were accepted, at a median
> growth-to-removal density ratio of roughly 6,000, and the gap widens rather
> than closing: the run never approaches the equimarginal condition of
> \cref{thm:equimarginal}. Accepted edits only; single run.

**`appendix_vgg16bn_cifar100_representation.jpg`**
> What the three arms represent, measured on 2,048 CIFAR-100 test images with
> spatial locations treated as samples. (A) Linear CKA between arms; (B)
> effective dimensionality (participation ratio) against the channels
> allocated. Every probed stage uses a small fraction of its width — conv5.1
> spans about 18 dimensions across 512 channels — and the site this run grew
> is no exception: $3.6\times$ the channels at conv1.1 (64 $\rightarrow$ 231)
> moved its effective dimensionality by $-0.9$ to $+1.4$. The three arms are
> least alike at conv5.1, the most-pruned stage, but the reference-vs-C2 pair
> is as far apart there as the pairs involving the online arm, so that
> divergence is seed variation at least as much as it is pruning. One seed per
> arm; the two matched arms share widths but not an initialisation.

**`appendix_vgg16bn_cifar100_score_cost.jpg`**
> Surrogate score against exact parameter cost for the accepted edits of the
> VGG run, raw (A) and per parameter (B). The costs fall into two clusters an
> order of magnitude apart — the 606-parameter channels of conv1.1, where
> every growth lands, and the several-thousand-parameter channels of blocks 4
> and 5, where nearly every removal lands — which is the cost asymmetry the
> exchange rule ranks on. Each point is a window's selected candidate or
> incumbent, not the pool it was chosen from; the two score types remain
> surrogates in different units.
