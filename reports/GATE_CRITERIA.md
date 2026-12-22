# Decision gate: criteria fixed before the results

Fixed on 22 December 2026, in the commit that adds this file. At that commit the repository holds no
result from the budget sweep, the width controls, measured growth or the budget-free runs:
`python scripts/gate_report.py` shows every comparison below as PENDING.

Accepted as written by the project owner on 22 December 2026, in answer to whether to accept these
thresholds before looking at any sweep or growth result.

The gate is read on 5 January 2027. It decides which paper the experiments support. Nothing here may be
changed after a result it concerns has been seen (section 7).

## 1. What is being decided

| Branch | Condition | Paper |
|---|---|---|
| **A** | G3 confirmed | Method paper centred on measured growth |
| **B** | G3 not confirmed, G1 passes | Removal-led method, with the controlled finding that growth adds nothing. If G2 fails, the same paper framed as an analysis in which a baseline is ahead |
| **C** | Neither G1 nor G3 | Not an ICML submission as it stands |

## 2. Which runs count

- **Metric.** Final-epoch top-1 on CIFAR-100. No checkpoint selection.
- **Seeds.** 42, 43, 44. A comparison exists only when both arms have all three.
- **Pairing.** Every comparison is a set of same-seed differences, arm minus comparator.
- **Primary outcome.** The *retrained* network: a fresh network at the widths a method exports, trained under
  the shared recipe. The one-run network is reported but decides nothing, except in G2.
- **Not counted, to be rerun:** a run that ended above its budget; a control or retrained network more than 1%
  under its target count or any amount above it; a measured-growth run whose edits were not measured on the
  5,000-example hold-out.

## 3. The rule for one comparison

With three seeds:

- **WIN**: mean difference ≥ +0.5 points and all three seeds positive.
- **LOSS**: mean difference ≤ −0.5 points and all three seeds negative.
- **OPEN**: not a win or loss, but |mean| ≥ 0.25 with two of three seeds on that side.
- Anything else: **no difference shown**.

An OPEN comparison that could change the branch may be extended **once**, to seeds 45 and 46 for both arms.
With five seeds a WIN needs mean ≥ +0.5 and at least four seeds positive (LOSS is the mirror image). There
is no second extension.

Why 0.5 points: it is about twice the seed-to-seed standard deviation of a dense network here (0.20 to 0.26),
and it is what three seeds can resolve. In the finished 85% runs the standard deviation of a same-seed
difference between two arms has median 0.30 points and 90th percentile 0.53 (ResNet-18, retrained, 28 pairs).
Simulated at those noise levels, the rule behaves as follows.

| True difference | P(WIN), s.d. 0.30 | s.d. 0.45 | s.d. 0.60 |
|---|---|---|---|
| 0 (false win), three seeds | 0.2% | 2.3% | 5.2% |
| 0 (false win), with the one extension | 0.2% | 2.5% | 6.4% |
| 0.5, with the extension | 60% | 58% | 54% |
| 0.75, with the extension | 98% | 91% | 83% |
| 1.0, with the extension | 100% | 99% | 96% |

So the gate reliably detects differences of about 0.75 points and more. A true difference of exactly 0.5 is
found about half the time, and anything smaller will usually read as "no difference shown". That is a limit
of three seeds, accepted here in advance.

## 4. The three questions

**G1. Does TSR's allocation beat uniform widths?**
Comparison: removal-only TSR retrained, minus uniform widths retrained, at the same parameter count.
Cells: ResNet-18 and MobileNetV2 at 70%, 50% and 30% of the dense count (six cells).
*Passes* with at least two WINs, at least one of them at 50% or tighter, and no LOSS.
Under no true difference anywhere this passes by chance 0.01% to 2.9% of the time, depending on the noise.

**G2. Is TSR behind a one-run baseline?**
Comparison: removal-only TSR minus HESSO (six cells) and minus OTOv2 (ResNet-18, three cells), separately for
the one-run networks and for the retrained widths.
*Fails* if TSR has a LOSS against the same baseline in two or more cells of the same kind.
G2 does not change the branch; it changes how branch B may be framed.

**G3. Does measured growth help?**
Five comparisons of retrained accuracy:

| Regime | Growth arm | Comparator |
|---|---|---|
| ResNet-18, budget 85% | measured growth | removal only, same candidate bank |
| ResNet-18, budget at the dense count | measured growth | the dense network |
| ResNet-18, mis-allocated start, budget 85% | measured growth | removal only |
| ResNet-18, no budget | budget-free run | uniform widths at the size that run chose |
| MobileNetV2, no budget | budget-free run | uniform widths at the size that run chose |

*Provisional* when at least one is a WIN, none is a LOSS, and in the winning regime the growth runs made a
median of at least 10 confirmed births with at least half of all grown units still present at the end. A WIN
without those births is not attributed to growth.
*Confirmed* when that same comparison is still a WIN at five seeds (42 to 46). Five comparisons are five
chances of a false win, which is why one of them at three seeds is not enough; a win at three seeds that also
holds at five has a false-positive rate of 0.01% to 1.6% per comparison.
*Fails* if any of the five is a LOSS, or if all five are settled and none is a WIN.

## 5. Reported whatever the outcome

Every comparison of section 4, with its differences and seed counts; random widths against uniform; each
one-run network against its own retrained widths; how far into training each one-run network was still above
its budget; for the growth runs, births, where they landed, how long they survived, and the share of a
candidate's gradient that transferred to held-out data (`scripts/eval_growth_logs.py`).

## 6. Outside the gate

ResNet-50 on ImageNet-100 (one seed) and the forecasting experiments are reported descriptively. They can
support a branch in the text but cannot pass or fail a question.

## 7. What may not change

The margin, the seed list, the metric, the choice of retrained accuracy as primary, the cells and regimes of
G1 to G3, and the one-extension rule. No seed is dropped for any reason other than the validity conditions of
section 2, and a rerun for validity replaces a run with the same seed.

If something here turns out to be unworkable, it is amended by a dated entry below, written before the
results it affects are looked at, stating what changed and why.

### Amendments

None.

## 8. How it is evaluated

```
python scripts/gate_report.py --markdown reports/GATE_REPORT.md
```

The script holds the same constants as this file and nothing else that is tunable.
