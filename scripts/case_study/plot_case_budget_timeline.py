"""Figure 1: budget tracking and the structural-event timeline.

Panel A  scheduled ceiling B(t) against the deployed parameter count, with the
         feasibility spans shaded and an inset at the scale of the oscillation.
Panel B  an event rug: one tick per logged decision, in its own lane.
Panel C  cumulative count of each action.

Reads results/case_study/case_events.csv (written by
extract_resnet_cifar100_case.py) and uses only logged fields: step, regime,
action, deployed_before, deployed_after, budget_at_t, reason.

Usage:
    python scripts/case_study/plot_case_budget_timeline.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import csv
from collections import OrderedDict

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from _case_style import (
    ACTION_COLOR, ACTION_LABEL, ACTION_ORDER, CASE_DIR, FEASIBILITY_BAND,
    GRID, INK, INK_MUTED, INK_SECONDARY, TEXT_WIDTH_IN, millions, save, tidy,
    use_paper_style,
)

# A window wide enough to show several updates, narrow enough that the
# few-thousand-parameter sawtooth around the ceiling is legible.
INSET_WINDOW = (9000, 10600)


def load_events():
    with (CASE_DIR / "case_events.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def regime_spans(per_step):
    """Contiguous [start, end) step ranges of one regime."""
    spans, current, start = [], None, None
    steps = sorted(per_step)
    for step in steps:
        regime = per_step[step][0]["regime"]
        if regime != current:
            if current is not None:
                spans.append((current, start, step))
            current, start = regime, step
    tail = steps[-1] + (steps[-1] - steps[-2] if len(steps) > 1 else 1)
    spans.append((current, start, tail))
    return spans


def series(per_step, steps):
    """B(t) at each update, and the deployed count as a post-step function."""
    budget_x, budget_y, deployed_x, deployed_y = [], [], [], []
    for step in steps:
        rec = per_step[step][0]
        budget_x.append(step)
        budget_y.append(int(rec["budget_at_t"]))
        deployed_x.extend([step, step])
        deployed_y.extend([int(rec["deployed_before"]), int(rec["deployed_after"])])
    return budget_x, budget_y, deployed_x, deployed_y


def draw_tracking(ax, budget_x, budget_y, deployed_x, deployed_y, lw=(2.6, 1.0)):
    """The ceiling as a wide recessive band, the trajectory thin on top."""
    ax.plot(budget_x, budget_y, lw=lw[0], color=GRID, solid_capstyle="round", zorder=2)
    ax.plot(budget_x, budget_y, lw=0.9, ls=(0, (3.5, 2)), color=INK_SECONDARY, zorder=3)
    ax.plot(deployed_x, deployed_y, lw=lw[1], color=INK, zorder=4)


def main() -> None:
    use_paper_style()
    events = load_events()

    per_step = OrderedDict()
    for ev in events:
        per_step.setdefault(int(ev["step"]), []).append(ev)
    steps = sorted(per_step)
    budget_x, budget_y, deployed_x, deployed_y = series(per_step, steps)

    baseline = int(per_step[steps[0]][0]["deployed_before"])
    final = int(per_step[steps[-1]][0]["deployed_after"])
    target = min(budget_y)
    anneal_end = min(s for s, b in zip(budget_x, budget_y) if b == target)

    fig, (axA, axB, axC) = plt.subplots(
        3, 1, figsize=(TEXT_WIDTH_IN, 5.3), sharex=True,
        gridspec_kw={"height_ratios": [2.6, 0.9, 1.3], "hspace": 0.30},
    )

    spans = regime_spans(per_step)
    for regime, start, end in spans:
        if regime == "feasibility":
            for ax in (axA, axB, axC):
                ax.axvspan(start, end, color=FEASIBILITY_BAND, lw=0, zorder=0)

    # --- Panel A ------------------------------------------------------------
    draw_tracking(axA, budget_x, budget_y, deployed_x, deployed_y)
    axA.axhline(baseline, lw=0.6, color=INK_MUTED, ls=(0, (1, 2.5)), zorder=1)
    axA.annotate(f"dense reference  {baseline / 1e6:.2f}M", xy=(0, baseline),
                 xytext=(2, 4), textcoords="offset points", fontsize=6.5,
                 color=INK_SECONDARY)
    axA.annotate(f"discovered  {final / 1e6:.2f}M  ($-15.0\\%$)", xy=(steps[-1], final),
                 xytext=(4, 1), textcoords="offset points", fontsize=6.5,
                 color=INK_SECONDARY, va="center")
    axA.axvline(anneal_end, lw=0.6, color=INK_MUTED, ls=(0, (2, 2)), zorder=1)
    axA.annotate(f"ceiling reaches target (step {anneal_end:,})",
                 xy=(anneal_end, target), xytext=(5, 26), textcoords="offset points",
                 fontsize=6.5, color=INK_SECONDARY)
    axA.yaxis.set_major_formatter(FuncFormatter(millions))
    axA.set_ylabel("deployed parameters")
    axA.set_title("A   Budget ceiling and deployed capacity", loc="left", color=INK)
    tidy(axA)

    legend_handles = [
        Line2D([], [], lw=0.9, ls=(0, (3.5, 2)), color=INK_SECONDARY,
               label="scheduled ceiling $B(t)$"),
        Line2D([], [], lw=1.2, color=INK, label="deployed parameters"),
        Patch(facecolor=FEASIBILITY_BAND, edgecolor=INK_MUTED, lw=0.5,
              label="feasibility regime"),
        Patch(facecolor="none", edgecolor=INK_MUTED, lw=0.5, label="optimality regime"),
    ]
    axA.legend(handles=legend_handles, loc="lower left", ncol=1,
               handlelength=1.8, handletextpad=0.5, borderaxespad=0.4,
               labelspacing=0.35)

    # Inset: the ceiling is tracked to within a few thousand parameters, so the
    # overshoot-and-repair cycle is invisible at full scale.
    lo, hi = INSET_WINDOW
    win = [s for s in steps if lo <= s <= hi]
    ins = axA.inset_axes([0.455, 0.53, 0.33, 0.42])
    bx, by, dx, dy = series(per_step, win)
    for regime, start, end in spans:
        if regime == "feasibility":
            ins.axvspan(max(start, lo), min(end, hi), color=FEASIBILITY_BAND, lw=0, zorder=0)
    draw_tracking(ins, bx, by, dx, dy, lw=(2.2, 0.9))
    ins.set_xlim(lo, hi)
    ins.set_title(f"detail: steps {lo:,}–{hi:,}", fontsize=6, color=INK_SECONDARY, pad=2)
    ins.tick_params(labelsize=5.5, length=2, pad=1)
    ins.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v / 1e6:.2f}M"))
    ins.set_xticks([lo, hi])
    for side in ("top", "right"):
        ins.spines[side].set_visible(False)

    # --- Panel B: one tick per logged decision -----------------------------
    lanes = {action: i for i, action in enumerate(ACTION_ORDER)}
    for action, lane in lanes.items():
        xs = [int(ev["step"]) for ev in events if ev["action"] == action]
        axB.vlines(xs, lane + 0.16, lane + 0.84, color=ACTION_COLOR[action],
                   lw=0.55, alpha=0.9, zorder=3)
    no_action = [int(ev["step"]) for ev in events if ev["action"] == "none"]
    if no_action:
        axB.vlines(no_action, len(lanes) + 0.16, len(lanes) + 0.84,
                   color=ACTION_COLOR["none"], lw=0.9, zorder=3)

    rows = list(ACTION_ORDER) + (["none"] if no_action else [])
    axB.set_yticks([lanes.get(a, len(lanes)) + 0.5 for a in rows])
    axB.set_yticklabels([f"{ACTION_LABEL[a]} ({sum(1 for e in events if e['action'] == a)})"
                         for a in rows])
    axB.set_ylim(-0.05, len(rows) + 0.05)
    axB.set_title("B   Every logged decision", loc="left", color=INK)
    tidy(axB, grid_axis="")
    axB.tick_params(axis="y", length=0)

    # --- Panel C: cumulative counts ----------------------------------------
    offsets = {"pure_prune": 0, "exchange": 4.5, "pure_grow": -4.5}
    for action in ACTION_ORDER:
        xs, ys, running = [0], [0], 0
        for ev in events:
            if ev["action"] == action:
                running += 1
                xs.append(int(ev["step"]))
                ys.append(running)
        xs.append(steps[-1])
        ys.append(running)
        axC.plot(xs, ys, lw=1.3, color=ACTION_COLOR[action], zorder=3)
        axC.annotate(f"{ACTION_LABEL[action]}  {running}", xy=(xs[-1], ys[-1]),
                     xytext=(4, offsets[action]), textcoords="offset points",
                     fontsize=6.5, color=INK_SECONDARY, va="center")
    axC.set_ylabel("cumulative events")
    axC.set_xlabel("training step")
    axC.set_xlim(0, steps[-1] * 1.22)
    axC.set_ylim(0, 215)
    axC.set_title("C   Cumulative count by action", loc="left", color=INK)
    tidy(axC)

    save(fig, "appendix_resnet_cifar100_budget_timeline.jpg")


if __name__ == "__main__":
    main()
