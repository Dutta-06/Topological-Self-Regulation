"""Chart: how the controller's surrogate signals move over training.

Panel A  the raw surrogate score of each accepted edit against training step,
         with a rolling median per side.
Panel B  the same edits as densities (score per parameter), which is what the
         controller ranks sites by, plus the gap between the growth density it
         accepted and the removal density it paid.

The two in-panel notes are computed from the run: how far the removal score
falls between the early and late accepted edits, and whether the
growth/removal density gap widens or narrows over the accepted exchanges.

Accepted edits only: the log records each window's argmax candidate and argmin
incumbent, not the pool they were drawn from.

The panel drawers are importable, so plot_case_pairs.py can put two baselines
side by side, one panel per figure.

Reads the case's case_events.csv.

Usage:
    python scripts/case_study/plot_case_signal_dynamics.py [--case NAME]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from _case_style import (
    FEASIBILITY_BAND, GROW, INK, INK_SECONDARY, PRUNE,
    SURFACE, TEXT_WIDTH_IN, save, tidy, use_paper_style,
)
from case_specs import case_from_argv

ROLL = 25   # events per rolling-median window


def series(events, score_field, density_field):
    steps, score, density = [], [], []
    for ev in events:
        if not ev[score_field]:
            continue
        steps.append(int(ev["step"]))
        score.append(float(ev[score_field]))
        density.append(float(ev[density_field]))
    order = np.argsort(steps)
    return (np.array(steps)[order], np.array(score)[order],
            np.array(density)[order])


def rolling_median(x, y, window=ROLL):
    if len(y) < window:
        return x, y
    med = np.array([np.median(y[max(0, i - window // 2):i + window // 2 + 1])
                    for i in range(len(y))])
    return x, med


def load_case(spec):
    with (spec.out_dir / "case_events.csv").open(encoding="utf-8") as fh:
        events = list(csv.DictReader(fh))
    grow = series(events, "grow_u", "grow_gamma")
    prune = series(events, "prune_saliency", "prune_rho")

    # The gap the equimarginal condition would have to close.
    gstep, _gscore, gdens = grow
    pstep, _pscore, pdens = prune
    common = np.intersect1d(gstep, pstep)
    gap_note = ""
    if common.size:
        ratio = gdens[np.searchsorted(gstep, common)] / pdens[np.searchsorted(pstep, common)]
        half = common.size // 2
        if common.size >= 4 and half:
            trend = ("widens rather than closing"
                     if np.median(ratio[half:]) > np.median(ratio[:half])
                     else "narrows but does not close")
        else:
            trend = "too few exchanges to read a trend"
        gap_note = (f"exchanges accept at $\\gamma/\\rho$ = {np.median(ratio):,.0f}$\\times$ "
                    f"(median, {common.size} exchanges);\nthe gap {trend}")

    # How far the removal score moves between the early and late accepted edits.
    pscore = prune[1]
    tenth = max(1, len(pscore) // 10)
    fall = np.log10(np.median(pscore[:tenth]) / np.median(pscore[-tenth:]))
    if fall >= 1:
        fall_note = (f"removal score falls {fall:.0f} decade{'s' if fall >= 1.5 else ''} as the inner\n"
                     "problem converges: an absolute prune floor would\n"
                     "eventually admit every channel in the network")
    else:
        span = np.log10(pscore.max() / pscore.min())
        fall_note = (f"removal scores span {span:.0f} decades across accepted\n"
                     f"edits but their median moves {10 ** abs(fall):.1f}$\\times$ over the run")

    return {
        "spec": spec, "grow": grow, "prune": prune,
        "feasibility_end": max((int(e["step"]) for e in events
                                if e["regime"] == "feasibility"), default=0),
        "xmax": max(int(e["step"]) for e in events),
        "gap_note": gap_note, "fall_note": fall_note,
    }


def _panel(ax, data, field_index, ylabel):
    ax.axvspan(0, data["feasibility_end"], color=FEASIBILITY_BAND, lw=0, zorder=0)
    for color, arrays in ((GROW, data["grow"]), (PRUNE, data["prune"])):
        steps, values = arrays[0], arrays[field_index]
        ax.scatter(steps, values, s=5, facecolor=color, edgecolor=SURFACE,
                   linewidth=0.3, alpha=0.55, zorder=3)
        rx, ry = rolling_median(steps, values)
        ax.plot(rx, ry, lw=1.3, color=color, zorder=4)
    ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, data["xmax"])
    tidy(ax)


def _note(ax, text):
    if text:
        ax.annotate(text, xy=(0.015, 0.06), xycoords="axes fraction", fontsize=6.0,
                    color=INK_SECONDARY, ha="left", va="bottom", linespacing=1.45)


def draw_score(ax, data, note=True):
    """Panel A: surrogate score of each accepted edit."""
    _panel(ax, data, 1, "surrogate score")
    if note:
        _note(ax, data["fall_note"])


def draw_density(ax, data, note=True):
    """Panel B: score per parameter of the index moved."""
    _panel(ax, data, 2, "score per parameter")
    if note:
        _note(ax, data["gap_note"])


def legend_handles():
    return [
        Line2D([], [], marker="o", ls="none", ms=3.2, color=GROW,
               label="growth: $\\|u_c\\|$ and $\\gamma$"),
        Line2D([], [], marker="o", ls="none", ms=3.2, color=PRUNE,
               label="removal: $\\bar s_j$ and $\\rho$"),
        Line2D([], [], lw=1.3, color=INK_SECONDARY,
               label=f"rolling median ({ROLL} events)"),
    ]


def main() -> None:
    spec = case_from_argv()
    use_paper_style()
    data = load_case(spec)

    fig, (axA, axB) = plt.subplots(
        2, 1, figsize=(TEXT_WIDTH_IN, 3.9), sharex=True,
        gridspec_kw={"hspace": 0.26},
    )
    draw_score(axA, data)
    axA.set_title("A   Surrogate score of each accepted edit", loc="left", color=INK)
    draw_density(axB, data)
    axB.set_title("B   Density: score per parameter of the index moved",
                  loc="left", color=INK)
    axB.set_xlabel("training step")

    fig.legend(handles=legend_handles(), loc="lower center", ncol=3,
               bbox_to_anchor=(0.54, -0.085), handlelength=1.3,
               handletextpad=0.5, columnspacing=1.5)
    fig.text(0.54, -0.135,
             "Shading marks the span containing feasibility-regime updates. "
             f"Accepted edits only; {spec.title}, single run.",
             fontsize=6.0, color=INK_SECONDARY, ha="center", va="top")

    save(fig, spec.fig("signal_dynamics"))


if __name__ == "__main__":
    main()
