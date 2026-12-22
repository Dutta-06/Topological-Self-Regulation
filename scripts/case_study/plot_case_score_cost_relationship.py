"""Figure: surrogate score against parameter cost, for accepted edits.

Panel A  the raw surrogate score of each accepted edit against the exact
         parameter cost of the index it moves.
Panel B  the same edits as densities -- score divided by cost -- which is the
         quantity the controller ranks sites by.

IMPORTANT, and stated in the caption: these are the *selected* events in the
log, not the distribution over every candidate and incumbent the controller
considered. The log records the argmax and argmin of each window, so nothing
here describes the population those extremes were drawn from.

The two score types share an axis because that is what the controller's Case C
does: it compares kappa*gamma against kappa*rho + delta directly. They are
surrogate scores in different units, not commensurable loss changes.

The panel drawers are importable, so plot_case_pairs.py can put two baselines
side by side, one panel per figure.

Reads the case's case_events.csv.

Usage:
    python scripts/case_study/plot_case_score_cost_relationship.py [--case NAME]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import csv

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from _case_style import (
    EXCHANGE, GROW, INK, INK_SECONDARY, PRUNE, SURFACE,
    TEXT_WIDTH_IN, save, tidy, use_paper_style,
)
from case_specs import case_from_argv

# (side, is_exchange) -> colour, marker, label
STYLES = {
    ("grow", False): (GROW, "o", "pure growth"),
    ("grow", True): (EXCHANGE, "^", "growth half of an exchange"),
    ("prune", False): (PRUNE, "o", "pure removal"),
    ("prune", True): (EXCHANGE, "v", "removal half of an exchange"),
}


def load_case(spec):
    with (spec.out_dir / "case_events.csv").open(encoding="utf-8") as fh:
        events = list(csv.DictReader(fh))

    points = {key: {"cost": [], "score": [], "density": []} for key in STYLES}
    for ev in events:
        exchange = ev["action"] == "exchange"
        if ev["action"] in ("pure_grow", "exchange"):
            bucket = points[("grow", exchange)]
            bucket["cost"].append(float(ev["grow_kappa_exact"]))
            bucket["score"].append(float(ev["grow_u"]))
            bucket["density"].append(float(ev["grow_gamma"]))
        if ev["action"] in ("pure_prune", "exchange"):
            bucket = points[("prune", exchange)]
            bucket["cost"].append(float(ev["prune_kappa_exact"]))
            bucket["score"].append(float(ev["prune_saliency"]))
            bucket["density"].append(float(ev["prune_rho"]))
    return {"spec": spec, "points": points}


def scatter_panel(ax, data, field, ylabel):
    for key, (color, marker, _label) in STYLES.items():
        bucket = data["points"][key]
        if not bucket["cost"]:
            continue
        ax.scatter(bucket["cost"], bucket[field], s=9, marker=marker,
                   facecolor=color, edgecolor=SURFACE, linewidth=0.4,
                   alpha=0.75, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("exact parameter cost of one index, $\\kappa$")
    ax.set_ylabel(ylabel)
    tidy(ax, grid_axis="both")


def draw_score(ax, data):
    """Panel A: raw surrogate score against cost."""
    scatter_panel(ax, data, "score", "$\\|u_c\\|$  /  $\\bar s_j$")


def draw_density(ax, data):
    """Panel B: score per parameter against cost."""
    scatter_panel(ax, data, "density", "$\\gamma$  /  $\\rho$")


def legend_handles():
    return [Line2D([], [], marker=marker, ls="none", ms=3.6, color=color,
                   markeredgecolor=SURFACE, markeredgewidth=0.4, label=label)
            for (color, marker, label) in STYLES.values()]


def main() -> None:
    spec = case_from_argv()
    use_paper_style()
    data = load_case(spec)

    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(TEXT_WIDTH_IN, 2.5), gridspec_kw={"wspace": 0.34},
    )
    draw_score(axA, data)
    axA.set_title("A   Surrogate score", loc="left", color=INK)
    draw_density(axB, data)
    axB.set_title("B   Score per parameter", loc="left", color=INK)

    fig.legend(handles=legend_handles(), loc="lower center", ncol=2,
               bbox_to_anchor=(0.54, -0.20), handletextpad=0.5,
               columnspacing=1.6, labelspacing=0.3)
    fig.text(0.54, -0.30, "Accepted edits only: each point is a window's "
             "selected candidate or incumbent, not the pool it was chosen from. "
             f"{spec.title}, single run.",
             fontsize=6.0, color=INK_SECONDARY, ha="center", va="top")

    save(fig, spec.fig("score_cost"))


if __name__ == "__main__":
    main()
