"""Figure: where growth and removal happen.

Panel A  a diverging bar chart of *event counts* per coupling group -- removals
         to the left, growth to the right, each split into the pure edits and
         the two halves of an exchange.
Panel B  the same edits weighted by their exact parameter cost, because one
         channel can cost ten times more at one site than another. Counts and
         parameter movement are not interchangeable, so both are shown rather
         than one standing in for the other.

The marker on each row is the net width change, which is the quantity the
exported architecture actually carries. Only edits up to the exported
checkpoint are tallied, so the marker and the exported architecture agree.

The panel drawers are importable, so plot_case_pairs.py can put two baselines
side by side, one panel per figure.

Reads the case's case_events.csv, case_group_metadata.csv and case_summary.json.

Usage:
    python scripts/case_study/plot_case_edit_distribution.py [--case NAME]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from _case_style import (
    EXCHANGE, GROW, INK, INK_SECONDARY, PRUNE,
    SURFACE, TEXT_WIDTH_IN, save, tidy, use_paper_style,
)
from case_specs import case_from_argv


def tally(events, taps):
    """Per group: event counts and exact parameter movement, by edit kind."""
    zeros = {t: 0.0 for t in taps}
    counts = {key: dict(zeros) for key in
              ("pure_grow", "exchange_grow", "pure_prune", "exchange_prune")}
    params = {key: dict(zeros) for key in counts}

    for ev in events:
        action = ev["action"]
        if action in ("pure_grow", "exchange"):
            key = "pure_grow" if action == "pure_grow" else "exchange_grow"
            tap = int(ev["grow_tap"])
            counts[key][tap] += 1
            params[key][tap] += float(ev["grow_kappa_exact"])
        if action in ("pure_prune", "exchange"):
            key = "pure_prune" if action == "pure_prune" else "exchange_prune"
            tap = int(ev["prune_tap"])
            counts[key][tap] += 1
            params[key][tap] += float(ev["prune_kappa_exact"])
    return counts, params


def load_case(spec):
    case_dir = spec.out_dir
    with (case_dir / "case_events.csv").open(encoding="utf-8") as fh:
        all_events = list(csv.DictReader(fh))
    with (case_dir / "case_group_metadata.csv").open(encoding="utf-8") as fh:
        meta = list(csv.DictReader(fh))
    summary = json.loads((case_dir / "case_summary.json").read_text(encoding="utf-8"))
    export_step = summary["checkpoint_step"]
    events = [e for e in all_events if int(e["step"]) <= export_step]

    taps = [int(m["tap"]) for m in meta]
    counts, params = tally(events, taps)
    net_params = np.array(
        [params["pure_grow"][t] + params["exchange_grow"][t]
         - params["pure_prune"][t] - params["exchange_prune"][t] for t in taps])

    # The single most visible fact, stated rather than left to be counted.
    grown = {int(e["grow_tap"]) for e in events if e["grow_tap"]}
    note = ""
    if len(grown) == 1:
        target = next(m["label"] for m in meta if int(m["tap"]) in grown)
        total = sum(1 for e in events if e["action"] in ("pure_grow", "exchange"))
        note = f"all {total} growth events\ntarget {target}"

    return {
        "spec": spec, "taps": taps, "labels": [m["label"] for m in meta],
        "counts": counts, "params": params,
        "net_width": np.array([int(m["width_delta"]) for m in meta], dtype=float),
        "net_params": net_params, "export_step": export_step,
        "later": len(all_events) - len(events), "growth_note": note,
    }


def diverging_panel(ax, taps, counts, scale, xlabel, net, net_label_fmt):
    """Removals to the left of zero, growth to the right, stacked by kind."""
    y = np.arange(len(taps))
    series = [
        ("pure_prune", -1, PRUNE),
        ("exchange_prune", -1, EXCHANGE),
        ("pure_grow", +1, GROW),
        ("exchange_grow", +1, EXCHANGE),
    ]
    left_off = np.zeros(len(taps))
    right_off = np.zeros(len(taps))
    for key, sign, color in series:
        values = np.array([counts[key][t] for t in taps]) / scale
        base = left_off if sign < 0 else right_off
        ax.barh(y, sign * values, left=sign * base, height=0.6, color=color,
                linewidth=0.6, edgecolor=SURFACE, zorder=3)
        if sign < 0:
            left_off = left_off + values
        else:
            right_off = right_off + values

    ax.axvline(0, color=INK_SECONDARY, lw=0.7, zorder=4)
    ax.plot(net, y, marker="D", ls="none", ms=3.4, color=INK,
            markeredgecolor=SURFACE, markeredgewidth=0.6, zorder=5)
    ax.set_yticks(y)
    ax.set_ylim(len(taps) - 0.5, -0.5)
    ax.set_xlabel(xlabel)
    tidy(ax, grid_axis="x")
    ax.tick_params(axis="y", length=0)

    span = max(left_off.max(), right_off.max())
    ax.set_xlim(-span * 1.7, span * 1.7)      # room for the net labels
    # Net labels sit just past the outer end of their own row's bars, on the
    # side the net change points to, so they never cross a bar.
    for yi, value, left, right in zip(y, net, left_off, right_off):
        if value == 0:
            continue
        outward = right if value > 0 else -left
        ax.annotate(net_label_fmt(value), xy=(outward, yi),
                    xytext=(5 if value > 0 else -5, 0), textcoords="offset points",
                    fontsize=5.8, color=INK_SECONDARY, va="center",
                    ha="left" if value > 0 else "right")


def draw_counts(ax, data, note=True):
    """Panel A: edits per group."""
    diverging_panel(ax, data["taps"], data["counts"], 1.0,
                    "removal events   |   growth events",
                    data["net_width"], lambda v: f"{v:+.0f}")
    ax.set_yticklabels(data["labels"])
    if note and data["growth_note"]:
        # Lower right is empty in every case so far: removals sit left of zero
        # and the deep groups, which are the last rows, only lose capacity.
        ax.text(0.99, 0.03, data["growth_note"], transform=ax.transAxes,
                fontsize=5.8, color=INK_SECONDARY, ha="right", va="bottom",
                linespacing=1.4)


def draw_params(ax, data, ylabels=True):
    """Panel B: parameters moved."""
    diverging_panel(ax, data["taps"], data["params"], 1e3,
                    "thousands of parameters",
                    data["net_params"] / 1e3, lambda v: f"{v:+,.0f}k")
    if ylabels:
        ax.set_yticklabels(data["labels"])
    else:
        plt.setp(ax.get_yticklabels(), visible=False)


def legend_handles():
    return [
        Patch(facecolor=GROW, edgecolor=SURFACE, lw=0.6, label="pure growth"),
        Patch(facecolor=PRUNE, edgecolor=SURFACE, lw=0.6, label="pure removal"),
        Patch(facecolor=EXCHANGE, edgecolor=SURFACE, lw=0.6, label="exchange half"),
        Line2D([], [], marker="D", ls="none", ms=3.4, color=INK, label="net change"),
    ]


def export_note(data):
    later, step = data["later"], data["export_step"]
    if later:
        return (f"Edits up to the exported checkpoint (step {step:,}); "
                f"the log holds {later} later decision{'s' if later != 1 else ''}.")
    return f"All edits up to the exported checkpoint (step {step:,})."


def main() -> None:
    spec = case_from_argv()
    use_paper_style()
    data = load_case(spec)

    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(TEXT_WIDTH_IN, 3.05), sharey=True,
        gridspec_kw={"wspace": 0.12},
    )
    draw_counts(axA, data)
    axA.set_title("A   Edits per group", loc="left", color=INK)
    draw_params(axB, data, ylabels=False)
    axB.set_title("B   Parameters moved", loc="left", color=INK)

    fig.legend(handles=legend_handles(), loc="lower center", ncol=4,
               bbox_to_anchor=(0.54, -0.10), handlelength=1.3, handletextpad=0.5,
               columnspacing=1.6)
    fig.text(0.54, -0.155, f"{export_note(data)} {spec.title}, single run.",
             fontsize=6.0, color=INK_SECONDARY, ha="center", va="top")

    save(fig, spec.fig("edit_distribution"))


if __name__ == "__main__":
    main()
