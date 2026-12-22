"""Main-paper figure: one network at four moments of its reallocation.

Each coupling group is a vertical bar in data-flow order, from the 3-channel
input to the 100-way classifier, with a few arrows between neighbours so the
drawing reads as a network. Bar height grows with the square root of the
group's width, which keeps the narrow early groups legible next to the 512-wide
deep ones. Colour is used only for change: blue is capacity added beyond the
dense reference, red is capacity removed since the previous moment, and both
are drawn at a small minimum thickness so a 17-channel removal stays visible.
Panels (a)-(c) are the reference, the moment the ceiling reaches its target,
and the last logged update; (d) is the discovered architecture on its own,
with no change marks.

Every width is replayed from the archived decision log by
extract_resnet_cifar100_case.py and checked against the exported checkpoint.
The arrows are a schematic of connectivity, not the weight matrix.

Usage:
    python scripts/case_study/plot_case_network_phases.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

from _case_style import (
    CASE_DIR, GROW, INK, INK_SECONDARY, PRUNE, TEXT_WIDTH_IN, save,
    use_paper_style,
)

PHASE_STEPS = [0, 19500, 38900]
PANEL_LABELS = [
    "(a) dense reference",
    "(b) step 19,500, ceiling at target",
    "(c) step 38,900, last update",
    "(d) discovered architecture",
]
LABEL_MIN_CHANGE = 0.05     # annotate a group when |final - ref| / ref >= this

H_MAX = 10.0                # bar height of the widest reference group
MIN_CAP = 0.05 * H_MAX     # minimum drawn thickness of each change cap
MIN_FIXED = 0.12 * H_MAX    # floor for the task-fixed input bar
BAR_W = 0.56
ARROWS_PER_PAIR = (0.22, 0.5, 0.78)   # departure fractions along a bar

BODY = "#d5d0c7"            # reference capacity in (a)-(c)
BODY_EDGE = "#a39e95"
FINAL = "#3a3f4a"           # the discovered architecture in (d)
FIXED_FILL = "#e9e6e0"
FIXED_EDGE = "#b3afa7"
ARROW = "#9d9a93"

FIXED_IN, FIXED_OUT = 3, 100
STAGES = [("stem, layer1", 1, 3), ("layer2", 4, 6), ("layer3", 7, 9), ("layer4", 10, 12)]


def load():
    with (CASE_DIR / "case_width_history.csv").open(encoding="utf-8") as fh:
        history = list(csv.DictReader(fh))
    with (CASE_DIR / "case_group_metadata.csv").open(encoding="utf-8") as fh:
        meta = list(csv.DictReader(fh))
    return history, meta


def height(width: int, ref_max: int) -> float:
    return H_MAX * np.sqrt(width / ref_max)


def draw_phase(ax, widths, prev_widths, ref_widths, final_widths, mode):
    """mode: 'ref' (a), 'change' (b, c) or 'final' (d)."""
    n = len(widths)
    xs = np.arange(n, dtype=float)
    ref_max = max(ref_widths[1:-1])

    def bar(x, h, fc, ec, z=3):
        ax.add_patch(Rectangle((x - BAR_W / 2, -h / 2), BAR_W, h, facecolor=fc,
                               edgecolor=ec, linewidth=0.5, zorder=z))

    def caps(x, inner, outer, color):
        # A pair of caps from inner to outer height, one on top and one below.
        thick = max((outer - inner) / 2, MIN_CAP)
        for lo in (inner / 2, -inner / 2 - thick):
            ax.add_patch(Rectangle((x - BAR_W / 2, lo), BAR_W, thick, facecolor=color,
                                   edgecolor=color, linewidth=0.4, zorder=4))
        return inner + 2 * thick

    extents = []                 # drawn full height of each column
    for i in range(n):
        if i in (0, n - 1):
            h = max(height(widths[i], ref_max), MIN_FIXED)
            bar(xs[i], h, FIXED_FILL, FIXED_EDGE)
            extents.append(h)
            continue
        cur, prev, ref = widths[i], prev_widths[i], ref_widths[i]
        if mode == "final":
            h = height(cur, ref_max)
            bar(xs[i], h, FINAL, FINAL)
            extents.append(h)
            continue
        body = height(min(cur, ref), ref_max)
        bar(xs[i], body, BODY, BODY_EDGE)
        outer = body
        if cur > ref:                                  # added beyond reference
            outer = caps(xs[i], body, height(cur, ref_max), GROW)
        if mode == "change" and prev > cur:            # removed since previous moment
            lost = height(prev, ref_max) - height(cur, ref_max)
            outer = caps(xs[i], outer, outer + lost, PRUNE)
        extents.append(outer)

    # A few arrows between neighbours, so the bars read as a network.
    for i in range(n - 1):
        h0 = extents[i] if i == 0 else height(widths[i], ref_max)
        h1 = extents[-1] if i + 1 == n - 1 else height(widths[i + 1], ref_max)
        for f0, f1 in zip(ARROWS_PER_PAIR, reversed(ARROWS_PER_PAIR)):
            ax.annotate("", xy=(xs[i + 1] - BAR_W / 2, (f1 - 0.5) * h1),
                        xytext=(xs[i] + BAR_W / 2, (f0 - 0.5) * h0),
                        arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=0.45,
                                        mutation_scale=4, shrinkA=0, shrinkB=0.4),
                        zorder=2)

    # Width labels on the groups that moved over the run, just above each bar;
    # a label whose left neighbour is also labelled is lifted clear of it.
    last_labelled = -2
    lifted = False
    for i in range(1, n - 1):
        if abs(final_widths[i] - ref_widths[i]) / ref_widths[i] < LABEL_MIN_CHANGE:
            continue
        lifted = (i == last_labelled + 1) and not lifted
        last_labelled = i
        y = extents[i] / 2 + 0.45 + (1.5 if lifted else 0.0)
        if mode == "ref":
            ax.text(xs[i], y, str(ref_widths[i]), ha="center", va="bottom",
                    fontsize=5.6, color=INK_SECONDARY)
        elif mode == "final":
            ax.text(xs[i], y, str(widths[i]), ha="center", va="bottom",
                    fontsize=5.6, color=INK)
        elif widths[i] != ref_widths[i]:
            delta = widths[i] - ref_widths[i]
            sign = "+" if delta > 0 else "−"
            ax.text(xs[i], y, f"{sign}{abs(delta)}", ha="center", va="bottom",
                    fontsize=5.8, fontweight="bold", color=GROW if delta > 0 else PRUNE)

    # Stage brackets.
    y_br = -H_MAX / 2 - 0.9
    for name, a, b in STAGES:
        ax.plot([xs[a] - 0.4, xs[b] + 0.4], [y_br, y_br], color=INK, lw=0.5, zorder=3)
        ax.plot([xs[a] - 0.4, xs[a] - 0.4], [y_br, y_br + 0.3], color=INK, lw=0.5)
        ax.plot([xs[b] + 0.4, xs[b] + 0.4], [y_br, y_br + 0.3], color=INK, lw=0.5)
        ax.text((xs[a] + xs[b]) / 2, y_br - 0.4, name, ha="center", va="top",
                fontsize=5.6, color=INK)

    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(-H_MAX / 2 - 2.6, H_MAX / 2 + 2.6)
    ax.axis("off")


def main() -> None:
    use_paper_style()
    history, meta = load()
    taps = [int(m["tap"]) for m in meta]
    ref_widths = [FIXED_IN] + [int(m["reference_width"]) for m in meta] + [FIXED_OUT]

    rows = {int(row["step"]): row for row in history}
    for step in PHASE_STEPS:
        if step not in rows:
            raise SystemExit(f"step {step} is not in case_width_history.csv")
    phase_widths = [[FIXED_IN] + [int(rows[s][f"tap_{t}"]) for t in taps] + [FIXED_OUT]
                    for s in PHASE_STEPS]
    params = [int(rows[s]["deployed_params"]) for s in PHASE_STEPS]
    base = params[0]

    fig, grid = plt.subplots(
        2, 2, figsize=(TEXT_WIDTH_IN, 3.8),
        gridspec_kw={"wspace": 0.14, "hspace": 0.30, "left": 0.01, "right": 0.99,
                     "top": 0.93, "bottom": 0.09},
    )
    # Clockwise: (a) top-left, (b) top-right, (c) bottom-right, (d) bottom-left.
    axes = [grid[0, 0], grid[0, 1], grid[1, 1], grid[1, 0]]
    modes = ["ref", "change", "change", "final"]
    widths_by_panel = phase_widths + [phase_widths[-1]]
    prev_by_panel = [phase_widths[0], phase_widths[0], phase_widths[1], phase_widths[2]]
    params_by_panel = params + [params[-1]]

    for k, ax in enumerate(axes):
        draw_phase(ax, widths_by_panel[k], prev_by_panel[k], ref_widths,
                   phase_widths[-1], modes[k])
        change = (params_by_panel[k] / base - 1) * 100
        sign = "−" if change < 0 else "+"
        pct = "" if k == 0 else f"; {sign}{abs(change):.1f}%"
        ax.text(0.5, -0.03, f"{PANEL_LABELS[k]}\n{params_by_panel[k] / 1e6:.2f}M parameters{pct}",
                transform=ax.transAxes, ha="center", va="top", fontsize=6.6,
                color=INK, linespacing=1.25)

    arrow = dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=7, shrinkA=0, shrinkB=0)
    a, b, c, d = (ax.get_position() for ax in axes)
    ymid_top = (a.y0 + a.y1) / 2 + 0.02
    ymid_bot = (c.y0 + c.y1) / 2 + 0.02
    for (x0, y0), (x1, y1) in [
        ((a.x1 - 0.004, ymid_top), (b.x0 + 0.004, ymid_top)),                     # a -> b
        ((b.x0 + 0.93 * (b.x1 - b.x0), b.y0 - 0.01), (c.x0 + 0.93 * (c.x1 - c.x0), c.y1 + 0.02)),   # b -> c, beside the caption
        ((c.x0 + 0.004, ymid_bot), (d.x1 - 0.004, ymid_bot)),                     # c -> d
    ]:
        axes[0].annotate("", xy=(x1, y1), xytext=(x0, y0), xycoords="figure fraction",
                         textcoords="figure fraction", annotation_clip=False,
                         arrowprops=arrow)

    handles = [
        Patch(facecolor=BODY, edgecolor=BODY_EDGE, linewidth=0.5, label="reference capacity"),
        Patch(facecolor=GROW, edgecolor=GROW, label="added"),
        Patch(facecolor=PRUNE, edgecolor=PRUNE, label="removed since previous panel"),
        Patch(facecolor=FINAL, edgecolor=FINAL, label="discovered"),
        Patch(facecolor=FIXED_FILL, edgecolor=FIXED_EDGE, linewidth=0.5, label="task-fixed"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=5.8,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.1, handleheight=0.9,
               handletextpad=0.4, columnspacing=1.0, frameon=False)

    save(fig, "fig_network_phases.jpg")


if __name__ == "__main__":
    main()
