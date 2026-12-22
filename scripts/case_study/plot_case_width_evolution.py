"""Figure 2: capacity migration across the network.

A heatmap of every editable coupling group's width over the discovery run,
reconstructed by replaying the accepted edits (see
extract_resnet_cifar100_case.py, which checks the replay against the
checkpoint's own widths and tensor shapes).

    x  structural-update step
    y  coupling groups in data-flow order, resolved to architecture locations
    c  width relative to the dense reference, as a diverging ramp

The side panel gives the final ratio n_g(final) / n_g(reference) per group.

Usage:
    python scripts/case_study/plot_case_width_evolution.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import csv

import matplotlib.pyplot as plt
import numpy as np

from _case_style import (
    CASE_DIR, DIVERGING, GROW, INK, INK_MUTED, INK_SECONDARY, PRUNE,
    TEXT_WIDTH_IN, save, tidy, use_paper_style,
)

# Half-width of the colour ramp, in log2 units: +/-0.5 spans 0.71x..1.41x.
COLOR_LIMIT = 0.5


def load():
    with (CASE_DIR / "case_width_history.csv").open(encoding="utf-8") as fh:
        history = list(csv.DictReader(fh))
    with (CASE_DIR / "case_group_metadata.csv").open(encoding="utf-8") as fh:
        meta = list(csv.DictReader(fh))
    return history, meta


def main() -> None:
    use_paper_style()
    history, meta = load()

    # case_group_metadata.csv is already written in data-flow order.
    taps = [int(m["tap"]) for m in meta]
    labels = [m["label"] for m in meta]
    reference = np.array([int(m["reference_width"]) for m in meta], dtype=float)

    steps = np.array([int(row["step"]) for row in history])
    widths = np.array([[int(row[f"tap_{t}"]) for t in taps] for row in history],
                      dtype=float).T          # (group, step)
    ratio = widths / reference[:, None]

    # Colour on log2(ratio): halving and doubling sit equally far from the
    # neutral midpoint, which a linear ratio scale cannot do once one group has
    # grown 2.6x while others have shrunk by a quarter. The ramp is then capped
    # at +/-0.5 (0.71x..1.41x) so the eleven groups that move by less than a
    # quarter stay legible; the one group past the cap saturates and is labelled
    # with its own value.
    log_ratio = np.log2(ratio)
    limit = COLOR_LIMIT
    over = [i for i in range(len(taps)) if np.abs(log_ratio[i]).max() > limit]

    # The colourbar gets its own gridspec cell. Attaching it to `ax` would
    # shrink that axes alone, and the side panel's rows would then no longer
    # line up with the heatmap's despite a shared y-axis.
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 3.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[4.2, 1.15], height_ratios=[1, 0.075],
                          wspace=0.06, hspace=0.62)
    ax = fig.add_subplot(gs[0, 0])
    axr = fig.add_subplot(gs[0, 1], sharey=ax)
    cax = fig.add_subplot(gs[1, 0])

    # Cell edges: one column per structural update, one row per group.
    mid = (steps[:-1] + steps[1:]) / 2.0
    x_edges = np.concatenate([[steps[0] - (mid[0] - steps[0])], mid,
                              [steps[-1] + (steps[-1] - mid[-1])]])
    y_edges = np.arange(len(taps) + 1) - 0.5
    mesh = ax.pcolormesh(x_edges, y_edges, log_ratio, cmap=DIVERGING,
                         vmin=-limit, vmax=limit, shading="flat", rasterized=True)
    ax.set_yticks(range(len(taps)))
    ax.set_yticklabels(labels)
    ax.set_ylim(len(taps) - 0.5, -0.5)   # data-flow order, top to bottom

    # The one group beyond the cap carries its value directly, so the
    # saturated colour is never read as its magnitude.
    for i in over:
        ax.annotate(f"{ratio[i, -1]:.2f}$\\times$", xy=(steps[-1], i),
                    xytext=(-3, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=6, color="#ffffff", zorder=5)
    ax.set_xlabel("training step")
    ax.set_xlim(steps.min(), steps.max())
    ax.set_title("Width relative to the dense reference", loc="left", color=INK)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    # Thin separators so each group reads as its own lane.
    for y in np.arange(len(taps)) + 0.5:
        ax.axhline(y, color="#ffffff", lw=0.6, zorder=3)

    ticks = [0.75, 0.9, 1.0, 1.1, 1.4]
    cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend="max",
                        ticks=[np.log2(t) for t in ticks])
    cbar.ax.set_xticklabels([f"{t:g}$\\times$" for t in ticks])
    cbar.set_label("$n_g(t) \\,/\\, n_g^{\\mathrm{reference}}$  "
                   "(log-spaced, capped)", labelpad=1)
    cbar.outline.set_linewidth(0.5)
    cbar.outline.set_edgecolor(INK_SECONDARY)
    cbar.ax.tick_params(length=2, labelsize=6.5)

    # --- side panel: final ratio -------------------------------------------
    final = np.array([int(m["final_width"]) for m in meta], dtype=float)
    final_ratio = final / reference
    colors = [GROW if r > 1 else (PRUNE if r < 1 else INK_MUTED) for r in final_ratio]
    ypos = np.arange(len(taps))
    axr.barh(ypos, final_ratio - 1.0, left=1.0, height=0.62, color=colors,
             zorder=3, linewidth=0)
    axr.axvline(1.0, color=INK_SECONDARY, lw=0.6, zorder=4)
    axr.set_xlim(0.0, 2.9)
    axr.set_xticks([0, 1, 2])
    plt.setp(axr.get_yticklabels(), visible=False)   # shared axis: label once
    axr.tick_params(axis="y", length=0)
    axr.set_xlabel("final ratio")
    axr.set_title("final", loc="left", color=INK)
    tidy(axr, grid_axis="")
    axr.spines["left"].set_visible(False)

    for y, (r, ref, fin) in enumerate(zip(final_ratio, reference, final)):
        text = f"{int(ref)}\\,$\\rightarrow$\\,{int(fin)}"
        axr.annotate(text.replace("\\,", " "),
                     xy=(max(r, 1.0), y), xytext=(3, 0), textcoords="offset points",
                     fontsize=6, color=INK_SECONDARY, va="center")

    save(fig, "appendix_resnet_cifar100_width_evolution.jpg")


if __name__ == "__main__":
    main()
