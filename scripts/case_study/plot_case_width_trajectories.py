"""Chart: per-group width trajectories, as small multiples.

Twelve editable coupling groups is past the point where distinct hues stay
separable, so this is a small-multiple grid rather than twelve lines on one
axis: one panel per group, in data-flow order, each showing its width relative
to the dense reference.

All panels share one log-scaled y-axis, so a panel's height is comparable
across the grid; the absolute widths are in each panel's title.

Reads results/case_study/case_width_history.csv and case_group_metadata.csv.

Usage:
    python scripts/case_study/plot_case_width_trajectories.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter

from _case_style import (
    CASE_DIR, GROW, INK, INK_MUTED, INK_SECONDARY, PRUNE, TEXT_WIDTH_IN,
    save, use_paper_style,
)

N_COLS = 4


def load():
    with (CASE_DIR / "case_width_history.csv").open(encoding="utf-8") as fh:
        history = list(csv.DictReader(fh))
    with (CASE_DIR / "case_group_metadata.csv").open(encoding="utf-8") as fh:
        meta = list(csv.DictReader(fh))
    return history, meta


def main() -> None:
    use_paper_style()
    history, meta = load()

    steps = np.array([int(row["step"]) for row in history], dtype=float)
    n_rows = int(np.ceil(len(meta) / N_COLS))

    fig, axes = plt.subplots(
        n_rows, N_COLS, figsize=(TEXT_WIDTH_IN, 0.92 * n_rows + 0.55),
        sharex=True, sharey=True,
        gridspec_kw={"wspace": 0.12, "hspace": 0.62},
    )
    axes = np.atleast_2d(axes)

    for idx, group in enumerate(meta):
        ax = axes[idx // N_COLS][idx % N_COLS]
        tap = int(group["tap"])
        reference = float(group["reference_width"])
        widths = np.array([int(row[f"tap_{tap}"]) for row in history], dtype=float)
        ratio = widths / reference

        ax.axhline(1.0, color=INK_MUTED, lw=0.6, ls=(0, (2, 2)), zorder=2)
        ax.fill_between(steps, 1.0, ratio, where=ratio >= 1.0, color=GROW,
                        alpha=0.30, linewidth=0, zorder=3, interpolate=True)
        ax.fill_between(steps, 1.0, ratio, where=ratio <= 1.0, color=PRUNE,
                        alpha=0.30, linewidth=0, zorder=3, interpolate=True)
        final = ratio[-1]
        ax.plot(steps, ratio, lw=0.9,
                color=GROW if final > 1 else (PRUNE if final < 1 else INK_MUTED),
                zorder=4)

        ax.set_title(f"{group['label']}\n{group['reference_width']} "
                     f"$\\rightarrow$ {group['final_width']}",
                     loc="left", fontsize=6.2, color=INK, linespacing=1.35, pad=2)
        ax.set_yscale("log")
        ax.set_ylim(0.62, 3.0)
        ax.yaxis.set_major_locator(FixedLocator([0.75, 1.0, 2.0]))
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}$\\times$"))
        ax.set_xlim(0, steps.max())
        ax.set_xticks([0, 20000])
        ax.set_xticklabels(["0", "20k"])
        ax.tick_params(labelsize=5.8, length=2)
        ax.grid(True, axis="y", zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    for empty in range(len(meta), n_rows * N_COLS):
        axes[empty // N_COLS][empty % N_COLS].axis("off")

    fig.supxlabel("training step", fontsize=7.5, y=0.012)
    fig.supylabel("width relative to the dense reference", fontsize=7.5, x=0.005)
    fig.text(0.5, -0.045,
             "Shared log y-axis; the dashed line is each group's reference width. "
             "Single discovery run.",
             fontsize=6.0, color=INK_SECONDARY, ha="center", va="top")

    save(fig, "appendix_resnet_cifar100_width_trajectories.jpg")


if __name__ == "__main__":
    main()
