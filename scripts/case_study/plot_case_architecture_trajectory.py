"""Chart: the architecture's own latent trajectory during the discovery run.

Each structural update leaves the model at a point in width space. Taking the
editable groups' widths relative to the dense reference, in log2, gives a path
through a (number of groups)-dimensional space; a PCA of that path is a latent
representation of the architecture as it is being edited.

Panel A  the path in its first two components, coloured by training step and
         drawn on equal axes -- the flatness is the finding, not a rendering
         choice.
Panel B  the component loadings, which say what those latent axes are made of.
Panel C  the dominant coordinate against training step, where the phases of the
         run are visible.

This is the architecture's latent space, not the network's feature space: it
says where capacity sits, not what the model represents.

The panel drawers are importable, so plot_case_pairs.py can put two baselines
side by side, one panel per figure.

Reads the case's case_width_history.csv, case_group_metadata.csv and
case_summary.json.

Usage:
    python scripts/case_study/plot_case_architecture_trajectory.py [--case NAME]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from _case_style import (
    GROW, INK, INK_MUTED, INK_SECONDARY, SEQUENTIAL,
    SURFACE, TEXT_WIDTH_IN, save, tidy, use_paper_style,
)
from case_specs import case_from_argv

N_LOADINGS = 6   # groups shown in panel B, by |PC1| magnitude


def load_case(spec):
    """Width history -> PCA of the log-ratio path, plus what the panels need."""
    case_dir = spec.out_dir
    with (case_dir / "case_width_history.csv").open(encoding="utf-8") as fh:
        history = list(csv.DictReader(fh))
    with (case_dir / "case_group_metadata.csv").open(encoding="utf-8") as fh:
        meta = list(csv.DictReader(fh))
    summary = json.loads((case_dir / "case_summary.json").read_text(encoding="utf-8"))

    taps = [int(g["tap"]) for g in meta]
    reference = np.array([float(g["reference_width"]) for g in meta])
    steps = np.array([int(row["step"]) for row in history], dtype=float)
    widths = np.array([[int(row[f"tap_{t}"]) for t in taps] for row in history],
                      dtype=float)
    # Log-ratio puts a 64-wide group and a 512-wide group on one scale without
    # standardising away a group that never moves (zero variance).
    coords = np.log2(widths / reference)
    centred = coords - coords.mean(axis=0)
    _u, singular, components = np.linalg.svd(centred, full_matrices=False)
    explained = singular ** 2 / (singular ** 2).sum()
    scores = centred @ components[:2].T
    return {
        "spec": spec, "labels": [g["label"] for g in meta], "steps": steps,
        "components": components, "explained": explained, "scores": scores,
        "checkpoint_step": summary["checkpoint_step"],
        "exported": int(np.searchsorted(steps, summary["checkpoint_step"])),
    }


def draw_path(ax, data):
    """Panel A: the path in PC1/PC2, coloured by step. Returns the mappable."""
    scores, steps, exported = data["scores"], data["steps"], data["exported"]
    segments = np.stack([scores[:-1], scores[1:]], axis=1)
    lines = LineCollection(segments, cmap=SEQUENTIAL, linewidth=1.3, zorder=3)
    lines.set_array(steps[:-1])
    lines.set_clim(0, steps.max())
    ax.add_collection(lines)

    ax.plot(*scores[0], marker="o", ms=5, markerfacecolor=SURFACE,
            markeredgecolor=INK, markeredgewidth=1.0, zorder=5)
    # Below-right of the start unless the start sits at the bottom of the
    # path's range, where a label below it would run into the tick labels.
    span = scores[:, 1].max() - scores[:, 1].min()
    at_bottom = scores[0, 1] - scores[:, 1].min() < 0.25 * span
    ax.annotate("dense reference", xy=scores[0],
                xytext=(6, -1) if at_bottom else (2, -9),
                textcoords="offset points", fontsize=6.3, color=INK_SECONDARY,
                ha="left", va="center" if at_bottom else "top")
    # The exported architecture is the best-validation epoch's, which need not
    # be the last point on the path. Label it on the side the path did not
    # arrive from: below if it descended into the point, above if it climbed.
    arriving = scores[exported, 1] - scores[max(0, exported - 15), 1]
    below = arriving < 0
    ax.plot(*scores[exported], marker="o", ms=5, color=INK, zorder=5)
    ax.annotate(f"discovered architecture (step {data['checkpoint_step']:,})",
                xy=scores[exported], xytext=(-4, -9 if below else 7),
                textcoords="offset points", fontsize=6.3, color=INK_SECONDARY,
                ha="right", va="top" if below else "bottom")
    if not np.allclose(scores[-1], scores[exported]):
        ax.plot(*scores[-1], marker="o", ms=5, markerfacecolor=SURFACE,
                markeredgecolor=INK, markeredgewidth=1.0, zorder=5)
        ax.annotate("last update", xy=scores[-1], xytext=(4, 7 if below else -9),
                    textcoords="offset points", fontsize=6.3, color=INK_SECONDARY,
                    ha="right", va="bottom" if below else "top")

    ax.set_aspect("equal")
    ax.margins(0.10)
    ax.autoscale_view()
    explained = data["explained"]
    ax.set_xlabel(f"PC1  ({explained[0] * 100:.1f}% of structural variance)")
    ax.set_ylabel(f"PC2  ({explained[1] * 100:.1f}%)")
    tidy(ax, grid_axis="both")
    return lines


def step_colorbar(fig, mappable, ax, steps, **kw):
    cbar = fig.colorbar(mappable, ax=ax, **kw)
    cbar.set_label("training step", labelpad=2)
    cbar.outline.set_linewidth(0.5)
    cbar.outline.set_edgecolor(INK_SECONDARY)
    cbar.ax.tick_params(length=2, labelsize=6)
    cbar.set_ticks([0, steps.max() / 2, steps.max()])
    cbar.ax.set_yticklabels(["0", f"{steps.max() / 2e3:.1f}k", f"{steps.max() / 1e3:.0f}k"])
    return cbar


def draw_loadings(ax, data, legend=True):
    """Panel B: what PC1 and PC2 are made of."""
    components, labels = data["components"], data["labels"]
    order = np.argsort(-np.abs(components[0]))[:N_LOADINGS][::-1]
    y = np.arange(len(order))
    ax.barh(y - 0.19, components[0][order], height=0.34, color=INK,
            zorder=3, linewidth=0, label="PC1")
    ax.barh(y + 0.19, components[1][order], height=0.34, color=INK_MUTED,
            zorder=3, linewidth=0, label="PC2")
    ax.axvline(0, color=INK_SECONDARY, lw=0.7, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[i] for i in order], fontsize=6.0)
    ax.set_xlabel("loading")
    ax.set_xlim(-1.0, 1.0)
    if legend:
        ax.legend(loc="lower left", handlelength=1.1, handletextpad=0.4,
                  labelspacing=0.25, borderaxespad=0.2)
    tidy(ax, grid_axis="x")
    ax.tick_params(axis="y", length=0)


def draw_pc1(ax, data):
    """Panel C: the dominant coordinate over training."""
    scores, steps = data["scores"], data["steps"]
    ax.axhline(scores[0, 0], color=INK_MUTED, lw=0.6, ls=(0, (2, 2)), zorder=2)
    ax.fill_between(steps, scores[0, 0], scores[:, 0],
                    where=scores[:, 0] >= scores[0, 0], color=GROW, alpha=0.22,
                    linewidth=0, zorder=2, interpolate=True)
    ax.plot(steps, scores[:, 0], lw=1.2, color=INK, zorder=4)
    ax.axvline(data["checkpoint_step"], color=INK_SECONDARY, lw=0.6,
               ls=(0, (1, 2)), zorder=3)
    ax.set_xlabel("training step")
    ax.set_ylabel("PC1 score")
    ax.set_xlim(0, steps.max())
    ax.annotate("reference", xy=(steps.max(), scores[0, 0]), xytext=(-2, 3),
                textcoords="offset points", fontsize=6.0, color=INK_SECONDARY,
                ha="right")
    ax.annotate("export", xy=(data["checkpoint_step"], ax.get_ylim()[1]),
                xytext=(-2, -1), textcoords="offset points", fontsize=5.8,
                color=INK_SECONDARY, ha="right", va="top")
    tidy(ax)


def headline(data):
    components, labels = data["components"], data["labels"]
    top = ", ".join(f"{labels[i]} {components[0][i]:+.2f}"
                    for i in np.argsort(-np.abs(components[0]))[:3])
    return f"PC1 carries {data['explained'][0] * 100:.1f}% of the structural variance ({top})."


def main() -> None:
    spec = case_from_argv()
    use_paper_style()
    data = load_case(spec)

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 4.15))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05],
                          width_ratios=[1.0, 1.0], hspace=0.62, wspace=0.34)
    axA = fig.add_subplot(gs[0, :])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1])

    lines = draw_path(axA, data)
    axA.set_title("A   Path through width space, coloured by training step",
                  loc="left", color=INK)
    step_colorbar(fig, lines, axA, data["steps"], pad=0.015, aspect=13, fraction=0.05)

    draw_loadings(axB, data)
    axB.set_title("B   Component loadings", loc="left", color=INK)

    draw_pc1(axC, data)
    axC.set_title("C   Dominant coordinate over time", loc="left", color=INK)

    fig.text(0.5, -0.02,
             f"{headline(data)}\nOne discovery run, {spec.title}; the components "
             "describe this run's trajectory, not a general basis.",
             fontsize=6.0, color=INK_SECONDARY, ha="center", va="top",
             linespacing=1.5)

    save(fig, spec.fig("architecture_trajectory"))


if __name__ == "__main__":
    main()
