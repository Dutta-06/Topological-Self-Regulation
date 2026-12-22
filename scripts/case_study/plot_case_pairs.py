"""Appendix figures: one panel per figure, two baselines side by side.

Each of the five case-study charts is split into its panels, and each panel is
drawn for ResNet-18 / CIFAR-100 (left) and VGG-16-BN / CIFAR-100 (right) in
one figure, so the two runs can be read against each other at the same scale
where a shared scale is meaningful (score axes, CKA, dimensionality) and on
their own axes where it is not (PCA scores, group rows).

Outputs paper/figures/appendix_pair_<panel>.jpg for:
    architecture_path, architecture_loadings, architecture_pc1
    edit_counts, edit_params
    signal_score, signal_density
    score_cost_raw, score_cost_density
    representation_cka, representation_dimensionality

Requires both cases' extractor products (and the representation caches, or the
forward passes are run).

Usage:
    python scripts/case_study/plot_case_pairs.py [--only PANEL ...]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import argparse

import matplotlib.pyplot as plt

import plot_case_architecture_trajectory as traj
import plot_case_edit_distribution as edits
import plot_case_representation_similarity as rep
import plot_case_score_cost_relationship as score
import plot_case_signal_dynamics as signal
from _case_style import INK, TEXT_WIDTH_IN, save, use_paper_style
from case_specs import CASES

PAIR = [CASES["resnet18_cifar100"], CASES["vgg16bn_cifar100"]]


def pair_figure(height, wspace=0.3, bottom=None):
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, height),
                             gridspec_kw={"wspace": wspace})
    for ax, spec in zip(axes, PAIR):
        ax.set_title(spec.title, loc="left", color=INK)
    return fig, axes


def share_ylim(axes):
    lo = min(ax.get_ylim()[0] for ax in axes)
    hi = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(lo, hi)


def slanted_ticks(ax, size=6.0):
    """Two-line stage labels become one slanted line at half width."""
    ax.set_xticklabels([t.get_text().replace("\n", "  ") for t in ax.get_xticklabels()],
                       rotation=32, ha="right", rotation_mode="anchor", fontsize=size)


def legend_below(fig, handles, ncol, y=-0.02, **kw):
    fig.legend(handles=handles, loc="upper center", ncol=ncol,
               bbox_to_anchor=(0.5, y), handlelength=1.3, handletextpad=0.5,
               columnspacing=1.4, labelspacing=0.3, **kw)


# --- architecture trajectory --------------------------------------------------

def architecture_path(data):
    # Equal-aspect paths are wide and flat, so the two baselines stack rather
    # than sit side by side; the colour scale (training step) is shared.
    fig, axes = plt.subplots(2, 1, figsize=(TEXT_WIDTH_IN, 3.6),
                             gridspec_kw={"hspace": 0.55})
    mappable = None
    for ax, d, spec in zip(axes, data, PAIR):
        mappable = traj.draw_path(ax, d)
        ax.set_title(spec.title, loc="left", color=INK)
    traj.step_colorbar(fig, mappable, list(axes), data[0]["steps"],
                       pad=0.02, fraction=0.03, aspect=28)
    return fig


def architecture_loadings(data):
    fig, axes = pair_figure(2.2, wspace=0.62)
    for i, (ax, d) in enumerate(zip(axes, data)):
        traj.draw_loadings(ax, d, legend=(i == 0))
    return fig


def architecture_pc1(data):
    fig, axes = pair_figure(2.1, wspace=0.34)
    for ax, d in zip(axes, data):
        traj.draw_pc1(ax, d)
    return fig


# --- edit distribution --------------------------------------------------------

def edit_counts(data):
    fig, axes = pair_figure(3.0, wspace=0.62)
    for ax, d in zip(axes, data):
        edits.draw_counts(ax, d)
    legend_below(fig, edits.legend_handles(), ncol=4, y=-0.04)
    return fig


def edit_params(data):
    fig, axes = pair_figure(3.0, wspace=0.62)
    for ax, d in zip(axes, data):
        edits.draw_params(ax, d, ylabels=True)
    legend_below(fig, edits.legend_handles(), ncol=4, y=-0.04)
    return fig


# --- signal dynamics ----------------------------------------------------------

def signal_score(data):
    fig, axes = pair_figure(2.3, wspace=0.34)
    for ax, d in zip(axes, data):
        signal.draw_score(ax, d, note=False)
        ax.set_xlabel("training step")
    share_ylim(axes)
    legend_below(fig, signal.legend_handles(), ncol=3, y=-0.1)
    return fig


def signal_density(data):
    fig, axes = pair_figure(2.3, wspace=0.34)
    for ax, d in zip(axes, data):
        signal.draw_density(ax, d, note=False)
        ax.set_xlabel("training step")
    share_ylim(axes)
    legend_below(fig, signal.legend_handles(), ncol=3, y=-0.1)
    return fig


# --- score against cost -------------------------------------------------------

def score_cost_raw(data):
    fig, axes = pair_figure(2.4, wspace=0.36)
    for ax, d in zip(axes, data):
        score.draw_score(ax, d)
    share_ylim(axes)
    legend_below(fig, score.legend_handles(), ncol=4, y=-0.1)
    return fig


def score_cost_density(data):
    fig, axes = pair_figure(2.4, wspace=0.36)
    for ax, d in zip(axes, data):
        score.draw_density(ax, d)
    share_ylim(axes)
    legend_below(fig, score.legend_handles(), ncol=4, y=-0.1)
    return fig


# --- representation -----------------------------------------------------------

def representation_cka(data):
    fig, axes = pair_figure(2.5, wspace=0.3)
    for ax, d in zip(axes, data):
        rep.draw_cka(ax, d, legend=False)
        slanted_ticks(ax)
    share_ylim(axes)
    legend_below(fig, rep.cka_handles(), ncol=3, y=-0.12)
    return fig


def representation_dimensionality(data):
    fig, axes = pair_figure(2.5, wspace=0.3)
    for ax, d in zip(axes, data):
        rep.draw_dimensionality(ax, d, headline=True)
        slanted_ticks(ax)
    legend_below(fig, rep.dimensionality_handles(), ncol=4, y=-0.12)
    return fig


PANELS = {
    "architecture_path": (traj.load_case, architecture_path),
    "architecture_loadings": (traj.load_case, architecture_loadings),
    "architecture_pc1": (traj.load_case, architecture_pc1),
    "edit_counts": (edits.load_case, edit_counts),
    "edit_params": (edits.load_case, edit_params),
    "signal_score": (signal.load_case, signal_score),
    "signal_density": (signal.load_case, signal_density),
    "score_cost_raw": (score.load_case, score_cost_raw),
    "score_cost_density": (score.load_case, score_cost_density),
    "representation_cka": (rep.load_case, representation_cka),
    "representation_dimensionality": (rep.load_case, representation_dimensionality),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=sorted(PANELS), default=None)
    args = parser.parse_args()
    use_paper_style()

    loaded = {}
    for name in (args.only or PANELS):
        loader, drawer = PANELS[name]
        if loader not in loaded:
            loaded[loader] = [loader(spec) for spec in PAIR]
        fig = drawer(loaded[loader])
        save(fig, f"appendix_pair_{name}.jpg")


if __name__ == "__main__":
    main()
