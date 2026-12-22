"""Figure 3: anatomy of one accepted exchange.

One real decision from the log -- the exchange at step 3000 -- drawn end to end:
the candidate that was promoted, the incumbent that paid for it, the scores the
controller actually compared, and the parameter arithmetic that made the edit
budget-feasible.

Deliberately NOT shown as a loss bound: the log's `delta_loss_bound` field is a
surrogate difference for the released controller, not a certified bound (paper
App. G.4), so it appears as "logged surrogate change" or not at all.

Reads results/case_study/case_exchange_examples.json.

Usage:
    python scripts/case_study/plot_case_exchange_anatomy.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import json

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter

from _case_style import (
    CASE_DIR, EXCHANGE, GRID, GROW, INK, INK_MUTED, INK_SECONDARY,
    NEUTRAL_MID, PRUNE, SURFACE, TEXT_WIDTH_IN, save, use_paper_style,
)


def load_featured():
    data = json.loads((CASE_DIR / "case_exchange_examples.json").read_text(encoding="utf-8"))
    step = data["featured_step"]
    for example in data["examples"]:
        if example["step"] == step:
            return example
    raise SystemExit(f"featured exchange at step {step} not in the extract")


HEADER_H = 0.075
ROW_H = 0.068


def site_box(ax, x, top, w, color, title, lines):
    """A titled panel of label/value rows, sized to its content."""
    h = HEADER_H + ROW_H * (len(lines) + 0.55)
    y = top - h
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=SURFACE, edgecolor=color, linewidth=1.0, zorder=3))
    ax.add_patch(FancyBboxPatch(
        (x, top - HEADER_H), w, HEADER_H, boxstyle="square,pad=0",
        facecolor=color, edgecolor="none", zorder=4))
    ax.text(x + 0.012, top - HEADER_H / 2, title, color="#ffffff", fontsize=7,
            va="center", ha="left", zorder=5)
    for i, (label, value) in enumerate(lines):
        ty = top - HEADER_H - ROW_H * (i + 0.75)
        ax.text(x + 0.012, ty, label, fontsize=6.4, color=INK_SECONDARY,
                va="center", ha="left", zorder=5)
        ax.text(x + w - 0.012, ty, value, fontsize=6.4, color=INK,
                va="center", ha="right", zorder=5)
    return y


def main() -> None:
    use_paper_style()
    ex = load_featured()
    grow, prune, params = ex["grow"], ex["prune"], ex["params"]

    fig, (ax, axp) = plt.subplots(
        2, 1, figsize=(TEXT_WIDTH_IN, 4.05),
        gridspec_kw={"height_ratios": [2.05, 1.0], "hspace": 0.32},
    )

    # ---------------- panel A: the two sites and the transfer --------------
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(f"A   One accepted exchange: step {ex['step']:,} "
                 f"(epoch {ex['epoch']:.1f}), {ex['regime']} regime",
                 loc="left", color=INK)

    box_w, box_top = 0.335, 0.97
    box_bottom = site_box(
        ax, 0.0, box_top, box_w, GROW,
        f"GROW   {grow['group']}  (tap {grow['tap']})",
        [
            ("producer", grow["producers"][0]),
            ("candidate", f"c = {grow['candidate']}"),
            ("growth signal $\\|u_c\\|$", f"{grow['u_norm']:.4f}"),
            ("cost $\\kappa$ (parameters)", f"{int(grow['kappa_logged']):,}"),
            ("density $\\gamma=\\|u_c\\|/\\kappa$", f"{grow['gamma']:.2e}"),
            ("width", f"{grow['width_before']} $\\rightarrow$ {grow['width_after']}"),
        ],
    )
    site_box(
        ax, 1.0 - box_w, box_top, box_w, PRUNE,
        f"REMOVE   {prune['group']}  (tap {prune['tap']})",
        [
            ("producers", f"{len(prune['producers'])} tied convolutions"),
            ("unit", f"j = {prune['unit_index']}"),
            ("removal score $\\bar s_j$", f"{prune['saliency']:.4f}"),
            ("cost $\\kappa$ (parameters)", f"{int(prune['kappa_logged']):,}"),
            ("density $\\rho=\\bar s_j/\\kappa$", f"{prune['rho']:.2e}"),
            ("width", f"{prune['width_before']} $\\rightarrow$ {prune['width_after']}"),
        ],
    )

    # The transfer itself, centred on the boxes.
    cx = 0.5
    mid_y = (box_top + box_bottom) / 2 + 0.04
    ax.add_patch(FancyBboxPatch(
        (cx - 0.105, mid_y - 0.068), 0.21, 0.136,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=NEUTRAL_MID, edgecolor=EXCHANGE, linewidth=1.0, zorder=3))
    ax.text(cx, mid_y + 0.030, "capacity exchange", fontsize=7, color=EXCHANGE,
            ha="center", va="center", zorder=5)
    ax.text(cx, mid_y - 0.030, f"net {params['exact_delta']:+,} parameters",
            fontsize=6.2, color=INK_SECONDARY, ha="center", va="center", zorder=5)

    ax.add_patch(FancyArrowPatch(
        (1.0 - box_w - 0.004, mid_y), (cx + 0.113, mid_y),
        arrowstyle="-|>", mutation_scale=7, linewidth=1.0, color=PRUNE, zorder=4))
    ax.add_patch(FancyArrowPatch(
        (cx - 0.113, mid_y), (box_w + 0.004, mid_y),
        arrowstyle="-|>", mutation_scale=7, linewidth=1.0, color=GROW, zorder=4))

    # The comparison the released controller actually makes. Each density is
    # rescaled by its own cost, so Case C reduces to the two raw scores.
    gain, cost = grow["u_norm"], prune["saliency"]
    rule_y = box_bottom - 0.10
    ax.text(cx, rule_y, "accept rule (Case C)", fontsize=6.6, color=INK_SECONDARY,
            ha="center", va="center")
    ax.text(cx, rule_y - 0.085,
            f"$\\kappa_{{\\mathrm{{grow}}}}\\gamma = {gain:.4f}"
            f"\\;>\\;\\kappa_{{\\mathrm{{rem}}}}\\rho + \\delta = {cost:.4f}$",
            fontsize=7.5, color=INK, ha="center", va="center")

    note = (f"Surrogate scores, not loss changes: the logged surrogate difference is "
            f"{ex['logged_surrogate_delta']:+.4f}, and the margin was "
            f"$\\delta = 10^{{-7}}$.\n"
            f"The removal score sits at {prune['saliency'] / prune['saliency_scale']:.2f}"
            f"$\\times$ its group median, with "
            f"{prune['first_order_share'] * 100:.1f}% of it first-order.")
    ax.text(cx, rule_y - 0.225, note, fontsize=6.2, color=INK_SECONDARY, ha="center",
            va="center", linespacing=1.5)

    # ---------------- panel B: the parameter arithmetic --------------------
    before, after, ceiling = params["before"], params["after"], params["budget_at_t"]
    lo = after - 0.28 * (ceiling - after)
    hi = ceiling + 0.32 * (ceiling - after)

    axp.set_xlim(lo, hi)
    axp.set_ylim(0, 1)
    axp.set_title("B   Why the edit was budget-feasible", loc="left", color=INK)
    axp.set_yticks([])
    for side in ("top", "right", "left"):
        axp.spines[side].set_visible(False)

    axp.axvspan(lo, ceiling, color=NEUTRAL_MID, lw=0, zorder=0, ymin=0.22, ymax=0.70)
    axp.vlines(ceiling, 0.22, 0.86, color=INK_SECONDARY, lw=1.0,
               ls=(0, (3.5, 2)), zorder=3)
    axp.annotate(f"ceiling $B(t)$  {ceiling:,}", xy=(ceiling, 0.72),
                 xytext=(-3, 0), textcoords="offset points", fontsize=6.4,
                 color=INK_SECONDARY, ha="right", va="bottom")

    axp.plot([after, before], [0.46, 0.46], lw=2.6, color=GRID,
             solid_capstyle="round", zorder=2)
    for value, label, color, ha in ((before, "before", INK_MUTED, "right"),
                                    (after, "after", EXCHANGE, "center")):
        axp.plot([value], [0.46], marker="o", ms=5, color=color, zorder=4,
                 markeredgecolor=SURFACE, markeredgewidth=0.8)
        axp.annotate(f"{label}  {value:,}", xy=(value, 0.46),
                     xytext=(3 if ha == "right" else 0, -7),
                     textcoords="offset points", fontsize=6.4, color=INK,
                     ha=ha, va="top")

    axp.annotate("", xy=(after, 0.60), xytext=(before, 0.60),
                 arrowprops=dict(arrowstyle="-|>", color=EXCHANGE, lw=1.0,
                                 shrinkA=0, shrinkB=0, mutation_scale=7))
    axp.annotate(f"exact change {params['exact_delta']:+,}",
                 xy=((before + after) / 2, 0.63), fontsize=6.4,
                 color=INK, ha="center", va="bottom")
    axp.text(lo, 0.93,
             f"{after:,}  $<$  {before:,}  $<$  {ceiling:,}",
             fontsize=6.6, color=INK, ha="left", va="top")
    axp.text(lo, 0.16,
             f"The controller projected {params['projected_delta']:+,} from pre-edit "
             f"$\\kappa$; the {abs(params['projected_delta'] - params['exact_delta'])}"
             "-parameter gap is dormant-candidate extent in those marginals.",
             fontsize=6.0, color=INK_SECONDARY, ha="left", va="top")
    axp.set_xlabel("deployed parameters")
    axp.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v / 1e6:.3f}M"))
    axp.tick_params(axis="x", labelsize=6)

    save(fig, "appendix_resnet_cifar100_exchange_example.jpg")


if __name__ == "__main__":
    main()
