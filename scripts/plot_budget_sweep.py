"""Frontier figure: each method's allocation against a uniform network of the
same parameter count, across budgets.

One panel per cell. x: parameters kept (% of dense). y: top-1 of the method's
retrained widths minus top-1 of the uniform-width network at that count, paired
by seed (mean, bars = s.d. over seeds). The dashed zero line is the uniform
network: a method above it is choosing widths better than no choice at all.

Reads the summaries of scripts/run_budget_sweep.py; `--also` adds another
results folder as one more budget column (the 85% ablation campaign).

    python scripts/plot_budget_sweep.py
    python scripts/plot_budget_sweep.py --also results/ablations:85 --out paper/figures/frontier.pdf
"""

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.eval_budget_sweep import acc  # noqa: E402

# entity -> (label, colour, marker). Colours are fixed per method, in the
# palette's validated order; the marker is the second encoding for print.
SERIES = [
    ("nobank", "TSR (removal-only)", "#257de0", "o"),
    ("oto", "OTOv2", "#f47230", "s"),
    ("taylor_scratch", "Taylor", "#00b894", "^"),
    ("l1_scratch", "ℓ1", "#f2a600", "D"),
    ("randw", "random widths", "#ee7fac", "v"),
    ("hesso", "HESSO", "#008a17", "P"),
    ("isotaylor_scratch", "Isomorphic", "#6a4ce2", "X"),
]
# Seven lines converge in one panel; --series picks the ones a figure is about.
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CELL_NAMES = {"resnet18_cifar100": "ResNet-18 / CIFAR-100", "mobilenetv2_cifar100": "MobileNetV2 / CIFAR-100",
              "vgg16bn_cifar100": "VGG-16 / CIFAR-100"}


def load(root: Path, also):
    """data[cell][budget %][(arm, seed)] -> top-1 of the retrained (C2) network."""
    data = {}
    sources = [(d, int(d.name[1:])) for d in sorted(root.glob("b[0-9]*")) if d.is_dir()]
    sources += [(Path(p), int(b)) for p, b in (item.rsplit(":", 1) for item in also)]
    return data, sources


def collect(root: Path, also, metric: str):
    data, sources = load(root, also)
    for folder, budget in sources:
        for f in sorted(folder.glob("*/*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(r, dict) or r.get("kind") != "c2" or "arm" not in r:
                continue
            v = acc(r, metric) if metric == "best" else (acc(r, "final") or acc(r, "best"))
            if v is not None:
                data.setdefault(f.parent.name, {}).setdefault(budget, {})[(r["arm"], int(r["seed"]))] = v
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "results" / "sweep"))
    ap.add_argument("--also", nargs="*", default=[], metavar="FOLDER:PCT")
    ap.add_argument("--metric", choices=["best", "final"], default="best")
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--series", nargs="*", default=None, choices=[k for k, *_ in SERIES],
                    help="methods to draw (default: every one with data); colours stay fixed per method")
    ap.add_argument("--out", default=str(ROOT / "paper" / "figures" / "frontier.pdf"))
    args = ap.parse_args()
    data = collect(Path(args.root), args.also, args.metric)
    cells = [c for c in (args.cells or sorted(data, key=lambda c: list(CELL_NAMES).index(c) if c in CELL_NAMES else 99))
             if any(("uniform", s) in runs for runs in data.get(c, {}).values() for (_, s) in runs)]
    if not cells:
        raise SystemExit("no cell has a uniform-width run yet: nothing to compare against")

    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": GRID,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, len(cells), figsize=(3.4 * len(cells), 2.9), squeeze=False, sharey=True)
    handles = {}
    max_n = 0
    for ax, cell in zip(axes[0], cells):
        budgets = sorted(data[cell], reverse=True)
        ax.axhline(0, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
        offsets = {key: (i - (len(SERIES) - 1) / 2) * 0.9 for i, (key, *_) in enumerate(SERIES)}
        for key, label, colour, marker in SERIES:
            if args.series and key not in args.series:
                continue
            xs, ys, es = [], [], []
            for b in budgets:
                runs = data[cell][b]
                d = [runs[(key, s)] - runs[("uniform", s)] for (a, s) in runs
                     if a == key and ("uniform", s) in runs]
                if d:
                    xs.append(b + offsets[key])       # small horizontal dodge so error bars do not overlap
                    ys.append(st.mean(d))
                    es.append(st.stdev(d) if len(d) > 1 else 0.0)
                    max_n = max(max_n, len(d))
            if not xs:
                continue
            ax.errorbar(xs, ys, yerr=es, color=colour, lw=2, marker=marker, ms=6.5, mec="white", mew=1.2,
                        elinewidth=1, capsize=0, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            handles[label] = plt.Line2D([], [], color=colour, lw=2, marker=marker, ms=6.5, mec="white", mew=1.2)
        ax.set_title(CELL_NAMES.get(cell, cell), fontsize=9, color=INK, loc="left")
        ax.set_xticks(budgets)
        ax.set_xticklabels([f"{b}%" for b in budgets])
        ax.set_xlim(max(budgets) + 6, min(budgets) - 6)   # tighter budgets to the right
        ax.set_xlabel("parameters kept (of dense)")
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    axes[0][0].set_ylabel("top-1 minus uniform widths\nat the same count (points)")
    last = axes[0][-1]
    # the reference line is named at its end, outside the plot, clear of every series
    last.annotate("uniform\nwidths", xy=(1.0, 0), xycoords=("axes fraction", "data"), xytext=(4, 0),
                  textcoords="offset points", ha="left", va="center", fontsize=8, color=MUTED,
                  annotation_clip=False)
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=min(len(handles), 4), frameon=False,
               fontsize=8, handlelength=2.2, columnspacing=1.4, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.995, 0.005, f"mean ± s.d. of same-seed differences, up to {max_n} seeds; all networks retrained "
             f"from scratch", ha="right", va="bottom", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 0.93, 0.92 if len(handles) <= 4 else 0.86))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    print(f"wrote {out} ({len(cells)} panels)")


if __name__ == "__main__":
    main()
