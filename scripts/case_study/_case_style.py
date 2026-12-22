"""Shared print style for the ResNet-18 / CIFAR-100 appendix case study.

One semantic palette across all five figures, so a colour means the same thing
everywhere: blue = capacity added, red = capacity removed, violet = an exchange
that does both. The three were validated together as a categorical set on the
light surface under the all-pairs rule (worst CVD dE 13.0, worst normal-vision
dE 16.3, all three >= 3:1 contrast). The heatmap in figure 2 uses the blue/red
poles as a diverging ramp through a neutral grey midpoint, so "grew" and
"shrank" keep the same reading there.

Figures are sized for the paper's 5.5in text width and carry no dark mode --
they are print artefacts.
"""

from pathlib import Path

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent.parent
CASE_DIR = ROOT / "results" / "case_study"
FIG_DIR = ROOT / "paper" / "figures"

TEXT_WIDTH_IN = 5.5

# --- semantic palette ------------------------------------------------------
GROW = "#2a78d6"      # categorical slot 1, blue   -- capacity added
PRUNE = "#e34948"     # categorical slot 8, red    -- capacity removed
EXCHANGE = "#4a3aa7"  # categorical slot 7, violet -- both in one decision
NONE_ACTION = "#8a8984"

ACTION_COLOR = {
    "pure_grow": GROW,
    "pure_prune": PRUNE,
    "exchange": EXCHANGE,
    "none": NONE_ACTION,
}
ACTION_LABEL = {
    "pure_grow": "pure growth",
    "pure_prune": "pure removal",
    "exchange": "exchange",
    "none": "no action",
}
ACTION_ORDER = ["pure_grow", "exchange", "pure_prune"]

# --- ink and surface -------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8984"
GRID = "#e4e3df"
NEUTRAL_MID = "#f0efec"
FEASIBILITY_BAND = "#ebe9e4"   # recessive shading, no hue: the regime is not a series

# Diverging ramp for width change: red (lost) -> neutral -> blue (gained).
DIVERGING = LinearSegmentedColormap.from_list(
    "tsrx_diverging", [PRUNE, "#f0b3b3", NEUTRAL_MID, "#a8c8ee", GROW], N=256,
)

# Sequential ramp (one hue, light -> dark) for magnitude along an ordered
# variable such as training step. Steps 150..700 of the blue scale; it starts
# at 150 rather than 100 so the earliest steps stay visible on the surface.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "tsrx_sequential",
    ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"],
    N=256,
)


def use_paper_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": INK_SECONDARY,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def tidy(ax, grid_axis: str = "y") -> None:
    """Recessive axes: no top/right spine, one grid direction, marks in front."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)


def millions(value, _pos=None) -> str:
    return f"{value / 1e6:.2f}M"


def save(fig, name: str) -> Path:
    """Write the figure the paper includes (JPG at 300 dpi), plus a PNG
    preview when TSRX_FIG_PREVIEW names a directory (proofreading only)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    if path.suffix.lower() in (".jpg", ".jpeg"):
        fig.savefig(path, dpi=300, pil_kwargs={"quality": 92})
    else:
        fig.savefig(path)
    preview_dir = os.environ.get("TSRX_FIG_PREVIEW")
    if preview_dir:
        preview = Path(preview_dir)
        preview.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview / (Path(name).stem + ".png"), dpi=200)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")
    return path
