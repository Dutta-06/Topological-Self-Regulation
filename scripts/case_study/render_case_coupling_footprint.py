"""Figure 5: the real coupling footprint of one archived edit.

Rebuilds ResNet-18, rediscovers its coupling groups, and renders every tensor
slot that the featured exchange's two edits actually touch -- producer output
axes, BatchNorm affine parameters and running buffers, consumer input axes, the
residual projection tied into the same index set, and the optimizer state that
is restricted along with them.

This is the archived decision from
results/tsrx/resnet18_cifar100_two_regime_decisions.jsonl, not a generic
schematic: the shapes are read from the model at the widths the replay puts it
at, and the index that moves is the one the log recorded.

Usage:
    python scripts/case_study/render_case_coupling_footprint.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import textwrap
from collections import OrderedDict

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from _case_style import (
    GROW, INK, INK_MUTED, INK_SECONDARY, NEUTRAL_MID, PRUNE,
    TEXT_WIDTH_IN, save, use_paper_style,
)
from extract_resnet_cifar100_case import (
    FEATURED_EXCHANGE_STEP, build_case, exchange_examples,
)

ROLE_LABEL = {
    "producer_out": "producer, out axis",
    "consumer_in": "consumer, in axis",
    "affine": "normalization",
    "self_couple": "self-coupled",
}
ROLE_ORDER = ["producer_out", "affine", "consumer_in", "self_couple"]
BUFFERS = ("running_mean", "running_var", "num_batches_tracked")


def footprint_rows(case, tap, widths_before, widths_after):
    """One row per (module, axis), with its parameters and buffers merged.

    A BatchNorm contributes four slots for one tensor family; showing them as
    four rows would overstate the footprint's width rather than its depth.
    """
    bundle = case.bundles[tap]
    model = case.model
    modules = dict(model.named_modules())
    before = case.cost.tensor_shapes(widths_before)
    after = case.cost.tensor_shapes(widths_after)

    grouped: "OrderedDict[tuple, dict]" = OrderedDict()
    for slot in bundle.slots:
        key = (slot.role, slot.module_name, slot.axis)
        entry = grouped.setdefault(key, {
            "role": slot.role, "module": slot.module_name, "axis": slot.axis,
            "params": [], "buffers": [],
        })
        target = "buffers" if slot.param_name in BUFFERS else "params"
        entry[target].append(slot.param_name)

    rows = []
    for (role, module_name, axis), entry in grouped.items():
        names = entry["params"] + entry["buffers"]
        shape_key = f"{module_name}.{entry['params'][0]}" if entry["params"] else None
        if shape_key is None or shape_key not in before:
            # Buffer-only slot: take the shape from the owning module directly.
            mod = modules[module_name]
            buf = getattr(mod, entry["buffers"][0])
            shape_before = shape_after = tuple(buf.shape)
        else:
            shape_before, shape_after = before[shape_key], after[shape_key]
        rows.append({
            "role": role,
            "module": module_name,
            "axis": axis,
            "names": names,
            "before": shape_before,
            "after": shape_after,
            "has_buffers": bool(entry["buffers"]),
        })
    rows.sort(key=lambda r: (ROLE_ORDER.index(r["role"]), r["module"]))
    return rows


def fmt_names(names):
    """Parameter names, with buffers folded into a dagger the footnote explains."""
    params = [n for n in names if n not in BUFFERS]
    shown = params or names
    return shown[0] if len(shown) == 1 else "{" + ", ".join(shown) + "}"


def fmt_shape(shape):
    return "[" + ", ".join(str(int(d)) for d in shape) + "]"


# Column positions, in axes-x units.
X_NAME = 0.030
X_AXIS = 0.470
X_BEFORE_RIGHT = 0.800
X_ARROW = 0.822
X_AFTER = 0.842


# At 5.9pt in this serif face, roughly this many characters fit the text width.
FOOTER_WRAP = 128


def wrap_footer(prune, prune_rows):
    """Footnotes, hard-wrapped so nothing overflows the 5.5in text width."""
    paragraphs = [
        "† also carries running_mean, running_var and num_batches_tracked, "
        "restricted by the same index map. Buffers are maintained by the edit "
        "but are not trainable parameters, so they do not enter $C(n)$.",

        "Optimizer state follows that map too: SGD momentum obeys "
        "$P(\\mu m + g) = \\mu\\,Pm + Pg$, so restricting the buffer alongside its "
        "parameter keeps every surviving coordinate's history. The promoted "
        "index is inserted with zero state.",

        f"A count-only resize cannot do this. Deleting index {prune['unit_index']} "
        f"but truncating {prune_rows[0]['module']} at its end leaves every shape "
        "legal and still pairs the surviving activations with the wrong affine "
        "parameters and running statistics.",
    ]
    return "\n".join(textwrap.fill(p, FOOTER_WRAP) for p in paragraphs)


def block_height(rows):
    """Height of one side, in row units, including its header and role labels."""
    roles = len({r["role"] for r in rows})
    return 2.0 + roles * 0.95 + len(rows)


def draw_side(ax, y_top, rows, color, title, subtitle, index_note):
    """Draw one side's footprint downward from y_top; return the new cursor."""
    ax.text(0.0, y_top + 0.35, title, fontsize=7.2, color=color,
            va="center", ha="left")
    ax.text(0.0, y_top + 1.15, subtitle, fontsize=6.2, color=INK_SECONDARY,
            va="center", ha="left")

    y = y_top + 2.0
    block_top = y - 0.35
    last_role = None
    for row in rows:
        if row["role"] != last_role:
            ax.text(0.0, y + 0.45, ROLE_LABEL[row["role"]], fontsize=6.0,
                    color=INK_MUTED, va="center", ha="left", style="italic")
            y += 0.95
            last_role = row["role"]

        label = f"{row['module']}.{fmt_names(row['names'])}"
        if row["has_buffers"]:
            label += "  †"
        ax.text(X_NAME, y + 0.5, label, fontsize=6.1, color=INK,
                va="center", ha="left")
        ax.text(X_AXIS, y + 0.5, f"axis {row['axis']}", fontsize=6.0,
                color=INK_SECONDARY, va="center", ha="left")
        ax.text(X_BEFORE_RIGHT, y + 0.5, fmt_shape(row["before"]), fontsize=6.1,
                color=INK_SECONDARY, va="center", ha="right", family="monospace")
        ax.text(X_ARROW, y + 0.5, "→", fontsize=6.1, color=color,
                va="center", ha="center")
        ax.text(X_AFTER, y + 0.5, fmt_shape(row["after"]), fontsize=6.1,
                color=color, va="center", ha="left", family="monospace")
        y += 1.0

    # One bar down the left edge: every row beside it shares a single index set.
    ax.add_patch(Rectangle((-0.016, block_top), 0.005, y - block_top - 0.15,
                           facecolor=color, edgecolor="none", zorder=3))
    ax.text(-0.028, (block_top + y) / 2, index_note, fontsize=6.0, color=color,
            rotation=90, va="center", ha="center")
    return y


def main() -> None:
    use_paper_style()
    case = build_case(verbose=False)
    example = next(e for e in exchange_examples(case)
                   if e["step"] == FEATURED_EXCHANGE_STEP)

    widths_before = case.width_at(example["step"] - 1)
    widths_after = dict(widths_before)
    widths_after[example["grow"]["tap"]] += 1
    widths_after[example["prune"]["tap"]] -= 1

    grow_rows = footprint_rows(case, example["grow"]["tap"], widths_before, widths_after)
    prune_rows = footprint_rows(case, example["prune"]["tap"], widths_before, widths_after)

    grow, prune = example["grow"], example["prune"]
    footer = wrap_footer(prune, prune_rows)
    footer_rows = (footer.count(chr(10)) + 1) * 0.88 + 1.5
    total_rows = (1.3 + block_height(grow_rows) + 1.2
                  + block_height(prune_rows) + footer_rows)

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, total_rows * 0.152))
    ax.set_xlim(-0.05, 1.02)
    ax.set_ylim(total_rows, 0)      # row units, increasing downward
    ax.axis("off")
    ax.set_title(f"Coupling footprint of the exchange at step {example['step']:,}",
                 loc="left", color=INK, pad=4)

    y = draw_side(
        ax, 0.6, grow_rows, GROW,
        f"GROW  {grow['group']}  (tap {grow['tap']}):  "
        f"width {grow['width_before']} → {grow['width_after']}",
        f"candidate {grow['candidate']} promoted; its port opens at "
        f"$v_c = -\\varepsilon\\, u_c / \\|u_c\\|$",
        f"appended at index {grow['width_before']}",
    )
    y = draw_side(
        ax, y + 1.2, prune_rows, PRUNE,
        f"REMOVE  {prune['group']}  (tap {prune['tap']}):  "
        f"width {prune['width_before']} → {prune['width_after']}",
        "one residual index set: two block outputs and the downsample "
        "projection are identified by the residual add",
        f"index j = {prune['unit_index']} removed",
    )

    ax.add_patch(FancyBboxPatch(
        (-0.02, y + 0.35), 1.03, footer_rows - 0.85,
        boxstyle="round,pad=0.01,rounding_size=0.01",
        facecolor=NEUTRAL_MID, edgecolor="none", zorder=1))
    ax.text(0.0, y + 0.75, footer, fontsize=5.9, color=INK_SECONDARY,
            va="top", ha="left", linespacing=1.6, zorder=2)

    save(fig, "appendix_resnet_cifar100_coupling_footprint.jpg")


if __name__ == "__main__":
    main()
