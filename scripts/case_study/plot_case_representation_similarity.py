"""Chart: what the three arms represent, stage by stage.

The other case-study figures describe where capacity sits. This one asks what
the networks holding that capacity actually compute, by running the same test
images through all three arms and comparing their hidden representations.

Panel A  linear CKA between arms at each stage. CKA is invariant to the width
         of the representations being compared, which is what makes it usable
         here: the arms have different channel counts by construction.
Panel B  effective dimensionality (participation ratio of the feature
         covariance spectrum) against the channels each arm allocates to that
         stage. Where the bar sits far below its allocation, the width was not
         being used.

Caveats that belong in the caption: one seed per arm, and the two matched arms
share an architecture but not an initialisation, so CKA below 1 between them
includes ordinary seed-to-seed variation and is not by itself evidence that
plasticity changed the representation.

The probe points are the case's `probe_stages` (case_specs.py). Forward passes
are cached to the case's case_representation.json; pass --recompute to redo
them. The panel drawers are importable, so plot_case_pairs.py can put two
baselines side by side, one panel per figure.

Usage:
    python scripts/case_study/plot_case_representation_similarity.py [--case NAME]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from _case_style import (
    EXCHANGE, GROW, INK, INK_MUTED, INK_SECONDARY, PRUNE, SURFACE,
    TEXT_WIDTH_IN, save, tidy, use_paper_style,
)
from case_specs import CASES, ROOT, add_case_argument
from extract_case import build_case, load_reference

N_IMAGES = 2048
LOCATIONS_PER_IMAGE = 8   # spatial positions sampled per image, per stage

ARMS = ["reference", "static_matched", "tsrx_online"]
ARM_LABEL = {"reference": "dense reference", "static_matched": "static matched (C2)",
             "tsrx_online": "TSR-X online"}
ARM_COLOR = {"reference": INK_MUTED, "static_matched": GROW, "tsrx_online": EXCHANGE}

PAIRS = [("reference", "static_matched"), ("reference", "tsrx_online"),
         ("static_matched", "tsrx_online")]
PAIR_COLOR = {PAIRS[0]: GROW, PAIRS[1]: PRUNE, PAIRS[2]: EXCHANGE}


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------

def strip_candidates(state, target_state):
    """Drop the trailing dormant-candidate indices from every axis."""
    out = {}
    for key, value in state.items():
        if key not in target_state:
            continue
        want = target_state[key].shape
        out[key] = value if value.shape == want else value[
            tuple(slice(0, s) for s in want)]
    return out


def build_arms(case):
    from bench.models import build_model
    from bench.train_static_matched import resize_model_to_widths

    spec = case.spec
    arch, num_classes, stem = spec.arch, spec.num_classes, case.args["cifar_stem"]
    widths = {str(t): w for t, w in case.final_widths.items()}
    example = torch.zeros(2, 3, spec.input_hw, spec.input_hw)

    _ref_path, ref_ckpt = load_reference(spec, case.args)
    reference = build_model(arch, num_classes, cifar_stem=stem)
    reference.load_state_dict(ref_ckpt["model_state_dict"])

    static_ckpt = torch.load(spec.static_ckpt, map_location="cpu", weights_only=False)
    static = resize_model_to_widths(
        build_model(arch, num_classes, cifar_stem=stem), widths, example)
    static.load_state_dict(static_ckpt["model_state_dict"])

    tsrx_ckpt = torch.load(spec.tsrx_ckpt, map_location="cpu", weights_only=False)
    online = resize_model_to_widths(
        build_model(arch, num_classes, cifar_stem=stem), widths, example)
    online.load_state_dict(
        strip_candidates(tsrx_ckpt["model_state_dict"], online.state_dict()))

    return {"reference": reference, "static_matched": static, "tsrx_online": online}


@torch.no_grad()
def stage_features(model, loader, device, stages, limit=N_IMAGES,
                   per_image=LOCATIONS_PER_IMAGE):
    """(samples, C) features per stage, treating spatial locations as samples.

    A channel's job is to carry a dimension of the representation at each
    location, so the question "is this width being used" is about the span of
    the channel vectors across locations. Averaging a conv map over space first
    would answer a different, much lower-dimensional question. Locations are
    subsampled at a fixed seed to keep the matrices small.
    """
    model.eval().to(device)
    generator = torch.Generator().manual_seed(0)
    captured, handles = {}, []
    modules = dict(model.named_modules())

    for stage in stages:
        def hook(_m, _i, out, stage=stage):
            out = out.detach().float()
            if out.dim() > 2:
                flat = out.flatten(2)                       # (B, C, HW)
                idx = torch.randint(flat.shape[2], (per_image,), generator=generator)
                picked = flat[:, :, idx.to(flat.device)]     # (B, C, per_image)
                sample = picked.permute(0, 2, 1).reshape(-1, out.shape[1])
            else:
                sample = out.flatten(1)
            captured.setdefault(stage, []).append(sample.cpu())
        handles.append(modules[stage].register_forward_hook(hook))

    seen = 0
    for images, _labels in loader:
        model(images.to(device, non_blocking=True))
        seen += images.size(0)
        if seen >= limit:
            break
    for handle in handles:
        handle.remove()
    model.cpu()
    return {s: torch.cat(v).numpy() for s, v in captured.items()}


@torch.no_grad()
def top1(model, loader, device, limit=10_000):
    """Guard: a mis-stripped checkpoint would still produce plausible-looking
    features, so each arm's accuracy is checked against its own record."""
    model.eval().to(device)
    correct = total = 0
    for images, labels in loader:
        predicted = model(images.to(device)).argmax(dim=1).cpu()
        correct += (predicted == labels).sum().item()
        total += labels.numel()
        if total >= limit:
            break
    model.cpu()
    return correct / max(total, 1)


def linear_cka(x, y):
    """Linear CKA between two centred feature matrices of differing width."""
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    cross = np.linalg.norm(y.T @ x, ord="fro") ** 2
    denom = (np.linalg.norm(x.T @ x, ord="fro")
             * np.linalg.norm(y.T @ y, ord="fro"))
    return float(cross / denom) if denom > 0 else float("nan")


def participation_ratio(x):
    """Effective dimensionality: (sum of eigenvalues)^2 / sum of squares."""
    x = x - x.mean(axis=0, keepdims=True)
    eigenvalues = np.linalg.svd(x, compute_uv=False) ** 2
    total = eigenvalues.sum()
    return float(total ** 2 / (eigenvalues ** 2).sum()) if total > 0 else 0.0


def measure(case, device):
    spec = case.spec
    stages = [module for module, _producer, _caption in spec.probe_stages]
    _train, val = spec.loaders(batch_size=256)
    models = build_arms(case)
    expected = {name: case.arms[name]["top1"] for name in ARMS}
    features, measured = {}, {}
    for name, model in models.items():
        print(f"  forward pass: {ARM_LABEL[name]}")
        measured[name] = top1(model, val, device)
        gap = abs(measured[name] - expected[name])
        print(f"      top-1 {measured[name] * 100:.2f}% "
              f"(recorded {expected[name] * 100:.2f}%)")
        if gap > 0.005:
            raise SystemExit(
                f"{name}: rebuilt model scores {measured[name] * 100:.2f}% but the "
                f"checkpoint records {expected[name] * 100:.2f}% -- the weights were "
                "not loaded as trained, so the representations would be meaningless"
            )
        features[name] = stage_features(model, val, device, stages)

    result = {"case": spec.name, "n_images": N_IMAGES,
              "locations_per_image": LOCATIONS_PER_IMAGE,
              "stages": stages, "top1": measured, "cka": {},
              "effective_rank": {}, "width": {}}
    for stage in stages:
        result["cka"][stage] = {
            f"{a}|{b}": linear_cka(features[a][stage], features[b][stage])
            for a, b in PAIRS
        }
        result["effective_rank"][stage] = {
            name: participation_ratio(features[name][stage]) for name in ARMS
        }
        result["width"][stage] = {
            name: int(features[name][stage].shape[1]) for name in ARMS
        }
    return result


# ---------------------------------------------------------------------------
# Loading and drawing
# ---------------------------------------------------------------------------

def load_case(spec, recompute=False, device=None):
    cache = spec.out_dir / "case_representation.json"
    if recompute or not cache.exists():
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print("measuring representations (this runs three forward passes)")
        case = build_case(spec, verbose=False)
        data = measure(case, device)
        cache.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"cached to {cache.relative_to(ROOT)}")
    else:
        data = json.loads(cache.read_text(encoding="utf-8"))
        wanted = [module for module, _p, _c in spec.probe_stages]
        if data["stages"] != wanted:
            raise SystemExit(f"cached stages {data['stages']} differ from the spec's "
                             f"{wanted}; re-run with --recompute")

    # Two-line tick labels: the caption, then reference -> exported width.
    labels = {}
    for module, _producer, caption in spec.probe_stages:
        widths = data["width"][module]
        ref, out = widths["reference"], widths["tsrx_online"]
        change = "unchanged" if ref == out else f"{ref}$\\rightarrow${out}"
        labels[module] = f"{caption}\n{change}"
    data["labels"] = labels
    data["spec"] = spec
    return data


def draw_cka(ax, data, legend=True):
    """Panel A: CKA between arms, as a depth profile."""
    stages = data["stages"]
    x = np.arange(len(stages))
    for pair in PAIRS:
        key = f"{pair[0]}|{pair[1]}"
        values = [data["cka"][s][key] for s in stages]
        ax.plot(x, values, lw=1.2, marker="o", ms=3.4, color=PAIR_COLOR[pair],
                markeredgecolor=SURFACE, markeredgewidth=0.5, zorder=3,
                label=f"{ARM_LABEL[pair[0]]} vs {ARM_LABEL[pair[1]]}")
    low = min(data["cka"][s][f"{a}|{b}"] for s in stages for a, b in PAIRS)
    ax.set_ylim(min(0.55, np.floor(low * 10) / 10 - 0.05), 1.03)
    ax.set_ylabel("linear CKA")
    ax.set_xticks(x)
    ax.set_xticklabels([data["labels"][s] for s in stages])
    if legend:
        ax.legend(loc="lower left", ncol=1, handlelength=1.4, handletextpad=0.5,
                  labelspacing=0.25, borderaxespad=0.3)
    tidy(ax)


def draw_dimensionality(ax, data, headline=True):
    """Panel B: effective dimensionality against allocated width."""
    stages = data["stages"]
    x = np.arange(len(stages))
    bar_w = 0.26
    for i, arm in enumerate(ARMS):
        offset = (i - 1) * bar_w
        values = [data["effective_rank"][s][arm] for s in stages]
        ax.bar(x + offset, values, width=bar_w * 0.92, color=ARM_COLOR[arm],
               linewidth=0.6, edgecolor=SURFACE, zorder=3, label=ARM_LABEL[arm])
        allocated = [data["width"][s][arm] for s in stages]
        ax.scatter(x + offset, allocated, s=14, marker="_", color=INK,
                   linewidth=0.9, zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(2, 1400)
    ax.set_ylabel("effective dimensionality")
    ax.set_xticks(x)
    ax.set_xticklabels([data["labels"][s] for s in stages])
    tidy(ax)

    # The headline the bars encode but do not say: at the probed stage this run
    # widened the most, how many effective dimensions the extra channels bought.
    if headline:
        growth = {s: data["width"][s]["tsrx_online"] / data["width"][s]["reference"]
                  for s in stages}
        grown = max(growth, key=growth.get)
        if growth[grown] > 1.0:
            ranks = data["effective_rank"][grown]
            gained = [ranks[a] - ranks["reference"] for a in ARMS[1:]]
            # Left-aligned from the first column so it never spills past the
            # y-axis; the region above the early stages' allocations is empty.
            ax.text(-0.35, 900,
                    f"${growth[grown]:.1f}\\times$ the channels at {data['labels'][grown].split(chr(10))[0]},\n"
                    f"{min(gained):+.1f} to {max(gained):+.1f} effective dimensions",
                    fontsize=5.9, color=INK_SECONDARY, ha="left", va="center",
                    linespacing=1.4)


def dimensionality_handles():
    return [
        *[plt.Rectangle((0, 0), 1, 1, facecolor=ARM_COLOR[a], edgecolor=SURFACE,
                        linewidth=0.6, label=ARM_LABEL[a]) for a in ARMS],
        Line2D([], [], marker="_", ls="none", ms=6, color=INK, markeredgewidth=0.9,
               label="channels allocated"),
    ]


def cka_handles():
    return [Line2D([], [], lw=1.2, marker="o", ms=3.4, color=PAIR_COLOR[p],
                   markeredgecolor=SURFACE, markeredgewidth=0.5,
                   label=f"{ARM_LABEL[p[0]]} vs {ARM_LABEL[p[1]]}") for p in PAIRS]


def main() -> None:
    parser = argparse.ArgumentParser()
    add_case_argument(parser)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    spec = CASES[args.case]
    data = load_case(spec, recompute=args.recompute, device=args.device)

    use_paper_style()
    fig, (axA, axB) = plt.subplots(
        2, 1, figsize=(TEXT_WIDTH_IN, 3.75), sharex=True,
        gridspec_kw={"hspace": 0.26},
    )
    draw_cka(axA, data)
    axA.set_title("A   Representation similarity between arms", loc="left", color=INK)
    plt.setp(axA.get_xticklabels(), visible=False)
    draw_dimensionality(axB, data)
    axB.set_title("B   Effective dimensionality, against channels allocated",
                  loc="left", color=INK)
    fig.legend(handles=dimensionality_handles(), loc="lower center", ncol=4,
               bbox_to_anchor=(0.54, -0.055), handlelength=1.1,
               handletextpad=0.5, columnspacing=1.4)

    fig.text(0.54, -0.105,
             f"{data['n_images']:,} {spec.dataset_title} test images, one seed per arm "
             f"({spec.title}). The two matched arms share widths but not an "
             "initialisation,\nso CKA below 1 between them includes ordinary "
             "seed-to-seed variation.",
             fontsize=6.0, color=INK_SECONDARY, ha="center", va="top",
             linespacing=1.5)

    save(fig, spec.fig("representation"))


if __name__ == "__main__":
    main()
