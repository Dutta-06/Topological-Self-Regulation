"""Rebuild every vision triangulation summary from measured numbers.

The archived summaries understated the reference arm in nine of thirteen cells,
and the code that produced them is not in the repository. This rebuilds them
from one auditable path:

  * accuracies come from results/vision_reeval_all_arms.csv, which
    scripts/reeval_vision_arms.py produced by loading all three arms and scoring
    them on the full validation split;
  * FLOPs are recomputed here from the rebuilt models rather than carried over,
    because the stale MobileNetV2 and EfficientNet Tiny-ImageNet summaries had
    them wrong too (they measured a stride-two stem against stride-one weights);
  * the superseded summary is kept beside the new one as `*_superseded.pt`, so
    the correction is auditable rather than silently overwritten.

Usage:
    python scripts/regenerate_vision_summaries.py [--apply]
"""

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn

from bench.checkpoints import save_atomic
from bench.models import build_model
from bench.train_static_matched import resize_model_to_widths

ROOT = Path(__file__).resolve().parent.parent
MEASURED = ROOT / "results" / "vision_reeval_all_arms.csv"

# (arch, dataset) -> (summary file, tsrx/static file, input hw)
CELLS = {
    ("resnet18", "cifar10"): ("cifar10_triangulation_summary.pt", "resnet18_cifar10_two_regime.pt", 32),
    ("resnet18", "cifar100"): ("cifar100_triangulation_summary.pt", "resnet18_cifar100_two_regime.pt", 32),
    ("resnet18", "tiny_imagenet"): ("tiny_imagenet_triangulation_summary.pt", "resnet18_tiny_imagenet_two_regime.pt", 64),
    ("resnet18", "imagenet100"): ("imagenet100_triangulation_summary.pt", "resnet18_imagenet100_two_regime.pt", 224),
    ("vgg16_bn", "cifar10"): ("vgg16bn_cifar10_triangulation_summary.pt", "vgg16bn_cifar10_two_regime.pt", 32),
    ("vgg16_bn", "cifar100"): ("vgg16bn_cifar100_triangulation_summary.pt", "vgg16bn_cifar100_two_regime.pt", 32),
    ("vgg16_bn", "tiny_imagenet"): ("vgg16bn_tiny_imagenet_triangulation_summary.pt", "vgg16bn_tiny_imagenet_two_regime.pt", 64),
    ("mobilenet_v2", "cifar10"): ("mobilenetv2_cifar10_triangulation_summary.pt", "mobilenetv2_cifar10_two_regime.pt", 32),
    ("mobilenet_v2", "cifar100"): ("mobilenetv2_cifar100_triangulation_summary.pt", "mobilenetv2_cifar100_two_regime.pt", 32),
    ("mobilenet_v2", "tiny_imagenet"): ("mobilenetv2_tiny_imagenet_triangulation_summary.pt", "mobilenetv2_tiny_imagenet_two_regime.pt", 64),
    ("efficientnet_b0", "cifar10"): ("efficientnet_b0_cifar10_triangulation_summary.pt", "efficientnet_b0_cifar10_two_regime.pt", 32),
    ("efficientnet_b0", "cifar100"): ("efficientnet_b0_cifar100_triangulation_summary.pt", "efficientnet_b0_cifar100_two_regime.pt", 32),
    ("efficientnet_b0", "tiny_imagenet"): ("efficientnet_b0_tiny_imagenet_triangulation_summary.pt", "efficientnet_b0_tiny_imagenet_two_regime.pt", 64),
}

PRETTY = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100",
          "tiny_imagenet": "Tiny-ImageNet-200", "imagenet100": "ImageNet-100"}
CLASSES = {"cifar10": 10, "cifar100": 100, "tiny_imagenet": 200, "imagenet100": 100}


def count_flops(model: nn.Module, hw: int) -> int:
    """Forward FLOPs, 2*MACs, matching the convention used across the repo."""
    total = 0
    handles = []

    def conv_hook(mod, inp, out):
        nonlocal total
        k = mod.kernel_size[0] * mod.kernel_size[1]
        total += 2 * k * (mod.in_channels // mod.groups) * out.shape[1] * out.shape[2] * out.shape[3]

    def linear_hook(mod, inp, out):
        nonlocal total
        total += 2 * mod.in_features * mod.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, hw, hw))
    for h in handles:
        h.remove()
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    if not MEASURED.exists():
        raise SystemExit(f"missing {MEASURED}; run scripts/reeval_vision_arms.py first")
    with MEASURED.open(encoding="utf-8") as fh:
        rows = {(r["arch"], r["dataset"]): r for r in csv.DictReader(fh)}

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"{'cell':<34} {'arm1 old':>9} {'arm1 new':>9} {'FLOP old':>11} {'FLOP new':>11}")

    for key, (summary_name, arm_file, hw) in CELLS.items():
        arch, dataset = key
        row = rows.get(key)
        if row is None or row["note"]:
            print(f"{arch + '/' + dataset:<34}  skipped (not measured cleanly)")
            continue

        summary_path = ROOT / "results" / summary_name
        old = (torch.load(summary_path, map_location="cpu", weights_only=False)
               if summary_path.exists() else {})

        tsr_ck = torch.load(ROOT / "results" / "tsrx" / arm_file,
                            map_location="cpu", weights_only=False)
        widths = tsr_ck["discovered_widths"]
        stem = (tsr_ck.get("args") or {}).get("cifar_stem", dataset != "imagenet100")
        nc = CLASSES[dataset]

        ref_model = build_model(arch, nc, cifar_stem=bool(stem))
        flops_ref = count_flops(ref_model, hw)
        matched = resize_model_to_widths(build_model(arch, nc, cifar_stem=bool(stem)),
                                         widths, torch.zeros(2, 3, hw, hw))
        flops_matched = count_flops(matched, hw)

        p_ref, p_matched = int(row["ref_params"]), int(row["matched_params"])
        new = {
            "dataset": PRETTY[dataset],
            "arch": arch,
            "cifar_stem": bool(stem),
            "input_hw": hw,
            "n_val": int(row["n_val"]),
            "arm1": {"params": p_ref, "flops": flops_ref,
                     "top1": float(row["ref_top1"]), "top5": float(row["ref_top5"])},
            "arm2": {"params": p_matched, "flops": flops_matched,
                     "top1": float(row["tsr_top1"]), "top5": float(row["tsr_top5"]),
                     "discovered_widths": widths},
            "arm3": {"params": p_matched, "flops": flops_matched,
                     "top1": float(row["c2_top1"]), "top5": float(row["c2_top5"])},
            "plasticity_delta": round(float(row["tsr_top1"]) - float(row["c2_top1"]), 2),
            "shape_delta": round(float(row["d_shape_now"]), 2),
            "efficiency_delta": round(float(row["d_online_now"]), 2),
            "param_saving_pct": round(100 * (1 - p_matched / p_ref), 4),
            "flop_saving_pct": round(100 * (1 - flops_matched / flops_ref), 4),
            # The archive grew two schemas: the ResNet/VGG generators read
            # *_saving_pct and efficiency_delta, the MobileNet/EfficientNet ones
            # read *_reduction_pct and delta_acc. Emit both so every existing
            # report generator keeps working off one regenerated file.
            "param_reduction_pct": round(100 * (1 - p_matched / p_ref), 4),
            "flop_reduction_pct": round(100 * (1 - flops_matched / flops_ref), 4),
            "delta_acc": round(float(row["d_online_now"]), 2),
            "delta_plasticity": round(float(row["tsr_top1"]) - float(row["c2_top1"]), 2),
            "measured_by": "scripts/reeval_vision_arms.py",
            "regenerated_at": now,
            "supersedes": summary_name.replace(".pt", "_superseded.pt") if old else None,
        }

        old_a1 = old.get("arm1", {}).get("top1")
        old_f = old.get("arm1", {}).get("flops")
        print(f"{arch + '/' + dataset:<34} "
              f"{(f'{old_a1:.2f}' if old_a1 is not None else '--'):>9} "
              f"{new['arm1']['top1']:>9.2f} "
              f"{(f'{old_f/1e9:.3f}G' if old_f else '--'):>11} "
              f"{flops_ref/1e9:>10.3f}G")

        if args.apply:
            superseded = summary_path.with_name(summary_name.replace(".pt", "_superseded.pt"))
            # Keep the FIRST superseded copy only. Re-running this script must
            # not overwrite the original archive with an already-corrected one,
            # which would erase the evidence the correction rests on.
            if old and not superseded.exists():
                save_atomic(old, superseded)
            save_atomic(new, summary_path)

    if not args.apply:
        print("\ndry run; pass --apply to write")


if __name__ == "__main__":
    main()
