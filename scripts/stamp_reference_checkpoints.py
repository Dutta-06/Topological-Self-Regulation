"""Bring the existing reference checkpoints up to the bench.checkpoints contract.

Checkpoints written before that contract carry neither `complete` nor
`best_val_acc`, so every consumer now refuses them. This stamps the ones whose
accuracy has actually been re-measured -- and only those.

The evidence for a stamp is results/vision_reeval_all_arms.csv, produced by
scripts/reeval_vision_arms.py, which loaded each checkpoint and scored it on the
full validation split. A file that is not in that CSV is left unstamped and will
keep failing, which is the correct outcome: nothing here should be asserted
complete on the strength of its filename.

Two files are stamped `complete: False` explicitly, because their own recorded
epoch proves they are abandoned runs sitting under a canonical name.

Usage:
    python scripts/stamp_reference_checkpoints.py [--apply]
"""

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from bench.checkpoints import save_atomic

ROOT = Path(__file__).resolve().parent.parent
MEASURED = ROOT / "results" / "vision_reeval_all_arms.csv"

# (arch, dataset) -> the reference file the measured row describes.
REFERENCE_FILE = {
    ("resnet18", "cifar10"): "resnet18_cifar10_stem.pt",
    ("resnet18", "cifar100"): "resnet18_cifar100_stem.pt",
    ("resnet18", "tiny_imagenet"): "resnet18_tiny_imagenet.pt",
    ("resnet18", "imagenet100"): "resnet18_imagenet100.pt",
    ("vgg16_bn", "cifar10"): "vgg16bn_cifar10.pt",
    ("vgg16_bn", "cifar100"): "vgg16bn_cifar100.pt",
    ("vgg16_bn", "tiny_imagenet"): "vgg16bn_tiny_imagenet.pt",
    ("mobilenet_v2", "cifar10"): "mobilenetv2_cifar10.pt",
    ("mobilenet_v2", "cifar100"): "mobilenetv2_cifar100.pt",
    ("mobilenet_v2", "tiny_imagenet"): "mobilenetv2_tiny_imagenet.pt",
    ("efficientnet_b0", "cifar10"): "efficientnet_b0_cifar10.pt",
    ("efficientnet_b0", "cifar100"): "efficientnet_b0_cifar100.pt",
    ("efficientnet_b0", "tiny_imagenet"): "efficientnet_b0_tiny_imagenet.pt",
}

# Files whose own recorded epoch shows they are abandoned runs, not references.
KNOWN_ABANDONED = {
    "resnet18_cifar100.pt": "stopped at epoch 1 of 200 (22.31%); superseded by "
                            "resnet18_cifar100_stem.pt",
    "vgg16bn_imagenet100.pt": "stopped at epoch 0 of 100 (6.14%); the VGG-16-BN "
                              "ImageNet-100 cell has no completed C2 arm either",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="write the stamps; without it, only report what would change")
    args = ap.parse_args()

    if not MEASURED.exists():
        raise SystemExit(f"missing {MEASURED}; run scripts/reeval_vision_arms.py first")

    with MEASURED.open(encoding="utf-8") as fh:
        measured = {(r["arch"], r["dataset"]): r for r in csv.DictReader(fh)}

    stamped_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ref_dir = ROOT / "results" / "reference"
    touched, refused = [], []

    for key, filename in REFERENCE_FILE.items():
        path = ref_dir / filename
        row = measured.get(key)
        if row is None:
            refused.append((filename, "not present in the measured CSV"))
            continue
        if not path.exists():
            refused.append((filename, "file missing"))
            continue
        if row["note"]:
            refused.append((filename, f"measurement carried a note: {row['note']}"))
            continue

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        top1 = float(row["ref_top1"])
        ckpt["complete"] = True
        ckpt["best_val_acc"] = ckpt.get("best_val_acc", ckpt.get("val_acc"))
        ckpt["total_epochs"] = (ckpt.get("args") or {}).get("epochs")
        # What was actually measured, kept beside the run's own claim so the two
        # can never be confused again.
        ckpt["verified_top1"] = top1
        ckpt["verified_top5"] = float(row["ref_top5"])
        ckpt["verified_n_val"] = int(row["n_val"])
        ckpt["verified_at"] = stamped_at
        ckpt["verified_by"] = "scripts/reeval_vision_arms.py"

        recorded = (ckpt.get("val_acc") or 0) * 100
        touched.append((filename, recorded, top1))
        if args.apply:
            save_atomic(ckpt, path)

    for filename, why in KNOWN_ABANDONED.items():
        path = ref_dir / filename
        if not path.exists():
            continue
        if args.apply:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            ckpt["complete"] = False
            ckpt["incomplete_reason"] = why
            save_atomic(ckpt, path)
        refused.append((filename, f"marked incomplete -- {why}"))

    verb = "stamped" if args.apply else "would stamp"
    print(f"{verb} {len(touched)} reference checkpoints as complete:")
    for filename, recorded, top1 in touched:
        flag = "" if abs(recorded - top1) < 0.05 else "   <- run's own record differs"
        print(f"  {filename:<34} recorded {recorded:6.2f}  measured {top1:6.2f}{flag}")

    print(f"\nleft unstamped ({len(refused)}):")
    for filename, why in refused:
        print(f"  {filename:<34} {why}")

    if not args.apply:
        print("\ndry run; pass --apply to write")


if __name__ == "__main__":
    main()
