"""Re-evaluate all three arms of every completed vision cell from its archived
checkpoints, so the table is measured rather than inherited from the summaries.

Writes one CSV row per cell as soon as it is measured, flushed, so partial
results are readable while it runs.
"""

import csv
import os
import sys

sys.path.insert(0, r"C:/Users/Odwitiyo/Desktop/Topological Self Regulation")

import torch

from bench.models import build_model
from bench.train_static_matched import resize_model_to_widths
from data.cifar import get_cifar10_loaders, get_cifar100_loaders
from data.imagenet100 import get_imagenet100_loaders
from data.tiny_imagenet import GPUBatchTransform, get_tiny_imagenet_loaders

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reeval_all_arms.csv")

_loaders = {}


def loader(ds):
    """(val_loader, gpu_batch_transform_or_None) per dataset, built once."""
    if ds not in _loaders:
        if ds == "cifar10":
            _loaders[ds] = (get_cifar10_loaders(root="./data", batch_size=256)[1], None)
        elif ds == "cifar100":
            _loaders[ds] = (get_cifar100_loaders(root="./data", batch_size=256)[1], None)
        elif ds == "imagenet100":
            _loaders[ds] = (get_imagenet100_loaders(root="./data", batch_size=128)[1], None)
        else:
            _loaders[ds] = (get_tiny_imagenet_loaders(root="./data", batch_size=256)[1],
                            GPUBatchTransform(is_train=False).to(DEV))
    return _loaders[ds]


@torch.no_grad()
def evaluate(model, ds):
    val, tf = loader(ds)
    model.eval().to(DEV)
    c1 = c5 = n = 0
    for x, y in val:
        x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
        out = model(tf(x) if tf is not None else x)
        top5 = out.topk(5, dim=1).indices
        c1 += (top5[:, 0] == y).sum().item()
        c5 += (top5 == y[:, None]).any(dim=1).sum().item()
        n += y.numel()
    model.cpu()
    return round(100 * c1 / n, 2), round(100 * c5 / n, 2), n


def params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def strip_candidates(state, target_state):
    """Dormant candidates occupy the trailing indices of every edited axis."""
    out = {}
    for k, v in state.items():
        if k not in target_state:
            continue
        want = target_state[k].shape
        out[k] = v if v.shape == want else v[tuple(slice(0, s) for s in want)]
    return out


def stem_of(ckpt, default=True):
    if "cifar_stem" in ckpt:
        return bool(ckpt["cifar_stem"])
    args = ckpt.get("args") or {}
    if args.get("cifar_stem") is not None:
        return bool(args["cifar_stem"])
    return default


# arch, dataset, classes, hw, reference file, tsrx/static stem, paper Ref/C2/TSR
CASES = [
    ("resnet18", "cifar10", 10, 32, "resnet18_cifar10_stem.pt", "resnet18_cifar10_two_regime.pt", 95.02, 95.08, 94.70),
    ("resnet18", "cifar100", 100, 32, "resnet18_cifar100_stem.pt", "resnet18_cifar100_two_regime.pt", 77.90, 77.62, 77.64),
    ("resnet18", "tiny_imagenet", 200, 64, "resnet18_tiny_imagenet.pt", "resnet18_tiny_imagenet_two_regime.pt", 63.21, 65.33, 66.14),
    ("resnet18", "imagenet100", 100, 224, "resnet18_imagenet100.pt", "resnet18_imagenet100_two_regime.pt", 81.74, 82.68, 82.46),
    ("vgg16_bn", "cifar10", 10, 32, "vgg16bn_cifar10.pt", "vgg16bn_cifar10_two_regime.pt", 93.27, 93.66, 93.48),
    ("vgg16_bn", "cifar100", 100, 32, "vgg16bn_cifar100.pt", "vgg16bn_cifar100_two_regime.pt", 72.09, 73.34, 73.39),
    ("vgg16_bn", "tiny_imagenet", 200, 64, "vgg16bn_tiny_imagenet.pt", "vgg16bn_tiny_imagenet_two_regime.pt", 59.82, 62.40, 62.08),
    ("mobilenet_v2", "cifar10", 10, 32, "mobilenetv2_cifar10.pt", "mobilenetv2_cifar10_two_regime.pt", 89.32, 90.80, 90.75),
    ("mobilenet_v2", "cifar100", 100, 32, "mobilenetv2_cifar100.pt", "mobilenetv2_cifar100_two_regime.pt", 63.27, 66.83, 68.23),
    ("mobilenet_v2", "tiny_imagenet", 200, 64, "mobilenetv2_tiny_imagenet.pt", "mobilenetv2_tiny_imagenet_two_regime.pt", 44.70, 43.08, 44.75),
    ("efficientnet_b0", "cifar10", 10, 32, "efficientnet_b0_cifar10.pt", "efficientnet_b0_cifar10_two_regime.pt", 90.07, 90.62, 90.19),
    ("efficientnet_b0", "cifar100", 100, 32, "efficientnet_b0_cifar100.pt", "efficientnet_b0_cifar100_two_regime.pt", 64.62, 67.99, 67.62),
    ("efficientnet_b0", "tiny_imagenet", 200, 64, "efficientnet_b0_tiny_imagenet.pt", "efficientnet_b0_tiny_imagenet_two_regime.pt", 51.51, 50.71, 51.13),
]

FIELDS = ["arch", "dataset", "paper_ref", "paper_c2", "paper_tsr",
          "ref_top1", "c2_top1", "tsr_top1",
          "ref_top5", "c2_top5", "tsr_top5",
          "ref_params", "matched_params", "n_val",
          "d_shape_paper", "d_shape_now", "d_online_now", "note"]


def main():
    fh = open(OUT, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    writer.writeheader()
    fh.flush()

    for arch, ds, nc, hw, ref_file, tsr_file, p_ref, p_c2, p_tsr in CASES:
        row = {"arch": arch, "dataset": ds, "paper_ref": p_ref,
               "paper_c2": p_c2, "paper_tsr": p_tsr, "note": ""}
        try:
            ref_ck = torch.load(f"results/reference/{ref_file}", map_location="cpu",
                                weights_only=False)
            tsr_ck = torch.load(f"results/tsrx/{tsr_file}", map_location="cpu",
                                weights_only=False)
            st_ck = torch.load(f"results/static_matched/{tsr_file}", map_location="cpu",
                               weights_only=False)

            stem = stem_of(ref_ck, default=(ds != "imagenet100"))
            tsr_stem = stem_of(tsr_ck, default=stem)
            if stem != tsr_stem:
                row["note"] = f"stem mismatch ref={stem} tsrx={tsr_stem}"

            reference = build_model(arch, nc, cifar_stem=stem)
            reference.load_state_dict(ref_ck["model_state_dict"])
            row["ref_params"] = params(reference)
            row["ref_top1"], row["ref_top5"], row["n_val"] = evaluate(reference, ds)
            del reference

            widths = tsr_ck["discovered_widths"]
            example = torch.zeros(2, 3, hw, hw)

            c2 = resize_model_to_widths(build_model(arch, nc, cifar_stem=tsr_stem),
                                        widths, example)
            c2.load_state_dict(st_ck["model_state_dict"])
            row["matched_params"] = params(c2)
            row["c2_top1"], row["c2_top5"], _ = evaluate(c2, ds)
            del c2

            online = resize_model_to_widths(build_model(arch, nc, cifar_stem=tsr_stem),
                                            widths, example)
            online.load_state_dict(
                strip_candidates(tsr_ck["model_state_dict"], online.state_dict()))
            row["tsr_top1"], row["tsr_top5"], _ = evaluate(online, ds)
            del online

            row["d_shape_paper"] = round(p_c2 - p_ref, 2)
            row["d_shape_now"] = round(row["c2_top1"] - row["ref_top1"], 2)
            row["d_online_now"] = round(row["tsr_top1"] - row["ref_top1"], 2)
        except Exception as exc:                       # keep going; record why
            row["note"] = f"{type(exc).__name__}: {exc}"[:180]

        writer.writerow(row)
        fh.flush()
        print(f"{arch:<16} {ds:<14} ref {row.get('ref_top1')} "
              f"c2 {row.get('c2_top1')} tsr {row.get('tsr_top1')} "
              f"| dshape {row.get('d_shape_paper')} -> {row.get('d_shape_now')} "
              f"{row['note']}", flush=True)
        if DEV == "cuda":
            torch.cuda.empty_cache()

    fh.close()
    print("done ->", OUT, flush=True)


if __name__ == "__main__":
    main()
