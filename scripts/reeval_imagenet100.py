"""Re-score whichever ImageNet-100 arms are present locally, from their checkpoints.

Same procedure as scripts/reeval_vision_arms.py: load each archived checkpoint
and score it on the full held-out split under its own eval transform. Prints
the measured value beside the one quoted in a report so the two can be compared.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from bench.models import build_model  # noqa: E402
from bench.train_static_matched import resize_model_to_widths  # noqa: E402
from scripts.reeval_vision_arms import evaluate, params, strip_candidates  # noqa: E402

# arch, key, reported Ref / C2 / TSR from the workstation report
CELLS = [
    ("resnet18", "resnet18", 81.74, 82.68, 82.46),
    ("vgg16_bn", "vgg16bn", 85.30, 86.16, 86.06),
    ("mobilenet_v2", "mobilenetv2", 77.10, 79.78, 80.36),
    ("efficientnet_b0", "efficientnet_b0", 77.72, 80.40, 80.42),
]
DS, NCLS, HW = "imagenet100", 100, 224
EXAMPLE = torch.zeros(2, 3, HW, HW)


def main() -> None:
    print(f"{'cell':18s} {'arm':4s} {'reported':>9s} {'measured':>9s} {'diff':>7s}")
    for arch, key, r_ref, r_c2, r_tsr in CELLS:
        ref_p = ROOT / "results" / "reference" / f"{key}_{DS}.pt"
        tsr_p = ROOT / "results" / "tsrx" / f"{key}_{DS}_two_regime.pt"
        c2_p = ROOT / "results" / "static_matched" / f"{key}_{DS}_two_regime.pt"

        if ref_p.exists():
            m = build_model(arch, NCLS, cifar_stem=False)
            m.load_state_dict(torch.load(ref_p, map_location="cpu",
                                         weights_only=False)["model_state_dict"])
            top1, _, n = evaluate(m, DS)
            print(f"{arch:18s} {'Ref':4s} {r_ref:9.2f} {top1:9.2f} {top1 - r_ref:+7.2f}"
                  f"   ({params(m):,} params, {n} val images)")
            del m
        else:
            print(f"{arch:18s} {'Ref':4s} {r_ref:9.2f} {'--':>9s}   (checkpoint not on this machine)")

        if not tsr_p.exists():
            print(f"{arch:18s} {'C2/TSR':4s} {'--':>9s}   (discovery checkpoint not on this machine)")
            continue
        tsr_ck = torch.load(tsr_p, map_location="cpu", weights_only=False)
        widths = tsr_ck["discovered_widths"]

        if c2_p.exists():
            c2 = resize_model_to_widths(build_model(arch, NCLS, cifar_stem=False), widths, EXAMPLE)
            c2.load_state_dict(torch.load(c2_p, map_location="cpu",
                                          weights_only=False)["model_state_dict"])
            top1, _, _ = evaluate(c2, DS)
            print(f"{arch:18s} {'C2':4s} {r_c2:9.2f} {top1:9.2f} {top1 - r_c2:+7.2f}")
            del c2

        online = resize_model_to_widths(build_model(arch, NCLS, cifar_stem=False), widths, EXAMPLE)
        online.load_state_dict(strip_candidates(tsr_ck["model_state_dict"], online.state_dict()))
        top1, _, _ = evaluate(online, DS)
        print(f"{arch:18s} {'TSR':4s} {r_tsr:9.2f} {top1:9.2f} {top1 - r_tsr:+7.2f}")
        del online


if __name__ == "__main__":
    main()
