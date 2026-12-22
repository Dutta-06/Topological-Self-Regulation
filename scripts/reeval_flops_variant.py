"""Re-measure the FLOP-budget arms the way the main vision table was measured.

The runs store their own checkpoint-selection accuracy. Every value in the
paper's vision table was instead re-scored from the archived checkpoint on the
full held-out split (scripts/reeval_vision_arms.py), so the FLOP-budget arms
are re-scored the same way here and the two budgets can be compared directly.

Run on the flops-budget branch (it needs tsrx.alloc.cost.model_flops).
Writes results/flops_variant_reeval.csv.
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from bench.models import build_model  # noqa: E402
from bench.train_static_matched import resize_model_to_widths  # noqa: E402
from scripts.reeval_vision_arms import evaluate, params, strip_candidates  # noqa: E402
from tsrx.alloc.cost import model_flops  # noqa: E402

# arch name for build_model -> key used in results/ filenames
ARCH_KEY = {"resnet18": "resnet18", "vgg16_bn": "vgg16bn",
            "mobilenet_v2": "mobilenetv2", "efficientnet_b0": "efficientnet_b0"}
CELLS = [("efficientnet_b0", "cifar10", 10), ("efficientnet_b0", "cifar100", 100),
         ("mobilenet_v2", "cifar10", 10), ("mobilenet_v2", "cifar100", 100)]
EXAMPLE = torch.zeros(2, 3, 32, 32)


def main() -> None:
    rows = []
    for arch, dataset, ncls in CELLS:
        key = ARCH_KEY[arch]
        tsrx_p = ROOT / "results" / "tsrx_flops" / f"{key}_{dataset}_flops.pt"
        c2_p = ROOT / "results" / "static_matched_flops" / f"{key}_{dataset}_flops.pt"
        if not (tsrx_p.exists() and c2_p.exists()):
            print(f"missing checkpoints for {arch}/{dataset}; skipped")
            continue
        tsr_ck = torch.load(tsrx_p, map_location="cpu", weights_only=False)
        c2_ck = torch.load(c2_p, map_location="cpu", weights_only=False)
        widths = tsr_ck["discovered_widths"]

        reference = build_model(arch, ncls, cifar_stem=True)
        reference.load_state_dict(torch.load(ROOT / "results" / "reference" / f"{key}_{dataset}.pt",
                                             map_location="cpu", weights_only=False)["model_state_dict"])
        ref_top1, _, _ = evaluate(reference, dataset)
        ref_params, ref_flops = params(reference), model_flops(reference, EXAMPLE)
        del reference

        c2 = resize_model_to_widths(build_model(arch, ncls, cifar_stem=True), widths, EXAMPLE)
        c2.load_state_dict(c2_ck["model_state_dict"])
        c2_top1, _, _ = evaluate(c2, dataset)
        c2_params, c2_flops = params(c2), model_flops(c2, EXAMPLE)
        del c2

        online = resize_model_to_widths(build_model(arch, ncls, cifar_stem=True), widths, EXAMPLE)
        online.load_state_dict(strip_candidates(tsr_ck["model_state_dict"], online.state_dict()))
        tsr_top1, _, _ = evaluate(online, dataset)
        del online

        rows.append({
            "arch": arch, "dataset": dataset,
            "ref_top1": ref_top1, "c2_top1": c2_top1, "tsr_top1": tsr_top1,
            "ref_params": ref_params, "c2_params": c2_params,
            "ref_flops": ref_flops, "c2_flops": c2_flops,
            "dP": round(100 * (c2_params / ref_params - 1), 2),
            "dF": round(100 * (c2_flops / ref_flops - 1), 2),
            "delta": round(c2_top1 - ref_top1, 2),
        })
        r = rows[-1]
        print(f"{arch}/{dataset}: ref {ref_top1:.2f}  c2 {c2_top1:.2f}  tsr {tsr_top1:.2f}  "
              f"dP {r['dP']:+.2f}%  dF {r['dF']:+.2f}%")

    out = ROOT / "results" / "flops_variant_reeval.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
