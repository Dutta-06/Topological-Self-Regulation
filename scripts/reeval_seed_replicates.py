"""Re-measure the seed replicates the way the main tables were measured.

Every value in the paper's vision table was re-scored from its archived
checkpoint on the full held-out set by scripts/reeval_vision_arms.py. The seed
runs store their own checkpoint-selection accuracy instead, so this script
re-scores seeds 43 and 44 with exactly that procedure, and re-scores the
seed-42 pair from the archived checkpoints in the same pass, so a seed table
compares like with like.

Writes results/seed_replicates_reeval.csv and prints the per-cell summary.
"""

import csv
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from bench.models import build_model  # noqa: E402
from bench.train_static_matched import resize_model_to_widths  # noqa: E402
from scripts.reeval_vision_arms import evaluate, params  # noqa: E402

CELLS = [("mobilenet_v2", "mobilenetv2", "cifar10", 10), ("mobilenet_v2", "mobilenetv2", "cifar100", 100)]
SEEDS = [42, 43, 44]
EXAMPLE = torch.zeros(2, 3, 32, 32)


def arm_paths(key: str, dataset: str, seed: int):
    """(reference ckpt, static-matched ckpt, tsrx ckpt) for one seed."""
    tsrx = ROOT / "results" / "tsrx" / f"{key}_{dataset}_two_regime.pt"
    if seed == 42:                                      # the archived campaign
        return (ROOT / "results" / "reference" / f"{key}_{dataset}.pt",
                ROOT / "results" / "static_matched" / f"{key}_{dataset}_two_regime.pt", tsrx)
    seeds = ROOT / "results" / "seeds"
    return (seeds / f"{key}_{dataset}_ref_s{seed}.pt",
            seeds / f"{key}_{dataset}_c2_s{seed}.pt", tsrx)


def main() -> None:
    rows = []
    for arch, key, dataset, nc in CELLS:
        widths = torch.load(ROOT / "results" / "tsrx" / f"{key}_{dataset}_two_regime.pt",
                            map_location="cpu", weights_only=False)["discovered_widths"]
        for seed in SEEDS:
            ref_p, c2_p, _ = arm_paths(key, dataset, seed)
            if not (ref_p.exists() and c2_p.exists()):
                print(f"missing {arch}/{dataset} seed {seed}; skipped")
                continue
            reference = build_model(arch, nc, cifar_stem=True)
            reference.load_state_dict(torch.load(ref_p, map_location="cpu",
                                                 weights_only=False)["model_state_dict"])
            ref_top1, _, n = evaluate(reference, dataset)
            ref_params = params(reference)
            del reference

            c2 = resize_model_to_widths(build_model(arch, nc, cifar_stem=True), widths, EXAMPLE)
            c2.load_state_dict(torch.load(c2_p, map_location="cpu",
                                          weights_only=False)["model_state_dict"])
            c2_top1, _, _ = evaluate(c2, dataset)
            c2_params = params(c2)
            del c2

            rows.append({"arch": arch, "dataset": dataset, "seed": seed,
                         "ref_top1": ref_top1, "c2_top1": c2_top1,
                         "diff": round(c2_top1 - ref_top1, 2),
                         "ref_params": ref_params, "c2_params": c2_params, "n_val": n})
            print(f"{arch}/{dataset} seed {seed}: ref {ref_top1:.2f}  c2 {c2_top1:.2f}  "
                  f"diff {c2_top1 - ref_top1:+.2f}")

    out = ROOT / "results" / "seed_replicates_reeval.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print()
    for arch, _, dataset, _ in CELLS:
        vals = [r for r in rows if r["arch"] == arch and r["dataset"] == dataset]
        if len(vals) < 2:
            continue
        def ms(field):
            xs = [v[field] for v in vals]
            return statistics.mean(xs), statistics.stdev(xs)
        (rm, rs), (cm, cs), (dm, ds) = ms("ref_top1"), ms("c2_top1"), ms("diff")
        print(f"{arch}/{dataset} (n={len(vals)}): ref {rm:.2f}+-{rs:.2f}  "
              f"c2 {cm:.2f}+-{cs:.2f}  c2-ref {dm:+.2f}+-{ds:.2f}")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
