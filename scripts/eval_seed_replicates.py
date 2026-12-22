"""Aggregate the seed replicates with the archived seed-42 arms.

For each cell under results/seeds/, lists Ref and C2 per seed (seed 42 from
the paper's re-measured values in bench/pruning_targets.json when present,
else from the archived checkpoints), the per-seed difference C2 - Ref, and
mean +- std over seeds of each. Prints Markdown and writes
results/seed_replicates.csv.

Usage:
    python scripts/eval_seed_replicates.py
"""

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
KEY_ARCH = {"resnet18": "resnet18", "vgg16bn": "vgg16_bn", "mobilenetv2": "mobilenet_v2",
            "efficientnet_b0": "efficientnet_b0"}


def seed42(arch: str, dataset: str):
    table = ROOT / "bench" / "pruning_targets.json"
    if table.exists():
        cell = json.loads(table.read_text(encoding="utf-8")).get("cells", {}).get(f"{arch}/{dataset}")
        if cell:
            return cell["reference_top1"], cell["c2_top1"]
    key = {v: k for k, v in KEY_ARCH.items()}[arch]
    ref = ROOT / "results" / "reference" / f"{key}_{dataset}.pt"
    c2 = ROOT / "results" / "static_matched" / f"{key}_{dataset}_two_regime.pt"
    vals = []
    for p in (ref, c2):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        vals.append(100 * float(ck.get("verified_top1", 100 * ck.get("best_val_acc", ck.get("val_acc"))) / 100))
    return vals


def main() -> None:
    runs = defaultdict(dict)          # (arch, dataset) -> {seed: {"ref": acc, "c2": acc}}
    for path in sorted((ROOT / "results" / "seeds").glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        runs[(r["arch"], r["dataset"])].setdefault(r["seed"], {})[r["arm"]] = 100 * r["best_val_acc"]
    if not runs:
        raise SystemExit("no records under results/seeds/")

    rows = []
    print("| cell | seed | Ref | C2 | C2 - Ref |\n|---|---|---|---|---|")
    for (arch, dataset), by_seed in sorted(runs.items()):
        ref42, c242 = seed42(arch, dataset)
        by_seed = {42: {"ref": ref42, "c2": c242}, **by_seed}
        diffs = []
        for seed in sorted(by_seed):
            v = by_seed[seed]
            if "ref" in v and "c2" in v:
                d = v["c2"] - v["ref"]
                diffs.append(d)
                print(f"| {arch}/{dataset} | {seed} | {v['ref']:.2f} | {v['c2']:.2f} | {d:+.2f} |")
                rows.append({"arch": arch, "dataset": dataset, "seed": seed, "ref": v["ref"], "c2": v["c2"], "diff": d})
        if len(diffs) > 1:
            refs = [by_seed[s]["ref"] for s in by_seed if "ref" in by_seed[s]]
            c2s = [by_seed[s]["c2"] for s in by_seed if "c2" in by_seed[s]]
            print(f"| {arch}/{dataset} | mean ± std (n={len(diffs)}) | "
                  f"{statistics.mean(refs):.2f} ± {statistics.stdev(refs):.2f} | "
                  f"{statistics.mean(c2s):.2f} ± {statistics.stdev(c2s):.2f} | "
                  f"{statistics.mean(diffs):+.2f} ± {statistics.stdev(diffs):.2f} |")
    out = ROOT / "results" / "seed_replicates.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["arch", "dataset", "seed", "ref", "c2", "diff"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
