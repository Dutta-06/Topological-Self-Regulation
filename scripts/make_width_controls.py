"""Write the uniform- and random-width controls as C2 width specs.

For every cell, budget and seed this writes two specs under
<out>/specs/b<pct>/<cell>/ that scripts/run_c2_from.py trains from scratch
under the shared recipe:

  uniform_s<seed>.json   every editable group scaled by one factor
  randw_s<seed>.json     random per-group factors (draw seed = training seed)

Both sit at or just below int(dense * budget), the count the controller and
OTOv2 are given. Building the specs needs no data and no GPU.

    python scripts/make_width_controls.py --budgets 0.85 0.7 0.5 0.3
    python scripts/make_width_controls.py --match results/ablations/*/free_s*.json   # at a run's own size
    python scripts/run_c2_from.py --specs results/sweep/specs/b70/*/*.json --out-root results/sweep/b70
"""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bench.models import build_model  # noqa: E402
from bench.width_controls import (DATASETS, count_params, editable_widths, random_widths,  # noqa: E402
                                  uniform_widths)

ARCH_KEY = {"resnet18": "resnet18", "resnet50": "resnet50", "vgg16_bn": "vgg16bn",
            "mobilenet_v2": "mobilenetv2", "efficientnet_b0": "efficientnet_b0"}


def budget_tag(ratio: float) -> str:
    return f"b{int(round(ratio * 100)):02d}"


def control_specs(arch: str, dataset: str, ratio: float, seeds, min_size: int = 8, spread: float = 0.5,
                  target_params: int = None, suffix: str = ""):
    """Yield one spec dict per (control, seed). `target_params` overrides the
    count implied by `ratio`; `suffix` is appended to the arm names."""
    num_classes, hw, cifar_stem = DATASETS[dataset]
    example = torch.zeros(2, 3, hw, hw)

    def build():
        return build_model(arch, num_classes, cifar_stem=cifar_stem)

    dense = count_params(build())
    target = int(dense * ratio) if target_params is None else int(target_params)
    ratio = target / dense
    base = editable_widths(build, example)
    common = {"arch": arch, "dataset": dataset, "cifar_stem": cifar_stem, "budget_ratio": ratio,
              "dense_params": dense, "target_params": target, "min_size": min_size,
              "dense_widths": {str(t): w for t, w in sorted(base.items())}}
    uw, up = uniform_widths(build, example, target, min_size)
    for seed in seeds:
        yield dict(common, arm="uniform" + suffix, seed=seed, params=up, widths_from="uniform scale",
                   final_widths={str(t): w for t, w in sorted(uw.items())})
        rw, rp = random_widths(build, example, target, seed=seed, min_size=min_size, spread=spread)
        yield dict(common, arm="randw" + suffix, seed=seed, params=rp, spread=spread,
                   widths_from=f"random factors U({1 - spread:g}, {1 + spread:g}), draw seed {seed}",
                   final_widths={str(t): w for t, w in sorted(rw.items())})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", nargs="*", default=["resnet18/cifar100", "mobilenet_v2/cifar100"])
    ap.add_argument("--budgets", nargs="*", type=float, default=[0.7, 0.5, 0.3])
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44])
    ap.add_argument("--min-size", type=int, default=8, help="width floor, as in the controller")
    ap.add_argument("--spread", type=float, default=0.5)
    ap.add_argument("--out", default=str(ROOT / "results" / "sweep"))
    ap.add_argument("--match", nargs="*", default=None, metavar="RUN.json",
                    help="instead of --cells/--budgets: summaries of finished runs (e.g. budget-free ones). "
                         "Writes controls at each run's own final count and seed, as arms uniform_<arm> / "
                         "randw_<arm>, under <out>/specs/match/<cell>/")
    args = ap.parse_args()
    if args.match:
        for path in args.match:
            rec = json.loads(Path(path).read_text(encoding="utf-8"))
            arch, ds, seed, arm = rec["arch"], rec["dataset"], int(rec["seed"]), rec["arm"]
            d = Path(args.out) / "specs" / "match" / f"{ARCH_KEY[arch]}_{ds}"
            d.mkdir(parents=True, exist_ok=True)
            for spec in control_specs(arch, ds, 1.0, [seed], args.min_size, args.spread,
                                      target_params=int(rec["params"]), suffix=f"_{arm}"):
                spec["matched_to"] = str(path)
                (d / f"{spec['arm']}_s{seed}.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
                print(f"{arch}/{ds} {spec['arm']} s{seed}: {spec['params']:,} params "
                      f"(run: {rec['params']:,}, {100 * spec['budget_ratio']:.1f}% of dense)")
        return
    for cell in args.cells:
        arch, ds = cell.split("/")
        for ratio in args.budgets:
            d = Path(args.out) / "specs" / budget_tag(ratio) / f"{ARCH_KEY[arch]}_{ds}"
            d.mkdir(parents=True, exist_ok=True)
            for spec in control_specs(arch, ds, ratio, args.seeds, args.min_size, args.spread):
                (d / f"{spec['arm']}_s{spec['seed']}.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
                gap = 100 * (1 - spec["params"] / spec["target_params"])
                print(f"{cell} {budget_tag(ratio)} {spec['arm']:8s} s{spec['seed']}: {spec['params']:,} params "
                      f"({gap:.3f}% under the target {spec['target_params']:,})")


if __name__ == "__main__":
    main()
