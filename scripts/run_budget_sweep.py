"""Budget sweep: where do width-allocation methods separate?

At 85% of the dense count every arm of the growth ablation sits within seed
noise of every other and of the dense network (reports/ABLATIONS.md), so that
budget cannot rank methods. This campaign repeats the comparison at tighter
budgets and adds the two controls the comparison was missing.

For every cell, seed and budget ratio b, at the count int(dense * b):

  nobank          bank-free removal-only TSR, one run          online + C2
  calibrated      TSR with calibrated growth (optional arm)    online + C2
  oto             OTOv2 / DHSPG, one run (ResNet-18, VGG-16)   online + C2
  hesso           HESSO (2024, OTO library 3.x), one run       online + C2
  isotaylor_scratch   Isomorphic Pruning (ECCV 2024), group-Taylor importance,
                      pruned from the dense reference, widths retrained      C2
  isomorphic_scratch  the same with group-magnitude importance              C2
  l1_scratch      l1-pruned from the dense reference, widths retrained   C2
  taylor_scratch  Taylor-pruned from the dense reference, widths retrained   C2
  uniform         every editable group scaled by one factor              C2
  randw           random per-group factors, same count                   C2

plus one dense reference per cell and seed, shared by all budgets. "C2" is a
from-scratch retrain of a width vector under the shared recipe, so the C2
column compares architectures and nothing else.

Layout (each job resumable; a finished job leaves a JSON summary):

    <out>/ref/<cell>/ref_s<seed>.pt
    <out>/b<pct>/<cell>/<arm>_s<seed>.pt        online runs
    <out>/b<pct>/<cell>/<arm>_c2_s<seed>.pt     retrains / static widths

Examples:
    python scripts/run_budget_sweep.py --dry-run
    python scripts/run_budget_sweep.py --budgets 0.5 --seeds 42 --gpus 0 1
    python scripts/run_budget_sweep.py --arms uniform randw --ref-root results/ablations
    python scripts/run_budget_sweep.py --cells resnet50/imagenet100 --seeds 42 --budgets 0.5   # larger scale
    python scripts/eval_budget_sweep.py
"""

import argparse
import json
import queue
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import scripts.run_ablations as ra  # noqa: E402
from scripts.make_width_controls import budget_tag, control_specs  # noqa: E402

ONLINE = {  # arm -> extra bench.train_tsrx arguments
    "nobank": ["--growth", "off", "--k", "0"],
    "calibrated": ["--growth", "calibrated"],
}
PRUNED = {"l1_scratch": "l1", "taylor_scratch": "taylor",
          "isotaylor_scratch": "isomorphic_taylor", "isomorphic_scratch": "isomorphic"}
CONTROLS = ("uniform", "randw")
OTO_ARCHS = ("resnet18", "vgg16_bn")
OTO_DATASETS = ("cifar10", "cifar100")
HESSO_ARCHS = ("resnet18", "resnet50", "vgg16_bn", "mobilenet_v2")
HESSO_DATASETS = ("cifar10", "cifar100", "imagenet100")
ALL_ARMS = ["ref"] + list(ONLINE) + ["oto", "hesso"] + list(PRUNED) + list(CONTROLS)


def dense_count(arch: str, ds: str) -> int:
    from bench.models import build_model
    from bench.width_controls import DATASETS, count_params
    num_classes, _, cifar_stem = DATASETS[ds]
    return count_params(build_model(arch, num_classes, cifar_stem=cifar_stem))


def find_ref(args, cell_key: str, seed: int) -> Path:
    """An existing finished reference under --ref-root, else the sweep's own path."""
    own = Path(args.out_root) / "ref" / cell_key / f"ref_s{seed}.pt"
    if args.ref_root:
        other = Path(args.ref_root) / cell_key / f"ref_s{seed}.pt"
        if ra.done(other):
            return other
    return own


def build(args):
    """(reference chains, all other chains). Seed-major, then budget, then cell."""
    py = sys.executable
    common = ["--epochs", str(args.epochs), "--batch-size", str(getattr(args, "batch_size", 128)),
              "--num-workers", str(args.num_workers), "--data-root", args.data_root]
    ref_chains, chains = [], []
    for seed in args.seeds:
        for cell in args.cells:
            arch, ds = cell.split("/")
            key = f"{ra.ARCH_KEY[arch]}_{ds}"
            ref = find_ref(args, key, seed)
            need_ref = "ref" in args.arms or any(a in args.arms for a in PRUNED)
            if need_ref and not ra.done(ref):
                ref_chains.append([(ref, [py, "-m", "bench.train_reference", "--arch", arch, "--dataset", ds,
                                          "--seed", str(seed), "--out", str(ref)] + common,
                                    {"arm": "ref", "arch": arch, "dataset": ds, "seed": seed, "kind": "ref"})])
            dense = dense_count(arch, ds) if any(a in args.arms for a in PRUNED) else None
            for b in args.budgets:
                cdir = Path(args.out_root) / budget_tag(b) / key
                meta0 = {"arch": arch, "dataset": ds, "seed": seed, "budget_ratio": b}

                def c2_job(arm, source):
                    out = cdir / f"{arm}_c2_s{seed}.pt"
                    return (out, [py, "-m", "bench.train_static_matched", "--tsrx-checkpoint", str(source),
                                  "--seed", str(seed), "--out", str(out)] + common,
                            dict(meta0, arm=arm, kind="c2"))

                for arm in [a for a in args.arms if a in ONLINE]:
                    disc = cdir / f"{arm}_s{seed}.pt"
                    chains.append([
                        (disc, [py, "-m", "bench.train_tsrx", "--arch", arch, "--dataset", ds, "--seed", str(seed),
                                "--budget-ratio", str(b), "--max-prunes-per-update", str(args.max_prunes_per_update),
                                "--budget-end-frac", str(args.budget_end_frac), "--out", str(disc)]
                         + ONLINE[arm] + list(getattr(args, "tsrx_extra", None) or []) + common,
                         dict(meta0, arm=arm, kind="online")),
                        c2_job(arm, disc)])
                if "oto" in args.arms and arch in OTO_ARCHS and ds in OTO_DATASETS:
                    disc = cdir / f"oto_s{seed}.pt"
                    chains.append([
                        (disc, [py, "-m", "bench.train_oto", "--arch", arch, "--dataset", ds, "--seed", str(seed),
                                "--budget-ratio", str(b), "--out", str(disc)] + common,
                         dict(meta0, arm="oto", kind="online")),
                        c2_job("oto", disc)])
                if "hesso" in args.arms and arch in HESSO_ARCHS and ds in HESSO_DATASETS:
                    disc = cdir / f"hesso_s{seed}.pt"
                    chains.append([
                        (disc, [py, "-m", "bench.train_hesso", "--arch", arch, "--dataset", ds, "--seed", str(seed),
                                "--budget-ratio", str(b), "--out", str(disc)] + common,
                         dict(meta0, arm="hesso", kind="online")),
                        c2_job("hesso", disc)])
                for arm in [a for a in args.arms if a in PRUNED]:
                    out = cdir / f"{arm}_c2_s{seed}.pt"
                    chains.append([(out, [py, "-m", "bench.prune_baseline", "--arch", arch, "--dataset", ds,
                                          "--criterion", PRUNED[arm], "--mode", "scratch", "--reference", str(ref),
                                          "--target-params", str(int(dense * b)), "--seed", str(seed),
                                          "--out", str(out)] + common,
                                    dict(meta0, arm=arm, kind="c2", reference=str(ref)))])
                wanted = [a for a in args.arms if a in CONTROLS]
                if wanted and not all(ra.done(cdir / f"{a}_c2_s{seed}.pt") for a in wanted):
                    for spec in control_specs(arch, ds, b, [seed]):
                        if spec["arm"] not in wanted:
                            continue
                        stub = cdir / f"{spec['arm']}_s{seed}_widths.pt"
                        if not args.dry_run:
                            cdir.mkdir(parents=True, exist_ok=True)
                            (cdir / f"{spec['arm']}_s{seed}_spec.json").write_text(json.dumps(spec, indent=1),
                                                                                   encoding="utf-8")
                            torch.save({"args": {"arch": arch, "dataset": ds, "cifar_stem": spec["cifar_stem"],
                                                 "seed": seed},
                                        "final_widths": {int(t): int(w) for t, w in spec["final_widths"].items()},
                                        "params": spec["params"], "target_params": spec["target_params"]}, stub)
                        chains.append([c2_job(spec["arm"], stub)])
    return ref_chains, chains


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", nargs="*", default=["resnet18/cifar100", "mobilenet_v2/cifar100"])
    ap.add_argument("--budgets", nargs="*", type=float, default=[0.7, 0.5, 0.3])
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44])
    ap.add_argument("--arms", nargs="*", choices=ALL_ARMS,
                    default=["ref", "nobank", "oto", "l1_scratch", "taylor_scratch", "uniform", "randw"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=128, help="every arm of the sweep uses this batch size")
    ap.add_argument("--max-prunes-per-update", type=int, default=32,
                    help="forced removals per update (at most one per group, so 32 means every group). "
                         "With the released 4 the archived MobileNetV2 runs sat at the cap in 290 of 300 "
                         "over-budget updates and reached the 85%% target only at step 30,100 of 39,100; "
                         "a tighter budget would not be reached at all")
    ap.add_argument("--budget-end-frac", type=float, default=0.5)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--concurrent", type=int, default=2)
    ap.add_argument("--gpus", nargs="*", default=None, help="GPU ids; one chain pinned to each")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "sweep"))
    ap.add_argument("--ref-root", default=str(ROOT / "results" / "ablations"),
                    help="reuse finished dense references found here (<cell>/ref_s<seed>.pt)")
    ap.add_argument("--stop-starting-after", type=float, default=None, metavar="HOURS")
    ap.add_argument("--tsrx-extra", nargs=argparse.REMAINDER, default=None,
                    help="everything after this flag is appended to every TSR discovery command. Must come last")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.stop_starting_after is not None:
        ra._stop_after_s = args.stop_starting_after * 3600
    if args.gpus:
        ra._gpu_pool = queue.Queue()
        for g in args.gpus:
            ra._gpu_pool.put(g)
        args.concurrent = len(args.gpus)

    ref_chains, chains = build(args)
    ra.say(f"budget sweep: {len(ref_chains)} reference jobs, then {len(chains)} chains "
           f"({sum(len(c) for c in chains)} jobs), concurrent={args.concurrent}")
    for phase in (ref_chains, chains):   # references first: the pruned arms read them
        with ThreadPoolExecutor(max_workers=max(1, args.concurrent)) as pool:
            for f in [pool.submit(ra.run_chain, c, args.dry_run) for c in phase]:
                f.result()
    ra.say("done; aggregate with: python scripts/eval_budget_sweep.py")


if __name__ == "__main__":
    main()
