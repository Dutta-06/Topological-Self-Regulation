"""Growth-ablation campaign (rebuttal): does gradient-directed growth matter?

For each cell and seed this trains, under one shared recipe:

  ref        dense reference                              (bench.train_reference)
  released   TSR-X as published: growth=grad, prune_first (bench.train_tsrx)
  fixed      growth=grad, grow_first -- births keep the measured direction
  off        growth=off: removal-only TSR-X, same schedule/scores/bank
  random     growth group drawn at random, released cadence (grow_first)
  cost       growth group = cheapest feasible one (grow_first)
  calibrated growth certified by measured loss changes (tsrx/alloc/calibrated.py)
  free       no parameter budget: edits decided on held-out data, size is an outcome

and, for the arms in --c2-arms, the static-matched retrain (C2) of each
discovered architecture from its converged widths (bench.train_static_matched).

Every job is resumable: an output whose checkpoint carries `complete` is
skipped, an interrupted one is retrained from scratch. Each finished job
writes a JSON summary next to its checkpoint; aggregate with
scripts/eval_ablations.py.

Jobs are grouped into chains (discovery -> its C2; or ref) and chains run
`--concurrent` at a time, ordered seed-major so that a complete first seed
across every arm arrives before any second seed.

Examples:
    python scripts/run_ablations.py --dry-run
    python scripts/run_ablations.py --cells resnet18/cifar100 --seeds 42 --concurrent 2
    python scripts/run_ablations.py --arms released off --seeds 43 44 --out-root /kaggle/working/ablations
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
ARCH_KEY = {"resnet18": "resnet18", "resnet50": "resnet50", "vgg16_bn": "vgg16bn",
            "mobilenet_v2": "mobilenetv2", "efficientnet_b0": "efficientnet_b0"}
ARMS = {  # name -> (--growth, --exchange-order)
    "released": ("grad", "prune_first"),
    "fixed": ("grad", "grow_first"),
    "off": ("off", "prune_first"),
    "random": ("random", "grow_first"),
    "cost": ("cost", "grow_first"),
    "nobank": ("off", "prune_first"),   # removal-only with no candidate bank (--k 0)
    # ResNet-18 only: start from a deliberately mis-allocated network at the dense
    # count (scripts/make_misalloc_widths.py); the ratio puts the target on 85% of
    # the DENSE count, as in every other arm
    "misalloc_released": ("grad", "prune_first"),
    "misalloc_off": ("off", "prune_first"),
    # Calibrated growth (tsrx/alloc/calibrated.py): births measured in loss units on
    # held-out batches, trained candidate features, newborn protection. Run it where
    # only growth can help: from the mis-allocated start, and with --budget-ratio 1.0
    # (no parameters to shed, so every edit is an exchange).
    "calibrated": ("calibrated", "grow_first"),
    "misalloc_calibrated": ("calibrated", "grow_first"),
    # Budget-free: no parameter target; edits decided on held-out data (--budget-ratio is ignored).
    # Its final size is an outcome, so match controls to it afterwards:
    #   python scripts/make_width_controls.py --match results/ablations/<cell>/free_s*.json
    "free": ("free", "grow_first"),
    "misalloc_free": ("free", "grow_first"),
}
_MISALLOC = ["--init-widths", "results/misalloc/resnet18_cifar100.json", "--budget-ratio", "0.8482104"]
ARM_EXTRA = {"nobank": ["--k", "0"], "misalloc_released": _MISALLOC, "misalloc_off": _MISALLOC,
             "misalloc_calibrated": _MISALLOC, "misalloc_free": _MISALLOC}
_print_lock = threading.Lock()


def say(msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def done(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        return bool(torch.load(path, map_location="cpu", weights_only=False).get("complete"))
    except Exception:
        return False


def summarize(path: Path, meta: dict, seconds: float) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    out = dict(meta)
    widths = ck.get("final_widths") or ck.get("discovered_widths")
    for key, val in (("final_widths", widths), ("target_params", ck.get("target_params")),
                     ("budget_met", ck.get("budget_met")), ("newborn_stats", ck.get("newborn_stats")),
                     ("struct_holdout", ck.get("struct_holdout"))):
        if val is not None:
            out[key] = val
    js = path.with_suffix(".json")
    if js.exists():  # a driver that writes its own record there (bench/prune_baseline.py): keep it
        try:
            prior = json.loads(js.read_text(encoding="utf-8"))
            if "kind" not in prior:
                out["driver_record"] = {k: v for k, v in prior.items() if k not in ("environment",)}
        except Exception:
            pass
    out.update({
        "best_val_acc": float(ck.get("best_val_acc", ck.get("val_acc", float("nan")))),
        "final_val_acc": ck.get("final_val_acc"),
        "best_epoch": int(ck.get("epoch", -1)),
        "params": int(ck.get("final_params", ck.get("params", 0)) or 0),
        "baseline_params": ck.get("baseline_params"),
        "port_init_counts": ck.get("port_init_counts"),
        "max_port_magnitude": ck.get("max_port_magnitude"),
        "wall_seconds": seconds,
        "train_seconds": ck.get("train_seconds"),
        "checkpoint": path.name,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    })
    path.with_suffix(".json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out


_t_start = time.time()
_stop_after_s = None  # --stop-starting-after, in seconds


def run_job(out: Path, cmd: list, meta: dict, dry_run: bool, gpu: str = None) -> bool:
    if done(out):
        say(f"skip  {out.parent.name}/{out.name} (complete)")
        return True
    if _stop_after_s is not None and time.time() - _t_start > _stop_after_s:
        say(f"defer {out.parent.name}/{out.name} (past --stop-starting-after; rerun to resume)")
        return False
    say(f"start {out.parent.name}/{out.name}" + (f" [gpu {gpu}]" if gpu is not None else ""))
    if dry_run:
        say("      $ " + " ".join(map(str, cmd)))
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    t0 = time.time()
    logfile = out.with_suffix(".log")
    with logfile.open("w", encoding="utf-8") as fh:
        res = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)
    if res.returncode != 0 or not out.exists():
        say(f"FAIL  {out.parent.name}/{out.name} (exit {res.returncode}; see {logfile})")
        return False
    ck = torch.load(out, map_location="cpu", weights_only=False)
    if not ck.get("complete"):  # C2 driver does not set it; a zero exit means it finished
        ck["complete"] = True
        torch.save(ck, out)
    s = summarize(out, meta, time.time() - t0)
    say(f"done  {out.parent.name}/{out.name} best={s['best_val_acc']:.4f} "
        f"final={s['final_val_acc'] if s['final_val_acc'] is not None else float('nan'):.4f} "
        f"params={s['params']:,} ({s['wall_seconds'] / 3600:.2f} h)")
    return True


def build_chains(args) -> list:
    """Seed-major list of chains; each chain is a list of (out, cmd, meta)."""
    py = sys.executable
    common = ["--epochs", str(args.epochs), "--batch-size", "128",
              "--num-workers", str(args.num_workers), "--data-root", args.data_root]
    chains = []
    skip = set(args.skip or [])
    for seed in args.seeds:
        for cell in args.cells:
            if f"{cell}:{seed}" in skip:
                continue
            arch, ds = cell.split("/")
            cdir = Path(args.out_root) / f"{ARCH_KEY[arch]}_{ds}"
            if "ref" in args.arms:
                out = cdir / f"ref_s{seed}.pt"
                chains.append([(out,
                                [py, "-m", "bench.train_reference", "--arch", arch, "--dataset", ds,
                                 "--seed", str(seed), "--out", str(out)] + common,
                                {"arm": "ref", "arch": arch, "dataset": ds, "seed": seed, "kind": "ref"})])
            for arm in [a for a in args.arms if a in ARMS]:
                growth, order = ARMS[arm]
                disc = cdir / f"{arm}_s{seed}.pt"
                chain = [(disc,
                          [py, "-m", "bench.train_tsrx", "--arch", arch, "--dataset", ds,
                           "--seed", str(seed), "--budget-ratio", str(args.budget_ratio),
                           "--growth", growth, "--exchange-order", order, "--out", str(disc)]
                          + ARM_EXTRA.get(arm, []) + list(args.tsrx_extra or []) + common,
                          {"arm": arm, "arch": arch, "dataset": ds, "seed": seed, "kind": "online",
                           "growth": growth, "exchange_order": order})]
                if arm in args.c2_arms:
                    c2 = cdir / f"{arm}_c2_s{seed}.pt"
                    chain.append((c2,
                                  [py, "-m", "bench.train_static_matched", "--tsrx-checkpoint", str(disc),
                                   "--seed", str(seed), "--out", str(c2)] + common,
                                  {"arm": arm, "arch": arch, "dataset": ds, "seed": seed, "kind": "c2",
                                   "growth": growth, "exchange_order": order}))
                chains.append(chain)
    return chains


_gpu_pool = None  # queue of free GPU ids when --gpus is given


def run_chain(chain: list, dry_run: bool) -> None:
    gpu = _gpu_pool.get() if _gpu_pool is not None else None
    try:
        for out, cmd, meta in chain:
            if not run_job(out, cmd, meta, dry_run, gpu):
                say(f"chain stopped after failure of {out.name}")
                return
    finally:
        if _gpu_pool is not None:
            _gpu_pool.put(gpu)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", nargs="*", default=["resnet18/cifar100", "vgg16_bn/cifar100"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44])
    ap.add_argument("--arms", nargs="*", default=["ref", "released", "fixed", "off", "random", "cost"],
                    choices=["ref"] + list(ARMS))
    ap.add_argument("--c2-arms", nargs="*", default=["released", "fixed", "off"], choices=list(ARMS))
    ap.add_argument("--budget-ratio", type=float, default=0.85)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--concurrent", type=int, default=2, help="chains trained at the same time on this GPU")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "ablations"))
    ap.add_argument("--gpus", nargs="*", default=None,
                    help="GPU ids; each running chain is pinned to one (CUDA_VISIBLE_DEVICES) and "
                         "--concurrent defaults to their number. e.g. --gpus 0 1 on a Kaggle T4x2")
    ap.add_argument("--skip", nargs="*", default=None,
                    help="cell:seed slices another machine is running, e.g. vgg16_bn/cifar100:44")
    ap.add_argument("--stop-starting-after", type=float, default=None, metavar="HOURS",
                    help="start no new job after this many hours (running jobs finish); for capped "
                         "sessions such as Kaggle's 12 h")
    ap.add_argument("--tsrx-extra", nargs=argparse.REMAINDER, default=None,
                    help="everything after this flag is appended to every discovery command, e.g. "
                         "--arms free --out-root results/free_p1e-7 --tsrx-extra --price 1e-7. Must come last")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    global _gpu_pool, _stop_after_s
    if args.stop_starting_after is not None:
        _stop_after_s = args.stop_starting_after * 3600
    if args.gpus:
        _gpu_pool = queue.Queue()
        for g in args.gpus:
            _gpu_pool.put(g)
        args.concurrent = len(args.gpus)

    chains = build_chains(args)
    say(f"{len(chains)} chains, {sum(len(c) for c in chains)} jobs, concurrent={args.concurrent}"
        + (f", gpus={args.gpus}" if args.gpus else ""))
    with ThreadPoolExecutor(max_workers=max(1, args.concurrent)) as pool:
        for f in [pool.submit(run_chain, c, args.dry_run) for c in chains]:
            f.result()
    say("all chains finished; aggregate with: python scripts/eval_ablations.py")


if __name__ == "__main__":
    main()
