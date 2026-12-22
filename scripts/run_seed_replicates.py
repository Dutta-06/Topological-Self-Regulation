"""Seed replicates of the dense reference and the C2 control for chosen cells.

Answers the reviewer's question about single-seed margins: for each cell,
retrains Ref and C2 (the archived discovered widths, retrained from scratch)
under seeds other than the archived 42, so the C2 - Ref difference gets a
mean and a spread. The discovered widths are NOT re-searched; the seed only
changes initialization and data order, so each (Ref, C2) pair at one seed is
still a matched pair.

Runs the cells concurrently (one pipeline per cell, sequential within it) and
writes results/seeds/<cell>_{ref,c2}_s<seed>.pt plus a JSON record each;
scripts/eval_seed_replicates.py aggregates them with the seed-42 values.

Usage:
    python scripts/run_seed_replicates.py                                   # MobileNetV2 x CIFARs, seeds 43 44
    python scripts/run_seed_replicates.py --cells resnet18/cifar100 --seeds 43 44 45
    python scripts/run_seed_replicates.py --concurrent 1                    # one at a time
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
ARCH_KEY = {"resnet18": "resnet18", "vgg16_bn": "vgg16bn",
            "mobilenet_v2": "mobilenetv2", "efficientnet_b0": "efficientnet_b0"}
OUT = ROOT / "results" / "seeds"


def done(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return ck.get("complete", ck.get("epoch", 0) >= 90)
    except Exception:
        return False


def record(path: Path, arm: str, arch: str, dataset: str, seed: int, seconds: float) -> None:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    out = {"arm": arm, "arch": arch, "dataset": dataset, "seed": seed,
           "best_val_acc": float(ck.get("best_val_acc", ck.get("val_acc"))),
           "params": int(ck.get("params", sum(v.numel() for v in ck["model_state_dict"].values()))),
           "epoch": int(ck.get("epoch", -1)), "seconds": seconds, "checkpoint": path.name,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    path.with_suffix(".json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def pipeline(arch: str, dataset: str, seeds, num_workers: int, dry_run: bool) -> str:
    key = ARCH_KEY[arch]
    tsrx_ckpt = ROOT / "results" / "tsrx" / f"{key}_{dataset}_two_regime.pt"
    if not tsrx_ckpt.exists():
        return f"{arch}/{dataset}: no discovery checkpoint at {tsrx_ckpt.name}; skipped"
    log = []
    for seed in seeds:
        jobs = [
            ("ref", OUT / f"{key}_{dataset}_ref_s{seed}.pt",
             [sys.executable, "-m", "bench.train_reference", "--arch", arch, "--dataset", dataset,
              "--epochs", "100", "--batch-size", "128", "--seed", str(seed),
              "--num-workers", str(num_workers)]),
            ("c2", OUT / f"{key}_{dataset}_c2_s{seed}.pt",
             [sys.executable, "-m", "bench.train_static_matched", "--tsrx-checkpoint", str(tsrx_ckpt),
              "--epochs", "100", "--batch-size", "128", "--seed", str(seed),
              "--num-workers", str(num_workers)]),
        ]
        for arm, out, cmd in jobs:
            cmd += ["--out", str(out)]
            if done(out):
                log.append(f"skip {out.name} (complete)")
                continue
            print(f"[{arch}/{dataset} seed {seed} {arm}] $ {' '.join(cmd)}", flush=True)
            if dry_run:
                continue
            t0 = time.time()
            logfile = out.with_suffix(".log")
            with logfile.open("w", encoding="utf-8") as fh:
                res = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
            if res.returncode != 0 or not out.exists():
                log.append(f"FAILED {out.name} (see {logfile.name})")
                continue
            ck = torch.load(out, map_location="cpu", weights_only=False)
            if not ck.get("complete"):
                ck["complete"] = True
                torch.save(ck, out)
            record(out, arm, arch, dataset, seed, time.time() - t0)
            log.append(f"done {out.name} best={ck.get('best_val_acc', ck.get('val_acc')):.4f} "
                       f"({(time.time() - t0) / 3600:.1f} h)")
    return "\n".join(log) or f"{arch}/{dataset}: nothing to do"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="*", default=["mobilenet_v2/cifar10", "mobilenet_v2/cifar100"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[43, 44])
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--concurrent", type=int, default=2, help="cells trained at the same time")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cells = [tuple(c.split("/")) for c in args.cells]
    with ThreadPoolExecutor(max_workers=max(1, args.concurrent)) as pool:
        futures = [pool.submit(pipeline, a, d, args.seeds, args.num_workers, args.dry_run) for a, d in cells]
        for f in futures:
            print(f.result(), flush=True)
    if not args.dry_run:
        print("\nAggregate: python scripts/eval_seed_replicates.py")


if __name__ == "__main__":
    main()
