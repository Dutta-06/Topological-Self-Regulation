"""One epoch of everything, before days of compute are committed.

Runs each driver of the post-review campaign through its real runner for a
single epoch on ResNet-18 / CIFAR-100 (plus one MobileNetV2 run for the
depthwise path), then every table, figure and report script on what came out.
The numbers mean nothing; the point is that each code path executes on this
machine's GPU, data and libraries. About 15 short jobs.

Each step ends PASS, FAIL (with the tail of the failing job's log) or SKIPPED
(a library is not installed; the message says how to install it). The exit
code is non-zero if anything failed. Outputs go to results/_preflight, which
is safe to delete.

    python scripts/preflight.py
    python scripts/preflight.py --only growth tables     # rerun some steps
    python scripts/preflight.py --imagenet               # also one epoch of ResNet-50 / ImageNet-100 (slow)
    python scripts/preflight.py --dry-run                # print the commands
    python scripts/preflight.py --synthetic              # random data, CPU-sized: checks the plumbing only

--synthetic needs no dataset and no GPU: every driver trains for a few dozen
steps on random CIFAR-shaped tensors (TSR_SYNTHETIC_DATA), with structural
updates every 10 steps so the edit paths still run. It leaves out the two
Taylor-scored baselines, which are slow on a CPU, and checks nothing about
speed, mixed precision or the real data loaders.
"""

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def has_oto2() -> bool:
    spec = importlib.util.find_spec("only_train_once")
    if spec is None or not spec.submodule_search_locations:
        return False
    pkg = Path(list(spec.submodule_search_locations)[0])
    return (pkg / "optimizer" / "dhspg.py").exists()          # 2.0.16 ships DHSPG; 3.x does not


def has_oto3() -> bool:
    return (ROOT / "third_party" / "oto3" / "only_train_once" / "optimizer" / "hesso.py").exists()


def steps(out: Path, args):
    """(key, title, skip reason or None, list of commands)."""
    sweep, abl = out / "sweep", out / "ablations"
    common = ["--seeds", "42", "--epochs", "1", "--num-workers", str(args.num_workers),
              "--data-root", args.data_root, "--concurrent", "1"]
    sweep_cmd = [PY, "scripts/run_budget_sweep.py", "--budgets", "0.5", "--out-root", str(sweep),
                 "--ref-root", str(sweep / "ref")] + common
    abl_cmd = [PY, "scripts/run_ablations.py", "--cells", "resnet18/cifar100", "--out-root", str(abl)] + common
    # --tsrx-extra swallows the rest of the line, so it is appended last
    fast = ["--tsrx-extra", "--update-interval", "10"] if args.synthetic else []
    fast_growth = fast + ["--struct-holdout", "1280"] if args.synthetic else []
    pruned = ["l1_scratch"] if args.synthetic else ["taylor_scratch", "isotaylor_scratch"]
    free_json = abl / "resnet18_cifar100" / "free_s42.json"
    yield ("sweep", "reference, removal-only TSR and its retrain, Taylor, Isomorphic, uniform, random", None, [
        sweep_cmd + ["--cells", "resnet18/cifar100", "--arms", "ref", "nobank"] + pruned + ["uniform", "randw"]
        + fast])
    yield ("mobilenet", "removal-only TSR on MobileNetV2 (depthwise groups)", None, [
        sweep_cmd + ["--cells", "mobilenet_v2/cifar100", "--arms", "nobank"] + fast])
    yield ("hesso", "HESSO", None if has_oto3() else
           "only_train_once 3.x is not in third_party/oto3: pip install --target third_party/oto3 --no-deps "
           "only_train_once==3.0.1 && pip install onnx pydot graphviz", [
        sweep_cmd + ["--cells", "resnet18/cifar100", "--arms", "hesso"]])
    yield ("oto", "OTOv2", None if has_oto2() else
           "only_train_once 2.0.16 is not installed: pip install only_train_once==2.0.16", [
        sweep_cmd + ["--cells", "resnet18/cifar100", "--arms", "oto"]])
    yield ("growth", "measured growth (every update an exchange), budget-free, mis-allocated start", None, [
        # at the dense budget nothing is forced, so the measured rule itself runs in a one-epoch job
        abl_cmd + ["--budget-ratio", "1.0", "--arms", "calibrated", "free", "--c2-arms", "calibrated", "free"]
        + fast_growth,
        abl_cmd + ["--arms", "misalloc_calibrated", "--c2-arms"] + fast_growth,
    ])
    yield ("controls", "controls from the committed specs, and controls matched to the budget-free run", None, [
        [PY, "scripts/run_c2_from.py", "--specs", "results/sweep/specs/b85/resnet18_cifar100/uniform_s42.json",
         "--epochs", "1", "--num-workers", str(args.num_workers), "--data-root", args.data_root,
         "--out-root", str(abl)],
        [PY, "scripts/make_width_controls.py", "--match", str(free_json), "--out", str(out / "match")],
    ])
    if args.imagenet:
        yield ("imagenet", "ResNet-50 on ImageNet-100, one epoch each (slow)", None, [
            [PY, "scripts/run_budget_sweep.py", "--cells", "resnet50/imagenet100", "--budgets", "0.5",
             "--out-root", str(sweep), "--ref-root", str(sweep / "ref"),
             "--arms", "ref", "nobank", "taylor_scratch", "uniform"] + common])
    yield ("tables", "tables, figure, growth-log analysis and gate report", None, [
        [PY, "scripts/eval_budget_sweep.py", "--root", str(sweep), "--ref-root", str(sweep / "ref"),
         "--metric", "final"],
        [PY, "scripts/eval_ablations.py", "--root", str(abl), "--metric", "final"],
        [PY, "scripts/eval_growth_logs.py", "--root", str(abl)],
        [PY, "scripts/make_paper_tables.py", "--ablations", str(abl), "--ablations-b100", str(abl),
         "--sweep", str(sweep), "--out", str(out / "tables")],
        [PY, "scripts/gate_report.py", "--ablations", str(abl), "--ablations-b100", str(abl), "--sweep", str(sweep)],
        [PY, "scripts/plot_budget_sweep.py", "--root", str(sweep), "--metric", "final",
         "--out", str(out / "frontier.pdf")],
    ])


ENV = dict(os.environ)      # --synthetic adds TSR_SYNTHETIC_DATA


FAIL_LINE = re.compile(r"FAIL\s+(\S+) \(exit (-?\d+); see (.+?)\)")


def run(cmd, dry_run: bool):
    """(ok, jobs failed inside a runner as (name, log path), output)."""
    if dry_run:
        if not cmd[1].startswith("scripts/run_"):
            return True, [], ""
        cmd = cmd[:2] + ["--dry-run"] + cmd[2:]          # before --tsrx-extra, which swallows the rest
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=ENV)
    text = res.stdout + res.stderr
    failed = [(m.group(1), m.group(3)) for m in FAIL_LINE.finditer(text)]
    return res.returncode == 0 and not failed, failed, text


def tail(path: str, n: int = 12) -> str:
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return "    (log not found)"
    keep = [ln for ln in lines if "it/s" not in ln and "s/it" not in ln][-n:]
    return "\n".join("    " + ln[:200] for ln in keep)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "_preflight"))
    ap.add_argument("--only", nargs="*", default=None, help="step keys to run (default: all)")
    ap.add_argument("--imagenet", action="store_true", help="also one epoch of ResNet-50 / ImageNet-100")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--synthetic", action="store_true",
                    help="random data and frequent updates: runs without the dataset or a GPU")
    args = ap.parse_args()
    if args.synthetic:
        ENV["TSR_SYNTHETIC_DATA"] = "6400"
        if args.out == str(ROOT / "results" / "_preflight"):
            args.out = str(ROOT / "results" / "_preflight" / "synthetic")
    out = Path(args.out)
    results = []
    for key, title, skip, cmds in steps(out, args):
        if args.only and key not in args.only:
            continue
        if skip:
            print(f"[SKIPPED] {key}: {title}\n    {skip}", flush=True)
            results.append((key, "SKIPPED"))
            continue
        print(f"[ .... ] {key}: {title}", flush=True)
        t0, ok, notes = time.time(), True, []
        for cmd in cmds:
            good, failed, text = run(cmd, args.dry_run)
            if args.dry_run:
                print("\n".join("    " + ln for ln in text.splitlines() if "$ " in ln) or
                      "    $ " + " ".join(cmd[1:]))
            ok &= good
            for name, log in failed:
                notes.append(f"  job {name} failed; end of {log}:\n{tail(log)}")
            if not good and not failed:
                notes.append("  $ " + " ".join(cmd[1:]) + "\n" + "\n".join("    " + ln[:200] for ln in text.splitlines()[-12:]))
        status = "PASS" if ok else "FAIL"
        print(f"[{status:^6}] {key} ({time.time() - t0:.0f} s)" + ("\n" + "\n".join(notes) if notes else ""), flush=True)
        results.append((key, status))
    print("\n" + "  ".join(f"{k}: {s}" for k, s in results))
    if any(s == "FAIL" for _, s in results):
        print("Preflight FAILED: fix the failing steps before starting the long runs.")
        return 1
    print("Preflight passed" + (" (with steps skipped)." if any(s == "SKIPPED" for _, s in results) else "."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
