"""Aggregate scripts/run_budget_sweep.py: accuracy against budget, per arm.

Per cell: one row per arm and kind, one column per budget (mean ± s.d. over
seeds, n in brackets), then same-seed paired differences for the questions the
sweep is run to answer. A run that ended above its target count, or a static
arm more than 1% away from it, is marked with † -- it is not a matched
comparison.

    python scripts/eval_budget_sweep.py
    python scripts/eval_budget_sweep.py --root results/sweep --metric final --markdown reports/BUDGET_SWEEP.md
"""

import argparse
import collections
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROWS = [("ref", "ref"), ("nobank", "online"), ("nobank", "c2"), ("calibrated", "online"), ("calibrated", "c2"),
        ("oto", "online"), ("oto", "c2"), ("hesso", "online"), ("hesso", "c2"),
        ("l1_scratch", "c2"), ("taylor_scratch", "c2"), ("isotaylor_scratch", "c2"), ("isomorphic_scratch", "c2"),
        ("uniform", "c2"), ("randw", "c2")]
PAIRS = [  # (a, b, question answered by a - b); both read as (arm, kind)
    (("uniform", "c2"), ("ref", "ref"), "what the budget costs with no allocation at all"),
    (("nobank", "c2"), ("uniform", "c2"), "is the discovered allocation better than a uniform one?"),
    (("nobank", "c2"), ("randw", "c2"), "... than a random non-uniform one?"),
    (("randw", "c2"), ("uniform", "c2"), "does non-uniformity alone help or hurt?"),
    (("oto", "c2"), ("uniform", "c2"), "is OTOv2's allocation better than uniform?"),
    (("l1_scratch", "c2"), ("uniform", "c2"), "is l1's allocation better than uniform?"),
    (("taylor_scratch", "c2"), ("uniform", "c2"), "is Taylor's allocation better than uniform?"),
    (("hesso", "c2"), ("uniform", "c2"), "is HESSO's allocation better than uniform?"),
    (("isotaylor_scratch", "c2"), ("uniform", "c2"), "is Isomorphic Pruning's allocation better than uniform?"),
    (("nobank", "c2"), ("oto", "c2"), "TSR's allocation vs OTOv2's"),
    (("nobank", "c2"), ("hesso", "c2"), "TSR's allocation vs HESSO's"),
    (("nobank", "c2"), ("isotaylor_scratch", "c2"), "TSR's allocation vs Isomorphic Pruning's"),
    (("nobank", "c2"), ("taylor_scratch", "c2"), "TSR's allocation vs Taylor's"),
    (("nobank", "online"), ("nobank", "c2"), "does training while shrinking beat retraining the result?"),
    (("nobank", "online"), ("oto", "online"), "one-run TSR vs one-run OTOv2"),
    (("nobank", "online"), ("hesso", "online"), "one-run TSR vs one-run HESSO"),
    (("calibrated", "c2"), ("nobank", "c2"), "does calibrated growth improve the allocation?"),
    (("calibrated", "online"), ("nobank", "online"), "does calibrated growth improve the one-run network?"),
]


def ms(xs):
    if not xs:
        return "--"
    return f"{xs[0]:.2f}" if len(xs) == 1 else f"{st.mean(xs):.2f} ± {st.stdev(xs):.2f}"


def acc(r, metric):
    v = r.get("final_val_acc") if metric == "final" else r.get("best_val_acc")
    if v is None:                       # static arms record no separate last-epoch value
        v = r.get("best_val_acc") if metric == "best" else None
    return None if v is None else 100.0 * float(v)


def off_target(r) -> bool:
    if r.get("budget_met") is False:
        return True
    target = r.get("target_params") or (r.get("driver_record") or {}).get("target_params")
    params = r.get("params")
    if not target or not params:
        return False
    return params > target or (r["kind"] == "c2" and params < 0.99 * target)


def over_budget_share(log: Path):
    """Fraction of training (by step) after which the run was last above its budget."""
    last_over, last = 0, 0
    for line in log.open(encoding="utf-8"):
        d = json.loads(line)
        last = max(last, d["step"])
        if d.get("budget_at_t") is not None and d["deployed_after"] > d["budget_at_t"]:
            last_over = max(last_over, d["step"])
    return last_over / last if last else None


def load(root: Path, ref_roots):
    """recs[cell][budget_tag][(arm, kind, seed)] -> record; refs[cell][seed] -> record."""
    recs = collections.defaultdict(lambda: collections.defaultdict(dict))
    refs = collections.defaultdict(dict)
    for bdir in sorted(p for p in root.glob("b[0-9]*") if p.is_dir()):
        for f in sorted(bdir.glob("*/*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            if "arm" in r and "kind" in r and "seed" in r and "best_val_acc" in r:
                recs[f.parent.name][bdir.name][(r["arm"], r["kind"], int(r["seed"]))] = r
    for rr in ref_roots:                 # the sweep's own references win over reused ones
        for f in sorted(Path(rr).glob("*/ref_s*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            if r.get("kind") == "ref":
                refs[f.parent.name].setdefault(int(r["seed"]), r)
    return recs, refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results" / "sweep"))
    ap.add_argument("--ref-root", default=str(ROOT / "results" / "ablations"))
    ap.add_argument("--metric", choices=["best", "final"], default="best")
    ap.add_argument("--markdown", default=None)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    root = Path(args.root)
    recs, refs = load(root, [root / "ref", args.ref_root])
    out = []

    def emit(s=""):
        print(s)
        out.append(s)

    emit(f"# Budget sweep ({args.metric}-epoch top-1, %)\n")
    if not recs:
        emit(f"No finished runs under {root}.")
    for cell in sorted(recs):
        budgets = sorted(recs[cell], reverse=True)

        def get(key, b, seed):
            arm, kind = key
            if kind == "ref":
                return refs[cell].get(seed)
            return recs[cell][b].get((arm, kind, seed))

        seeds = sorted({k[2] for b in budgets for k in recs[cell][b]} | set(refs[cell]))
        emit(f"## {cell}  (seeds present: {seeds})\n")
        emit("| arm | kind | " + " | ".join(f"{b[1:]}%" for b in budgets) + " |")
        emit("|---|---|" + "---|" * len(budgets))
        flagged = False
        for key in ROWS:
            cells = []
            for b in budgets:
                rows = [r for r in (get(key, b, s) for s in seeds) if r is not None]
                vals = [acc(r, args.metric) for r in rows if acc(r, args.metric) is not None]
                bad = any(off_target(r) for r in rows) and key[1] != "ref"
                flagged |= bad
                cells.append(f"{ms(vals)} ({len(vals)}){'†' if bad else ''}" if vals else "--")
            if any(c != "--" for c in cells):
                emit(f"| {key[0]} | {key[1]} | " + " | ".join(cells) + " |")
        if flagged:
            emit("\n† at least one run is not at its target parameter count.")
        emit("")
        emit("Paired same-seed differences, a − b (points); `w` = seeds where a > b.\n")
        emit("| a − b | " + " | ".join(f"{b[1:]}%" for b in budgets) + " | question |")
        emit("|---|" + "---|" * len(budgets) + "---|")
        for a, b_, q in PAIRS:
            cells = []
            for b in budgets:
                d = []
                for s in seeds:
                    ra_, rb_ = get(a, b, s), get(b_, b, s)
                    if ra_ is None or rb_ is None:
                        continue
                    va, vb = acc(ra_, args.metric), acc(rb_, args.metric)
                    if va is not None and vb is not None:
                        d.append(va - vb)
                cells.append(f"{ms(d)} (w {sum(x > 0 for x in d)}/{len(d)})" if d else "--")
            if any(c != "--" for c in cells):
                emit(f"| {a[0]} {a[1]} − {b_[0]} {b_[1]} | " + " | ".join(cells) + f" | {q} |")
        emit("")
        sched = []
        for arm in ("nobank", "calibrated"):
            cells_ = []
            for b in budgets:
                v = [over_budget_share(p) for p in sorted((root / b / cell).glob(f"{arm}_s*_decisions.jsonl"))]
                v = [x for x in v if x is not None]
                cells_.append(f"{100 * st.mean(v):.0f}% ({len(v)})" if v else "--")
            if any(c != "--" for c in cells_):
                sched.append(f"| {arm} | " + " | ".join(cells_) + " |")
        if sched:
            emit("Schedule: how far into training the online run was still above its budget. The ramp ends at "
                 "50%; a larger value means the network trained oversized for longer than intended.\n")
            emit("| arm | " + " | ".join(f"{b[1:]}%" for b in budgets) + " |")
            emit("|---|" + "---|" * len(budgets))
            for line in sched:
                emit(line)
            emit("")
    if args.markdown:
        Path(args.markdown).write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
