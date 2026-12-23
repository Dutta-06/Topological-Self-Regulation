"""Evaluate the decision gate of reports/GATE_CRITERIA.md from the run summaries.

The criteria are fixed in that file; the constants below are the same numbers
and must not be changed without a dated amendment there. The script only
reads results: it prints, for every comparison the gate uses, the same-seed
differences and their verdict, then the status of the three gate questions and
the branch they imply. Missing runs show as PENDING, never as a failure.

    python scripts/gate_report.py
    python scripts/gate_report.py --markdown reports/GATE_REPORT.md
"""

import argparse
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.make_paper_tables import load  # noqa: E402  (final-epoch top-1 per arm, kind and seed)

# ---- fixed by reports/GATE_CRITERIA.md -------------------------------------
MARGIN = 0.5          # points of top-1 a mean same-seed difference must reach
OPEN_MARGIN = 0.25    # a three-seed comparison at or above this, 2 of 3 seeds positive, may be extended once
MIN_SEEDS = 3
CONFIRM_SEEDS = 5     # a growth win must hold at this many seeds before it is claimed
MIN_BIRTHS = 10       # median confirmed births per run for a win to be attributed to growth
MIN_SURVIVAL = 0.5    # share of grown units still present at the end
G1_MIN_WINS = 2       # of the six (backbone, budget) cells; at least one at 50% or tighter; no loss
BUDGETS = (70, 50, 30)
SWEEP_CELLS = (("resnet18_cifar100", "ResNet-18"), ("mobilenetv2_cifar100", "MobileNetV2"))
# -----------------------------------------------------------------------------


def needed_positive(n: int) -> int:
    """All seeds at three or four; all but one from five."""
    return n if n < 5 else n - 1


def verdict(a: dict, b: dict) -> dict:
    """Compare arm a with arm b on the seeds both have."""
    seeds = sorted(set(a) & set(b))
    n = len(seeds)
    if n < MIN_SEEDS:
        return {"status": "PENDING", "n": n, "mean": None, "pos": None, "neg": None}
    d = [a[s] - b[s] for s in seeds]
    mean, pos, neg = st.mean(d), sum(x > 0 for x in d), sum(x < 0 for x in d)
    need = needed_positive(n)
    if mean >= MARGIN and pos >= need:
        status = "WIN"
    elif mean <= -MARGIN and neg >= need:
        status = "LOSS"
    elif n == MIN_SEEDS and abs(mean) >= OPEN_MARGIN and max(pos, neg) >= 2 and (mean > 0) == (pos >= 2):
        status = "OPEN"          # may be extended once to five seeds
    else:
        status = "NONE"          # no difference shown
    return {"status": status, "n": n, "mean": mean, "pos": pos, "neg": neg,
            "sd": st.stdev(d) if n > 1 else 0.0}


def show(v: dict) -> str:
    if v["status"] == "PENDING":
        return f"PENDING ({v['n']} of {MIN_SEEDS} seeds)"
    return f"{v['status']} ({v['mean']:+.2f} ± {v['sd']:.2f}, {v['pos']}/{v['n']} seeds ahead)"


def newborns(root: Path, cell: str, arm: str) -> dict:
    """Median births and survival over the one-run summaries of a growth arm."""
    births, alive = [], []
    for f in sorted((root / cell).glob(f"{arm}_s*.json")):
        try:
            nb = json.loads(f.read_text(encoding="utf-8")).get("newborn_stats") or {}
        except Exception:
            continue
        if "births" in nb:
            births.append(nb["births"])
            alive.append(nb.get("born_alive", 0))
    if not births:
        return {"ok": None, "text": "no newborn statistics found"}
    mb = st.median(births)
    surv = (sum(alive) / sum(births)) if sum(births) else 0.0
    ok = mb >= MIN_BIRTHS and surv >= MIN_SURVIVAL
    return {"ok": ok, "text": f"median {mb:g} births per run, {100 * surv:.0f}% of grown units alive at the end"}


def validity(roots) -> list:
    """Runs that may not be counted as they stand (criteria, section 2)."""
    issues = []
    for root in dict.fromkeys(Path(r).resolve() for r in roots):     # each folder once
        for f in sorted(root.glob("*/*.json")):
            try:
                r = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(r, dict) or "kind" not in r:
                continue
            name = f"{f.parent.parent.name}/{f.parent.name}/{f.name}"
            if r.get("budget_met") is False:
                issues.append(f"{name}: ended above its budget")
            target, params = r.get("target_params"), r.get("params")
            if target and params and r["kind"] == "c2" and not (0.99 * target <= params <= target):
                issues.append(f"{name}: {params:,} parameters against a target of {target:,}")
            if r.get("arm", "").split("_")[-1] in ("calibrated", "free") and r["kind"] == "online" \
                    and r.get("struct_holdout") != 5000:
                issues.append(f"{name}: edits not measured on the 5,000-example hold-out "
                              f"(struct_holdout = {r.get('struct_holdout')})")
    return issues


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ablations", default=str(ROOT / "results" / "ablations"))
    ap.add_argument("--ablations-b100", default=str(ROOT / "results" / "ablations_b100"))
    ap.add_argument("--sweep", default=str(ROOT / "results" / "sweep"))
    ap.add_argument("--markdown", default=None)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    abl_root, b100_root, sweep_root = Path(args.ablations), Path(args.ablations_b100), Path(args.sweep)
    abl, b100 = load(abl_root)[0], load(b100_root)[0]
    sweep = {b: load(sweep_root / f"b{b}")[0] for b in BUDGETS}
    out = []

    def emit(s=""):
        print(s)
        out.append(s)

    emit("# Decision gate\n")
    emit(f"Rule for one comparison (reports/GATE_CRITERIA.md): WIN if the mean same-seed difference is at least "
         f"{MARGIN} points and every seed agrees (all but one from five seeds); LOSS is the mirror image.\n")

    # ------------------------------------------------------------- validity
    issues = validity([abl_root, b100_root] + [sweep_root / f"b{b}" for b in BUDGETS])
    emit("## Validity\n")
    emit("\n".join(f"- {i}" for i in issues) if issues else "No run is flagged.")
    emit("\nFlagged runs are to be rerun, not counted.\n")

    # ------------------------------------------------------------------- G1
    emit("## G1. Does TSR's allocation beat uniform widths?\n")
    emit("Retrained widths, removal-only TSR minus uniform, same seed.\n")
    emit("| backbone | " + " | ".join(f"{b}%" for b in BUDGETS) + " |")
    emit("|---|" + "---|" * len(BUDGETS))
    g1 = {}
    for cell, name in SWEEP_CELLS:
        row = []
        for b in BUDGETS:
            v = verdict(sweep[b][cell][("nobank", "c2")], sweep[b][cell][("uniform", "c2")])
            g1[(cell, b)] = v
            row.append(show(v))
        emit(f"| {name} | " + " | ".join(row) + " |")
    st1 = [v["status"] for v in g1.values()]
    wins, losses = st1.count("WIN"), st1.count("LOSS")
    tight_win = any(v["status"] == "WIN" and b <= 50 for (_, b), v in g1.items())
    if losses:
        g1_status = "FAIL"
    elif wins >= G1_MIN_WINS and tight_win:
        g1_status = "PASS"
    elif "PENDING" in st1:
        g1_status = "PENDING"
    elif "OPEN" in st1:
        g1_status = "OPEN"
    else:
        g1_status = "FAIL"
    emit(f"\n**G1: {g1_status}** ({wins} wins, {losses} losses; needs at least {G1_MIN_WINS} wins, one of them at "
         f"50% or tighter, and no loss).\n")

    emit("For context, every method against uniform (wins / losses over the cells run):\n")
    emit("| method | wins | losses | cells with three seeds |")
    emit("|---|---|---|---|")
    for arm, label in (("nobank", "TSR, removal only"), ("oto", "OTOv2"), ("hesso", "HESSO"),
                       ("taylor_scratch", "Taylor"), ("l1_scratch", "l1"), ("isotaylor_scratch", "Isomorphic"),
                       ("randw", "random widths")):
        vs = [verdict(sweep[b][c][(arm, "c2")], sweep[b][c][("uniform", "c2")]) for c, _ in SWEEP_CELLS for b in BUDGETS
              if not (arm == "oto" and c.startswith("mobilenet"))]            # OTOv2 has no MobileNetV2 driver
        done = [v for v in vs if v["status"] != "PENDING"]
        emit(f"| {label} | {sum(v['status'] == 'WIN' for v in done)} | {sum(v['status'] == 'LOSS' for v in done)} | "
             f"{len(done)} of {len(vs)} |")
    emit("")

    # ------------------------------------------------------------------- G2
    emit("## G2. Is TSR behind a one-run baseline?\n")
    emit("| baseline | network | TSR losses | TSR wins | cells with three seeds |")
    emit("|---|---|---|---|---|")
    g2_fail, g2_pending = False, False
    for arm, label in (("hesso", "HESSO"), ("oto", "OTOv2")):
        for kind, kname in (("online", "one run"), ("c2", "retrained")):
            cells = [(c, b) for c, _ in SWEEP_CELLS for b in BUDGETS
                     if not (arm == "oto" and c.startswith("mobilenet"))]     # OTOv2 has no MobileNetV2 driver
            vs = [verdict(sweep[b][c][("nobank", kind)], sweep[b][c][(arm, kind)]) for c, b in cells]
            done = [v for v in vs if v["status"] != "PENDING"]
            n_loss = sum(v["status"] == "LOSS" for v in done)
            g2_fail |= n_loss >= 2
            g2_pending |= len(done) < len(vs)
            emit(f"| {label} | {kname} | {n_loss} | {sum(v['status'] == 'WIN' for v in done)} | {len(done)} of {len(vs)} |")
    g2_status = "FAIL" if g2_fail else ("PENDING" if g2_pending else "PASS")
    emit(f"\n**G2: {g2_status}** (fails if a baseline beats TSR in two or more cells of the same kind).\n")

    # ------------------------------------------------------------------- G3
    emit("## G3. Does measured growth help?\n")
    emit("Retrained widths on CIFAR-100, same seed.\n")
    r18, mb = "resnet18_cifar100", "mobilenetv2_cifar100"
    comps = [  # (label, growth records, comparator records, root and cell and arm of the growth runs)
        ("85% budget: measured growth vs removal only", abl[r18][("calibrated", "c2")], abl[r18][("off", "c2")],
         (abl_root, r18, "calibrated")),
        ("budget at the dense count: measured growth vs the dense network", b100[r18][("calibrated", "c2")],
         b100[r18][("ref", "ref")], (b100_root, r18, "calibrated")),
        ("mis-allocated start: measured growth vs removal only", abl[r18][("misalloc_calibrated", "c2")],
         abl[r18][("misalloc_off", "c2")], (abl_root, r18, "misalloc_calibrated")),
        ("no budget, ResNet-18: vs uniform widths of the size it chose", abl[r18][("free", "c2")],
         abl[r18][("uniform_free", "c2")], (abl_root, r18, "free")),
        ("no budget, MobileNetV2: vs uniform widths of the size it chose", abl[mb][("free", "c2")],
         abl[mb][("uniform_free", "c2")], (abl_root, mb, "free")),
    ]
    emit("| regime | verdict | births |")
    emit("|---|---|---|")
    g3 = []
    for label, a, b, (root, cell, arm) in comps:
        v = verdict(a, b)
        nb = newborns(root, cell, arm) if v["status"] != "PENDING" else {"ok": None, "text": "--"}
        g3.append((label, v, nb))
        emit(f"| {label} | {show(v)} | {nb['text']} |")
    st3 = [v["status"] for _, v, _ in g3]
    real_wins = [(lab, v) for lab, v, nb in g3 if v["status"] == "WIN" and nb["ok"]]
    hollow = [lab for lab, v, nb in g3 if v["status"] == "WIN" and nb["ok"] is False]
    if "LOSS" in st3:
        g3_status = "FAIL"
    elif any(v["n"] >= CONFIRM_SEEDS for _, v in real_wins):
        g3_status = "CONFIRMED"
    elif real_wins:
        g3_status = "PROVISIONAL"
    elif "PENDING" in st3:
        g3_status = "PENDING"
    elif "OPEN" in st3:
        g3_status = "OPEN"
    else:
        g3_status = "FAIL"
    emit(f"\n**G3: {g3_status}**")
    if g3_status == "PROVISIONAL":
        emit(f"\nA win at three seeds must hold at {CONFIRM_SEEDS}: run seeds 45 and 46 for both arms of "
             + "; ".join(lab for lab, _ in real_wins) + ".")
    if hollow:
        emit("\nNot attributed to growth (fewer than " + f"{MIN_BIRTHS} births per run or under "
             f"{100 * MIN_SURVIVAL:.0f}% survival): " + "; ".join(hollow) + ".")
    emit("")

    # --------------------------------------------------------------- branch
    emit("## Branch\n")
    if g3_status == "CONFIRMED":
        branch = "A: method paper centred on measured growth (\\growthhelpstrue)."
    elif g3_status == "PROVISIONAL":
        branch = "Undecided between A and B: run the two confirmation seeds for the growth win."
    elif g3_status in ("PENDING", "OPEN") or g1_status in ("PENDING", "OPEN"):
        todo = [n for n, s in (("G1", g1_status), ("G3", g3_status)) if s in ("PENDING", "OPEN")]
        branch = ("Undecided: " + " and ".join(todo) + " not settled (PENDING = runs missing; OPEN = extend the "
                  "open comparisons to five seeds, once).")
    elif g1_status == "PASS":
        branch = ("B: removal-led method with the controlled finding on growth (\\growthhelpsfalse)."
                  + (" G2 failed, so frame it as an analysis: a baseline is ahead of TSR." if g2_status == "FAIL"
                     else " G2 is still pending." if g2_status == "PENDING" else ""))
    else:
        branch = "C: neither growth nor the allocation is shown to help. Not an ICML submission as it stands."
    emit(branch)
    if args.markdown:
        Path(args.markdown).write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
