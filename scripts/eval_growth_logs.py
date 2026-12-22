"""What did growth actually do? Read from the decision logs of the measured
controllers (--growth calibrated / free), one table per question.

  outcome      births, removals, final size, how long grown units lived
  placement    which groups grew, and whether growth still lands on the cheapest
  signal       how much of a candidate's first-order gain on the direction
               batch survives on a held-out batch (the `transfer` ratio)
  model        the quadratic model's predicted gain at its own optimum against
               the gain measured there (the one point not used to fit it)
  certificate  the selected edit's gain on the selection batch against the
               same edit re-measured on the confirmation batch

    python scripts/eval_growth_logs.py                       # every calibrated / free run under results/ablations
    python scripts/eval_growth_logs.py --root results/ablations_b100 --markdown reports/GROWTH_LOGS.md
    python scripts/eval_growth_logs.py --logs path/to/run_decisions.jsonl
"""

import argparse
import collections
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEASURED = ("calibrated", "free")


def med(xs, digits=4):
    xs = [x for x in xs if x is not None]
    return "--" if not xs else f"{st.median(xs):.{digits}g}"


def share(flags):
    flags = list(flags)
    return "--" if not flags else f"{100 * sum(flags) / len(flags):.0f}%"


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    return None if sx == 0 or sy == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def read_run(log: Path) -> dict:
    """Everything the tables need from one decision log."""
    rows = [json.loads(line) for line in log.open(encoding="utf-8")]
    if not rows or rows[0].get("growth_mode") not in MEASURED:
        return {}
    summary = log.with_name(log.name.replace("_decisions.jsonl", ".json"))
    rec = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else {}
    steps = sorted({r["step"] for r in rows})
    last_step = steps[-1]
    run = {"name": f"{log.parent.name}/{log.name.replace('_decisions.jsonl', '')}",
           "mode": rows[0]["growth_mode"], "updates": len(steps), "rec": rec,
           "start": rows[0]["deployed_before"], "end": rows[-1]["deployed_after"],
           "births": [], "removals": [], "probes": [], "confirmed": [], "rejected": [],
           "reasons": collections.Counter(), "kappas": {}}
    for r in rows:
        det = r.get("details") or {}
        site = det.get("grow", det) if r["action"] in ("pure_grow", "exchange") else det
        for p in site.get("probes") or []:
            run["probes"].append(dict(p, step=r["step"], phase=min(2, 3 * r["step"] // (last_step + 1))))
            run["kappas"][p["tap"]] = p["kappa"]
        for rej in site.get("rejected") or []:
            if "net" in rej:
                run["rejected"].append((rej["selection_net"], rej["net"]))
        if r["action"] in ("pure_grow", "exchange") and r.get("grow_step") is not None:
            conf = site.get("confirm") or {}
            run["births"].append({"step": r["step"], "tap": r["grow_tap"], "kappa": site.get("kappa"),
                                  "net": site.get("net"), "payers": site.get("n_payers", 0),
                                  "ports": set((r.get("applied") or {}).get("port_init", {}).values())})
            if "net" in conf:
                run["confirmed"].append((site["net"], conf["net"]))
        if r["action"] in ("pure_prune", "exchange") and r.get("prune_tap") is not None:
            run["removals"].append({"step": r["step"], "tap": r["prune_tap"], "regime": r["regime"],
                                    "reason": r["reason"], "harm": det.get("harm")})
        if r["action"] == "none":
            for part in r["reason"].split(";"):
                run["reasons"][part] += 1
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", nargs="*", default=[str(ROOT / "results" / "ablations")])
    ap.add_argument("--logs", nargs="*", default=None, help="explicit decision logs instead of --root")
    ap.add_argument("--markdown", default=None)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logs = [Path(p) for p in args.logs] if args.logs else sorted(
        p for r in args.root for p in Path(r).glob("*/*_decisions.jsonl"))
    runs = [r for r in (read_run(p) for p in logs) if r]
    out = []

    def emit(s=""):
        print(s)
        out.append(s)

    emit("# Growth under the measured controllers\n")
    if not runs:
        emit("No calibrated or budget-free decision logs found.")
    else:
        emit("## Outcome\n")
        emit("| run | mode | updates | births | removals (forced / chosen) | params: start → end | grown units "
             "removed | median life of those (steps) | updates with no edit: main reasons |")
        emit("|---|---|---|---|---|---|---|---|---|")
        for r in runs:
            nb = (r["rec"].get("newborn_stats") or {})
            forced = sum(x["regime"] == "feasibility" for x in r["removals"])
            why = ", ".join(f"{k} {v}" for k, v in r["reasons"].most_common(3)) or "--"
            emit(f"| {r['name']} | {r['mode']} | {r['updates']} | {len(r['births'])} | "
                 f"{len(r['removals'])} ({forced} / {len(r['removals']) - forced}) | "
                 f"{r['start']:,} → {r['end']:,} ({100 * (r['end'] / r['start'] - 1):+.1f}%) | "
                 f"{nb.get('born_removed', '--')} of {nb.get('births', '--')} | "
                 f"{nb.get('median_lifetime_of_removed', '--')} | {why} |")

        emit("\n## Placement: where births land\n")
        emit("The released rule put 85-100% of births in one group, the cheapest or nearly so.\n")
        emit("| run | groups grown | share in top group | top group's cost rank (1 = cheapest) of groups probed | "
             "births paid by >1 removal | ports opened along the measured direction |")
        emit("|---|---|---|---|---|---|")
        for r in runs:
            if not r["births"]:
                emit(f"| {r['name']} | 0 | -- | -- | -- | -- |")
                continue
            by_tap = collections.Counter(b["tap"] for b in r["births"])
            top, n_top = by_tap.most_common(1)[0]
            order = sorted(r["kappas"], key=r["kappas"].get)
            rank = f"{order.index(top) + 1} of {len(order)}" if top in order else "--"
            emit(f"| {r['name']} | {len(by_tap)} | {100 * n_top / len(r['births']):.0f}% | {rank} | "
                 f"{share(b['payers'] > 1 for b in r['births'])} | "
                 f"{share(b['ports'] == {'grad'} for b in r['births'])} |")

        emit("\n## Signal: does a candidate's gradient transfer to held-out data?\n")
        emit("`transfer` = held-out slope / direction-batch gradient norm. 1 = the whole first-order gain "
             "survives, 0 = none of it, negative = the direction hurts on fresh data.\n")
        emit("| run | probes | median transfer (first / middle / last third of training) | share > 0 | "
             "share with a positive measured gain |")
        emit("|---|---|---|---|---|")
        for r in runs:
            ps = r["probes"]
            thirds = " / ".join(med([p["transfer"] for p in ps if p["phase"] == k], 3) for k in range(3))
            emit(f"| {r['name']} | {len(ps)} | {thirds} | {share(p['transfer'] > 0 for p in ps)} | "
                 f"{share(p['gain'] > 0 for p in ps)} |")

        emit("\n## Model: predicted against measured gain at the model's optimum\n")
        emit("Only probes whose optimum was measured separately from the two fit points.\n")
        emit("| run | probes | Pearson r | median measured / predicted | share where the prediction overstates |")
        emit("|---|---|---|---|---|")
        for r in runs:
            pairs = [(p["model_predicted"], p["model_measured"]) for p in r["probes"]
                     if p.get("model_measured") is not None and p.get("model_predicted")]
            rr = pearson([a for a, _ in pairs], [b for _, b in pairs])
            emit(f"| {r['name']} | {len(pairs)} | {'--' if rr is None else f'{rr:.2f}'} | "
                 f"{med([b / a for a, b in pairs if a > 0], 3)} | {share(a > b for a, b in pairs)} |")

        emit("\n## Certificate: selection batch against confirmation batch\n")
        emit("The selected edit is the best of several noisy measurements, so its selection-batch value "
             "should overstate it; the gap is what the confirmation step exists to remove.\n")
        emit("| run | edits confirmed | edits refused at confirmation | median gain at selection → at confirmation "
             "(confirmed) | (refused) |")
        emit("|---|---|---|---|---|")
        for r in runs:
            c, j = r["confirmed"], r["rejected"]
            emit(f"| {r['name']} | {len(c)} | {len(j)} | {med([a for a, _ in c])} → {med([b for _, b in c])} | "
                 f"{med([a for a, _ in j])} → {med([b for _, b in j])} |")
    if args.markdown:
        Path(args.markdown).write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
