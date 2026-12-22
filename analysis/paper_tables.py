"""Paper-ready time-series results tables, built from checkpoints on disk.

Mirrors the vision tables' 3-arm structure (reference / TSR-X / C2) plus the
C3 random-reallocation control, one row per (architecture, dataset) at that
cell's KNEE, and a full per-budget frontier for the appendix.

Knee rule (identical to scripts/campaign.sh::detect_knee, so the rows land
exactly where the Stage-2 seeds were run): the tightest budget whose seed-42
C2 MSE is within TOL of the seed-42 reference. A fixed tolerance, declared
up front -- never argmin, which would be selecting on noise.

Which split the knee is read on is `--knee-on`. The submitted tables used
`test`: the budget each row reports was chosen with the very numbers the row
then shows, so "C2 within 3% of the reference at the knee" holds by
construction. `val` selects on validation MSE (each checkpoint's `val_mse`,
recorded at its best-validation epoch) and leaves the test numbers untouched
by the choice. `--knee-report` lists both knees per cell.

Conventions that must survive into the paper's caption:
  * TSR-X is reported at its FINAL (search-converged) architecture
    (`final_test_mse`), not its best-val checkpoint, which sits at a partial,
    larger architecture and is not comparable to C2/C3.
  * mean +/- std across whatever seeds exist; n is printed.
  * a row failing a validity check is marked with a dagger, never dropped
    silently (C2 params != TSR-X final params, C3 off target by >1%, or
    dormancy leaked).

Usage:
    python -m analysis.paper_tables                      # markdown to stdout
    python -m analysis.paper_tables --latex-dir results  # also writes .tex (booktabs, graphicx)
"""

import argparse
import glob
import os
import re
import statistics

import torch

ARCHS = [("patchtst", "PatchTST"), ("itransformer", "iTransformer"),
         ("tsmixer", "TSMixer"), ("tcn", "TCN")]
DATASETS = [("weather", "Weather"), ("electricity", "Electricity"), ("traffic", "Traffic")]


# ----------------------------------------------------------------- loading

def _load(p):
    try:
        return torch.load(p, map_location="cpu", weights_only=False)
    except Exception:
        return None


def _tag(arch, ds, h):
    # TCN kept the original untagged sweep naming (see scripts/campaign.sh).
    return f"{ds}_h{h}" if arch == "tcn" else f"{arch}_{ds}_h{h}"


def _budgets(sweep, arch, ds, h):
    t = _tag(arch, ds, h)
    out = set()
    for p in glob.glob(os.path.join(sweep, f"tsrx_{t}_br*.pt")):
        m = re.match(rf"^tsrx_{re.escape(t)}_br([0-9.]+)(?:_s\d+)?\.pt$", os.path.basename(p))
        if m:
            out.add(m.group(1))
    by_value = {}
    for b in out:  # "0.5" and "0.50" are the same budget from two campaigns
        if float(b) not in by_value or len(b) > len(by_value[float(b)]):
            by_value[float(b)] = b
    return sorted(by_value.values(), key=float)


def _variants(sweep, arm, arch, ds, h, br, draws=False):
    """(suffix, path) for the base run, every _s<seed> run and, for C3, every
    _c<draw> run. All are samples of the same arm at the same budget."""
    base = f"{arm}_{_tag(arch, ds, h)}_br{br}"
    found = [("", os.path.join(sweep, base + ".pt"))]
    found += [(os.path.basename(p)[len(base):-3], p)
              for p in sorted(glob.glob(os.path.join(sweep, base + "_s*.pt")))]
    if draws:
        found += [(os.path.basename(p)[len(base):-3], p)
                  for p in sorted(glob.glob(os.path.join(sweep, base + "_c*.pt")))]
    return [(s, p) for s, p in found if os.path.exists(p)]


def _references(ref_dir, arch, ds, h):
    base = os.path.join(ref_dir, f"{arch}_{ds}_h{h}")
    paths = [base + ".pt"] + sorted(glob.glob(base + "_s*.pt"))
    return [ck for ck in (_load(p) for p in paths if os.path.exists(p)) if ck]


# --------------------------------------------------------------- statistics

def _stat(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else None, len(vals))


def _human(n):
    if n is None:
        return "--"
    return f"{n/1e6:.2f}M" if n >= 999_500 else f"{n/1e3:.1f}K"


def _fmt(st, latex=False, bold=False):
    if st is None:
        return "--"
    mean, std, _ = st
    if latex:
        core = f"{mean:.4f}" if std is None else f"{mean:.4f}_{{\\pm {std:.4f}}}"
        return f"$\\mathbf{{{core}}}$" if bold else f"${core}$"
    core = f"{mean:.4f}" if std is None else f"{mean:.4f}±{std:.4f}"
    return f"**{core}**" if bold else core


# ------------------------------------------------------------------ one cell

def _cell(sweep, ref_dir, arch, ds, h, br, metric):
    """Every arm's statistic for one (arch, dataset, budget)."""
    refs = _references(ref_dir, arch, ds, h)
    ref_params = refs[0].get("params") if refs else None
    # `issues` invalidate the row; `notes` are handled conditions that must be
    # disclosed but leave the reported numbers valid (an excluded C3 draw).
    issues, notes, tx_vals, tx_params, fallback = [], [], [], [], False
    c2_vals, c2_params = [], []

    for suffix, p in _variants(sweep, "tsrx", arch, ds, h, br):
        tx = _load(p)
        if tx is None:
            issues.append(f"unreadable tsrx{suffix}")
            continue
        v = tx.get(f"final_test_{metric}")
        if v is None:
            v, fallback = tx.get(f"test_{metric}"), True
        tx_vals.append(v)
        fp = tx.get("final_params")
        tx_params.append(fp)
        if tx.get("max_port_magnitude") not in (None, 0.0):
            issues.append(f"dormancy leaked{suffix}")

        c2 = _load(os.path.join(sweep, f"c2_{_tag(arch, ds, h)}_br{br}{suffix}.pt"))
        if c2 is not None:
            c2_vals.append(c2.get(f"test_{metric}"))
            c2_params.append(c2.get("params"))
            if fp is not None and c2.get("params") != fp:
                issues.append(f"C2 built wrong architecture{suffix}")

    c3_vals = []
    for suffix, p in _variants(sweep, "c3", arch, ds, h, br, draws=True):
        c3 = _load(p)
        if c3 is None:
            continue
        # A draw that missed the budget is a differently-sized model, not a
        # matched control, so it is excluded from the mean rather than averaged
        # in and flagged. The gate is parameter count -- independent of
        # accuracy -- so this is a validity criterion, not outcome selection.
        rel = c3.get("param_match_rel_error")
        if rel is None or rel > 0.01:
            notes.append(f"C3 draw{suffix} off target, excluded")
            continue
        c3_vals.append(c3.get(f"test_{metric}"))

    # TSR-X's final_params is the source of truth for the discovered size; a
    # C2 that disagrees with it is the validity failure, not the reference.
    params = (statistics.mean([x for x in tx_params if x]) if any(tx_params)
              else statistics.mean([x for x in c2_params if x]) if any(c2_params) else None)
    return {
        "ref": _stat([r.get(f"test_{metric}") for r in refs]),
        "tsrx": _stat(tx_vals),
        "c2": _stat(c2_vals),
        "c3": _stat(c3_vals),
        "ref_params": ref_params,
        "params": params,
        "reduction": (1 - params / ref_params) * 100 if (params and ref_params) else None,
        "issues": issues,
        "notes": notes,
        "tsrx_fallback": fallback,
    }


KNEE_ON = "test"   # "test" (as submitted) or "val"; set from --knee-on


def _knee(sweep, ref_dir, arch, ds, h, tol, split=None):
    key = f"{split or KNEE_ON}_mse"
    refs = _references(ref_dir, arch, ds, h)
    if not refs or refs[0].get(key) is None:
        return None
    ref = refs[0][key]  # seed-42 reference, as the campaign used
    best = None
    for br in _budgets(sweep, arch, ds, h):
        c2 = _load(os.path.join(sweep, f"c2_{_tag(arch, ds, h)}_br{br}.pt"))
        t = c2.get(key) if c2 else None
        if t is not None and (t - ref) / ref <= tol:
            if best is None or float(br) < float(best):
                best = br
    return best


def _knee_split():
    return "validation" if KNEE_ON == "val" else "test"


def knee_report(sweep, ref_dir, h, tol, datasets=None):
    """Per cell: the knee chosen on test MSE, the knee chosen on validation
    MSE, and the seed-42 C2 test gap to the reference at each."""
    lines = ["| model | dataset | knee on test | knee on val | C2 test gap at test-knee | at val-knee |",
             "|---|---|---|---|---|---|"]
    moved = total = 0
    for arch, aname in ARCHS:
        for ds, dname in DATASETS:
            if datasets and ds not in datasets:
                continue
            kt = _knee(sweep, ref_dir, arch, ds, h, tol, "test")
            kv = _knee(sweep, ref_dir, arch, ds, h, tol, "val")
            if kt is None and kv is None:
                continue
            refs = _references(ref_dir, arch, ds, h)
            ref = refs[0].get("test_mse") if refs else None

            def gap(br):
                if br is None or not ref:
                    return "--"
                c2 = _load(os.path.join(sweep, f"c2_{_tag(arch, ds, h)}_br{br}.pt"))
                t = c2.get("test_mse") if c2 else None
                return "--" if t is None else f"{100 * (t - ref) / ref:+.2f}%"

            total += 1
            moved += kt != kv
            lines.append(f"| {aname} | {dname} | {kt or 'none'} | {kv or 'none'} | {gap(kt)} | {gap(kv)} |")
    lines.append(f"\n{moved} of {total} cells change their knee when it is chosen on validation.")
    return "\n".join(lines)


# -------------------------------------------------------------------- tables

def _best_arm(cell):
    means = {k: cell[k][0] for k in ("ref", "tsrx", "c2", "c3") if cell[k]}
    return min(means, key=means.get) if means else None


def main_rows(sweep, ref_dir, h, tol, metric, datasets=None):
    rows = []
    for arch, aname in ARCHS:
        for ds, dname in DATASETS:
            if datasets and ds not in datasets:
                continue
            br = _knee(sweep, ref_dir, arch, ds, h, tol)
            if br is None:
                continue
            cell = _cell(sweep, ref_dir, arch, ds, h, br, metric)
            # Accuracy never crossed tolerance at any budget tried: the knee is
            # bounded by the budget grid / architectural ceiling, not by accuracy.
            cell["censored"] = br == _budgets(sweep, arch, ds, h)[0]
            rows.append((aname, dname, br, cell))
    return rows


def render_main_md(rows, metric):
    out = [f"| Model | Dataset | Params (ref → ours) | Reduction | Reference | TSR-X | **C2 (ours)** | C3 (random) | Δ C2 vs ref | n |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for aname, dname, br, c in rows:
        best = _best_arm(c)
        d = (f"{(c['c2'][0] - c['ref'][0]) / c['ref'][0] * 100:+.2f}%"
             if c["c2"] and c["ref"] else "--")
        flag = (" †" if c["issues"] else "") + (" §" if c.get("censored") else "")
        tsrx = _fmt(c["tsrx"], bold=best == "tsrx") + (" ‡" if c["tsrx_fallback"] else "")
        n = "/".join(str(c[k][2]) if c[k] else "0" for k in ("ref", "tsrx", "c2", "c3"))
        out.append(
            f"| {aname}{flag} | {dname} | {_human(c['ref_params'])} → {_human(c['params'])} | "
            f"{c['reduction']:.1f}% | {_fmt(c['ref'], bold=best == 'ref')} | {tsrx} | "
            f"{_fmt(c['c2'], bold=best == 'c2')} | {_fmt(c['c3'], bold=best == 'c3')} | {d} | {n} |"
            if c["reduction"] is not None else
            f"| {aname}{flag} | {dname} | -- | -- | {_fmt(c['ref'])} | {tsrx} | {_fmt(c['c2'])} | "
            f"{_fmt(c['c3'])} | {d} | {n} |")
    return "\n".join(out)


def render_main_tex(rows, metric, tol, h):
    M = metric.upper()
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrccccrc@{}}",
        r"\toprule",
        rf"& & \multicolumn{{2}}{{c}}{{Parameters}} & \multicolumn{{4}}{{c}}{{Test {M} ($\downarrow$)}} & & \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-8}",
        r"Model & Dataset & Ref $\to$ Ours & Red. & Reference & TSR-X & \textbf{C2 (ours)} & C3 (random) & $\Delta_{\mathrm{C2}}$ & $n$ \\",
        r"\midrule",
    ]
    prev = None
    for aname, dname, br, c in rows:
        if prev is not None and aname != prev:
            lines.append(r"\midrule")
        best = _best_arm(c)
        d = (f"${(c['c2'][0] - c['ref'][0]) / c['ref'][0] * 100:+.2f}\\%$"
             if c["c2"] and c["ref"] else "--")
        name = aname + (r"$^\dagger$" if c["issues"] else "") + (r"$^\S$" if c.get("censored") else "")
        tsrx = _fmt(c["tsrx"], latex=True, bold=best == "tsrx") + (r"$^\ddagger$" if c["tsrx_fallback"] else "")
        red = f"{c['reduction']:.1f}\\%" if c["reduction"] is not None else "--"
        params = (f"{_human(c['ref_params'])} $\\to$ {_human(c['params'])}"
                  if c["params"] else "--")
        lines.append(
            f"{name if aname != prev else ''} & {dname} & {params} & {red} & "
            f"{_fmt(c['ref'], latex=True, bold=best == 'ref')} & {tsrx} & "
            f"{_fmt(c['c2'], latex=True, bold=best == 'c2')} & "
            f"{_fmt(c['c3'], latex=True, bold=best == 'c3')} & {d} & "
            f"{'/'.join(str(c[k][2]) if c[k] else '0' for k in ('ref', 'tsrx', 'c2', 'c3'))} \\\\")
        prev = aname
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        (rf"\caption{{Time-series forecasting at horizon {h}, one row per model and dataset at its "
         rf"\emph{{knee}}: the tightest parameter budget whose C2 {_knee_split()} MSE stays within "
         rf"{tol*100:.0f}\% of the reference (declared before inspecting results). "
         rf"\textbf{{C2}} retrains the architecture discovered by TSR-X from scratch and is the claim; "
         rf"\textbf{{C3}} retrains a \emph{{random}} allocation matched to the same parameter count "
         rf"($\le$1\%). TSR-X is reported at its final, search-converged architecture. "
         rf"Values are mean$_{{\pm\mathrm{{std}}}}$ across available seeds; best mean per row in bold. "
         rf"$\Delta_{{\mathrm{{C2}}}}$ is the relative change of C2 against the reference. "
         rf"$^\dagger$Row failed a validity check. "
         rf"$^\ddagger$Final-architecture metric unavailable; best-validation value shown. "
         rf"$^\S$Knee is the tightest budget evaluated: accuracy stayed within tolerance throughout, "
         rf"so compression is bounded by the budget grid or the architecture's reallocatable share, not by accuracy. "
         rf"$n$ gives the number of runs for reference / TSR-X / C2 / C3 (C3 includes extra random draws).}}"),
        rf"\label{{tab:ts-main-{metric}}}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def frontier(sweep, ref_dir, h, tol, datasets=None):
    blocks = []
    for arch, aname in ARCHS:
        for ds, dname in DATASETS:
            if datasets and ds not in datasets:
                continue
            brs = _budgets(sweep, arch, ds, h)
            if not brs:
                continue
            knee = _knee(sweep, ref_dir, arch, ds, h, tol)
            refs = _references(ref_dir, arch, ds, h)
            ref = _stat([r.get("test_mse") for r in refs])
            rows = []
            for br in sorted(brs, key=float, reverse=True):
                c = _cell(sweep, ref_dir, arch, ds, h, br, "mse")
                gap = (c["c2"][0] - c["c3"][0]) if (c["c2"] and c["c3"]) else None
                rows.append((br, c, gap, br == knee))
            blocks.append((aname, dname, ref, rows))
    return blocks


def render_frontier_md(blocks):
    out = []
    for aname, dname, ref, rows in blocks:
        out.append(f"\n**{aname} — {dname}**  (reference test MSE {_fmt(ref)})\n")
        out.append("| Budget | Params | Reduction | TSR-X | C2 (ours) | C3 (random) | C2 − C3 |")
        out.append("|---|---|---|---|---|---|---|")
        for br, c, gap, is_knee in rows:
            g = f"{gap:+.4f}" if gap is not None else "--"
            red = f"{c['reduction']:.1f}%" if c["reduction"] is not None else "--"
            mark = " ★" if is_knee else ""
            dag = " †" if c["issues"] else ""
            out.append(f"| {br}{mark}{dag} | {_human(c['params'])} | {red} | {_fmt(c['tsrx'])} | "
                       f"{_fmt(c['c2'])} | {_fmt(c['c3'])} | {g} |")
    return "\n".join(out)


def render_frontier_tex(blocks, tol, h, label="tab:ts-frontier", title=""):
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{@{}rrrcccr@{}}", r"\toprule",
             r"Budget & Params & Red. & TSR-X & C2 (ours) & C3 (random) & C2$-$C3 \\"]
    for aname, dname, ref, rows in blocks:
        lines += [r"\midrule",
                  rf"\multicolumn{{7}}{{@{{}}l}}{{\textbf{{{aname}}} --- {dname} "
                  rf"(reference {_fmt(ref, latex=True)})}} \\",
                  r"\midrule"]
        for br, c, gap, is_knee in rows:
            g = f"${gap:+.4f}$" if gap is not None else "--"
            red = f"{c['reduction']:.1f}\\%" if c["reduction"] is not None else "--"
            b = br + (r"$^\star$" if is_knee else "") + (r"$^\dagger$" if c["issues"] else "")
            lines.append(f"{b} & {_human(c['params'])} & {red} & {_fmt(c['tsrx'], latex=True)} & "
                         f"{_fmt(c['c2'], latex=True)} & {_fmt(c['c3'], latex=True)} & {g} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              (rf"\caption{{{title}Full compression frontier at horizon {h} (test MSE, lower is better). "
               rf"$^\star$marks the knee (tightest budget with C2 {_knee_split()} MSE within "
               rf"{tol*100:.0f}\% of the reference). "
               rf"C2$-$C3 $<0$ means the TSR-X-discovered allocation beat random allocation at the same "
               rf"parameter count. $^\dagger$Validity check failed.}}"),
              rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines)


def _tex_escape(text):
    return (str(text).replace("\\", r"\textbackslash{}").replace("_", r"\_")
            .replace("%", r"\%").replace("&", r"\&").replace("#", r"\#"))


def render_standalone(args, main_mse, main_mae, blocks):
    """A complete, compilable document with every result for the chosen
    datasets -- for sending to a collaborator without the codebase."""
    import datetime
    ds_names = [n for d, n in DATASETS if not args.datasets or d in args.datasets]
    models = sorted({a for a, _, _, _ in main_mse} | {a for a, _, _, _ in blocks},
                    key=[n for _, n in ARCHS].index)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    # validity, from every cell in the frontier (the main rows are a subset)
    failures, disclosures = [], []
    for aname, dname, _, rows in blocks:
        for br, c, _, _ in rows:
            for why in sorted(set(c["issues"])):
                failures.append((aname, dname, br, why))
            for why in sorted(set(c.get("notes") or [])):
                disclosures.append((aname, dname, br, why))

    # mechanism summary at the knees, computed not asserted
    knee_pairs = [(a, d, c) for a, d, _, c in main_mse if c["c2"] and c["c3"]]
    c2_wins = sum(1 for _, _, c in knee_pairs if c["c2"][0] < c["c3"][0])
    ref_single = any(c["ref"] and c["ref"][2] == 1 for _, _, _, c in main_mse)
    censored = [f"{a} ({d})" for a, d, _, c in main_mse if c.get("censored")]

    out = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=0.9in]{geometry}",
        r"\usepackage{amsmath,amssymb,booktabs,graphicx,float}",
        r"\usepackage[hidelinks]{hyperref}",
        r"\title{\textbf{TSR-X: Time-Series Forecasting Results}}",
        rf"\author{{Generated from checkpoints by \texttt{{analysis/paper\_tables.py}}}}",
        rf"\date{{{stamp}}}",
        r"\begin{document}",
        r"\maketitle",
        "",
        r"\section{Setup}",
        r"\begin{itemize}",
        rf"  \item \textbf{{Datasets:}} {', '.join(ds_names)}; forecast horizon {args.horizon}.",
        rf"  \item \textbf{{Models:}} {', '.join(models)}.",
        r"  \item \textbf{Reference:} the dense architecture, trained normally.",
        r"  \item \textbf{TSR-X:} the discovery run, which reallocates capacity during training under an "
        r"annealed parameter budget. Reported at its final, search-converged architecture.",
        r"  \item \textbf{C2 (the claim):} the architecture discovered by TSR-X, retrained from scratch.",
        r"  \item \textbf{C3 (control):} a \emph{random} width allocation at the same parameter count "
        r"(matched to within 1\%), retrained from scratch. C2 vs.\ C3 isolates whether the TSR-X "
        r"signal chose the allocation better than chance.",
        rf"  \item \textbf{{Knee:}} the tightest budget whose seed-42 C2 {_knee_split()} MSE is within "
        rf"{args.tol*100:.0f}\% of the seed-42 reference. The tolerance was fixed before results were read.",
        r"  \item Values are mean$_{\pm\text{std}}$ over available runs; $n$ is shown per cell. "
        r"Test metrics are computed on normalised data (train-split statistics).",
        r"\end{itemize}",
        "",
        r"\section{Main results}",
        render_main_tex(main_mse, "mse", args.tol, args.horizon).replace("[t]", "[H]", 1),
        "",
        render_main_tex(main_mae, "mae", args.tol, args.horizon).replace("[t]", "[H]", 1),
        "",
        r"\paragraph{Summary.}",
        (rf"At the knee, C2 has lower test MSE than C3 in {c2_wins} of {len(knee_pairs)} cells." if knee_pairs
         else r"No cell has both C2 and C3 at the knee."),
        "",
        r"\section{Validity checks}",
        r"Every cell was checked for: C2 parameter count equal to TSR-X's final count; C3 within 1\% "
        r"of that count; candidate ports exactly zero (dormancy). ",
    ]
    if failures:
        out += [r"The following cells \textbf{failed} and must not be reported as-is:", r"\begin{itemize}"]
        out += [rf"  \item {_tex_escape(a)} / {_tex_escape(d)}, budget {br}: {_tex_escape(w)}"
                for a, d, br, w in failures]
        out += [r"\end{itemize}"]
    else:
        out += [r"All cells passed."]

    if disclosures:
        out += ["", r"A random draw whose parameter count misses the target by more than 1\% is a "
                r"differently-sized model rather than a matched control, so it is excluded from the "
                r"C3 mean. The exclusion criterion is parameter count alone --- it is independent of "
                r"the draw's accuracy --- so this is a validity gate, not selection on the outcome. "
                r"The affected cells, with the excluded draws, are:", r"\begin{itemize}"]
        out += [rf"  \item {_tex_escape(a)} / {_tex_escape(d)}, budget {br}: {_tex_escape(w)}"
                for a, d, br, w in disclosures]
        out += [r"\end{itemize}"]

    out += ["", r"\section{Full compression frontier}"]
    for aname in models:
        sub = [b for b in blocks if b[0] == aname]
        if sub:
            out += [render_frontier_tex(sub, args.tol, args.horizon,
                                        label=f"tab:ts-frontier-{aname.lower()}",
                                        title=rf"\textbf{{{aname}.}} ").replace("[t]", "[H]", 1), ""]
    out += [r"\clearpage", "", r"\section{Notes}", r"\begin{itemize}"]
    if ref_single:
        out.append(r"  \item The reference is a single run in at least one cell, so its own seed "
                   r"variance is not yet reflected in $\Delta_{\mathrm{C2}}$.")
    if censored:
        out.append(rf"  \item Knees at the tightest budget evaluated (accuracy never left the tolerance "
                   rf"band, so compression is limited by the budget grid or by the architecture's "
                   rf"reallocatable share): {_tex_escape(', '.join(censored))}.")
    if args.datasets and "weather" not in args.datasets:
        out.append(r"  \item Weather is excluded: the local copy of the dataset was found to have its rows "
                   r"out of time order, which invalidates every weather run. Results are pending a re-run "
                   r"on the canonical file.")
    out.append(r"  \item Parameter reduction is exact; accuracy differences at $n=1$ are not yet "
               r"statistically resolved.")
    out += [r"\end{itemize}", "", r"\end{document}", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir", default="results/ts_sweep")
    ap.add_argument("--ref-dir", default="results/ts_reference")
    ap.add_argument("--horizon", type=int, default=96)
    ap.add_argument("--tol", type=float, default=0.03,
                    help="knee tolerance, relative to reference test MSE (must match the campaign)")
    ap.add_argument("--knee-on", choices=["test", "val"], default="test",
                    help="split the knee is selected on: test (as submitted) or val (selection-free test numbers)")
    ap.add_argument("--knee-report", action="store_true",
                    help="only list, per cell, the knee under each rule and the test gap there")
    ap.add_argument("--latex-dir", default=None, help="write ts_table_*.tex here")
    ap.add_argument("--datasets", nargs="+", default=None,
                    choices=[d for d, _ in DATASETS],
                    help="restrict to these datasets, e.g. --datasets electricity traffic")
    ap.add_argument("--standalone", default=None,
                    help="write a complete compilable .tex document with all results to this path")
    args = ap.parse_args()
    global KNEE_ON
    KNEE_ON = args.knee_on
    if args.knee_report:
        print(knee_report(args.sweep_dir, args.ref_dir, args.horizon, args.tol, args.datasets))
        return

    main_mse = main_rows(args.sweep_dir, args.ref_dir, args.horizon, args.tol, "mse", args.datasets)
    main_mae = main_rows(args.sweep_dir, args.ref_dir, args.horizon, args.tol, "mae", args.datasets)
    blocks = frontier(args.sweep_dir, args.ref_dir, args.horizon, args.tol, args.datasets)
    if not main_mse and not blocks:
        raise SystemExit(f"no sweep checkpoints under {args.sweep_dir}")

    print(f"## Main results — test MSE at each knee (horizon {args.horizon}, tolerance {args.tol*100:.0f}%, "
          f"knee chosen on {_knee_split()} MSE)\n")
    print(render_main_md(main_mse, "mse"))
    print(f"\n## Main results — test MAE at the same knees\n")
    print(render_main_md(main_mae, "mae"))
    print("\n## Appendix — full frontier (test MSE)")
    print(render_frontier_md(blocks))
    print("\nn = seeds for reference / TSR-X / C2 / C3 (C3 also counts extra random draws). "
          "† failed validity check. ‡ TSR-X best-val value shown (no final-architecture metric). "
          "§ knee at tightest budget tried (bounded by grid/architecture, not accuracy). ★ knee.")

    issues = [(a, d, c["issues"]) for a, d, _, c in main_mse if c["issues"]]
    if issues:
        print("\n!! VALIDITY FAILURES — these rows must not be reported as-is:")
        for a, d, iss in issues:
            print(f"   {a}/{d}: {', '.join(sorted(set(iss)))}")

    notes = [(a, d, c.get("notes")) for a, d, _, c in main_mse if c.get("notes")]
    if notes:
        print("\n   Disclosures (handled; the rows above stay valid) — report these:")
        for a, d, nts in notes:
            print(f"   {a}/{d}: {', '.join(sorted(set(nts)))}")

    if args.latex_dir:
        os.makedirs(args.latex_dir, exist_ok=True)
        for name, body in [("ts_table_main_mse.tex", render_main_tex(main_mse, "mse", args.tol, args.horizon)),
                           ("ts_table_main_mae.tex", render_main_tex(main_mae, "mae", args.tol, args.horizon)),
                           ("ts_table_frontier.tex", render_frontier_tex(blocks, args.tol, args.horizon))]:
            with open(os.path.join(args.latex_dir, name), "w") as f:
                f.write(body + "\n")
        print(f"\nLaTeX written to {args.latex_dir}/ts_table_{{main_mse,main_mae,frontier}}.tex "
              f"(\\input them; needs booktabs)")

    if args.standalone:
        os.makedirs(os.path.dirname(args.standalone) or ".", exist_ok=True)
        with open(args.standalone, "w") as f:
            f.write(render_standalone(args, main_mse, main_mae, blocks))
        print(f"\nStandalone document written to {args.standalone}\n"
              f"  compile: pdflatex {os.path.basename(args.standalone)}   (run twice)")


if __name__ == "__main__":
    main()
