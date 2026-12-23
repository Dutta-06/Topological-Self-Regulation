"""Width controls, the budget sweep runner and its aggregator, and the
validation-selected forecasting knee.
Run: python -m pytest tests_tsrx/test_width_controls.py -q
"""

import argparse
import json
import sys

import pytest
import torch
import torch.nn as nn

from bench.models import build_model
from bench.resize import resize_model_to_widths
from bench.width_controls import (count_params, editable_widths, params_at, random_widths, scaled_to_budget,
                                  uniform_widths)
from tsrx.graph.bundle import build_all_bundles
from tsrx.graph.groups import discover_groups
from tsrx.graph.trace import trace_model
from tsrx.sense.candidates import CandidateBank


def _small():
    return nn.Sequential(
        nn.Conv2d(3, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.ReLU(),
        nn.Conv2d(24, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.ReLU(),
        nn.Conv2d(48, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96, 10))


X = torch.zeros(2, 3, 16, 16)


def test_controls_span_exactly_the_groups_the_controller_edits():
    x = torch.zeros(2, 3, 32, 32)
    m = build_model("resnet18", 100, cifar_stem=True)
    bank = CandidateBank(m, build_all_bundles(discover_groups(trace_model(m.eval(), (x,))), m), k=4)
    ours = editable_widths(lambda: build_model("resnet18", 100, cifar_stem=True), x)
    assert ours == {t: h.base_size for t, h in bank.handles.items()}


@pytest.mark.parametrize("ratio", [0.85, 0.5, 0.3])
def test_uniform_control_sits_just_under_the_target(ratio):
    base = editable_widths(_small, X)
    dense = count_params(_small())
    target = int(dense * ratio)
    widths, params = uniform_widths(_small, X, target, min_size=8)
    assert set(widths) == set(base)
    assert params == params_at(_small, X, widths) <= target
    assert params >= 0.99 * target                       # within one unit's cost on a network this small
    assert all(w >= 8 for w in widths.values())
    scale = [widths[t] / base[t] for t in base]
    assert max(scale) - min(scale) <= 2.0 / min(base.values())   # one common factor, up to rounding and top-up
    # one more unit anywhere would break the budget
    for t in widths:
        bigger = dict(widths)
        bigger[t] += 1
        assert params_at(_small, X, bigger) > target


def test_random_control_is_reproducible_nonuniform_and_under_the_target():
    base = editable_widths(_small, X)
    target = int(count_params(_small()) * 0.5)
    a, pa = random_widths(_small, X, target, seed=1)
    b, pb = random_widths(_small, X, target, seed=1)
    c, pc = random_widths(_small, X, target, seed=2)
    assert a == b and pa == pb and a != c
    for w, p in ((a, pa), (c, pc)):
        assert 0.98 * target <= p <= target
        for t in w:                                      # no further unit fits anywhere
            bigger = dict(w)
            bigger[t] += 1
            assert params_at(_small, X, bigger) > target
    scale = [a[t] / base[t] for t in base]
    assert max(scale) - min(scale) > 0.05                # visibly not a common factor
    rebuilt = resize_model_to_widths(_small(), {str(t): w for t, w in a.items()}, X)
    assert count_params(rebuilt) == pa
    assert torch.isfinite(rebuilt(X)).all()


def test_target_below_the_width_floor_is_refused():
    with pytest.raises(ValueError, match="width floor"):
        scaled_to_budget(_small, X, target_params=100, min_size=8)


# ------------------------------------------------------------------ runner

def _args(tmp_path, **kw):
    base = dict(cells=["resnet18/cifar100", "mobilenet_v2/cifar100"], budgets=[0.5, 0.3], seeds=[42, 43],
                arms=["ref", "nobank", "oto", "l1_scratch", "taylor_scratch"], epochs=100,
                max_prunes_per_update=32, budget_end_frac=0.5, num_workers=2, data_root="./data",
                out_root=str(tmp_path / "sweep"), ref_root=None, dry_run=True)
    base.update(kw)
    return argparse.Namespace(**base)


def test_sweep_chains_cover_every_arm_at_every_budget(tmp_path):
    import scripts.run_budget_sweep as rs
    refs, chains = rs.build(_args(tmp_path))
    assert len(refs) == 4                                            # 2 cells x 2 seeds, shared by all budgets
    outs = [job[0] for chain in chains for job in chain]
    assert len(outs) == len(set(outs))
    rel = {str(o.relative_to(tmp_path / "sweep")) for o in outs}
    for b in ("b50", "b30"):
        for s in (42, 43):
            for cell in ("resnet18_cifar100", "mobilenetv2_cifar100"):
                for name in (f"nobank_s{s}.pt", f"nobank_c2_s{s}.pt", f"l1_scratch_c2_s{s}.pt",
                             f"taylor_scratch_c2_s{s}.pt"):
                    assert f"{b}/{cell}/{name}" in rel
            assert f"{b}/resnet18_cifar100/oto_s{s}.pt" in rel and f"{b}/resnet18_cifar100/oto_c2_s{s}.pt" in rel
            assert f"{b}/mobilenetv2_cifar100/oto_s{s}.pt" not in rel     # OTOv2 driver has no MobileNetV2
    by_out = {str(job[0].relative_to(tmp_path / "sweep")): job for chain in chains for job in chain}
    out, cmd, meta = by_out["b30/resnet18_cifar100/nobank_s42.pt"]
    assert cmd[cmd.index("--budget-ratio") + 1] == "0.3" and cmd[cmd.index("--k") + 1] == "0"
    assert cmd[cmd.index("--max-prunes-per-update") + 1] == "32" and meta["kind"] == "online"
    out, cmd, meta = by_out["b30/resnet18_cifar100/taylor_scratch_c2_s42.pt"]
    dense = count_params(build_model("resnet18", 100, cifar_stem=True))
    assert cmd[cmd.index("--target-params") + 1] == str(int(dense * 0.3))
    assert cmd[cmd.index("--reference") + 1].endswith("ref/resnet18_cifar100/ref_s42.pt")
    assert meta["kind"] == "c2" and meta["budget_ratio"] == 0.3
    # the recent baselines: HESSO as a one-run arm on both cells, Isomorphic Pruning from the reference
    refs2, chains2 = rs.build(_args(tmp_path, budgets=[0.5], seeds=[42], arms=["hesso", "isotaylor_scratch"]))
    names = {str(j[0].relative_to(tmp_path / "sweep")): j for c in chains2 for j in c}
    for cell in ("resnet18_cifar100", "mobilenetv2_cifar100"):
        assert f"b50/{cell}/hesso_s42.pt" in names and f"b50/{cell}/hesso_c2_s42.pt" in names
        cmd = names[f"b50/{cell}/isotaylor_scratch_c2_s42.pt"][1]
        assert cmd[cmd.index("--criterion") + 1] == "isomorphic_taylor" and "--reference" in cmd
    assert names["b50/resnet18_cifar100/hesso_s42.pt"][1][2] == "bench.train_hesso"
    assert len(refs2) == 2                                            # the pruned arm needs the dense references
    # a discovery run and its retrain are one chain, in that order
    chain = next(c for c in chains if c[0][0].name == "nobank_s42.pt" and "b30" in str(c[0][0]))
    assert [j[0].name for j in chain] == ["nobank_s42.pt", "nobank_c2_s42.pt"]
    assert not (tmp_path / "sweep").exists()                          # a dry run writes nothing


def test_sweep_writes_control_stubs_that_the_c2_trainer_reads(tmp_path, monkeypatch):
    import scripts.run_budget_sweep as rs

    def fake_specs(arch, ds, ratio, seeds, *a, **k):
        for seed in seeds:
            for arm in ("uniform", "randw"):
                yield {"arm": arm, "arch": arch, "dataset": ds, "seed": seed, "cifar_stem": True,
                       "final_widths": {"1": 40, "3": 41}, "params": 123, "target_params": 130,
                       "budget_ratio": ratio}
    monkeypatch.setattr(rs, "control_specs", fake_specs)
    args = _args(tmp_path, cells=["resnet18/cifar100"], budgets=[0.5], seeds=[42], arms=["uniform"], dry_run=False)
    refs, chains = rs.build(args)
    assert refs == [] and len(chains) == 1
    out, cmd, meta = chains[0][0]
    assert out.name == "uniform_c2_s42.pt" and meta == {"arch": "resnet18", "dataset": "cifar100", "seed": 42,
                                                         "budget_ratio": 0.5, "arm": "uniform", "kind": "c2"}
    stub = torch.load(cmd[cmd.index("--tsrx-checkpoint") + 1], weights_only=False)
    assert stub["final_widths"] == {1: 40, 3: 41} and stub["args"]["arch"] == "resnet18"
    assert (out.parent / "uniform_s42_spec.json").exists() and not (out.parent / "randw_s42_spec.json").exists()


# -------------------------------------------------------------- aggregator

def test_sweep_table_pairs_by_seed_and_flags_unmatched_counts(tmp_path, capsys, monkeypatch):
    import scripts.eval_budget_sweep as ev
    root = tmp_path / "sweep"
    acc = {"ref": {42: 0.77, 43: 0.78}, "uniform": {42: 0.70, 43: 0.72}, "nobank": {42: 0.73, 43: 0.74}}
    for s in (42, 43):
        d = root / "ref" / "resnet18_cifar100"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"ref_s{s}.json").write_text(json.dumps({"arm": "ref", "kind": "ref", "seed": s,
                                                      "best_val_acc": acc["ref"][s], "params": 1000}))
        d = root / "b30" / "resnet18_cifar100"
        d.mkdir(parents=True, exist_ok=True)
        for arm in ("uniform", "nobank"):
            over = arm == "nobank" and s == 43
            (d / f"{arm}_c2_s{s}.json").write_text(json.dumps({
                "arm": arm, "kind": "c2", "seed": s, "best_val_acc": acc[arm][s],
                "params": 310 if over else 299, "target_params": 300}))
        (d / f"uniform_s{s}_spec.json").write_text(json.dumps({"arm": "uniform", "seed": s}))   # not a result
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(root), "--ref-root", str(tmp_path / "none")])
    ev.main()
    text = capsys.readouterr().out
    assert "| uniform | c2 | 71.00 ± 1.41 (2) |" in text
    assert "| nobank | c2 | 73.50 ± 0.71 (2)† |" in text             # one run above its target
    assert "| nobank c2 − uniform c2 | 2.50 ± 0.71 (w 2/2) |" in text
    assert "| uniform c2 − ref ref | -6.50 ± 0.71 (w 0/2) |" in text


# ----------------------------------------------------------- forecasting knee

def test_knee_can_be_chosen_on_validation_instead_of_test(tmp_path):
    import analysis.paper_tables as pt
    sweep, ref = tmp_path / "sweep", tmp_path / "ref"
    sweep.mkdir()
    ref.mkdir()
    torch.save({"test_mse": 0.200, "val_mse": 0.300, "params": 1000}, ref / "patchtst_weather_h96.pt")
    for br, test, val in (("0.3", 0.204, 0.330), ("0.5", 0.215, 0.305), ("0.7", 0.201, 0.301)):
        torch.save({"test_mse": test, "val_mse": val, "params": 500}, sweep / f"c2_patchtst_weather_h96_br{br}.pt")
        torch.save({"final_test_mse": test, "final_params": 500}, sweep / f"tsrx_patchtst_weather_h96_br{br}.pt")
    a = (str(sweep), str(ref), "patchtst", "weather", 96, 0.03)
    assert pt._knee(*a) == "0.3" and pt._knee(*a, "test") == "0.3"     # default: as submitted
    assert pt._knee(*a, "val") == "0.5"                                 # 0.3 is 10% worse on validation
    report = pt.knee_report(str(sweep), str(ref), 96, 0.03)
    assert "| PatchTST | Weather | 0.3 | 0.5 | +2.00% | +7.50% |" in report
    assert "1 of 1 cells change" in report


def test_controls_can_be_matched_to_a_run_that_chose_its_own_size(tmp_path, monkeypatch):
    import scripts.make_width_controls as mk
    seen = {}

    def fake_specs(arch, ds, ratio, seeds, min_size=8, spread=0.5, target_params=None, suffix=""):
        seen.update(arch=arch, ds=ds, seeds=list(seeds), target=target_params, suffix=suffix)
        for arm in ("uniform", "randw"):
            yield {"arm": arm + suffix, "seed": seeds[0], "params": target_params - 3,
                   "budget_ratio": 1.02, "final_widths": {"1": 70}}
    monkeypatch.setattr(mk, "control_specs", fake_specs)
    run = tmp_path / "free_s43.json"
    run.write_text(json.dumps({"arm": "free", "kind": "online", "arch": "resnet18", "dataset": "cifar100",
                               "seed": 43, "params": 11_500_000}))
    monkeypatch.setattr(sys, "argv", ["x", "--match", str(run), "--out", str(tmp_path / "o")])
    mk.main()
    assert seen == {"arch": "resnet18", "ds": "cifar100", "seeds": [43], "target": 11_500_000, "suffix": "_free"}
    d = tmp_path / "o" / "specs" / "match" / "resnet18_cifar100"
    spec = json.loads((d / "uniform_free_s43.json").read_text())
    assert spec["arm"] == "uniform_free" and spec["matched_to"] == str(run)
    assert (d / "randw_free_s43.json").exists()


def test_control_target_may_exceed_the_dense_count():
    dense = count_params(_small())
    widths, params = uniform_widths(_small, X, int(dense * 1.2))
    base = editable_widths(_small, X)
    assert dense < params <= int(dense * 1.2) and all(widths[t] >= base[t] for t in base)


def test_schedule_share_and_growth_log_tables(tmp_path, capsys, monkeypatch):
    import scripts.eval_budget_sweep as ev
    import scripts.eval_growth_logs as gl
    log = tmp_path / "nobank_s42_decisions.jsonl"
    rows = [{"step": s, "budget_at_t": 100, "deployed_after": 120 if s <= 300 else 99} for s in (100, 200, 300, 400)]
    log.write_text("\n".join(json.dumps(r) for r in rows))
    assert ev.over_budget_share(log) == 0.75                       # above budget until step 300 of 400

    d = tmp_path / "res" / "resnet18_cifar100"
    d.mkdir(parents=True)
    probe = {"tap": 5, "cand_idx": 0, "kappa": 10.0, "u": 1.0, "slope": -0.5, "h": 1.0, "transfer": 0.5,
             "t_star": 0.5, "predicted_gain": 0.125, "gain": 0.1, "model_predicted": 0.125, "model_measured": 0.1}
    cheap = dict(probe, tap=3, kappa=2.0, transfer=-0.2, gain=-0.01, model_measured=None)
    site = {"kappa": 10.0, "net": 0.1, "n_payers": 2, "probes": [probe, cheap],
            "confirm": {"net": 0.06, "se": 0.01, "lower": 0.04}, "rejected": []}
    lines = [
        {"step": 100, "regime": "optimality", "action": "exchange", "reason": "calibrated_accepted",
         "growth_mode": "calibrated", "deployed_before": 1000, "deployed_after": 1000, "grow_tap": 5,
         "grow_step": 0.5, "prune_tap": 7, "applied": {"port_init": {"a": "grad"}},
         "details": {"grow": site, "prune": {}}},
        {"step": 200, "regime": "optimality", "action": "none", "reason": "growth_not_confirmed;not_relatively_dead",
         "growth_mode": "calibrated", "deployed_before": 1000, "deployed_after": 1000,
         "details": {"probes": [probe], "rejected": [{"tap": 5, "selection_net": 0.2, "net": 0.01, "se": 0.02,
                                                     "lower": -0.03}]}},
    ]
    (d / "calibrated_s42_decisions.jsonl").write_text("\n".join(json.dumps(r) for r in lines))
    (d / "calibrated_s42.json").write_text(json.dumps({"newborn_stats": {"births": 1, "born_removed": 0,
                                                                         "median_lifetime_of_removed": None}}))
    (d / "released_s42_decisions.jsonl").write_text(json.dumps(dict(lines[1], growth_mode="grad")))  # not a measured run
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path / "res")])
    gl.main()
    text = capsys.readouterr().out
    assert "| resnet18_cifar100/calibrated_s42 | calibrated | 2 | 1 | 1 (0 / 1) | 1,000 → 1,000 (+0.0%) | 0 of 1 |" in text
    assert "| resnet18_cifar100/calibrated_s42 | 1 | 100% | 2 of 2 | 100% | 100% |" in text   # grew the dearer group
    assert "| resnet18_cifar100/calibrated_s42 | 1 | 1 | 0.1 → 0.06 | 0.2 → 0.01 |" in text
    assert "released_s42" not in text


def test_paper_tables_show_numbers_where_runs_exist_and_pending_elsewhere(tmp_path):
    import scripts.make_paper_tables as mk
    abl = tmp_path / "ablations" / "resnet18_cifar100"
    abl.mkdir(parents=True)
    vals = {("ref", "ref"): [0.77, 0.78, 0.79], ("nobank", "online"): [0.76, 0.77, 0.78],
            ("off", "c2"): [0.70, 0.71, 0.72], ("released", "c2"): [0.71, 0.70, 0.74]}
    for (arm, kind), accs in vals.items():
        for seed, a in zip((42, 43, 44), accs):
            (abl / f"{arm}_{kind}_s{seed}.json").write_text(json.dumps(
                {"arm": arm, "kind": kind, "seed": seed, "final_val_acc": a, "best_val_acc": a + 0.05, "params": 9}))
    (abl / "uniform_s42_spec.json").write_text(json.dumps({"arm": "uniform", "seed": 42}))       # not a result
    sweep = tmp_path / "sweep" / "b50" / "resnet18_cifar100"
    sweep.mkdir(parents=True)
    for seed, (u, t) in zip((42, 43), ((0.70, 0.72), (0.71, 0.70))):
        (sweep / f"uniform_c2_s{seed}.json").write_text(json.dumps({"arm": "uniform", "kind": "c2", "seed": seed, "final_val_acc": u}))
        (sweep / f"nobank_c2_s{seed}.json").write_text(json.dumps({"arm": "nobank", "kind": "c2", "seed": seed, "final_val_acc": t}))
    out = tmp_path / "tables"
    acc, par = mk.load(tmp_path / "ablations")
    mk.budget85(acc, par, out)
    mk.frontier(tmp_path / "sweep", out)
    mk.growth(tmp_path / "ablations", tmp_path / "none", out)

    b85 = (out / "budget85.tex").read_text()
    assert r"Dense reference & $78.00_{\pm 1.00}$ & --" in b85                # final-epoch value, not the best epoch
    assert r"\method{}, removal only & $77.00_{\pm 1.00}$ & \pending{}" in b85
    assert r"Uniform widths & -- & \pending{}" in b85
    fr = (out / "frontier.tex").read_text()
    row = next(l for l in fr.splitlines() if l.startswith(r"\method{}, removal only") and "pm" in l)
    assert r"$+0.50_{\pm 2.12}$\,(1/2)" in row and row.count(r"\pending{}") == 5   # one budget of one cell has runs
    assert r"$70.50_{\pm 0.71}$\,\textsuperscript{2}" in fr                    # seed count shown when not three
    gr = (out / "growth.tex").read_text()
    assert r"\emph{vs removal only} & -- & $+0.67_{\pm 1.53}$\,(2/3) & \pending{}" in gr
    for text in (b85, fr, gr):
        assert text.count("{") == text.count("}")


# ------------------------------------------------------------ larger scale

def test_resnet50_bottlenecks_are_edited_exactly():
    """The coupling engine on bottleneck blocks: 37 editable groups, silent
    candidates, and growth / removal that the parameter count follows."""
    import torch.nn.functional as F
    from tsrx.edit.edits import materialize_candidate, prune_group_index
    torch.manual_seed(0)
    m = build_model("resnet50", 100, cifar_stem=False)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        ref = m.eval()(x).clone()
    dense = count_params(m)
    bank = CandidateBank(m, build_all_bundles(discover_groups(trace_model(m, (x,))), m), k=2)
    assert len(bank.handles) == 37 and not bank.skipped
    assert sorted({h.base_size for h in bank.handles.values()}) == [64, 128, 256, 512, 1024, 2048]
    with torch.no_grad():
        assert torch.equal(m.eval()(x), ref)                          # candidates are silent
    assert bank.deployed_params() == dense
    m.train()
    opt = torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9)
    y = torch.randint(0, 100, (2,))
    opt.zero_grad()
    F.cross_entropy(m(x), y).backward()
    trunk = max(bank.handles, key=lambda t: len({s.module_name for s in bank.handles[t].bundle.producer_slots}))
    inner = min(bank.handles, key=lambda t: bank.handles[t].base_size)
    for tap in (trunk, inner):                                        # a residual trunk and a block-internal group
        h = bank.handles[tap]
        width, before = h.base_size, bank.deployed_params()
        info = materialize_candidate(bank, tap, 0, eps=1e-3, optimizer=opt)
        assert set(info.values()) == {"grad"} and h.base_size == width + 1
        grown = bank.deployed_params()
        assert grown > before
        prune_group_index(m, h.bundle, idx=0, optimizer=opt, bank=bank)
        assert h.base_size == width and bank.deployed_params() == before
    bank.zero_ports()
    opt.zero_grad()
    F.cross_entropy(m(x), y).backward()
    opt.step()
    assert torch.isfinite(m(x)).all()


def test_sweep_builds_the_imagenet100_cell(tmp_path):
    import scripts.run_budget_sweep as rs
    args = _args(tmp_path, cells=["resnet50/imagenet100"], budgets=[0.5], seeds=[42], batch_size=128,
                 arms=["ref", "nobank", "oto", "hesso", "taylor_scratch"])
    refs, chains = rs.build(args)
    jobs = {str(j[0].relative_to(tmp_path / "sweep")): j for c in chains for j in c}
    cell = "b50/resnet50_imagenet100"
    assert f"{cell}/hesso_s42.pt" in jobs and f"{cell}/nobank_c2_s42.pt" in jobs
    assert not any("oto_" in k for k in jobs)                         # OTOv2's driver is CIFAR-only
    cmd = jobs[f"{cell}/hesso_s42.pt"][1]
    assert cmd[cmd.index("--dataset") + 1] == "imagenet100" and cmd[cmd.index("--arch") + 1] == "resnet50"
    assert cmd[cmd.index("--batch-size") + 1] == "128"
    dense = count_params(build_model("resnet50", 100, cifar_stem=False))
    cmd = jobs[f"{cell}/taylor_scratch_c2_s42.pt"][1]
    assert cmd[cmd.index("--target-params") + 1] == str(int(dense * 0.5))
    assert len(refs) == 1


def test_perseed_and_compute_tables(tmp_path):
    import scripts.make_paper_tables as mk
    abl = tmp_path / "ablations" / "resnet18_cifar100"
    abl.mkdir(parents=True)

    def rec(arm, kind, seed, acc, sec, gpu):
        name = f"{arm}_s{seed}.json" if kind != "c2" else f"{arm}_c2_s{seed}.json"
        (abl / name).write_text(json.dumps({"arm": arm, "kind": kind, "seed": seed, "final_val_acc": acc,
                                            "train_seconds": sec, "gpu": gpu}))
    for seed, gpu in ((42, "T4"), (43, "T4"), (44, "A100")):
        rec("ref", "ref", seed, 0.77, 1000.0, gpu)
    rec("nobank", "online", 42, 0.7612, 1200.0, "T4")       # same GPU as its reference: counted
    rec("nobank", "online", 43, 0.7634, 1300.0, "T4")
    rec("nobank", "online", 44, 0.7650, 400.0, "T4")        # reference ran on another GPU: not counted
    out = tmp_path / "tables"
    acc, _ = mk.load(tmp_path / "ablations")
    mk.perseed(acc, out)
    mk.compute([tmp_path / "ablations"], out, "Shared GPUs.")
    assert (out / "compute_note.tex").read_text().splitlines()[-1] == r"\renewcommand{\computenote}{Shared GPUs.}"
    per = (out / "perseed.tex").read_text()
    assert r"\method{}, removal only & one run & 76.12 & 76.34 & 76.50 \\" in per
    assert r" & retrained & \pending{} & \pending{} & \pending{} \\" in per
    comp = (out / "compute.tex").read_text()
    assert r"\method{}, removal only (no candidates) & $1.25\times$\,\textsuperscript{2} \\" in comp
    assert r"OTOv2 & \pending{} \\" in comp
    # a method with no driver for a backbone reads n/a, not pending
    mb = tmp_path / "ablations" / "mobilenetv2_cifar100"
    mb.mkdir()
    (mb / "ref_s42.json").write_text(json.dumps({"arm": "ref", "kind": "ref", "seed": 42, "final_val_acc": 0.68}))
    acc, par = mk.load(tmp_path / "ablations")
    mk.budget85(acc, par, out)
    oto = next(l for l in (out / "budget85.tex").read_text().splitlines() if l.startswith("OTOv2"))
    assert oto.endswith(r"& n/a & n/a \\") and r"\pending{}" in oto
    # the ImageNet-100 cell: one seed, pending until run
    sw = tmp_path / "sweep"
    for sub, arm, kind, name in (("ref", "ref", "ref", "ref_s42.json"), ("b50", "nobank", "c2", "nobank_c2_s42.json")):
        d = sw / sub / "resnet50_imagenet100"
        d.mkdir(parents=True)
        (d / name).write_text(json.dumps({"arm": arm, "kind": kind, "seed": 42, "final_val_acc": 0.8012}))
    mk.scale(sw, out)
    sc = (out / "scale.tex").read_text()
    assert r"Dense reference & $80.12$\,\textsuperscript{1} & --" in sc
    assert r"\method{}, removal only & \pending{} & $80.12$\,\textsuperscript{1}" in sc
