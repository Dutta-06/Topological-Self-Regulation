"""The decision gate (scripts/gate_report.py) applies reports/GATE_CRITERIA.md
as written: the single-comparison rule, and the branch each pattern of
results leads to.
Run: python -m pytest tests_tsrx/test_gate_report.py -q
"""

import json
import sys

import pytest

import scripts.gate_report as gate


def test_single_comparison_rule():
    v = lambda a, b: gate.verdict(dict(enumerate(a)), dict(enumerate(b)))["status"]
    assert v([71.0, 71.2, 70.9], [70.3, 70.5, 70.4]) == "WIN"            # mean +0.63, all three ahead
    assert v([71.0, 71.2, 70.3], [70.3, 70.5, 70.4]) == "OPEN"           # mean +0.43, two of three: may be extended
    assert v([72.0, 72.0, 70.3], [70.3, 70.5, 70.4]) == "OPEN"           # mean +1.03 but one seed behind: not a win
    assert v([70.6, 70.7, 70.2], [70.3, 70.5, 70.4]) == "NONE"           # mean +0.10, two of three
    assert v([70.4, 70.6, 70.5], [70.3, 70.5, 70.4]) == "NONE"           # all ahead, but only +0.10
    assert v([69.6, 69.9, 69.7], [70.3, 70.5, 70.4]) == "LOSS"
    assert v([71.0, 71.2], [70.3, 70.5]) == "PENDING"                    # fewer than three seeds
    # five seeds: one seed may disagree, the mean must still clear the margin
    assert v([71.0, 71.2, 70.9, 71.1, 70.2], [70.3, 70.5, 70.4, 70.4, 70.3]) == "WIN"
    assert v([71.0, 71.2, 70.2, 71.1, 70.2], [70.3, 70.5, 70.4, 70.4, 70.3]) == "NONE"
    assert gate.MARGIN == 0.5 and gate.OPEN_MARGIN == 0.25 and gate.CONFIRM_SEEDS == 5   # as in the criteria file


def _write(root, cell, arm, kind, accs, seeds=(42, 43, 44), **extra):
    d = root / cell
    d.mkdir(parents=True, exist_ok=True)
    for seed, a in zip(seeds, accs):
        name = f"{arm}_s{seed}.json" if kind in ("online", "ref") else f"{arm}_c2_s{seed}.json"
        rec = {"arm": arm, "kind": kind, "seed": seed, "final_val_acc": a / 100}
        rec.update(extra)
        (d / name).write_text(json.dumps(rec))


def _sweep(tmp_path, tsr_gain, hesso_gain=0.0):
    """Six sweep cells: uniform at 70, TSR retrained at 70 + tsr_gain[budget]."""
    for cell in ("resnet18_cifar100", "mobilenetv2_cifar100"):
        for b in (70, 50, 30):
            root = tmp_path / "sweep" / f"b{b}"
            _write(root, cell, "uniform", "c2", [70.0, 70.2, 69.8])
            g = tsr_gain[b]
            _write(root, cell, "nobank", "c2", [70.0 + g, 70.2 + g, 69.8 + g])
            _write(root, cell, "nobank", "online", [70.0, 70.2, 69.8])
            _write(root, cell, "hesso", "online", [70.0 + hesso_gain, 70.2 + hesso_gain, 69.8 + hesso_gain])
            _write(root, cell, "hesso", "c2", [70.0, 70.2, 69.8])
            if cell.startswith("resnet"):
                _write(root, cell, "oto", "online", [70.0, 70.2, 69.8])
                _write(root, cell, "oto", "c2", [70.0, 70.2, 69.8])


def _growth(tmp_path, gain, seeds=(42, 43, 44), births=40, alive=30):
    """All five growth regimes present; only the mis-allocated start differs by `gain`."""
    abl, b100 = tmp_path / "abl", tmp_path / "b100"
    r18, mb = "resnet18_cifar100", "mobilenetv2_cifar100"
    base = [75.0, 75.3, 74.9, 75.1, 75.2][:len(seeds)]
    nb = {"newborn_stats": {"births": births, "born_alive": alive}, "struct_holdout": 5000}
    for arm, comp, root, cell in (("calibrated", "off", abl, r18), ("misalloc_calibrated", "misalloc_off", abl, r18),
                                  ("free", "uniform_free", abl, r18), ("free", "uniform_free", abl, mb)):
        g = gain if arm == "misalloc_calibrated" else 0.0
        _write(root, cell, arm, "c2", [x + g for x in base], seeds)
        _write(root, cell, comp, "c2", base, seeds)
        _write(root, cell, arm, "online", base, seeds, **nb)
    _write(b100, r18, "calibrated", "c2", base, seeds)
    _write(b100, r18, "calibrated", "online", base, seeds, **nb)
    _write(b100, r18, "ref", "ref", base, seeds)


def _run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["x", "--ablations", str(tmp_path / "abl"), "--ablations-b100",
                                      str(tmp_path / "b100"), "--sweep", str(tmp_path / "sweep")])
    gate.main()
    return capsys.readouterr().out


def test_nothing_run_is_pending_not_a_failure(tmp_path, monkeypatch, capsys):
    text = _run(tmp_path, monkeypatch, capsys)
    assert "**G1: PENDING**" in text and "**G3: PENDING**" in text and "Undecided: G1 and G3" in text


def test_branch_b_allocation_beats_uniform_growth_does_not(tmp_path, monkeypatch, capsys):
    _sweep(tmp_path, {70: 0.1, 50: 0.8, 30: 1.2})
    _growth(tmp_path, gain=0.0)
    text = _run(tmp_path, monkeypatch, capsys)
    assert "**G1: PASS** (4 wins, 0 losses" in text and "**G2: PASS**" in text and "**G3: FAIL**" in text
    assert "B: removal-led method" in text and "analysis" not in text.split("## Branch")[1]


def test_a_win_only_at_the_mild_budget_does_not_pass_g1(tmp_path, monkeypatch, capsys):
    _sweep(tmp_path, {70: 0.9, 50: 0.1, 30: 0.0})
    _growth(tmp_path, gain=0.0)
    text = _run(tmp_path, monkeypatch, capsys)
    assert "**G1: FAIL** (2 wins" in text and "C: neither growth nor the allocation" in text


def test_baseline_ahead_turns_b_into_an_analysis(tmp_path, monkeypatch, capsys):
    _sweep(tmp_path, {70: 0.1, 50: 0.8, 30: 1.2}, hesso_gain=0.9)
    _growth(tmp_path, gain=0.0)
    text = _run(tmp_path, monkeypatch, capsys)
    assert "**G2: FAIL**" in text and "frame it as an analysis" in text


def test_growth_win_is_provisional_until_five_seeds(tmp_path, monkeypatch, capsys):
    _sweep(tmp_path, {70: 0.0, 50: 0.0, 30: 0.0})
    _growth(tmp_path, gain=0.8)
    text = _run(tmp_path, monkeypatch, capsys)
    assert "**G3: PROVISIONAL**" in text and "run seeds 45 and 46" in text and "Undecided between A and B" in text


def test_growth_win_confirmed_at_five_seeds_is_branch_a(tmp_path, monkeypatch, capsys):
    _sweep(tmp_path, {70: 0.0, 50: 0.0, 30: 0.0})
    _growth(tmp_path, gain=0.8, seeds=(42, 43, 44, 45, 46))
    text = _run(tmp_path, monkeypatch, capsys)
    assert "**G3: CONFIRMED**" in text and "A: method paper centred on measured growth" in text


def test_growth_win_without_births_is_not_attributed_to_growth(tmp_path, monkeypatch, capsys):
    _sweep(tmp_path, {70: 0.0, 50: 0.0, 30: 0.0})
    _growth(tmp_path, gain=0.8, births=2, alive=2)
    text = _run(tmp_path, monkeypatch, capsys)
    assert "Not attributed to growth" in text and "**G3: FAIL**" in text


def test_invalid_runs_are_flagged(tmp_path, monkeypatch, capsys):
    _sweep(tmp_path, {70: 0.0, 50: 0.0, 30: 0.0})
    _growth(tmp_path, gain=0.0)
    root = tmp_path / "sweep" / "b30"
    _write(root, "resnet18_cifar100", "nobank", "online", [70.0], seeds=(42,), budget_met=False)
    _write(root, "resnet18_cifar100", "uniform", "c2", [70.0], seeds=(42,), params=3_500_000, target_params=3_366_039)
    _write(tmp_path / "abl", "resnet18_cifar100", "calibrated", "online", [75.0], seeds=(42,), struct_holdout=0)
    text = _run(tmp_path, monkeypatch, capsys)
    assert "nobank_s42.json: ended above its budget" in text
    assert "uniform_c2_s42.json: 3,500,000 parameters against a target of 3,366,039" in text
    assert "calibrated_s42.json: edits not measured on the 5,000-example hold-out" in text
