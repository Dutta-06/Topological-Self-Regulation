"""HESSO at a matched parameter count (bench/train_hesso.py).

Skipped unless only_train_once 3.x is present in third_party/oto3:
    pip install --target third_party/oto3 --no-deps only_train_once==3.0.1
Run: python -m pytest tests_tsrx/test_recent_baselines.py -q
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (ROOT / "third_party" / "oto3" / "only_train_once").exists(),
                                reason="only_train_once 3.x not vendored in third_party/oto3")

# The library and the 2.0.16 used by the OTOv2 driver share one module name, so
# the check runs in its own interpreter and cannot leak into other tests.
SCRIPT = r"""
import json, sys, torch, torch.nn.functional as F
from bench.models import build_model
from bench.resize import resize_model_to_widths
from bench.train_hesso import budget_matched_hesso, install_oto3, map_groups_to_taps
from bench.train_oto import coupling_map, surviving_widths
install_oto3()
from only_train_once import OTO

torch.manual_seed(0)
arch, ratio, floor = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
build = lambda: build_model(arch, 10, cifar_stem=True)
ex = torch.randn(2, 3, 32, 32)
_, bases, bundles, dense, count = coupling_map(build, ex)
editable = {int(t): b for t, b in bundles.items() if b.size > 0 and b.producer_slots and b.consumer_slots}
model = build()
oto = OTO(model=model, dummy_input=torch.zeros(1, 3, 32, 32))
opt = oto.hesso(variant="sgd", lr=0.05, first_momentum=0.9, weight_decay=5e-4, target_group_sparsity=0.5,
                start_pruning_step=2, pruning_steps=9, pruning_periods=3)
group_tap, unmapped = map_groups_to_taps(opt, editable, bases)
target = int(dense * ratio)
budget_matched_hesso(opt, group_tap, bases, count, dense, target, min_width=floor)
x, y = torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,))
model.train()
for _ in range(14):
    opt.zero_grad(set_to_none=True)
    F.cross_entropy(model(x), y).backward()
    opt.step()
widths, removed = surviving_widths(model, bundles)
params = sum(p.numel() for p in resize_model_to_widths(build(), widths, ex).parameters())
out = model.eval()(ex)
print(json.dumps({"mapped": len(group_tap), "editable": len(editable), "unmapped": len(unmapped),
                  "dense": dense, "target": target, "params": params, "log": opt.budget_log,
                  "min_width": min(widths[t] for t in editable), "bases_min": min(bases[t] for t in editable),
                  "untouched_outside": all(widths[t] == bases[t] for t in bases if t not in editable),
                  "finite": bool(torch.isfinite(out).all())}))
"""


def _run(arch, ratio, floor=8):
    import json
    res = subprocess.run([sys.executable, "-c", SCRIPT, arch, str(ratio), str(floor)], cwd=ROOT,
                         capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    return json.loads(res.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("arch", ["resnet18", "mobilenet_v2"])
def test_hesso_lands_on_the_parameter_target(arch):
    r = _run(arch, 0.6)
    assert r["mapped"] == r["editable"] and r["unmapped"] == 0        # every editable group is HESSO-prunable
    assert r["params"] <= r["target"] and r["target"] - r["params"] < 0.003 * r["target"]
    assert r["finite"] and r["untouched_outside"]
    # three periods, each planned to its share of the way down; the realised count is the last plan
    goals = [p["goal_params"] for p in r["log"]]
    assert len(goals) == 3 and goals == sorted(goals, reverse=True) and goals[-1] == r["target"]
    assert all(p["planned_params"] <= p["goal_params"] for p in r["log"])
    assert r["log"][-1]["planned_params"] == r["params"]
    assert r["min_width"] >= 8


def test_hesso_respects_the_width_floor_when_the_budget_is_out_of_reach():
    r = _run("resnet18", 0.01, floor=48)                              # cannot be met with 48 channels per group
    assert r["min_width"] == 48 and r["params"] > r["target"]
    assert r["log"][-1]["groups_taken"] == r["log"][-1]["candidates"]  # took everything it was allowed to
