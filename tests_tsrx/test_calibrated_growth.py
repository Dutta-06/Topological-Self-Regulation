"""Calibrated growth, newborn protection and trained candidates.

What these pin down:
- the released controller is untouched when none of the new options is used;
- a protected unit is never offered for removal, and the tracker's birth list
  stays aligned with every group through growth and removal;
- the probe measures exactly the edit that is then applied (the loss after the
  edit equals the loss the probe reported), and leaves the network as it was;
- an edit that does not clear its margin, or is not confirmed on the third
  batch, is refused;
- candidate training raises the growth signal without waking any candidate.
Run: python -m pytest tests_tsrx/test_calibrated_growth.py -q
"""

import copy

import pytest
import torch
import torch.nn.functional as F

from tsrx.alloc.calibrated import ProbeConfig, _pick_payers, evaluate_calibrated_update, probe_growth
from tsrx.alloc.exchange import (ExchangeDecision, _feasibility_prunes, _gather_removal_options,
                                 apply_exchange, evaluate_structural_update)
from tsrx.alloc.newborn import NewbornTracker
from tsrx.edit.edits import materialize_candidate
from tsrx.sense.candidate_train import train_candidates
from tsrx.sense.probe import probe_mode
from tsrx.sense.topo import compute_uc_norms

from tests_tsrx.test_exchange import _attach_and_train


def _loss_fn(m, b):
    return F.cross_entropy(m(b[0]), b[1], reduction="none")


def _batch(seed, n=8, num_classes=10):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, 32, 32, generator=g), torch.randint(0, num_classes, (n,), generator=g)


def _probe_loss(m, batch):
    with probe_mode(m), torch.no_grad():
        return float(_loss_fn(m, batch).double().mean())


def _state(m):
    return {k: v.clone() for k, v in m.state_dict().items()}


# ------------------------------------------------------------- protection

def test_protected_unit_is_not_offered_for_removal():
    m, bank, win, sal, n, act, opt = _attach_and_train()
    free = {o["tap"]: o for o in _gather_removal_options(bank, sal, n, 8, act)}
    tap, first = next(iter(free.items()))
    shielded = {o["tap"]: o for o in _gather_removal_options(bank, sal, n, 8, act,
                                                             protected={tap: {first["unit_idx"]}})}
    assert shielded[tap]["unit_idx"] != first["unit_idx"]
    assert shielded[tap]["saliency"] >= first["saliency"]
    assert shielded[tap]["saliency_scale"] == first["saliency_scale"]   # scale still over the whole group
    for other in free:
        if other != tap:
            assert shielded[other]["unit_idx"] == free[other]["unit_idx"]

    everything = {tap: set(range(bank.handles[tap].base_size))}
    assert tap not in {o["tap"] for o in _gather_removal_options(bank, sal, n, 8, act, protected=everything)}


def test_feasibility_prunes_respect_protection():
    m, bank, win, sal, n, act, opt = _attach_and_train()
    deployed = bank.deployed_params()
    plain = _feasibility_prunes(bank, sal, n, deployed, deployed - 50_000, 8, 8, act)
    protected = {d.prune_tap: {d.prune_idx} for d in plain}
    again = _feasibility_prunes(bank, sal, n, deployed, deployed - 50_000, 8, 8, act, protected=protected)
    assert again and all(d.action == "pure_prune" for d in again)
    for d in again:
        assert d.prune_idx not in protected.get(d.prune_tap, set())


def test_no_protection_is_the_released_controller():
    m, bank, win, sal, n, act, opt = _attach_and_train()
    deployed = bank.deployed_params()
    for budget in (None, deployed, deployed - 20_000):
        a = evaluate_structural_update(bank=bank, windowed_signal=win, saliency_sum=sal, n_seen=n,
                                       deployed_params=deployed, budget_at_t=budget, act_stats=act)
        b = evaluate_structural_update(bank=bank, windowed_signal=win, saliency_sum=sal, n_seen=n,
                                       deployed_params=deployed, budget_at_t=budget, act_stats=act,
                                       protected=NewbornTracker(bank, protect_steps=0).protected(100))
        assert [(d.action, d.grow_tap, d.grow_cand_idx, d.prune_tap, d.prune_idx) for d in a] == \
               [(d.action, d.grow_tap, d.grow_cand_idx, d.prune_tap, d.prune_idx) for d in b]
        assert all(d.grow_step is None for d in a)


def test_tracker_follows_growth_and_removal():
    m, bank, win, sal, n, act, opt = _attach_and_train()
    tracker = NewbornTracker(bank, protect_steps=300)
    tap = next(t for t, h in sorted(bank.handles.items()) if h.base_size > 8 and h.bundle.consumer_slots)
    base = bank.handles[tap].base_size

    grow = ExchangeDecision(action="pure_grow", regime="optimality", reason="t", grow_tap=tap, grow_cand_idx=0)
    apply_exchange(grow, bank, optimizer=opt, tracker=tracker, step=100)
    tracker.check(bank)
    assert tracker.protected(200) == {tap: {base}}          # the newborn is the last real unit
    assert tracker.protected(400) == {}                      # and ages out

    # removing an older unit below it shifts the newborn down by one
    prune = ExchangeDecision(action="pure_prune", regime="optimality", reason="t", prune_tap=tap, prune_idx=0)
    apply_exchange(prune, bank, optimizer=opt, tracker=tracker, step=200)
    tracker.check(bank)
    assert tracker.protected(200) == {tap: {base - 1}}
    assert tracker.stats(200)["born_alive"] == 1 and tracker.stats(200)["born_removed"] == 0

    # a same-group exchange, grow-first: second newborn appended, then an original removed
    ex = ExchangeDecision(action="exchange", regime="optimality", reason="t", grow_tap=tap, grow_cand_idx=1,
                          prune_tap=tap, prune_idx=3)
    apply_exchange(ex, bank, optimizer=opt, grow_first=True, tracker=tracker, step=300)
    tracker.check(bank)
    assert tracker.protected(350) == {tap: {base - 2, base - 1}}

    # removing a grown unit records its lifetime
    kill = ExchangeDecision(action="pure_prune", regime="optimality", reason="t", prune_tap=tap,
                            prune_idx=base - 2)
    apply_exchange(kill, bank, optimizer=opt, tracker=tracker, step=700)
    tracker.check(bank)
    s = tracker.stats(700)
    assert s["births"] == 2 and s["born_removed"] == 1 and s["median_lifetime_of_removed"] == 600


# ---------------------------------------------------------------- the port

def test_joint_norm_opens_the_port_at_exactly_the_requested_step():
    m, bank, win, sal, n, act, opt = _attach_and_train()
    mods = dict(m.named_modules())
    # a group read by several consumers is where per-block normalisation differs
    tap = max(bank.handles, key=lambda t: len({s.module_name for s in bank.handles[t].bundle.consumer_slots}))
    h = bank.handles[tap]
    blocks = {s.module_name: s.multiplicity for s in h.bundle.consumer_slots}
    assert len(blocks) > 1
    base, step = h.base_size, 0.37
    grads = {name: mods[name].weight.grad[:, base * mult:(base + 1) * mult].clone()
             for name, mult in blocks.items()}
    u = torch.sqrt(sum(g.double().pow(2).sum() for g in grads.values())).item()
    assert abs(u - compute_uc_norms(bank, tap)[0].item()) < 1e-5 * max(u, 1.0)

    materialize_candidate(bank, tap, cand_idx=0, eps=step, optimizer=opt, joint_norm=True)
    mods = dict(m.named_modules())
    sq = 0.0
    for name, mult in blocks.items():
        port = mods[name].weight.data[:, base * mult:(base + 1) * mult]
        assert torch.allclose(port, -step * grads[name] / u, atol=1e-6)
        sq += port.double().pow(2).sum().item()
    assert abs(sq ** 0.5 - step) < 1e-5


# --------------------------------------------------------------- the probe

def test_probe_leaves_the_network_as_it_found_it():
    m, bank, win, sal, n, act, opt = _attach_and_train()
    m.train()
    before = _state(m)
    with probe_mode(m):
        L0, options = probe_growth(bank, _loss_fn, _batch(1), ProbeConfig(probe_taps=0), eval_batch=_batch(2))
    after = _state(m)
    assert options and before.keys() == after.keys()
    for k in before:
        assert torch.equal(before[k], after[k]), k           # weights, ports and BN statistics
    assert bank.max_port_magnitude() == 0.0
    assert m.training
    for o in options:
        assert o["t_star"] > 0 and o["u"] > 0
        assert o["t_star"] <= o["port_scale"] * 1.0 + 1e-9   # never larger than a typical incumbent port


def test_probe_measures_a_bounded_number_of_sites():
    m, bank, win, sal, n, act, opt = _attach_and_train()
    with probe_mode(m):
        _, some = probe_growth(bank, _loss_fn, _batch(1), ProbeConfig(probe_taps=3))
        _, every = probe_growth(bank, _loss_fn, _batch(1), ProbeConfig(probe_taps=0))
    assert len(some) == 3 and len(every) == len(bank.handles)
    assert {o["tap"] for o in some} <= {o["tap"] for o in every}


def test_measured_gain_is_the_loss_change_of_the_applied_birth():
    m, bank, win, sal, n, act, opt = _attach_and_train()
    m.train()
    batch = _batch(3)
    decisions = evaluate_calibrated_update(bank, _loss_fn, batch, sal, n, bank.deployed_params(), None,
                                           ProbeConfig(probe_taps=0), act_stats=act)
    assert len(decisions) == 1
    d = decisions[0]
    assert d.action == "pure_grow" and d.reason == "calibrated_accepted" and d.grow_step == d.details["t_star"]
    L0, net = d.details["L0"], d.details["net"]
    assert abs(L0 - _probe_loss(m, batch)) < 1e-6
    width = bank.handles[d.grow_tap].base_size
    info = apply_exchange(d, bank, optimizer=opt)
    bank.zero_ports()
    assert set(info["port_init"].values()) == {"grad"} and info["grow_step"] == d.grow_step
    assert bank.handles[d.grow_tap].base_size == width + 1
    assert abs(_probe_loss(m, batch) - (L0 - net)) < 1e-5 * max(1.0, abs(L0))


def test_measured_net_is_the_loss_change_of_the_applied_exchange():
    m, bank, win, sal, n, act, opt = _attach_and_train()
    m.train()
    batch = _batch(4)
    deployed = bank.deployed_params()
    decisions = evaluate_calibrated_update(bank, _loss_fn, batch, sal, n, deployed, deployed,
                                           ProbeConfig(probe_taps=0), act_stats=act)
    head = decisions[0]
    assert head.action == "exchange" and head.grow_step is not None
    assert all(d.action == "pure_prune" and d.reason == "calibrated_payer" for d in decisions[1:])
    assert len({d.prune_tap for d in decisions}) == len(decisions)        # one payer per group
    L0, net = head.details["grow"]["L0"], head.details["grow"]["net"]
    tracker = NewbornTracker(bank, protect_steps=100)
    for d in decisions:
        info = apply_exchange(d, bank, optimizer=opt, tracker=tracker, step=10)
    bank.zero_ports()
    tracker.check(bank)
    assert decisions[0].applied_info["order"] == "grow_first"
    assert set(decisions[0].applied_info["port_init"].values()) == {"grad"}
    assert abs(_probe_loss(m, batch) - (L0 - net)) < 1e-5 * max(1.0, abs(L0))
    # the edit pays for itself: growth plus its payers never ends above the budget
    assert bank.deployed_params() <= deployed
    # and the network still trains
    opt.zero_grad()
    _loss_fn(m, batch).mean().backward()
    opt.step()
    assert torch.isfinite(m(batch[0])).all()


def test_edit_below_margin_or_unconfirmed_is_refused():
    m, bank, win, sal, n, act, opt = _attach_and_train()
    m.train()
    deployed = bank.deployed_params()
    before = _state(m)
    out = evaluate_calibrated_update(bank, _loss_fn, _batch(5), sal, n, deployed, None,
                                     ProbeConfig(eta=1e9), eval_batch=_batch(6), confirm_batch=_batch(7),
                                     act_stats=act, prune_tolerance=0.0)
    assert [d.action for d in out] == ["none"] and "growth_below_margin" in out[0].reason

    out = evaluate_calibrated_update(bank, _loss_fn, _batch(5), sal, n, deployed, None,
                                     ProbeConfig(probe_taps=0, eta=-1e9, z=1e12),
                                     eval_batch=_batch(6), confirm_batch=_batch(7),
                                     act_stats=act, prune_tolerance=0.0)
    assert [d.action for d in out] == ["none"] and "growth_not_confirmed" in out[0].reason
    assert len(out[0].details["rejected"]) == 2            # confirm_trials proposals were re-measured
    for r in out[0].details["rejected"]:
        assert r["n"] == 8 and r["se"] >= 0 and r["lower"] < r["net"]
    after = _state(m)
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_over_budget_falls_back_to_the_released_feasibility_rule():
    m, bank, win, sal, n, act, opt = _attach_and_train()
    deployed = bank.deployed_params()
    ours = evaluate_calibrated_update(bank, _loss_fn, _batch(8), sal, n, deployed, deployed - 20_000,
                                      act_stats=act)
    theirs = evaluate_structural_update(bank=bank, windowed_signal=win, saliency_sum=sal, n_seen=n,
                                        deployed_params=deployed, budget_at_t=deployed - 20_000, act_stats=act)
    assert [(d.regime, d.action, d.prune_tap, d.prune_idx) for d in ours] == \
           [(d.regime, d.action, d.prune_tap, d.prune_idx) for d in theirs]
    assert all(d.regime == "feasibility" for d in ours)


def test_payers_are_the_cheapest_prefix_that_covers_the_cost():
    opts = [{"tap": t, "kappa": k, "rho": r} for t, k, r in [(1, 100.0, 0.1), (2, 300.0, 0.2), (3, 50.0, 0.3)]]
    assert _pick_payers(opts, 0.0, {}, 4) == []
    assert [p["tap"] for p in _pick_payers(opts, 90.0, {}, 4)] == [1]
    assert [p["tap"] for p in _pick_payers(opts, 350.0, {}, 4)] == [1, 2]
    assert _pick_payers(opts, 350.0, {}, 1) is None
    assert _pick_payers(opts, 10_000.0, {}, 4) is None


# ----------------------------------------------------- trained candidates

def test_candidate_training_raises_the_signal_and_keeps_candidates_dormant():
    m, bank, win, sal, n, act, opt = _attach_and_train()
    m.train()
    batch = _batch(9)
    mods = dict(m.named_modules())
    x = batch[0]
    m.eval()
    with torch.no_grad():
        out_before = m(x).clone()
    m.train()
    rows_before, real_before = {}, {}
    for tap, h in bank.handles.items():
        for name in {s.module_name for s in h.bundle.producer_slots}:
            w = mods[name].weight.data
            rows_before[(tap, name)] = w[h.base_size:h.base_size + h.k].clone()
            real_before[(tap, name)] = w[:h.base_size].clone()
    grads_before = {id(p): (None if p.grad is None else p.grad.clone()) for p in m.parameters()}

    stats = train_candidates(bank, _loss_fn, batch, steps=2, lr=0.3)
    assert stats["after"] > stats["before"] > 0
    assert bank.max_port_magnitude() == 0.0
    moved = 0
    for (tap, name), old in rows_before.items():
        h = bank.handles[tap]
        w = mods[name].weight.data
        assert torch.equal(w[:h.base_size], real_before[(tap, name)])          # real units untouched
        new = w[h.base_size:h.base_size + h.k]
        assert torch.allclose(new.reshape(h.k, -1).norm(dim=1), old.reshape(h.k, -1).norm(dim=1), rtol=1e-4)
        moved += int(not torch.equal(new, old))
    assert moved > 0
    for p in m.parameters():                                                    # the step's .grad is left alone
        g = grads_before[id(p)]
        assert (p.grad is None) == (g is None) and (g is None or torch.equal(p.grad, g))
    m.eval()
    with torch.no_grad():
        assert torch.equal(m(x), out_before)                                   # function preserved


def test_candidate_training_is_a_no_op_without_a_bank():
    m, bank, win, sal, n, act, opt = _attach_and_train(k=0)
    assert train_candidates(bank, _loss_fn, _batch(10), steps=2)["steps"] == 0


# ------------------------------------------------------------ budget-free

def test_free_update_removes_only_what_it_measured_as_harmless():
    from tsrx.alloc.calibrated import evaluate_free_update
    m, bank, win, sal, n, act, opt = _attach_and_train()
    m.train()
    before = _state(m)
    # a price so high that every removal is "worth it" and no birth is
    out = evaluate_free_update(bank, _loss_fn, _batch(11), sal, n, ProbeConfig(removal_trials=5),
                               eval_batch=_batch(12), confirm_batch=_batch(13), price=1.0,
                               act_stats=act, max_prunes_per_update=3)
    after = _state(m)
    assert all(torch.equal(before[k], after[k]) for k in before)          # deciding changes nothing
    assert [d.action for d in out] == ["pure_prune"] * 3
    assert all(d.regime == "free" and d.reason == "free_removal" for d in out)
    assert len({d.prune_tap for d in out}) == 3                           # one per group
    for d in out:
        r = d.details
        assert r["upper"] < r["threshold"] == pytest.approx(1.0 * r["kappa"] - 1e-7)
        assert r["removal"]["confirm"]["upper"] < sum(x.details["threshold"] for x in out)
        assert r["removal"]["measured"] == 5 and r["removal"]["held_out"]
    # the joint measurement is the loss change of the applied removals
    joint = out[0].details["removal"]["confirm"]["harm"]
    base = _probe_loss(m, _batch(13))
    tracker = NewbornTracker(bank, protect_steps=0)
    for d in out:
        apply_exchange(d, bank, optimizer=opt, tracker=tracker, step=5)
    tracker.check(bank)
    assert abs(_probe_loss(m, _batch(13)) - (base + joint)) < 1e-5 * max(1.0, abs(base))


def test_free_update_at_zero_price_refuses_removals_that_do_not_help():
    from tsrx.alloc.calibrated import evaluate_free_update
    m, bank, win, sal, n, act, opt = _attach_and_train()
    m.train()
    # z so large that no upper bound can be negative and no lower bound positive
    out = evaluate_free_update(bank, _loss_fn, _batch(11), sal, n, ProbeConfig(z=1e9),
                               eval_batch=_batch(12), confirm_batch=_batch(13), price=0.0, act_stats=act)
    assert [d.action for d in out] == ["none"] and out[0].regime == "free"
    assert "no_free_removal" in out[0].reason and out[0].details["removal"]["passed"] == 0


def test_free_update_can_grow_and_remove_in_one_update():
    from tsrx.alloc.calibrated import evaluate_free_update
    m, bank, win, sal, n, act, opt = _attach_and_train()
    m.train()
    # z very negative: every test passes, so both halves fire
    out = evaluate_free_update(bank, _loss_fn, _batch(11), sal, n, ProbeConfig(probe_taps=0, z=-1e9, eta=-1e9),
                               eval_batch=_batch(12), confirm_batch=_batch(13), act_stats=act,
                               max_prunes_per_update=2)
    assert [d.action for d in out] == ["pure_grow", "pure_prune", "pure_prune"]
    assert out[0].grow_step is not None and out[0].details["price"] == 0.0
    tracker = NewbornTracker(bank, protect_steps=50)
    width = {t: h.base_size for t, h in bank.handles.items()}
    for d in out:
        apply_exchange(d, bank, optimizer=opt, tracker=tracker, step=3)
    bank.zero_ports()
    tracker.check(bank)
    delta = {t: bank.handles[t].base_size - w for t, w in width.items() if bank.handles[t].base_size != w}
    assert sum(delta.values()) == -1 and sorted(delta.values())[-1] <= 1
    opt.zero_grad()
    _loss_fn(m, _batch(11)).mean().backward()
    opt.step()
    assert torch.isfinite(m(_batch(11)[0])).all()


def test_price_raises_the_bar_for_a_birth():
    m, bank, win, sal, n, act, opt = _attach_and_train()
    m.train()
    args = (bank, _loss_fn, _batch(3), sal, n, bank.deployed_params(), None, ProbeConfig(probe_taps=0))
    free = evaluate_calibrated_update(*args, act_stats=act, score_prune=False)
    assert free[0].action == "pure_grow" and free[0].details["price"] == 0.0
    priced = evaluate_calibrated_update(*args, act_stats=act, score_prune=False, price=1e6)
    assert [d.action for d in priced] == ["none"]


def test_holdout_split_is_disjoint_and_reproducible():
    from torch.utils.data import DataLoader, TensorDataset
    from bench.holdout import endless, split_holdout
    ds = TensorDataset(torch.arange(100).float().unsqueeze(1), torch.arange(100))
    loader = DataLoader(ds, batch_size=10, shuffle=True, drop_last=True)
    train, held = split_holdout(loader, 30, seed=7, batch_size=15)
    train2, held2 = split_holdout(loader, 30, seed=7)
    ids = lambda l: sorted(int(y) for _, yb in l for y in yb)
    assert len(train.dataset) == 70 and len(held.dataset) == 30
    assert set(ids(train)).isdisjoint(ids(held)) and len(set(ids(train)) | set(ids(held))) == 100
    assert ids(held) == ids(held2) and ids(train) == ids(train2)
    assert train.batch_size == 10 and train.drop_last and held.batch_size == 15 and held2.batch_size == 10
    stream = endless(held)
    assert sum(next(stream)[0].shape[0] for _ in range(5)) == 75          # wraps around past one pass
    with pytest.raises(ValueError):
        split_holdout(loader, 100, seed=0)
