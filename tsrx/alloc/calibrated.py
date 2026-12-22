"""Calibrated growth: both sides of an exchange measured in loss units.

The released accept rule compares `max_c ||u_c||` (a gradient norm: loss per
unit of port weight) with a removal score (a loss change). The two are not
commensurable, the opening step is a fixed 1e-3, and no curvature enters, so
the rule cannot say whether a birth pays for the removal that funds it. This
module replaces that comparison, and only that comparison, by measurements at
the current parameters on two batches: a *direction* batch A, whose gradient
supplies u_c, and a *held-out* batch B, on which every loss is read. The split
matters: along -u_c the loss on A falls for any candidate at all, so a gain
measured on A certifies nothing. On B it falls only if the direction carries
signal beyond A's sampling noise.

  growth    for a candidate c with port gradient u_c on A (norm u), open the
            port along d = -u_c/u and read the loss on B at steps t1 and 2 t1.
            With L0 these fix the quadratic model of Eq. (11) on B,

                L(t) = L0 + s t + (t^2/2) h_c,
                s = (4 L(t1) - L(2 t1) - 3 L0) / (2 t1),   h_c = (L(2 t1) - 2 L(t1) + L0) / t1^2,

            whose minimiser t* = -s/h_c is the opening step (capped at the
            norm of a typical incumbent port). The gain is then *measured*:
            G_c = L0 - L(t*). The ratio -s/u is the share of the first-order
            signal that transfers from A to B; it is logged with every probe.

  removal   the units that would pay for it are switched off in the same
            pass, so the quantity tested is the net change of the whole edit,

                net = L0 - L(port of c open at t*, payers removed),

            which includes the growth/removal interaction that a sum of
            separate scores leaves out.

  accept    the best measured edit is the maximum over several noisy
            measurements, so its value on B overstates it. It is therefore
            re-measured on a third, *confirmation* batch C, sample by sample,
            and accepted only if the lower confidence bound of its mean
            per-sample decrease clears the threshold:

                mean_i d_i - z * se(d_i) > delta + eta,   d_i = l_i(before) - l_i(after).

            z * se is the data-driven part of Theorem 4.7's estimation margin;
            eta is a fixed floor on top of it.

Removal keeps the released score for *ranking* (which unit in which group is
cheapest per parameter freed); the measurement decides whether the exchange
happens. An edit that needs more parameters than one removal frees may be paid
for by several removals, one per group, cheapest density first -- without this
a birth in an expensive group can never be funded and growth is confined to
the cheapest group regardless of where it is worth most.

Budget-free mode (`evaluate_free_update`, `--growth free`) drops the parameter
budget altogether. Every edit then has to justify itself on held-out data:

  grow      if the confirmed gain of the birth exceeds   price * kappa + delta + eta
  remove    if the confirmed harm of the removal is below price * kappa - delta

with harm measured like gain (the unit's consumers read zero; per-sample loss
change; upper confidence bound). `price` is an exchange rate in loss per
parameter. At the default price = 0 the rule has no size knob at all: a unit is
added when it confidently lowers held-out loss and removed when the network is
confidently better without it, and the final size is whatever that leaves.
These tests must read data the weights are not trained on (`--struct-holdout`):
on training batches extra capacity nearly always lowers the loss.

Nothing here is used unless the harness asks for `--growth calibrated` or
`--growth free`.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn

from tsrx.alloc.cost import kappa_params
from tsrx.alloc.exchange import ExchangeDecision, _feasibility_prunes, _gather_removal_options
from tsrx.sense.candidates import CandidateBank
from tsrx.sense.probe import probe_mode
from tsrx.sense.saliency import port_norm_sq
from tsrx.sense.topo import compute_uc_norms

# loss_fn(model, batch) -> per-sample losses, shape (N,). A scalar is accepted
# too, but then no confirmation interval can be formed.
LossFn = Callable[[nn.Module, object], torch.Tensor]


@dataclass
class ProbeConfig:
    probe_taps: int = 8          # growth sites measured per update (0 = every group)
    alpha: float = 0.25          # trial step, as a fraction of the group's median incumbent port norm
    step_cap: float = 1.0        # opening step never exceeds this multiple of that norm
    eta: float = 1e-4            # fixed floor of the certificate margin, in loss units
    z: float = 2.0               # confirmation: standard errors below the mean that must still clear it
    confirm_trials: int = 2      # proposals re-measured on the confirmation batch per update
    removal_trials: int = 8      # budget-free mode: removals measured per update (one per group)
    exchange_trials: int = 3     # growth sites for which a paid exchange is measured
    max_payers: int = 4          # removals that may fund one birth (one per group)


# --------------------------------------------------------------------- ports

def _consumer_blocks(bank: CandidateBank, tap: int, modules: Dict[str, nn.Module]) -> List[Tuple[nn.Module, int]]:
    """(consumer module, multiplicity), one entry per module."""
    out, seen = [], set()
    for slot in bank.handles[tap].bundle.consumer_slots:
        if slot.module_name in seen:
            continue
        seen.add(slot.module_name)
        out.append((modules[slot.module_name], slot.multiplicity))
    return out


def _cols(index: int, mult: int) -> slice:
    return slice(index * mult, (index + 1) * mult)


class _Patch:
    """Temporary in-place changes to consumer weights, undone on exit."""

    def __init__(self) -> None:
        self._saved: List[Tuple[torch.Tensor, slice, torch.Tensor]] = []

    def set(self, weight: torch.Tensor, cols: slice, value) -> None:
        self._saved.append((weight, cols, weight.data[:, cols].clone()))
        weight.data[:, cols] = value

    def undo(self) -> None:
        for weight, cols, old in reversed(self._saved):
            weight.data[:, cols] = old
        self._saved.clear()


def _open_port(patch: _Patch, bank: CandidateBank, tap: int, cand_idx: int, step: float, u: float,
               modules: Dict[str, nn.Module]) -> None:
    """Candidate port := -step * u_c / ||u_c|| (read from the consumers' .grad)."""
    base = bank.handles[tap].base_size
    for mod, mult in _consumer_blocks(bank, tap, modules):
        cols = _cols(base + cand_idx, mult)
        g = mod.weight.grad
        if g is None:
            continue
        patch.set(mod.weight, cols, -step * g[:, cols] / max(u, 1e-30))


def _silence_unit(patch: _Patch, bank: CandidateBank, tap: int, idx: int,
                  modules: Dict[str, nn.Module]) -> None:
    """Zero every consumer's read of real unit `idx`: the network without it."""
    for mod, mult in _consumer_blocks(bank, tap, modules):
        patch.set(mod.weight, _cols(idx, mult), 0.0)


@torch.no_grad()
def _per_sample(bank: CandidateBank, loss_fn: LossFn, batch) -> torch.Tensor:
    return loss_fn(bank.model, batch).detach().double().reshape(-1)


def _loss(bank: CandidateBank, loss_fn: LossFn, batch) -> float:
    # averaged in float64: one unit's effect is often below float32's
    # ~1e-7 relative resolution of the batch mean
    return float(_per_sample(bank, loss_fn, batch).mean().item())


def _median_port_norm(bank: CandidateBank, tap: int) -> float:
    h = bank.handles[tap]
    vsq = port_norm_sq(bank.model, h.bundle, h.base_size)
    return float(vsq.clamp_min(0).sqrt().median().item()) if vsq.numel() else 0.0


# -------------------------------------------------------------------- growth

def probe_growth(bank: CandidateBank, loss_fn: LossFn, batch, cfg: ProbeConfig,
                 max_size_per_group: int = 1024, eval_batch=None) -> Tuple[float, List[dict]]:
    """Measure the gain of the best candidate in up to `cfg.probe_taps` groups.

    `batch` gives the direction (its gradient is u_c); every loss is read on
    `eval_batch`. With `eval_batch=None` both are the same batch and the gain
    is an in-sample, optimistic one -- for tests, not for experiments.

    Must run inside `probe_mode(model)`. Leaves fresh `.grad` on every
    parameter (the direction batch's gradient at the current point, dropout
    off), which is what `materialize_candidate` then reads, and leaves every
    port exactly zero.

    Returns (L0, options); each option carries tap, cand_idx, kappa, u, the
    fitted slope and curvature on the evaluation batch, the opening step, the
    quadratic model's predicted gain and the measured one.
    """
    model = bank.model
    modules = dict(model.named_modules())
    model.zero_grad(set_to_none=True)
    loss = loss_fn(model, batch).double().mean()
    loss.backward()
    if eval_batch is None:
        eval_batch = batch
        L0 = float(loss.item())
    else:
        L0 = _loss(bank, loss_fn, eval_batch)

    sites: List[dict] = []
    with torch.no_grad():
        for tap, h in bank.handles.items():
            if h.k == 0 or h.base_size >= max_size_per_group:
                continue
            kp = kappa_params(h.bundle, model)
            if kp <= 0:
                continue
            u_all = compute_uc_norms(bank, tap, modules=modules)
            u_all = torch.where(torch.isfinite(u_all), u_all, torch.zeros_like(u_all))
            c = int(u_all.argmax().item())
            u = float(u_all[c].item())
            if u <= 0.0:
                continue
            sites.append({"tap": tap, "cand_idx": c, "u": u, "kappa": kp, "size": h.base_size})

    # Which sites to measure. Half by the raw signal, half by signal per
    # parameter: the second alone is the released ranking and always lands on
    # the cheapest group, the first alone ignores cost.
    if cfg.probe_taps and len(sites) > cfg.probe_taps:
        by_u = sorted(sites, key=lambda s: -s["u"])
        by_density = sorted(sites, key=lambda s: -s["u"] / s["kappa"])
        chosen, order = {}, []
        for a, b in zip(by_u, by_density):
            for s in (a, b):
                if s["tap"] not in chosen and len(chosen) < cfg.probe_taps:
                    chosen[s["tap"]] = s
                    order.append(s)
        sites = order

    options: List[dict] = []
    for s in sites:
        tap, c, u = s["tap"], s["cand_idx"], s["u"]
        scale = _median_port_norm(bank, tap)
        if not scale > 0.0:
            continue
        t1 = cfg.alpha * scale
        t_cap = cfg.step_cap * scale
        patch = _Patch()

        def loss_at(step: float) -> float:
            try:
                _open_port(patch, bank, tap, c, step, u, modules)
                return _loss(bank, loss_fn, eval_batch)
            finally:
                patch.undo()

        measured = {t1: loss_at(t1), 2 * t1: loss_at(2 * t1)}
        L1, L2 = measured[t1], measured[2 * t1]
        slope = (4 * L1 - L2 - 3 * L0) / (2 * t1)
        h_c = (L2 - 2 * L1 + L0) / (t1 * t1)
        if slope >= 0:
            t_model = 0.0                       # no first-order gain on the held-out batch
        elif h_c > 0:
            t_model = min(-slope / h_c, t_cap)
        else:
            t_model = t_cap
        if t_model > 0 and min(abs(t_model - t) for t in measured) > 1e-3 * t1:
            measured[t_model] = loss_at(t_model)
        # the opening step is the best step actually measured, never an extrapolation
        t_star = min(measured, key=measured.get)
        gain = L0 - measured[t_star]
        predicted = -slope * t_star - 0.5 * h_c * t_star * t_star
        o = dict(s)
        o.update({"port_scale": scale, "t_trial": t1, "slope": slope, "h": h_c,
                  "transfer": -slope / u, "t_model": t_model, "t_star": t_star,
                  "predicted_gain": predicted, "gain": gain, "gamma": gain / s["kappa"],
                  # the model's own optimum is the one point not used to fit it
                  "model_predicted": -slope * t_model - 0.5 * h_c * t_model * t_model,
                  "model_measured": (L0 - measured[t_model]) if t_model in measured else None})
        options.append(o)
    return L0, options


# ------------------------------------------------------------------ decision

def _pick_payers(removal_options: List[dict], need: float, grow_site: dict, max_payers: int) -> Optional[List[dict]]:
    """Cheapest-density removals, one per group, freeing at least `need` parameters."""
    if need <= 0:
        return []
    payers, freed = [], 0.0
    for r in removal_options:              # already sorted by rho, lowest first
        if len(payers) >= max_payers:
            break
        payers.append(r)
        freed += r["kappa"]
        if freed >= need:
            return payers
    return None


def evaluate_calibrated_update(
    bank: CandidateBank,
    loss_fn: LossFn,
    batch,
    saliency_sum: Dict[int, torch.Tensor],
    n_seen: int,
    deployed_params: int,
    budget_at_t: Optional[int],
    cfg: Optional[ProbeConfig] = None,
    eval_batch=None,
    confirm_batch=None,
    delta: float = 1e-7,
    prune_tolerance: float = 1e-3,
    min_size_per_group: int = 8,
    max_size_per_group: int = 1024,
    act_stats=None,
    H_max: float = 1.0,
    max_prunes_per_update: int = 4,
    protected: Optional[Dict[int, Set[int]]] = None,
    price: float = 0.0,
    score_prune: bool = True,
) -> List[ExchangeDecision]:
    """Structural update with measured growth. Same contract as
    `exchange.evaluate_structural_update`: at least one decision, to be applied
    in list order. A birth funded by several removals is returned as one
    `exchange` (grow-first) followed by `pure_prune`s tagged `calibrated_payer`.

    `batch` supplies the growth direction, losses are read on `eval_batch`
    (see `probe_growth`) and the chosen edit is confirmed on `confirm_batch`.
    Pass three different batches in any real run; with fewer the certificate
    is optimistic (tests only).

    The feasibility regime (over budget) and the pure removal of a relatively
    dead unit are the released rules, unchanged. `price` (loss per parameter)
    raises each birth's threshold by price * kappa; `score_prune=False` turns
    the score-based dead-unit removal off (budget-free mode measures removals).
    """
    cfg = cfg or ProbeConfig()
    if budget_at_t is not None and deployed_params > budget_at_t:
        return _feasibility_prunes(bank, saliency_sum, n_seen, deployed_params, budget_at_t,
                                   min_size_per_group, max_prunes_per_update, act_stats, H_max,
                                   protected=protected)

    # Removal options first: the probe's forward passes would otherwise leak
    # into the activation statistics the removal score reads.
    removal_options = _gather_removal_options(bank, saliency_sum, n_seen, min_size_per_group,
                                              act_stats, H_max, protected=protected)
    removal_options.sort(key=lambda r: r["rho"])
    modules = dict(bank.model.named_modules())
    margin = delta + cfg.eta

    with probe_mode(bank.model):
        L0, growth = probe_growth(bank, loss_fn, batch, cfg, max_size_per_group, eval_batch=eval_batch)
        measure_on = batch if eval_batch is None else eval_batch
        growth.sort(key=lambda g: -g["gain"])
        probes = [{k: g[k] for k in ("tap", "cand_idx", "kappa", "u", "slope", "h", "transfer", "t_star",
                                     "predicted_gain", "gain", "model_predicted", "model_measured")}
                  for g in growth]

        proposals: List[Tuple[float, dict, List[dict]]] = []   # (measured net, growth site, payers)
        chosen, rejected = None, []
        trials = 0
        for g in growth:
            g["threshold"] = margin + price * g["kappa"]
            if g["gain"] <= g["threshold"]:
                continue
            need = 0.0 if budget_at_t is None else deployed_params + g["kappa"] - budget_at_t
            if need <= 0:
                proposals.append((g["gain"], g, []))
                continue
            if trials >= cfg.exchange_trials:
                continue
            payers = _pick_payers(removal_options, need, g, cfg.max_payers)
            if payers is None:
                continue
            trials += 1
            patch = _Patch()
            try:
                _open_port(patch, bank, g["tap"], g["cand_idx"], g["t_star"], g["u"], modules)
                for p in payers:
                    _silence_unit(patch, bank, p["tap"], p["unit_idx"], modules)
                net = L0 - _loss(bank, loss_fn, measure_on)
            finally:
                patch.undo()
            g["exchange_net"] = net
            if net > g["threshold"]:
                proposals.append((net, g, payers))

        # Confirmation on a batch that took no part in choosing the edit.
        proposals.sort(key=lambda p: -(p[0] - p[1]["threshold"]))
        for net, g, payers in proposals[:max(1, cfg.confirm_trials)]:
            confirm = {"held_out": confirm_batch is not None}
            if confirm_batch is not None:
                before = _per_sample(bank, loss_fn, confirm_batch)
                patch = _Patch()
                try:
                    _open_port(patch, bank, g["tap"], g["cand_idx"], g["t_star"], g["u"], modules)
                    for p in payers:
                        _silence_unit(patch, bank, p["tap"], p["unit_idx"], modules)
                    d = before - _per_sample(bank, loss_fn, confirm_batch)
                finally:
                    patch.undo()
                n = d.numel()
                mean = float(d.mean().item())
                se = float(d.std(unbiased=True).item() / n ** 0.5) if n > 1 else 0.0
                confirm.update({"net": mean, "se": se, "n": n, "lower": mean - cfg.z * se})
                if not confirm["lower"] > g["threshold"]:
                    rejected.append({"tap": g["tap"], "selection_net": net, **confirm})
                    continue
            chosen = (net, g, payers, confirm)
            break

    if chosen is not None:
        net, g, payers, confirm = chosen
        site = {k: v for k, v in g.items()}
        site.update({"L0": L0, "net": net, "margin": g["threshold"], "price": price, "calibrated": True,
                     "held_out": eval_batch is not None, "confirm": confirm, "rejected": rejected,
                     "n_payers": len(payers), "probes": probes})
        if not payers:
            return [ExchangeDecision(
                action="pure_grow", regime="optimality", reason="calibrated_accepted",
                grow_tap=g["tap"], grow_cand_idx=g["cand_idx"], grow_gamma=g["gamma"],
                delta_loss_bound=-net, details=site, grow_step=g["t_star"])]
        first, rest = payers[0], payers[1:]
        out = [ExchangeDecision(
            action="exchange", regime="optimality", reason="calibrated_accepted",
            grow_tap=g["tap"], grow_cand_idx=g["cand_idx"], grow_gamma=g["gamma"],
            prune_tap=first["tap"], prune_idx=first["unit_idx"], prune_rho=first["rho"],
            delta_loss_bound=-net, details={"grow": site, "prune": first}, grow_step=g["t_star"])]
        for p in rest:
            out.append(ExchangeDecision(
                action="pure_prune", regime="optimality", reason="calibrated_payer",
                prune_tap=p["tap"], prune_idx=p["unit_idx"], prune_rho=p["rho"],
                delta_loss_bound=p["kappa"] * p["rho"], details=p))
        return out

    # No certified birth. Released Case B: drop a unit that contributes ~nothing.
    reasons = (["no_growth_site"] if not growth else
               ["growth_not_confirmed"] if rejected else ["growth_below_margin"])
    if removal_options and score_prune:
        worst = removal_options[0]
        scale = worst.get("saliency_scale", 0.0)
        abs_cost = worst["kappa"] * worst["rho"]
        if scale > 0 and (abs_cost / scale) < prune_tolerance:
            return [ExchangeDecision(
                action="pure_prune", regime="optimality", reason="accepted",
                prune_tap=worst["tap"], prune_idx=worst["unit_idx"], prune_rho=worst["rho"],
                delta_loss_bound=abs_cost, details=worst)]
        reasons.append("not_relatively_dead")
    return [ExchangeDecision(action="none", regime="optimality", reason=";".join(reasons),
                             details={"L0": L0, "margin": margin, "probes": probes, "rejected": rejected})]


# --------------------------------------------------------------- budget-free

def _harm(bank: CandidateBank, loss_fn: LossFn, batch, units: List[dict], modules, z: float,
          before: Optional[torch.Tensor] = None) -> dict:
    """Per-sample loss increase on `batch` when `units` are switched off."""
    if before is None:
        before = _per_sample(bank, loss_fn, batch)
    patch = _Patch()
    try:
        for r in units:
            _silence_unit(patch, bank, r["tap"], r["unit_idx"], modules)
        d = _per_sample(bank, loss_fn, batch) - before
    finally:
        patch.undo()
    n = d.numel()
    mean = float(d.mean().item())
    se = float(d.std(unbiased=True).item() / n ** 0.5) if n > 1 else 0.0
    return {"harm": mean, "se": se, "n": n, "upper": mean + z * se}


def evaluate_free_update(
    bank: CandidateBank,
    loss_fn: LossFn,
    batch,
    saliency_sum: Dict[int, torch.Tensor],
    n_seen: int,
    cfg: Optional[ProbeConfig] = None,
    eval_batch=None,
    confirm_batch=None,
    price: float = 0.0,
    delta: float = 1e-7,
    min_size_per_group: int = 8,
    max_size_per_group: int = 1024,
    act_stats=None,
    H_max: float = 1.0,
    max_prunes_per_update: int = 4,
    protected: Optional[Dict[int, Set[int]]] = None,
) -> List[ExchangeDecision]:
    """Structural update with no parameter budget (module docstring).

    Removal: the released score only nominates (the cheapest-density unit of up
    to `cfg.removal_trials` groups); each nominee's harm is measured on
    `eval_batch`, those whose upper bound is under `price * kappa - delta` are
    then switched off together on `confirm_batch`, and removed only if the joint
    upper bound is under the summed threshold. If the set fails, its single
    best member is tried alone.

    Growth: `evaluate_calibrated_update` without a budget, each birth's
    threshold raised by `price * kappa`.

    Growth and removal are decided on the unedited network and may both be
    applied in one update (growth first); their interaction is not measured.
    """
    cfg = cfg or ProbeConfig()
    modules = dict(bank.model.named_modules())
    nominees = _gather_removal_options(bank, saliency_sum, n_seen, min_size_per_group, act_stats, H_max,
                                       protected=protected)
    nominees.sort(key=lambda r: r["rho"])
    nominees = nominees[:max(0, cfg.removal_trials)]
    measure_on = batch if eval_batch is None else eval_batch
    removals: List[dict] = []
    removal_log: dict = {"held_out": eval_batch is not None, "confirmed_on_third_batch": confirm_batch is not None}

    if nominees:
        with probe_mode(bank.model):
            before = _per_sample(bank, loss_fn, measure_on)
            passed = []
            for r in nominees:
                m = _harm(bank, loss_fn, measure_on, [r], modules, cfg.z, before)
                r = dict(r, **m, threshold=price * r["kappa"] - delta)
                if r["upper"] < r["threshold"]:
                    passed.append(r)
            passed.sort(key=lambda r: r["upper"] - r["threshold"])
            passed = passed[:max_prunes_per_update]
            removal_log.update({"measured": len(nominees), "passed": len(passed)})
            for group in ([passed] if len(passed) <= 1 else [passed, passed[:1]]):
                if not group:
                    break
                if confirm_batch is None:
                    removals = group
                    break
                joint = _harm(bank, loss_fn, confirm_batch, group, modules, cfg.z)
                if joint["upper"] < sum(r["threshold"] for r in group):
                    removals, removal_log["confirm"] = group, joint
                    break
                removal_log.setdefault("rejected", []).append(dict(joint, units=len(group)))

    growth = evaluate_calibrated_update(
        bank, loss_fn, batch, saliency_sum, n_seen, deployed_params=0, budget_at_t=None, cfg=cfg,
        eval_batch=eval_batch, confirm_batch=confirm_batch, delta=delta,
        min_size_per_group=min_size_per_group, max_size_per_group=max_size_per_group,
        act_stats=act_stats, H_max=H_max, protected=protected, price=price, score_prune=False)
    out = [d for d in growth if d.action != "none"]
    for d in out:
        d.regime = "free"
    for r in removals:
        out.append(ExchangeDecision(
            action="pure_prune", regime="free", reason="free_removal",
            prune_tap=r["tap"], prune_idx=r["unit_idx"], prune_rho=r["rho"],
            delta_loss_bound=r["harm"], details=dict(r, price=price, removal=removal_log)))
    if not out:
        none = growth[0]
        none.regime = "free"
        none.reason = none.reason + (";removal_not_confirmed" if removal_log.get("rejected") else ";no_free_removal")
        none.details["removal"] = removal_log
        out = [none]
    return out
