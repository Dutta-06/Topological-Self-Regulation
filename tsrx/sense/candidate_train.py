"""Trained candidate features.

A dormant candidate's port is zero, so no task gradient reaches its incoming
weights: in the released bank they stay at their random initialisation (minus
weight decay) for the whole run. The growth signal ||u_c|| is then the signal
of a random feature, and a negative result about growth is a result about
random features.

This module trains the incoming weights for the one thing a dormant candidate
can be trained for: to be a feature whose port gradient is large. That is the
GradMax objective (Evci et al., 2022) applied to the candidate bank,

    maximise over the candidates' incoming rows   sum_c ||u_c||^2,   u_c = dL/dv_c at v_c = 0,

by a few normalised ascent steps per structural update. Each row keeps its
norm (the feature's direction is trained, not its scale), ports stay exactly
zero, and the real network's function and gradients are untouched.

It needs one double-backward pass per step, so it is run at structural updates
only, never per training step.
"""

from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn

from tsrx.sense.candidates import CandidateBank
from tsrx.sense.probe import probe_mode


def train_candidates(bank: CandidateBank, loss_fn: Callable, batch, steps: int = 1, lr: float = 0.3,
                     taps: Optional[List[int]] = None) -> Dict[str, float]:
    """Ascent on sum_c ||u_c||^2 over the candidates' incoming rows.

    `lr` is relative: each row moves by `lr * ||row||` along its normalised
    gradient and is then rescaled to its previous norm. Returns the objective
    before the first step and after the last, for logging.
    """
    model = bank.model
    handles = [h for t, h in bank.handles.items() if h.k > 0 and (taps is None or t in taps)]
    if not handles or steps <= 0:
        return {"before": 0.0, "after": 0.0, "steps": 0}
    modules = dict(model.named_modules())

    def consumers(h):
        seen = {}
        for s in h.bundle.consumer_slots:
            seen.setdefault(s.module_name, s.multiplicity)
        return [(modules[n], m) for n, m in seen.items()]

    def producers(h):
        seen = []
        for s in h.bundle.producer_slots:
            if s.module_name not in seen:
                seen.append(s.module_name)
        return [modules[n] for n in seen]

    cons_weights = list({id(m.weight): m.weight for h in handles for m, _ in consumers(h)}.values())
    prod_weights = list({id(m.weight): m.weight for h in handles for m in producers(h)}.values())
    slot_of = {id(w): i for i, w in enumerate(cons_weights)}
    prod_of = {id(w): i for i, w in enumerate(prod_weights)}
    # A producer of one group is usually a consumer of another, so its rows
    # contain that group's port columns. Those stay zero: no step along them.
    port_cols: Dict[int, list] = {}
    for mod, cols in bank._port_columns():
        port_cols.setdefault(id(mod.weight), []).append(cols)

    def objective(create_graph: bool):
        loss = loss_fn(model, batch).float().mean()     # per-sample or scalar
        grads = torch.autograd.grad(loss, cons_weights, create_graph=create_graph)
        total = loss.new_zeros(())
        for h in handles:
            for mod, mult in consumers(h):
                g = grads[slot_of[id(mod.weight)]]
                total = total + g[:, h.base_size * mult:(h.base_size + h.k) * mult].pow(2).sum()
        return total

    stats = {"steps": steps}
    with probe_mode(model):
        for i in range(steps):
            obj = objective(create_graph=True)
            if i == 0:
                stats["before"] = float(obj.item())
            g2 = list(torch.autograd.grad(obj, prod_weights, allow_unused=True))
            with torch.no_grad():
                for i_w, w_ in enumerate(prod_weights):
                    if g2[i_w] is not None and id(w_) in port_cols:
                        g2[i_w] = g2[i_w].clone()
                        for cols in port_cols[id(w_)]:
                            g2[i_w][:, cols] = 0.0
                for h in handles:
                    rows = slice(h.base_size, h.base_size + h.k)
                    for mod in producers(h):
                        g = g2[prod_of[id(mod.weight)]]
                        if g is None:
                            continue
                        w = mod.weight.data[rows]
                        gr = g[rows]
                        flat_w, flat_g = w.reshape(h.k, -1), gr.reshape(h.k, -1)
                        wn = flat_w.norm(dim=1, keepdim=True)
                        gn = flat_g.norm(dim=1, keepdim=True)
                        ok = (gn > 0) & torch.isfinite(gn) & (wn > 0)
                        step = torch.where(ok, lr * wn * flat_g / gn.clamp_min(1e-30), torch.zeros_like(flat_g))
                        new = flat_w + step
                        new = new * (wn / new.norm(dim=1, keepdim=True).clamp_min(1e-30))
                        mod.weight.data[rows] = torch.where(ok, new, flat_w).reshape(w.shape)
        with torch.enable_grad():
            stats["after"] = float(objective(create_graph=False).item())
    return stats
