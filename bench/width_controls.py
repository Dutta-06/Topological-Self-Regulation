"""Width controls at a matched parameter count, for vision.

Two static architectures that answer what a discovered allocation is being
compared against:

  uniform   every editable group scaled by one common factor. Beating it is
            the minimum a width-allocation method has to do; without it "the
            method reaches 85% at no loss" cannot be told from "this network
            can be thinned by 15% at no loss".

  random    each group scaled by its own random factor, then by a common one
            to hit the count (the C3 control of the forecasting half,
            bench/c3_random.py). Beating it says the allocation carries
            information beyond being non-uniform.

Both span exactly the groups the controller may edit (the candidate bank's
eligibility rule), keep the controller's width floor, and never exceed the
target count: the common factor is the largest one whose rebuilt network fits.
"""

from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from bench.resize import resize_model_to_widths
from tsrx.graph.bundle import build_all_bundles
from tsrx.graph.groups import discover_groups
from tsrx.graph.trace import trace_model
from tsrx.sense.candidates import CandidateBank

DATASETS = {  # name -> (num_classes, input size, cifar_stem)
    "cifar10": (10, 32, True), "cifar100": (100, 32, True),
    "tiny_imagenet": (200, 64, True), "imagenet100": (100, 224, False),
}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def editable_widths(build_fn: Callable[[], nn.Module], example: torch.Tensor) -> Dict[int, int]:
    """{tap: dense width} of every group the controller may resize."""
    m = build_fn()
    bundles = build_all_bundles(discover_groups(trace_model(m.eval(), (example,))), m)
    return {int(t): int(h.base_size) for t, h in CandidateBank(m, bundles, k=0).handles.items()}


def params_at(build_fn: Callable[[], nn.Module], example: torch.Tensor, widths: Dict[int, int]) -> int:
    return count_params(resize_model_to_widths(build_fn(), {str(t): w for t, w in widths.items()}, example))


def scaled_to_budget(build_fn: Callable[[], nn.Module], example: torch.Tensor, target_params: int,
                     factors: Optional[Dict[int, float]] = None, min_size: int = 8,
                     max_iter: int = 40) -> Tuple[Dict[int, int], int]:
    """Largest common scale s with params(round(base * factor * s)) <= target.

    Returns (widths, params). The count is a step function of s; a final pass
    adds single units where the rounding fell furthest short, so the result is
    within about one unit's cost of the target and never above it.
    """
    base = editable_widths(build_fn, example)
    factors = factors or {t: 1.0 for t in base}

    def widths_at(s: float) -> Dict[int, int]:
        return {t: max(min_size, int(round(base[t] * factors[t] * s))) for t in base}

    lo, hi = 0.0, 1.0
    while params_at(build_fn, example, widths_at(hi)) <= target_params:
        lo, hi = hi, hi * 2
        if hi > 64:
            raise ValueError("target is above anything the scale search reaches")
    floor_params = params_at(build_fn, example, widths_at(lo))
    if floor_params > target_params:
        raise ValueError(f"target {target_params:,} is below the width floor ({floor_params:,})")
    best = (widths_at(lo), floor_params)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        w = widths_at(mid)
        if w == best[0]:
            lo = mid
            continue
        p = params_at(build_fn, example, w)
        if p <= target_params:
            lo, best = mid, (w, p)
        else:
            hi = mid

    # Top up: whole groups round together, so the best common scale can sit a
    # visible fraction of a percent below the target. Give one more unit to the
    # groups the rounding short-changed most, while the count still fits.
    widths, params = best
    ideal = {t: base[t] * factors[t] * hi for t in base}
    for _ in range(8):                      # until no single unit fits anywhere
        added = False
        for t in sorted(base, key=lambda t: widths[t] - ideal[t]):
            trial = dict(widths)
            trial[t] += 1
            p = params_at(build_fn, example, trial)
            if p <= target_params:
                widths, params, added = trial, p, True
        if not added:
            break
    return widths, params


def uniform_widths(build_fn, example, target_params: int, min_size: int = 8) -> Tuple[Dict[int, int], int]:
    return scaled_to_budget(build_fn, example, target_params, None, min_size)


def random_widths(build_fn, example, target_params: int, seed: int, min_size: int = 8,
                  spread: float = 0.5) -> Tuple[Dict[int, int], int]:
    """Per-group factor ~ U(1 - spread, 1 + spread), as bench/c3_random.py draws it."""
    base = editable_widths(build_fn, example)
    rng = np.random.default_rng(seed)
    taps = sorted(base)
    draws = rng.uniform(1.0 - spread, 1.0 + spread, size=len(taps))
    return scaled_to_budget(build_fn, example, target_params,
                            {t: float(f) for t, f in zip(taps, draws)}, min_size)
