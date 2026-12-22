"""TSR-X Training Harness for Coupled Reference Architectures (ResNet-18, VGG-16).

Dynamically reallocates channel capacity across coupled groups under a fixed or
reduced parameter budget B <= C(n_A) to achieve strict Pareto dominance
(higher accuracy with fewer parameters and FLOPs).

Usage:
    python -m bench.train_tsrx --arch resnet18 --dataset cifar100 --epochs 100 \\
        --budget-ratio 0.85 --out results/tsrx/resnet18_cifar100.pt
"""

import argparse
import collections
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from tqdm import tqdm

from bench.models import build_model, describe
from data.cifar import get_cifar10_loaders, get_cifar100_loaders
from data.tiny_imagenet import get_tiny_imagenet_loaders, GPUBatchTransform
from data.imagenet100 import get_imagenet100_loaders
from tsrx.alloc.cost import kappa_params
from bench.holdout import endless, split_holdout
from tsrx.alloc.calibrated import ProbeConfig, evaluate_calibrated_update, evaluate_free_update
from tsrx.alloc.exchange import evaluate_structural_update, apply_exchange, GROWTH_MODES
from tsrx.alloc.newborn import NewbornTracker
from tsrx.alloc.schedule import budget_at
from tsrx.graph.bundle import build_all_bundles
from tsrx.graph.groups import discover_groups
from tsrx.graph.trace import trace_model
from tsrx.sense.candidate_train import train_candidates
from tsrx.sense.candidates import CandidateBank, UnsupportedGroupError
from tsrx.sense.curvature import calibrate_h_max
from tsrx.sense.saliency import ActivationStats, first_order_saliency
from tsrx.sense.topo import WindowedSignal, compute_uc_norms


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: str, batch_tf: nn.Module = None, use_amp: bool = False) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in tqdm(loader, desc="Eval", leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if batch_tf is not None:
            x = batch_tf(x)
        with torch.amp.autocast("cuda", enabled=use_amp):
            pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    model.train()
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser(description="TSR-X Dynamic Architecture Training")
    ap.add_argument("--arch", choices=["resnet18", "resnet50", "vgg16_bn", "mobilenet_v2", "efficientnet_b0"], default="resnet18")
    ap.add_argument("--dataset", choices=["cifar10", "cifar100", "tiny_imagenet", "tiny-imagenet", "imagenet100", "imagenet-100"], default="tiny_imagenet")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--k", type=int, default=4, help="Candidate bank size per group")
    ap.add_argument("--init-widths", default=None,
                    help="JSON {tap: width}: start from these coupling-group widths instead of the "
                         "standard ones (fresh initialization); the budget is then a fraction of "
                         "this starting count")
    ap.add_argument("--update-interval", type=int, default=100, help="Steps between structural updates")
    ap.add_argument("--budget-ratio", type=float, default=0.85, help="Max param budget as ratio of baseline (e.g. 0.85)")
    ap.add_argument("--delta", type=float, default=1e-7, help="Exchange acceptance margin")
    ap.add_argument("--prune-tol", type=float, default=1e-3,
                    help="RELATIVE pure-prune tolerance (fraction of group median saliency)")
    ap.add_argument("--min-size", type=int, default=8, help="Min channels per group")
    ap.add_argument("--cifar-stem", dest="cifar_stem", action="store_true", default=None)
    ap.add_argument("--imagenet-stem", dest="cifar_stem", action="store_false")
    ap.add_argument("--amp", dest="amp", action="store_true", default=True, help="Enable automatic mixed precision")
    ap.add_argument("--no-amp", dest="amp", action="store_false", help="Disable automatic mixed precision")
    ap.add_argument("--H-max", type=float, default=1.0, help="curvature bound for Eq.14 removal score")
    ap.add_argument("--calibrate-hmax", action="store_true",
                    help="Replace --H-max with a data-driven estimate (curvature.calibrate_h_max), "
                         "refreshed every structural-update window")
    ap.add_argument("--budget-end-frac", type=float, default=0.5,
                    help="Fraction of total steps over which the budget anneals from baseline to target; "
                         "held at target after. Stretch toward 0.7 for aggressive (tight) budgets.")
    ap.add_argument("--max-prunes-per-update", type=int, default=4,
                    help="Feasibility-regime cap: at most this many groups pruned (one index each) per update")
    ap.add_argument("--growth", choices=list(GROWTH_MODES) + ["calibrated", "free"], default="grad",
                    help="Growth ablation: grad = released controller; off = removal-only; "
                         "random / cost = released cadence, growth group drawn at random / cheapest "
                         "(see tsrx/alloc/exchange.py). calibrated = gain and net change of every "
                         "birth measured in loss units on a probe batch (tsrx/alloc/calibrated.py). "
                         "free = no parameter budget at all: a unit is added when it confidently lowers "
                         "held-out loss and removed when the network is confidently no worse without it")
    ap.add_argument("--struct-holdout", type=int, default=None,
                    help="Training examples kept away from the weights and used only to measure edits "
                         "(bench/holdout.py). Default 0 for the released rules, 5000 with --growth calibrated "
                         "or free. With 0 a measured rule falls back to the two training batches before the "
                         "update, on which extra capacity nearly always looks useful")
    ap.add_argument("--struct-batch", type=int, default=None,
                    help="Batch size of the hold-out measurements (default: twice --batch-size). Larger = "
                         "narrower confidence intervals on each edit, more forward-pass cost per update")
    ap.add_argument("--price", type=float, default=0.0,
                    help="free: exchange rate in loss per parameter. A birth must gain more than price*kappa, "
                         "a removal must cost less. 0 = no size preference at all")
    ap.add_argument("--removal-trials", type=int, default=8,
                    help="free: removals measured per update (one per group)")
    ap.add_argument("--protect-steps", type=int, default=None,
                    help="A grown unit cannot be removed for this many steps after birth. Default 0 "
                         "(released behaviour), or 10 update intervals with --growth calibrated")
    ap.add_argument("--cand-train-steps", type=int, default=None,
                    help="Ascent steps on the candidates' incoming weights before each structural "
                         "update (tsrx/sense/candidate_train.py). Default 0 = fixed random features "
                         "(released), or 2 with --growth calibrated")
    ap.add_argument("--cand-train-lr", type=float, default=0.3,
                    help="Relative step of that ascent (fraction of each row's norm)")
    ap.add_argument("--probe-taps", type=int, default=8,
                    help="calibrated: growth sites measured per update (0 = every group)")
    ap.add_argument("--probe-alpha", type=float, default=0.25,
                    help="calibrated: trial step as a fraction of the group's median incumbent port norm")
    ap.add_argument("--probe-step-cap", type=float, default=1.0,
                    help="calibrated: opening step capped at this multiple of that norm")
    ap.add_argument("--eta", type=float, default=1e-4,
                    help="calibrated: fixed floor of the certificate margin, in loss units")
    ap.add_argument("--confirm-z", type=float, default=2.0,
                    help="calibrated: an edit is accepted only if, on a batch that took no part in choosing "
                         "it, mean - z * s.e. of its per-sample loss decrease exceeds --delta + --eta")
    ap.add_argument("--exchange-trials", type=int, default=3,
                    help="calibrated: growth sites for which a paid exchange is measured per update")
    ap.add_argument("--max-payers", type=int, default=4,
                    help="calibrated: removals (one per group) that may fund one birth")
    ap.add_argument("--exchange-order", choices=["prune_first", "grow_first"], default="prune_first",
                    help="prune_first = released controller (a same-group exchange then opens its port "
                         "randomly, the consumer's .grad having been dropped); grow_first keeps the "
                         "measured direction")
    ap.add_argument("--growth-seed", type=int, default=None,
                    help="RNG seed for --growth random (defaults to --seed); separate from torch's RNG")
    ap.add_argument("--save-final", dest="save_final", action="store_true", default=True,
                    help="Also write <out>_final.pt with the last-epoch weights (selection-free online arm)")
    ap.add_argument("--no-save-final", dest="save_final", action="store_false")
    ap.add_argument("--verbose-decisions", action="store_true",
                    help="Print a compact line for every structural-update decision, including no-ops")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out", default="results/tsrx/resnet18_tiny_imagenet.pt")
    ap.add_argument("--smoke-test", action="store_true", help="Quick 500-step test")
    args = ap.parse_args()

    if args.smoke_test:
        args.max_steps = 500
        args.update_interval = 50

    if args.cifar_stem is None:
        args.cifar_stem = False if args.dataset in ("imagenet100", "imagenet-100") else True
    free = args.growth == "free"
    calibrated = args.growth in ("calibrated", "free")     # both measure their edits
    if args.struct_holdout is None:
        args.struct_holdout = 5000 if calibrated else 0
    if free and args.budget_ratio:
        print(f"  --growth free has no parameter budget: ignoring --budget-ratio {args.budget_ratio}")
        args.budget_ratio = None
    if args.protect_steps is None:
        args.protect_steps = 10 * args.update_interval if calibrated else 0
    if args.cand_train_steps is None:
        args.cand_train_steps = 2 if calibrated else 0

    torch.manual_seed(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("imagenet100", "imagenet-100"):
        num_classes = 100
        loader_fn = get_imagenet100_loaders
    elif args.dataset == "cifar10":
        num_classes = 10
        loader_fn = get_cifar10_loaders
    elif args.dataset == "cifar100":
        num_classes = 100
        loader_fn = get_cifar100_loaders
    else:  # tiny_imagenet / tiny-imagenet
        num_classes = 200
        loader_fn = get_tiny_imagenet_loaders

    train_loader, val_loader = loader_fn(
        root=args.data_root, batch_size=args.batch_size, num_workers=args.num_workers
    )

    held_batches = None
    if args.struct_holdout:
        train_loader, held_loader = split_holdout(train_loader, args.struct_holdout, args.seed,
                                                  batch_size=args.struct_batch or 2 * args.batch_size)
        held_batches = endless(held_loader)
        print(f"  Held out {args.struct_holdout} training examples for edit tests; "
              f"{len(train_loader.dataset)} remain for the weights")

    if args.dataset in ("tiny_imagenet", "tiny-imagenet"):
        train_batch_tf = GPUBatchTransform(is_train=True).to(args.device)
        eval_batch_tf = GPUBatchTransform(is_train=False).to(args.device)
    else:
        train_batch_tf = None
        eval_batch_tf = None

    # 1. Build Reference Model
    model = build_model(args.arch, num_classes, cifar_stem=args.cifar_stem).to(args.device)
    if args.init_widths:
        from bench.resize import resize_model_to_widths
        spec = json.loads(Path(args.init_widths).read_text(encoding="utf-8"))
        start_widths = spec.get("widths", spec)
        in_hw = {"tiny_imagenet": 64, "tiny-imagenet": 64, "imagenet100": 224, "imagenet-100": 224}.get(args.dataset, 32)
        model = resize_model_to_widths(model, start_widths,
                                       torch.zeros(2, 3, in_hw, in_hw, device=args.device)).to(args.device)
        print(f"  Starting widths from {args.init_widths}: {start_widths}")

    baseline_params = count_params(model)
    if args.budget_ratio is None or args.budget_ratio <= 0 or args.budget_ratio >= 100.0:
        budget_params = None
        cap_str = "None (Unconstrained Capacity Discovery)"
    else:
        budget_params = int(baseline_params * args.budget_ratio)
        cap_str = f"{budget_params:,} ({args.budget_ratio*100:.0f}% of baseline)"

    dev_name = torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else args.device
    print(f"\n{'='*70}")
    print(f"  TSR-X Dynamic Plasticity Training: {args.arch.upper()} on {args.dataset.upper()}")
    print(f"  Compute Device               : {dev_name} ({args.device})")
    print(f"  Baseline Architecture Params : {baseline_params:,}")
    print(f"  Target Parameter Budget Cap  : {cap_str}")
    print(f"  Candidate Bank Size (k)      : {args.k}")
    print(f"  Structural Update Interval   : Every {args.update_interval} steps")
    print(f"  Growth Mode / Exchange Order : {args.growth} / "
          f"{'grow_first' if calibrated else args.exchange_order}")
    print(f"  Newborn protection / cand. training steps : {args.protect_steps} / {args.cand_train_steps}")
    print(f"{'='*70}\n")
    growth_rng = random.Random(args.seed if args.growth_seed is None else args.growth_seed)

    # 2. Graph Tracing & Coupling Group Discovery
    it = iter(train_loader)
    xb0, _ = next(it)
    xb0 = xb0[:2].to(args.device)
    if train_batch_tf is not None:
        xb0 = train_batch_tf(xb0)
    traced = trace_model(model, (xb0,))
    res = discover_groups(traced)
    bundles = build_all_bundles(res, model)

    if args.k == 0 and args.growth != "off":
        raise SystemExit("--k 0 (no candidate bank) is only meaningful with --growth off")
    # With growth off the candidate window is never read, so it is not
    # recorded; with --k 0 there is no bank to read at all ("bank-free"
    # removal-only TSR: same controller, same removal scores, no dormant
    # candidates in any tensor).
    # The calibrated rule reads fresh gradients on its probe batch instead of
    # the per-step window, so it records nothing between updates either.
    sense_growth = args.growth not in ("off", "calibrated")
    if args.k == 0 and args.cand_train_steps:
        raise SystemExit("--cand-train-steps needs a candidate bank (--k > 0)")
    bank = CandidateBank(model, bundles, k=args.k)
    bank = bank.to(args.device)
    tracker = NewbornTracker(bank, protect_steps=args.protect_steps)
    probe_cfg = ProbeConfig(probe_taps=args.probe_taps, alpha=args.probe_alpha, step_cap=args.probe_step_cap,
                            eta=args.eta, z=args.confirm_z, exchange_trials=args.exchange_trials,
                            max_payers=args.max_payers, removal_trials=args.removal_trials)

    def held_out_pair():
        """(measurement batch, confirmation batch) for the calibrated probe."""
        if held_batches is None:      # no hold-out: the two training batches before the update's own
            return (recent[-1] if recent else None), (recent[-2] if len(recent) > 1 else None)
        pair = []
        for _ in range(2):
            hx, hy = next(held_batches)
            hx, hy = hx.to(args.device, non_blocking=True), hy.to(args.device, non_blocking=True)
            pair.append((train_batch_tf(hx) if train_batch_tf is not None else hx, hy))
        return pair[0], pair[1]

    def probe_loss(m, b):
        # per-sample, full precision (the probe averages in float64)
        with torch.amp.autocast("cuda", enabled=False):
            return F.cross_entropy(m(b[0]).float(), b[1], reduction="none")

    # 3. Optimizer & Scheduler
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                           weight_decay=args.weight_decay, nesterov=True)
    total_steps = args.max_steps or (args.epochs * len(train_loader))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    use_amp = args.amp and args.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    win = WindowedSignal(window=args.update_interval)
    act_stats = ActivationStats(model, bank)   # E[a_j^2] for Eq.(14)'s 2nd-order term
    saliency_sum: Dict[int, torch.Tensor] = {tap: None for tap in bank.handles}
    n_saliency_seen = 0
    h_max_value = args.H_max
    decisions_path = out_path.parent / f"{out_path.stem}_decisions.jsonl"
    # "w", not "a": a rerun after an interruption must not append its decisions
    # onto the dead run's log (each run owns exactly one trace).
    decisions_file = open(decisions_path, "w")

    # Assert dormancy holds before training starts (should be exactly 0.0).
    assert bank.max_port_magnitude() == 0.0, "candidate ports must start dormant"

    # Edits replace parameters, never modules, so one name->module map serves
    # the whole run (rebuilt after each batch of edits anyway, for safety).
    modules_by_name = dict(model.named_modules())
    # The deployed count changes only at structural updates; recount there,
    # not every step (it is shown in the progress bar only).
    current_params = bank.deployed_params()

    global_step = 0
    # Calibrated probe: the update's own batch gives the growth direction, the
    # previous one measures the candidates, the one before confirms the choice.
    recent = collections.deque(maxlen=2)
    best_acc = 0.0
    structural_events_count = 0
    events_log = []
    port_init_counts: Dict[str, int] = {}
    history = []          # per-epoch val accuracy / params / wall-clock
    t_train_start = time.time()

    for epoch in range(args.epochs):
        t_epoch = time.time()
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}", leave=False)
        total_loss, n_samples = 0.0, 0

        for xb, yb in pbar:
            if args.max_steps and global_step >= args.max_steps:
                break

            xb, yb = xb.to(args.device, non_blocking=True), yb.to(args.device, non_blocking=True)
            if train_batch_tf is not None:
                xb = train_batch_tf(xb)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(xb)
                loss = F.cross_entropy(out, yb)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
            else:
                loss.backward()

            # Sense candidate gradients u_c and compute removal saliency
            with torch.no_grad():
                for tap, h in bank.handles.items():
                    if sense_growth:  # the growth signal is read only when growth is on
                        u = compute_uc_norms(bank, tap, modules=modules_by_name)
                        win.record(tap, u)
                    sal = first_order_saliency(model, h.bundle, h.base_size, modules=modules_by_name)
                    saliency_sum[tap] = sal if saliency_sum[tap] is None else saliency_sum[tap] + sal

            n_saliency_seen += 1
            if use_amp:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            # CRITICAL (Definition 3.2 / Lemma 2.2): candidate ports carry a
            # real gradient (u_c IS that gradient), so opt.step() trains them
            # away from zero unless we re-zero. Without this the "candidates"
            # become live channels, u_c stops being the topological derivative
            # at the silent point, and accuracy gets measured on a model that
            # deployed_params() does not count.
            if bank.k > 0:
                bank.zero_ports()
            sched.step()

            loss_val = loss.item()
            total_loss += loss_val * xb.size(0)
            n_samples += xb.size(0)

            pbar.set_postfix({
                "loss": f"{loss_val:.4f}",
                "lr": f"{opt.param_groups[0]['lr']:.2e}",
                "params": f"{current_params:,}",
                "saved": f"{(1 - current_params/baseline_params)*100:.1f}%",
                "events": structural_events_count,
            })

            # Slow timescale: Two-regime structural update (feasibility vs
            # optimality — see tsrx/alloc/exchange.py module docstring)
            if global_step > 0 and global_step % args.update_interval == 0:
                t0_struct = time.time()
                deployed_before = bank.deployed_params()
                B_t = budget_at(global_step, total_steps, baseline_params, budget_params,
                                 end_frac=args.budget_end_frac)

                if args.calibrate_hmax:
                    def _loss_fn(m, b):
                        return F.cross_entropy(m(b[0]), b[1])
                    h_max_value = calibrate_h_max(bank, _loss_fn, (xb, yb))

                protected = tracker.protected(global_step)
                cand_train = None
                act_stats.paused = calibrated or bool(args.cand_train_steps)
                if args.cand_train_steps and args.growth != "off" and (B_t is None or deployed_before <= B_t):
                    cand_train = train_candidates(bank, probe_loss, (xb, yb),
                                                  steps=args.cand_train_steps, lr=args.cand_train_lr)
                if free:
                    eval_b, confirm_b = held_out_pair()
                    decisions = evaluate_free_update(
                        bank=bank, loss_fn=probe_loss, batch=(xb, yb), eval_batch=eval_b, confirm_batch=confirm_b,
                        saliency_sum=saliency_sum, n_seen=n_saliency_seen, cfg=probe_cfg, price=args.price,
                        delta=args.delta, min_size_per_group=args.min_size, act_stats=act_stats,
                        H_max=h_max_value, max_prunes_per_update=args.max_prunes_per_update, protected=protected,
                    )
                elif calibrated:
                    eval_b, confirm_b = held_out_pair()
                    decisions = evaluate_calibrated_update(
                        bank=bank, loss_fn=probe_loss, batch=(xb, yb),
                        eval_batch=eval_b, confirm_batch=confirm_b,
                        saliency_sum=saliency_sum, n_seen=n_saliency_seen,
                        deployed_params=deployed_before, budget_at_t=B_t, cfg=probe_cfg,
                        delta=args.delta, prune_tolerance=args.prune_tol,
                        min_size_per_group=args.min_size, act_stats=act_stats, H_max=h_max_value,
                        max_prunes_per_update=args.max_prunes_per_update, protected=protected,
                    )
                else:
                    decisions = evaluate_structural_update(
                        bank=bank,
                        windowed_signal=win,
                        saliency_sum=saliency_sum,
                        n_seen=n_saliency_seen,
                        deployed_params=deployed_before,
                        budget_at_t=B_t,
                        delta=args.delta,
                        prune_tolerance=args.prune_tol,
                        min_size_per_group=args.min_size,
                        act_stats=act_stats,
                        H_max=h_max_value,
                        max_prunes_per_update=args.max_prunes_per_update,
                        growth_mode=args.growth,
                        rng=growth_rng,
                        protected=protected,
                    )

                applied = [d for d in decisions if d.action != "none"]
                for dec in applied:
                    info = apply_exchange(dec, bank, optimizer=opt, eps=1e-3,
                                          grow_first=(args.exchange_order == "grow_first"),
                                          tracker=tracker, step=global_step)
                    if "port_init" in info:
                        kinds = set(info["port_init"].values())
                        key = "grad" if kinds == {"grad"} else ("random" if "grad" not in kinds else "mixed")
                        port_init_counts[key] = port_init_counts.get(key, 0) + 1

                if applied:
                    # materialize_candidate writes a NONZERO port for the
                    # promoted unit (that is the point: v* = -eps*u_c/||u_c||),
                    # but every REMAINING candidate must stay dormant. One
                    # zero_ports() call after the WHOLE batch, not per-edit.
                    bank.zero_ports()
                    act_stats.remove()
                    act_stats = ActivationStats(model, bank)
                    modules_by_name = dict(model.named_modules())
                    structural_events_count += len(applied)
                    if args.device.startswith("cuda"):
                        torch.cuda.empty_cache()

                overhead_ms = (time.time() - t0_struct) * 1000
                new_p = bank.deployed_params()
                current_params = new_p

                for dec in decisions:
                    if args.verbose_decisions or dec.action != "none":
                        tag = {"exchange": "EXCHANGE", "pure_grow": "GROW",
                               "pure_prune": "PRUNE", "none": "NONE"}[dec.action]
                        name = ""
                        if dec.grow_tap is not None:
                            name += f" grow={bank.handles.get(dec.grow_tap, None) and bank.handles[dec.grow_tap].bundle.producer_slots[0].module_name}"
                        if dec.prune_tap is not None:
                            name += f" prune={bank.handles.get(dec.prune_tap, None) and bank.handles[dec.prune_tap].bundle.producer_slots[0].module_name}(idx {dec.prune_idx})"
                        tqdm.write(
                            f"  [{global_step:>6}] [{dec.regime:>11}:{tag:<8}]{name}  "
                            f"reason={dec.reason}  B_t={B_t}  params={new_p:,} ({overhead_ms:.0f}ms)"
                        )
                    decisions_file.write(json.dumps({
                        "step": global_step,
                        "regime": dec.regime,
                        "action": dec.action,
                        "reason": dec.reason,
                        "deployed_before": deployed_before,
                        "deployed_after": new_p,
                        "budget_at_t": B_t,
                        "H_max": h_max_value,
                        "grow_tap": dec.grow_tap,
                        "grow_cand_idx": dec.grow_cand_idx,
                        "grow_gamma": dec.grow_gamma,
                        "prune_tap": dec.prune_tap,
                        "prune_idx": dec.prune_idx,
                        "prune_rho": dec.prune_rho,
                        "delta_loss_bound": dec.delta_loss_bound,
                        "growth_mode": args.growth,
                        "grow_step": dec.grow_step,
                        "n_protected": sum(len(v) for v in protected.values()),
                        "cand_train": cand_train,
                        "applied": dec.applied_info,
                        "details": {k: v for k, v in dec.details.items()
                                    if not isinstance(v, (dict, list))
                                    or k in ("grow", "prune", "probes", "confirm", "rejected", "removal")},
                    }, default=str) + "\n")
                decisions_file.flush()

                if applied:
                    events_log.append({
                        "step": global_step,
                        "actions": [d.action for d in applied],
                        "params": new_p,
                        "decisions": [d.details for d in applied],
                    })

                # Reset saliency + activation accumulators for next window
                saliency_sum = {tap: None for tap in bank.handles}
                n_saliency_seen = 0
                act_stats.reset()
                act_stats.paused = False

            if calibrated:
                recent.append((xb, yb))
            global_step += 1

        # Per-epoch evaluation
        val_acc = evaluate(model, val_loader, args.device, batch_tf=eval_batch_tf, use_amp=use_amp)
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        is_best = val_acc > best_acc
        best_acc = max(best_acc, val_acc)
        curr_p = bank.deployed_params()
        pct_saved = (1.0 - curr_p / baseline_params) * 100.0
        history.append({"epoch": epoch, "val_acc": val_acc, "params": curr_p,
                        "events": structural_events_count, "seconds": time.time() - t_epoch})

        print(
            f"Epoch {epoch+1:3d}/{args.epochs}  loss={total_loss/max(n_samples, 1):.4f}  "
            f"val_acc={val_acc:.4f}  best={best_acc:.4f}  "
            f"params={curr_p:,} ({pct_saved:+.1f}% saved)  events={structural_events_count}"
        )

        if is_best:
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_acc": val_acc,
                "best_val_acc": best_acc,
                "params": curr_p,
                "baseline_params": baseline_params,
                "param_saving_pct": pct_saved,
                "structural_events": events_log,
                "discovered_widths": {str(t): h.base_size for t, h in bank.handles.items()},
                "max_port_magnitude": bank.max_port_magnitude(),
                "args": vars(args),
            }, out_path)

        if args.max_steps and global_step >= args.max_steps:
            break

    decisions_file.close()

    final_p = bank.deployed_params()
    final_saved = (1.0 - final_p / baseline_params) * 100.0

    # The checkpoint above is the best-val epoch, whose widths can predate the
    # search converging. Record the converged architecture alongside it; C2
    # rebuilds from `final_widths` (the same fix as the forecasting harness).
    final_widths = {str(t): h.base_size for t, h in bank.handles.items()}
    final_val_acc = history[-1]["val_acc"] if history else None
    train_seconds = time.time() - t_train_start
    if out_path.exists():
        ck = torch.load(out_path, map_location="cpu", weights_only=False)
        ck["final_widths"] = final_widths
        ck["final_params"] = final_p
        ck["final_val_acc"] = final_val_acc
        ck["history"] = history
        ck["train_seconds"] = train_seconds
        ck["port_init_counts"] = port_init_counts
        ck["target_params"] = budget_params
        ck["budget_met"] = (budget_params is None) or (final_p <= budget_params)
        ck["newborn_stats"] = tracker.stats(global_step)
        ck["struct_holdout"] = args.struct_holdout
        ck["complete"] = True  # absent while training: an interrupted run is never read as final
        torch.save(ck, out_path)
    if args.save_final:
        # Last-epoch weights: scores the online arm without best-epoch
        # selection (CIFAR's "val" split is the test split).
        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": len(history) - 1,
            "val_acc": final_val_acc,
            "params": final_p,
            "baseline_params": baseline_params,
            "final_widths": final_widths,
            "max_port_magnitude": bank.max_port_magnitude(),
            "port_init_counts": port_init_counts,
            "args": vars(args),
        }, out_path.with_name(f"{out_path.stem}_final.pt"))
    print(f"\n{'='*70}")
    print(f"  TSR-X Training Complete")
    print(f"  Baseline Reference Params : {baseline_params:,}")
    print(f"  Final Discovered Params   : {final_p:,} ({final_saved:+.1f}% parameter reduction)")
    print(f"  Best Validation Accuracy  : {best_acc:.4f}")
    print(f"  Total Structural Events   : {structural_events_count}")
    print(f"  Births by port init       : {port_init_counts or 'none'}")
    print(f"  Newborns                  : {tracker.stats(global_step)}")
    if budget_params is not None and final_p > budget_params:
        print(f"  WARNING: finished ABOVE the budget ({final_p:,} > {budget_params:,}); raise "
              f"--max-prunes-per-update or --budget-end-frac")
    print(f"  Wall-clock (train+eval)   : {train_seconds/3600:.2f} h")
    print(f"  Checkpoint Saved To       : {out_path}")
    print(f"  Decision Trace Saved To   : {decisions_path}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
