"""HESSO (Chen et al., arXiv 2409.09085, 2024) at a matched parameter count.

HESSO is the optimizer that replaced DHSPG in the Only-Train-Once library
(only_train_once >= 3.0). Like OTOv2 it trains a network once from scratch and
removes whole channel groups along the way, but without a sparsity penalty:
over `pruning_periods` periods it scores every group with a blend of magnitude,
cosine-similarity and first/second-order Taylor proxies, marks the lowest-
scoring groups redundant, and shrinks them linearly to exactly zero over the
period. It is the most recent published relative of removal-only TSR with
public code, and is run here under the recipe every other CIFAR arm uses
(100 epochs, batch 128, lr 0.1 cosine, momentum 0.9, weight decay 5e-4, AMP).

Schedule. The library's ResNet-18/CIFAR-10 tutorial starts pruning at 1/10 of
training and finishes it by 1/5, in 10 periods; those are the defaults here
(epochs 10 to 20 of 100). The tutorial's batch size (64), weight decay (1e-4)
and step learning-rate schedule are replaced by the shared recipe.

Matching the count. HESSO is configured by a target fraction of groups, not
parameters, and groups differ in cost. At the start of each period it ranks
all remaining groups by its own score and takes a fixed number of them; here
that number is chosen at that moment as the smallest one that brings the
exactly counted network (rebuilt by the coupling engine at the surviving
widths) down to that period's share of the way to the target, the last period
landing on the target itself. The ranking, the scores and the shrinking are
HESSO's own code. Two things are imposed for parity with the other arms: no
group is taken below `--min-width` (TSR's floor), and a group HESSO would
prune that does not correspond to one of TSR's coupling groups is left alone
and reported.

The library. only_train_once 3.x and the 2.0.16 that bench/train_oto.py needs
cannot be installed side by side under one name. Keep 3.x in its own folder:

    pip install --target third_party/oto3 --no-deps only_train_once==3.0.1
    pip install onnx pydot graphviz

    python -m bench.train_hesso --arch resnet18 --dataset cifar100 --seed 42 \\
        --budget-ratio 0.5 --out results/sweep/b50/resnet18_cifar100/hesso_s42.pt
"""

import argparse
import importlib
import json
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bench.train_oto import coupling_map, evaluate, install_oto_shims, surviving_widths  # noqa: E402

DEFAULT_OTO3 = ROOT / "third_party" / "oto3"


def install_oto3(oto_root=None):
    """Make only_train_once 3.x importable on current Python / PyTorch."""
    if oto_root is None and DEFAULT_OTO3.exists():
        oto_root = str(DEFAULT_OTO3)
    install_oto_shims(oto_root)
    try:
        import torch.onnx._globals  # noqa: F401  (moved in recent PyTorch; the library imports it by this name)
    except ImportError:
        sys.modules["torch.onnx._globals"] = importlib.import_module(
            "torch.onnx._internal.torchscript_exporter._globals")
    try:
        from only_train_once.optimizer import hesso  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            "HESSO needs only_train_once >= 3.0, kept apart from the 2.0.16 the OTOv2 driver uses:\n"
            "  pip install --target third_party/oto3 --no-deps only_train_once==3.0.1\n"
            f"({e})")


def map_groups_to_taps(opt, bundles, bases):
    """{HESSO group id: coupling tap} for every prunable group whose parameters
    all belong to one coupling group of the same width; the rest are returned
    as (id, reason) and never pruned."""
    owner = {}
    for tap, bd in bundles.items():
        for slot in list(bd.producer_slots) + list(bd.affine_slots):
            owner[slot.module_name] = int(tap)
    group_tap, unmapped = {}, []
    for g in opt.param_groups:
        if not g["is_prunable"] or g["is_auxiliary"]:
            continue
        taps = {owner.get(n.rsplit(".", 1)[0]) for n in g["p_names"]} - {None}
        if len(taps) == 1 and g["num_groups"] == bases[next(iter(taps))]:
            group_tap[g["id"]] = taps.pop()
        else:
            unmapped.append((g["id"], f"{g['num_groups']} groups, taps {sorted(taps)}"))
    return group_tap, unmapped


def budget_matched_hesso(opt, group_tap, bases, count, dense_params, target_params, min_width=8):
    """Replace HESSO's fixed per-period group count with the smallest count
    that reaches the period's parameter target (module docstring). Scores and
    their order are HESSO's; everything after the choice is HESSO's code path
    for `group_divisible=1`, written on the parameters' own device (the
    library's version assumes CUDA)."""
    opt.budget_log = []
    opt.target_num_redundant_groups = opt.total_num_groups + 1   # periods, not a group count, end the pruning

    def identify_redundant_groups(self):
        scores = torch.cat(self.global_scores, dim=0).detach().float().cpu()
        prunable = [g for g in self.param_groups if g["is_prunable"] and not g["is_auxiliary"]]
        tap_of = torch.full((scores.numel(),), -1, dtype=torch.long)
        for g in prunable:
            tap_of[torch.as_tensor(np.asarray(g["global_idxes"]), dtype=torch.long)] = group_tap.get(g["id"], -1)

        widths = dict(bases)
        for idx in self.pruned_group_idxes:
            widths[int(tap_of[idx])] -= 1
        already = set(self.pruned_group_idxes)
        # HESSO's order, least important first; skip what it may not take here
        room = {t: w - min_width for t, w in widths.items()}
        candidates = []
        for idx in torch.argsort(scores).tolist():
            t = int(tap_of[idx])
            if idx in already or t < 0 or room[t] <= 0:
                continue
            room[t] -= 1
            candidates.append(idx)

        period, periods = self.curr_pruning_period, self.pruning_periods
        goal = target_params if period == periods - 1 else \
            dense_params - (dense_params - target_params) * (period + 1) / periods

        def params_for(k):
            w = dict(widths)
            for idx in candidates[:k]:
                w[int(tap_of[idx])] -= 1
            return count(w)

        lo, hi = 0, len(candidates)          # smallest k with params_for(k) <= goal
        if params_for(hi) > goal:
            lo = hi                           # every group is at its floor: take all that is left
        while lo < hi:
            mid = (lo + hi) // 2
            if params_for(mid) <= goal:
                hi = mid
            else:
                lo = mid + 1
        chosen = candidates[:lo]
        planned = params_for(lo)
        self.pruned_group_idxes.extend(chosen)
        self.budget_log.append({"period": period, "step": self.num_steps, "goal_params": int(goal),
                                "planned_params": int(planned), "groups_taken": len(chosen),
                                "candidates": len(candidates)})
        print(f"[hesso] period {period + 1}/{periods}: {len(chosen)} groups -> planned deployed count "
              f"{planned:,} (goal {int(goal):,})", flush=True)

        chosen_arr = np.asarray(chosen, dtype=np.int64)
        for g in prunable:
            mine = np.intersect1d(chosen_arr, g["global_idxes"]) - g["global_start_idx"]
            self.active_redundant_idxes[g["id"]] = mine.tolist()
            taken = set(self.active_redundant_idxes[g["id"]]) | set(self.pruned_idxes[g["id"]])
            self.important_idxes[g["id"]] = [i for i in range(g["num_groups"]) if i not in taken]
            flag = torch.zeros(g["num_groups"], dtype=torch.bool, device=g["params"][0].device)
            if len(mine):
                flag[torch.as_tensor(mine, dtype=torch.long, device=flag.device)] = True
            g["active_redundant_bool"] = flag

    opt.identify_redundant_groups = types.MethodType(identify_redundant_groups, opt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50", "vgg16_bn", "mobilenet_v2"])
    ap.add_argument("--dataset", default="cifar100", choices=["cifar10", "cifar100", "imagenet100"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--budget-ratio", type=float, default=0.85, help="deployed-count target as a fraction of dense")
    ap.add_argument("--start-pruning-frac", type=float, default=0.1,
                    help="pruning starts after this fraction of training (library tutorial: 1/10)")
    ap.add_argument("--pruning-frac", type=float, default=0.1,
                    help="and lasts this fraction of training (tutorial: done by 1/5 to 1/4 of training)")
    ap.add_argument("--pruning-periods", type=int, default=10, help="library tutorial: 10")
    ap.add_argument("--min-width", type=int, default=8, help="width floor, as in TSR and the pruning baselines")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke tests only")
    ap.add_argument("--amp", dest="amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--oto-root", default=None,
                    help="dir containing only_train_once 3.x (default: third_party/oto3, else the installed package)")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    install_oto3(args.oto_root)
    from only_train_once import OTO

    from bench.models import build_model
    from bench.resize import resize_model_to_widths
    from data.cifar import get_cifar10_loaders, get_cifar100_loaders

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    num_classes = 10 if args.dataset == "cifar10" else 100
    imagenet = args.dataset == "imagenet100"
    hw = 224 if imagenet else 32
    if imagenet:
        from data.imagenet100 import get_imagenet100_loaders as loaders
    else:
        loaders = get_cifar10_loaders if args.dataset == "cifar10" else get_cifar100_loaders
    train_loader, val_loader = loaders(root=args.data_root, batch_size=args.batch_size, num_workers=args.num_workers)
    steps_per_epoch = len(train_loader)
    total_steps = args.max_steps or args.epochs * steps_per_epoch

    def builder():
        return build_model(args.arch, num_classes, cifar_stem=not imagenet)

    ex = torch.randn(2, 3, hw, hw)
    _, bases, bundles, dense, count = coupling_map(builder, ex)
    # only groups TSR may edit (a producer and a consumer) are offered to HESSO
    editable = {int(t): b for t, b in bundles.items() if b.size > 0 and b.producer_slots and b.consumer_slots}
    target = int(dense * args.budget_ratio)

    model = builder().to(args.device)
    oto = OTO(model=model, dummy_input=torch.zeros(1, 3, hw, hw, device=args.device))
    start = max(1, int(args.start_pruning_frac * total_steps))
    pruning_steps = max(args.pruning_periods, int(args.pruning_frac * total_steps))
    opt = oto.hesso(variant="sgd", lr=args.lr, first_momentum=args.momentum, weight_decay=args.weight_decay,
                    target_group_sparsity=0.5, start_pruning_step=start, pruning_steps=pruning_steps,
                    pruning_periods=args.pruning_periods)
    group_tap, unmapped = map_groups_to_taps(opt, editable, bases)
    if unmapped:
        print(f"[hesso] {len(unmapped)} HESSO groups not mapped to one editable coupling group "
              f"(never pruned): {unmapped[:4]}")
    if not group_tap:
        raise SystemExit("no HESSO group maps to a coupling group: nothing could be pruned")
    budget_matched_hesso(opt, group_tap, bases, count, dense, target, min_width=args.min_width)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    use_amp = args.amp and args.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"[hesso] {args.arch}/{args.dataset} seed {args.seed}: dense {dense:,}, target {target:,} "
          f"({args.budget_ratio:.0%}), pruning steps {start}..{start + pruning_steps} of {total_steps} "
          f"in {args.pruning_periods} periods; {len(group_tap)} of {len(editable)} editable groups mapped", flush=True)
    history, best, step = [], 0.0, 0
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        te = time.time()
        for x, y in train_loader:
            if step >= total_steps:
                break
            x, y = x.to(args.device, non_blocking=True), y.to(args.device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
        acc = evaluate(model, val_loader, args.device, use_amp)
        best = max(best, acc)
        widths, _ = surviving_widths(model, bundles)
        params = sum(p.numel() for p in resize_model_to_widths(builder(), widths, ex).parameters())
        history.append({"epoch": epoch, "val_acc": acc, "params": params, "seconds": time.time() - te})
        print(f"Epoch {epoch + 1:3d}/{args.epochs}  loss={loss.item():.4f}  val_acc={acc:.4f}  best={best:.4f}  "
              f"params={params:,}", flush=True)
        if step >= total_steps:
            break

    widths, removed = surviving_widths(model, bundles)
    params = sum(p.numel() for p in resize_model_to_widths(builder(), widths, ex).parameters())
    rec = {"arm": "hesso", "arch": args.arch, "dataset": args.dataset, "seed": args.seed, "kind": "online",
           "best_val_acc": best, "final_val_acc": history[-1]["val_acc"] if history else None,
           "params": params, "baseline_params": dense, "target_params": target,
           "budget_met": params <= target,
           "cifar_stem": not imagenet,
           "final_widths": widths, "removed_per_group": removed, "budget_match": opt.budget_log,
           "unmapped_groups": len(unmapped),
           "train_seconds": time.time() - t0, "history": history,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "settings": {k: v for k, v in vars(args).items() if k not in ("out",)},
           "library": "only_train_once 3.x (HESSO)", "complete": step >= total_steps}
    torch.save({**rec, "model_state_dict": model.state_dict()}, out)
    out.with_suffix(".json").write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    print(f"[hesso] done: last {rec['final_val_acc']:.4f}  best {best:.4f}  params {params:,} "
          f"(target {target:,}, {params / dense:.2%} of dense)", flush=True)


if __name__ == "__main__":
    main()
