"""Shared case-study extractor: one TSR-X discovery run, replayed and verified.

Every case-study figure reads the CSV/JSON products of this script rather than
re-parsing checkpoints, so all visuals of one case describe the same
reconstruction of the same run. Which run is a `CaseSpec` (case_specs.py).

What it does, and refuses to do without:

  1. load the TSR-X checkpoint's own `args`, so the model is rebuilt exactly as
     it was trained (stem variant included -- never hardcoded);
  2. rebuild the model and rediscover its coupling groups with the SAME tracer
     the run used, so tap ids are the run's tap ids;
  3. resolve numeric taps to architecture locations ("layer2 trunk", "conv4.2");
  4. parse the decision JSONL;
  5. replay every accepted edit into a per-step width history;
  6. check replayed final widths against `discovered_widths` AND against the
     checkpoint's own tensor shapes;
  7. check an exact analytic C(n) (Eq. 26: a sum over parameter tensors of the
     product of their extents) against every logged deployed_before /
     deployed_after, and the annealed schedule against every logged budget_at_t;
  8. raise on any event whose tap, index or width cannot be mapped.

Outputs, under the case's out_dir:
    case_events.csv             one row per logged decision, fully resolved
    case_width_history.csv      group widths after every structural update
    case_group_metadata.csv     tap -> modules, role, depth, reference width
    case_exchange_examples.json worked exchanges incl. tensor-level footprint
    case_audit.txt              every check above, with its numbers

Usage:
    python scripts/case_study/extract_case.py --case vgg16bn_cifar100
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import csv
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from bench.models import build_model
from tsrx.alloc.cost import kappa_params
from tsrx.alloc.schedule import budget_at
from tsrx.graph.bundle import IndexBundle, build_all_bundles
from tsrx.graph.groups import discover_groups
from tsrx.graph.trace import trace_model

from case_specs import ROOT, CaseExtractionError, CaseSpec, case_from_argv


# ---------------------------------------------------------------------------
# Exact parameter accounting (paper Eq. 26)
# ---------------------------------------------------------------------------

class ExactCost:
    """C(n) = sum over parameter tensors of the product of their extents.

    Built from the coupling bundles of the reference (candidate-free) model, so
    it reports *deployed* parameters -- the quantity bank.deployed_params()
    reports during training -- for any width vector, without rebuilding a model.
    Unlike the controller's kappa_params, it is a finite difference of the real
    cost: it includes cross terms and excludes dormant candidate extents.
    """

    def __init__(self, model: nn.Module, bundles: Dict[int, IndexBundle]):
        modules = dict(model.named_modules())
        axis_tap: Dict[Tuple[str, str], Dict[int, Tuple[int, int]]] = {}
        for tap, bd in bundles.items():
            for slot in bd.slots:
                mod = modules.get(slot.module_name)
                tensor = getattr(mod, slot.param_name, None) if mod is not None else None
                if not isinstance(tensor, nn.Parameter):
                    continue  # buffers are maintained by edits but are not parameters
                key = (slot.module_name, slot.param_name)
                axis_tap.setdefault(key, {})[slot.axis] = (tap, slot.multiplicity)

        # Task-fixed groups (the classifier head) keep their reference extent:
        # a width vector only ever carries the editable groups.
        self.default_widths = {tap: bd.size for tap, bd in bundles.items()}

        self.tensors: List[Tuple[str, Tuple[int, ...], Dict[int, Tuple[int, int]]]] = []
        self.unmapped: List[str] = []
        for name, param in model.named_parameters():
            mod_name, _, param_name = name.rpartition(".")
            amap = axis_tap.get((mod_name, param_name), {})
            if not amap:
                self.unmapped.append(name)
            self.tensors.append((name, tuple(param.shape), amap))

    def __call__(self, widths: Dict[int, int]) -> int:
        total = 0
        for _name, shape, amap in self.tensors:
            prod = 1
            for axis, extent in enumerate(shape):
                if axis in amap:
                    tap, mult = amap[axis]
                    prod *= widths.get(tap, self.default_widths[tap]) * mult
                else:
                    prod *= extent
            total += prod
        return total

    def marginal(self, widths: Dict[int, int], tap: int, delta: int = 1) -> int:
        """Exact finite difference of C for a one-index change at `tap`."""
        moved = dict(widths)
        moved[tap] += delta
        return self(moved) - self(widths)

    def tensor_shapes(self, widths: Dict[int, int]) -> Dict[str, Tuple[int, ...]]:
        out: Dict[str, Tuple[int, ...]] = {}
        for name, shape, amap in self.tensors:
            dims = []
            for axis, extent in enumerate(shape):
                if axis in amap:
                    tap, mult = amap[axis]
                    dims.append(widths.get(tap, self.default_widths[tap]) * mult)
                else:
                    dims.append(extent)
            out[name] = tuple(dims)
        return out


# ---------------------------------------------------------------------------
# Case object
# ---------------------------------------------------------------------------

@dataclass
class Case:
    spec: CaseSpec
    args: dict
    model: nn.Module
    bundles: Dict[int, IndexBundle]
    cost: ExactCost
    meta: Dict[int, dict]
    order: List[int]
    events: List[dict]
    width_history: List[dict]
    reference_widths: Dict[int, int]
    final_widths: Dict[int, int]
    baseline_params: int
    final_params: int
    target_params: int
    total_steps: int
    steps_per_epoch: int
    checkpoint_step: int             # last structural update inside the exported epoch
    checkpoint_epoch: int
    arms: Dict[str, dict] = field(default_factory=dict)
    audit: List[str] = field(default_factory=list)

    def label(self, tap: int) -> str:
        return self.meta[tap]["label"]

    def width_at(self, step: int) -> Dict[int, int]:
        """Replayed widths in force immediately after update `step`."""
        row = max((r for r in self.width_history if r["step"] <= step), key=lambda r: r["step"])
        return {t: row[f"tap_{t}"] for t in self.order}

    def tap_of_producer(self, module_name: str) -> int:
        for tap in self.order:
            if module_name in self.meta[tap]["producers"]:
                return tap
        raise CaseExtractionError(f"{module_name} produces no editable group")


def load_reference(spec: CaseSpec, args: dict) -> Tuple[Path, dict]:
    """The dense reference arm, chosen by inspecting the checkpoint, never by name."""
    checked = []
    for path in spec.reference_candidates:
        if not path.exists():
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ok, why = spec.reference_accepts(ckpt, args)
        checked.append((path.name, why))
        if ok:
            return path, ckpt
    raise CaseExtractionError(
        f"no dense reference checkpoint is acceptable for {spec.name}; inspected {checked}"
    )


def reference_top1(ckpt: dict) -> float:
    """The re-measured accuracy where a checkpoint has been stamped with one."""
    if "verified_top1" in ckpt:
        return float(ckpt["verified_top1"]) / 100.0
    return float(ckpt.get("best_val_acc", ckpt["val_acc"]))


def _side(event: dict, side: str) -> dict:
    """Per-side detail dict of a decision record.

    Exchange records nest `details` under "grow"/"prune"; a pure edit stores its
    single side at the top level. Returns {} when the side is absent.
    """
    details = event.get("details") or {}
    if event["action"] == "exchange":
        return details.get(side) or {}
    if (side == "grow" and event["action"] == "pure_grow") or \
       (side == "prune" and event["action"] == "pure_prune"):
        return details
    return {}


def build_case(spec: CaseSpec, verbose: bool = True) -> Case:
    audit: List[str] = []

    def say(line: str = "") -> None:
        audit.append(line)
        if verbose:
            print(line)

    say(f"TSR-X case study -- {spec.title}")
    say("=" * 78)

    # --- 1. checkpoint arguments -------------------------------------------
    for path in (spec.tsrx_ckpt, spec.decisions, spec.static_ckpt):
        if not path.exists():
            raise CaseExtractionError(f"missing case artifact: {path}")
    ckpt = torch.load(spec.tsrx_ckpt, map_location="cpu", weights_only=False)
    args = dict(ckpt["args"])
    if args["arch"] != spec.arch or args["dataset"] != spec.dataset:
        raise CaseExtractionError(
            f"checkpoint is not {spec.arch}/{spec.dataset}: {args['arch']}/{args['dataset']}")
    say(f"[1] checkpoint args   arch={args['arch']} dataset={args['dataset']} "
        f"cifar_stem={args['cifar_stem']} k={args['k']} update_interval={args['update_interval']}")
    say(f"                      budget_ratio={args['budget_ratio']} "
        f"budget_end_frac={args['budget_end_frac']} epochs={args['epochs']} "
        f"batch_size={args['batch_size']} seed={args['seed']}")

    # --- 2. rebuild and rediscover -----------------------------------------
    model = build_model(args["arch"], spec.num_classes, cifar_stem=args["cifar_stem"])
    hw = spec.input_hw
    traced = trace_model(model, (torch.zeros(2, 3, hw, hw),))
    result = discover_groups(traced)
    bundles = build_all_bundles(result, model)

    # Editable groups are exactly those CandidateBank attaches to: a producer
    # and at least one consumer. The classifier has no consumer -- its width is
    # the class count, not a capacity dimension.
    editable = {t: b for t, b in bundles.items() if b.size and b.producer_slots and b.consumer_slots}
    reference_widths = {t: b.size for t, b in editable.items()}
    final_widths = {int(k): v for k, v in ckpt["discovered_widths"].items()}
    if set(final_widths) != set(editable):
        raise CaseExtractionError(
            f"tap sets disagree: checkpoint {sorted(final_widths)} vs rediscovered {sorted(editable)}"
        )
    say(f"[2] rediscovered {len(editable)} editable coupling groups; tap ids match the checkpoint "
        f"({len(bundles) - len(editable)} group(s) excluded as task-fixed)")

    cost = ExactCost(model, bundles)
    if cost.unmapped:
        raise CaseExtractionError(f"parameters outside every coupling group: {cost.unmapped}")
    baseline_params = cost(reference_widths)
    if baseline_params != ckpt["baseline_params"]:
        raise CaseExtractionError(
            f"analytic C(reference)={baseline_params} != logged baseline {ckpt['baseline_params']}"
        )
    say(f"    exact C(n) spans all {len(cost.tensors)} parameter tensors; "
        f"C(reference) = {baseline_params:,} = logged baseline")

    # --- 3. tap -> architecture location ------------------------------------
    node_order = {n.target: i for i, n in enumerate(traced.gm.graph.nodes) if n.op == "call_module"}
    meta: Dict[int, dict] = {}
    for tap, bd in editable.items():
        label, role = spec.labeler(bd, model)
        producers = [s.module_name for s in bd.producer_slots if s.param_name == "weight"]
        meta[tap] = {
            "tap": tap,
            "label": label,
            "role": role,
            "producers": producers,
            "affine": sorted({s.module_name for s in bd.affine_slots}),
            "consumers": [s.module_name for s in bd.consumer_slots],
            "depth": min(node_order.get(p, 10 ** 6) for p in producers),
            "reference_width": bd.size,
            "final_width": final_widths[tap],
            "kappa_reference": kappa_params(bd, model),
        }
    order = sorted(meta, key=lambda t: meta[t]["depth"])
    labels = [meta[t]["label"] for t in order]
    if len(set(labels)) != len(labels):
        raise CaseExtractionError(f"group labels are not unique: {labels}")
    say("[3] every tap resolved to an architecture location, in data-flow order:")
    for tap in order:
        m = meta[tap]
        say(f"      tap {tap:>2}  {m['label']:<22} {m['role']:<6} "
            f"{m['reference_width']:>4} -> {m['final_width']:<4}  producers={m['producers']}")

    # --- 4. decision log -----------------------------------------------------
    records = [json.loads(line) for line in spec.decisions.read_text().splitlines() if line.strip()]
    per_step: Dict[int, List[dict]] = {}
    for rec in records:
        per_step.setdefault(rec["step"], []).append(rec)
    steps = sorted(per_step)
    say(f"[4] parsed {len(records)} decision records over {len(steps)} structural updates "
        f"(steps {steps[0]}..{steps[-1]})")

    interval = args["update_interval"]
    steps_per_epoch = spec.train_size // args["batch_size"]  # loader uses drop_last=True
    total_steps = args["epochs"] * steps_per_epoch
    grid = list(range(interval, total_steps, interval))
    off_grid = sorted(set(steps) - set(grid))
    if off_grid:
        raise CaseExtractionError(f"decision log has steps off the update grid: {off_grid[:5]}")
    say(f"    update grid: every {interval} steps of {total_steps} ({args['epochs']} epochs x "
        f"{steps_per_epoch} steps, drop_last=True); {len(set(grid) - set(steps))} of "
        f"{len(grid)} scheduled updates absent from the log")

    # --- 5/6/7. replay, checking at every step -------------------------------
    widths = dict(reference_widths)
    target_params = int(baseline_params * args["budget_ratio"])
    events: List[dict] = []
    history: List[dict] = [{
        "step": 0, "epoch": 0.0, "regime": "", "action_count": 0,
        "deployed_params": baseline_params, "budget_at_t": baseline_params,
        **{f"tap_{t}": widths[t] for t in order},
    }]
    schedule_mismatch: List[int] = []

    for step in steps:
        recs = per_step[step]
        before_logged = recs[0]["deployed_before"]
        after_logged = recs[0]["deployed_after"]
        if any(r["deployed_before"] != before_logged or r["deployed_after"] != after_logged
               for r in recs):
            raise CaseExtractionError(f"step {step}: decision rows disagree on the deployed count")

        if cost(widths) != before_logged:
            raise CaseExtractionError(
                f"step {step}: replayed C(n)={cost(widths)} != logged deployed_before {before_logged}"
            )
        if budget_at(step, total_steps, baseline_params, target_params,
                     args["budget_end_frac"]) != recs[0]["budget_at_t"]:
            schedule_mismatch.append(step)

        for rec in recs:
            action = rec["action"]
            grow, prune = _side(rec, "grow"), _side(rec, "prune")
            row = {
                "step": step,
                "epoch": round(step / steps_per_epoch, 4),
                "regime": rec["regime"],
                "action": action,
                "reason": rec["reason"],
                "budget_at_t": rec["budget_at_t"],
                "deployed_before": before_logged,
                "deployed_after": after_logged,
                "H_max": rec["H_max"],
                "grow_tap": rec["grow_tap"] if rec["grow_tap"] is not None else "",
                "grow_group": "",
                "grow_cand_idx": rec["grow_cand_idx"] if rec["grow_cand_idx"] is not None else "",
                "grow_u": grow.get("u_val", ""),
                "grow_kappa_logged": grow.get("kappa", ""),
                "grow_kappa_exact": "",
                "grow_gamma": rec["grow_gamma"] or "",
                "grow_width_before": "",
                "prune_tap": rec["prune_tap"] if rec["prune_tap"] is not None else "",
                "prune_group": "",
                "prune_idx": rec["prune_idx"] if rec["prune_idx"] is not None else "",
                "prune_saliency": prune.get("saliency", ""),
                "prune_saliency_scale": prune.get("saliency_scale", ""),
                "prune_first_order_share": prune.get("first_order_share", ""),
                "prune_kappa_logged": prune.get("kappa", ""),
                "prune_kappa_exact": "",
                "prune_rho": rec["prune_rho"] or "",
                "prune_width_before": "",
                # The controller's own logged surrogate difference. This is NOT a
                # certified loss bound for the released controller (paper App.
                # G.4); the column name and every figure label say "surrogate".
                "logged_surrogate_delta": rec["delta_loss_bound"],
            }

            if action in ("pure_grow", "exchange"):
                tap = rec["grow_tap"]
                if tap not in meta:
                    raise CaseExtractionError(f"step {step}: growth at unmapped tap {tap}")
                if grow.get("size") != widths[tap]:
                    raise CaseExtractionError(
                        f"step {step}: logged growth size {grow.get('size')} != replayed width "
                        f"{widths[tap]} at tap {tap}"
                    )
                row["grow_group"] = meta[tap]["label"]
                row["grow_width_before"] = widths[tap]
                row["grow_kappa_exact"] = cost.marginal(widths, tap, +1)

            if action in ("pure_prune", "exchange"):
                tap = rec["prune_tap"]
                if tap not in meta:
                    raise CaseExtractionError(f"step {step}: removal at unmapped tap {tap}")
                if prune.get("size") != widths[tap]:
                    raise CaseExtractionError(
                        f"step {step}: logged removal size {prune.get('size')} != replayed width "
                        f"{widths[tap]} at tap {tap}"
                    )
                idx = rec["prune_idx"]
                if idx is None or not 0 <= idx < widths[tap]:
                    raise CaseExtractionError(
                        f"step {step}: removal index {idx} outside tap {tap} width {widths[tap]}"
                    )
                row["prune_group"] = meta[tap]["label"]
                row["prune_width_before"] = widths[tap]
                row["prune_kappa_exact"] = -cost.marginal(widths, tap, -1)

            if action in ("pure_grow", "exchange"):
                widths[rec["grow_tap"]] += 1
            if action in ("pure_prune", "exchange"):
                widths[rec["prune_tap"]] -= 1
            events.append(row)

        if cost(widths) != after_logged:
            raise CaseExtractionError(
                f"step {step}: replayed C(n)={cost(widths)} != logged deployed_after {after_logged}"
            )
        history.append({
            "step": step,
            "epoch": round(step / steps_per_epoch, 4),
            "regime": recs[0]["regime"],
            "action_count": sum(1 for r in recs if r["action"] != "none"),
            "deployed_params": after_logged,
            "budget_at_t": recs[0]["budget_at_t"],
            **{f"tap_{t}": widths[t] for t in order},
        })

    if schedule_mismatch:
        raise CaseExtractionError(
            f"annealed schedule disagrees with the log at {len(schedule_mismatch)} steps, "
            f"first {schedule_mismatch[:3]}"
        )

    say(f"[5] replayed {len(events)} decisions; exact C(n) matches deployed_before AND "
        f"deployed_after at all {len(steps)} updates")
    say("    every logged width field matches the replay; every removal index within range")
    say(f"    budget_at(step, total={total_steps}, base={baseline_params:,}, "
        f"target={target_params:,}, end_frac={args['budget_end_frac']}) reproduces all "
        f"{len(records)} logged budget_at_t values")

    # The exported checkpoint is the best-validation epoch, not necessarily the
    # last one, so its widths are the replay's state at the last update inside
    # that epoch. Edits logged after it belong to the run, not to the exported
    # architecture; the products keep both and mark the export step.
    checkpoint_epoch = int(ckpt["epoch"])                       # 0-indexed
    export_end = (checkpoint_epoch + 1) * steps_per_epoch
    checkpoint_step = max(s for s in steps if s <= export_end)
    at_export = {t: v for t, v in
                 next(r for r in history if r["step"] == checkpoint_step).items()
                 if t.startswith("tap_")}
    exported = {int(t[4:]): v for t, v in at_export.items()}
    if exported != final_widths:
        diff = {t: (exported[t], final_widths[t]) for t in exported if exported[t] != final_widths[t]}
        raise CaseExtractionError(
            f"replayed widths at step {checkpoint_step} (end of checkpoint epoch "
            f"{checkpoint_epoch}) != checkpoint discovered_widths: {diff}")
    final_params = cost(exported)
    if final_params != ckpt["params"]:
        raise CaseExtractionError(f"C(exported)={final_params} != checkpoint params {ckpt['params']}")
    after_export = [e for e in events if e["step"] > checkpoint_step]
    say(f"[6] checkpoint is the best-validation epoch {checkpoint_epoch} (steps up to "
        f"{export_end:,}); replayed widths at update {checkpoint_step:,} == discovered_widths, "
        f"all {len(exported)} groups")
    say(f"    C(exported) = {final_params:,} = checkpoint params, "
        f"{(1 - final_params / baseline_params) * 100:.2f}% below the dense reference "
        f"(target was {args['budget_ratio'] * 100:.0f}%)")
    if after_export:
        moved = {t: widths[t] - exported[t] for t in order if widths[t] != exported[t]}
        say(f"    {len(after_export)} logged decisions fall after the export "
            f"(steps {after_export[0]['step']:,}..{after_export[-1]['step']:,}); net width "
            f"change after export: { {meta[t]['label']: d for t, d in moved.items()} or 'none'}")
    else:
        say("    no logged decision falls after the export")

    k = args["k"]
    state = ckpt["model_state_dict"]
    for tap in order:
        producer = meta[tap]["producers"][0]
        got = int(state[f"{producer}.weight"].shape[0])
        if got != exported[tap] + k:
            raise CaseExtractionError(
                f"tap {tap}: checkpoint {producer}.weight has {got} rows, expected exported "
                f"width {exported[tap]} + k={k}"
            )
    say(f"    checkpoint tensor shapes == exported width + k={k} dormant candidates for all "
        f"{len(order)} groups (max port magnitude {ckpt['max_port_magnitude']})")

    # --- the three arms ------------------------------------------------------
    ref_path, ref_ckpt = load_reference(spec, args)
    static = torch.load(spec.static_ckpt, map_location="cpu", weights_only=False)
    if static["params"] != final_params:
        raise CaseExtractionError("static-matched arm does not carry the discovered parameter count")
    arms = {
        "reference": {"checkpoint": ref_path.name, "params": baseline_params,
                      "top1": reference_top1(ref_ckpt)},
        "tsrx_online": {"checkpoint": spec.tsrx_ckpt.name, "params": final_params,
                        "top1": float(ckpt["best_val_acc"])},
        "static_matched": {"checkpoint": spec.static_ckpt.name, "params": int(static["params"]),
                           "top1": float(static["best_val_acc"])},
    }
    _ok, why = spec.reference_accepts(ref_ckpt, args)
    say(f"[7] arms: reference      {ref_path.name}  {arms['reference']['top1'] * 100:.2f}% "
        f"at {baseline_params:,} params ({why})")
    say(f"          TSR-X online   {arms['tsrx_online']['top1'] * 100:.2f}% at {final_params:,} params")
    say(f"          static matched {arms['static_matched']['top1'] * 100:.2f}% "
        f"at {static['params']:,} params")
    say("")
    say("All checks passed. These figures illustrate the mechanism of one run; "
        "they are not evidence of generality.")

    return Case(
        spec=spec, args=args, model=model, bundles=editable, cost=cost, meta=meta, order=order,
        events=events, width_history=history, reference_widths=reference_widths,
        final_widths=final_widths, baseline_params=baseline_params,
        final_params=final_params, target_params=target_params, total_steps=total_steps,
        steps_per_epoch=steps_per_epoch, checkpoint_step=checkpoint_step,
        checkpoint_epoch=checkpoint_epoch, arms=arms, audit=audit,
    )


# ---------------------------------------------------------------------------
# Worked exchange examples
# ---------------------------------------------------------------------------

def exchange_examples(case: Case, featured_step: Optional[int] = None,
                      n_alternates: int = 4) -> Tuple[int, List[dict]]:
    """Fully resolved exchanges: scores, exact costs, and tensor footprints."""
    exchanges = [e for e in case.events if e["action"] == "exchange"]
    if not exchanges:
        raise CaseExtractionError("no exchange in the decision log")
    if featured_step is None:
        featured_step = exchanges[0]["step"]
    featured = [e for e in exchanges if e["step"] == featured_step]
    if not featured:
        raise CaseExtractionError(f"no exchange logged at step {featured_step}")

    chosen = featured + [e for e in exchanges[:: max(1, len(exchanges) // n_alternates)]
                         if e["step"] != featured_step][:n_alternates]
    out = []
    for ev in chosen:
        before = case.width_at(ev["step"] - 1)
        after = dict(before)
        after[ev["grow_tap"]] += 1
        after[ev["prune_tap"]] -= 1
        shapes_before = case.cost.tensor_shapes(before)
        shapes_after = case.cost.tensor_shapes(after)
        touched = {n: {"before": list(shapes_before[n]), "after": list(shapes_after[n])}
                   for n in shapes_before if shapes_before[n] != shapes_after[n]}
        out.append({
            "step": ev["step"],
            "epoch": ev["epoch"],
            "regime": ev["regime"],
            "grow": {
                "tap": ev["grow_tap"], "group": ev["grow_group"],
                "candidate": ev["grow_cand_idx"],
                "u_norm": ev["grow_u"], "gamma": ev["grow_gamma"],
                "kappa_logged": ev["grow_kappa_logged"], "kappa_exact": ev["grow_kappa_exact"],
                "width_before": ev["grow_width_before"],
                "width_after": ev["grow_width_before"] + 1,
                "producers": case.meta[ev["grow_tap"]]["producers"],
                "affine": case.meta[ev["grow_tap"]]["affine"],
                "consumers": case.meta[ev["grow_tap"]]["consumers"],
            },
            "prune": {
                "tap": ev["prune_tap"], "group": ev["prune_group"],
                "unit_index": ev["prune_idx"],
                "saliency": ev["prune_saliency"], "saliency_scale": ev["prune_saliency_scale"],
                "first_order_share": ev["prune_first_order_share"], "rho": ev["prune_rho"],
                "kappa_logged": ev["prune_kappa_logged"], "kappa_exact": ev["prune_kappa_exact"],
                "width_before": ev["prune_width_before"],
                "width_after": ev["prune_width_before"] - 1,
                "producers": case.meta[ev["prune_tap"]]["producers"],
                "affine": case.meta[ev["prune_tap"]]["affine"],
                "consumers": case.meta[ev["prune_tap"]]["consumers"],
            },
            "params": {
                "before": ev["deployed_before"],
                "after": ev["deployed_after"],
                "budget_at_t": ev["budget_at_t"],
                "exact_delta": ev["deployed_after"] - ev["deployed_before"],
                "projected_delta": int(ev["grow_kappa_logged"]) - int(ev["prune_kappa_logged"]),
            },
            "logged_surrogate_delta": ev["logged_surrogate_delta"],
            "tensors": touched,
        })
    return featured_step, out


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        raise CaseExtractionError(f"refusing to write empty {path.name}")
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def extract(spec: CaseSpec) -> Case:
    out_dir = spec.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    case = build_case(spec, verbose=True)

    _write_csv(out_dir / "case_events.csv", case.events)
    _write_csv(out_dir / "case_width_history.csv", case.width_history)
    _write_csv(out_dir / "case_group_metadata.csv", [
        {
            "tap": m["tap"], "label": m["label"], "role": m["role"],
            "depth_rank": rank,
            "reference_width": m["reference_width"], "final_width": m["final_width"],
            "width_delta": m["final_width"] - m["reference_width"],
            "width_ratio": round(m["final_width"] / m["reference_width"], 4),
            "kappa_reference": m["kappa_reference"],
            "producers": " | ".join(m["producers"]),
            "affine": " | ".join(m["affine"]),
            "consumers": " | ".join(m["consumers"]),
        }
        for rank, m in enumerate((case.meta[t] for t in case.order))
    ])

    featured_step, examples = exchange_examples(case, spec.featured_exchange_step)
    (out_dir / "case_exchange_examples.json").write_text(
        json.dumps({"case": spec.name, "featured_step": featured_step,
                    "arms": case.arms, "examples": examples}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "case_summary.json").write_text(json.dumps({
        "case": spec.name, "title": spec.title, "arch": spec.arch, "dataset": spec.dataset,
        "baseline_params": case.baseline_params, "final_params": case.final_params,
        "target_params": case.target_params, "budget_ratio": case.args["budget_ratio"],
        "total_steps": case.total_steps, "steps_per_epoch": case.steps_per_epoch,
        "checkpoint_step": case.checkpoint_step, "checkpoint_epoch": case.checkpoint_epoch,
        "arms": case.arms,
    }, indent=2), encoding="utf-8")
    (out_dir / "case_audit.txt").write_text("\n".join(case.audit) + "\n", encoding="utf-8")

    print()
    print(f"wrote 6 artifacts to {out_dir.relative_to(ROOT)}/")
    return case


def main() -> None:
    extract(case_from_argv())


if __name__ == "__main__":
    main()
