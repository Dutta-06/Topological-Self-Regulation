"""The case-study baselines: which archived run each set of figures describes.

A CaseSpec names the three arms of one triangulation cell, how to rebuild its
model, how to name its coupling groups, and where its extracted products and
figures go. `extract_case.build_case(spec)` does the verified replay; the plot
scripts take `--case <name>` and read that case's products only.

Registered cases:
    resnet18_cifar100   the original case (products in results/case_study/)
    vgg16bn_cifar100    a plain chain with no residual coupling, same dataset
"""

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent.parent
CASE_ROOT = ROOT / "results" / "case_study"


class CaseExtractionError(RuntimeError):
    """Raised when the archive cannot be reconstructed exactly."""


# ---------------------------------------------------------------------------
# Group naming, one function per architecture family
# ---------------------------------------------------------------------------

def _layer_prefix(module_name: str) -> Optional[str]:
    m = re.match(r"(layer\d+)\.", module_name)
    return m.group(1) if m else None


def _producer_weights(bundle) -> List[str]:
    producers = [s.module_name for s in bundle.producer_slots if s.param_name == "weight"]
    if not producers:
        raise CaseExtractionError(f"tap {bundle.tap} has no producer weight slot")
    return producers


def label_group_resnet(bundle, _model: nn.Module) -> Tuple[str, str]:
    """(label, role) for a ResNet coupling group, derived from its producers.

    A group with several producers is a residual *trunk*: the block outputs and
    any downsample projection that a residual add has identified into one index
    set. A single-producer group is the *inner* width of one basic block, free
    to move without touching a skip path.
    """
    producers = _producer_weights(bundle)
    if len(producers) == 1:
        name = producers[0]
        m = re.match(r"(layer\d+)\.(\d+)\.conv(\d+)$", name)
        if m:
            return f"{m.group(1)}.{m.group(2)} inner", "inner"
        return name, "inner"

    prefixes = {p for p in (_layer_prefix(n) for n in producers) if p}
    has_stem = any(_layer_prefix(n) is None for n in producers)
    if len(prefixes) != 1:
        raise CaseExtractionError(
            f"tap {bundle.tap} spans several stages {sorted(prefixes)}; no unambiguous label"
        )
    prefix = prefixes.pop()
    label = f"stem + {prefix} trunk" if has_stem else f"{prefix} trunk"
    return label, "trunk"


def label_group_vgg(bundle, model: nn.Module) -> Tuple[str, str]:
    """(label, role) for a VGG coupling group: every group is one conv's output,
    consumed only by the next conv (or the classifier), so it is named by its
    position -- conv<block>.<k>, blocks separated by max-pooling.
    """
    producers = _producer_weights(bundle)
    if len(producers) != 1:
        raise CaseExtractionError(f"tap {bundle.tap} has {len(producers)} producers; VGG groups have one")
    name = producers[0]
    m = re.match(r"features\.(\d+)$", name)
    if not m:
        raise CaseExtractionError(f"unexpected VGG producer {name}")
    target = int(m.group(1))
    block, k = 1, 0
    for i, mod in enumerate(model.features):
        if isinstance(mod, nn.MaxPool2d):
            block, k = block + 1, 0
        elif isinstance(mod, nn.Conv2d):
            k += 1
            if i == target:
                return f"conv{block}.{k}", "chain"
    raise CaseExtractionError(f"{name} is not a conv in model.features")


# ---------------------------------------------------------------------------
# Reference-arm selection
# ---------------------------------------------------------------------------

def accept_resnet_reference(ckpt: dict, args: dict) -> Tuple[bool, str]:
    """The reference must carry the same stem the run trained with."""
    stem = tuple(ckpt["model_state_dict"]["conv1.weight"].shape)
    return (stem[2] == 3) == bool(args["cifar_stem"]), f"stem {stem}"


def accept_complete_reference(ckpt: dict, args: dict) -> Tuple[bool, str]:
    """The reference must be a finished run of the same architecture."""
    arch_ok = ckpt.get("arch") in (None, args["arch"])
    return arch_ok and bool(ckpt.get("complete", True)), \
        f"arch {ckpt.get('arch')} complete {ckpt.get('complete')}"


def cifar100_loaders(batch_size: int = 256):
    from data.cifar import get_cifar100_loaders
    return get_cifar100_loaders(root=str(ROOT / "data"), batch_size=batch_size, num_workers=0)


# ---------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------

@dataclass
class CaseSpec:
    name: str
    title: str                       # "ResNet-18 / CIFAR-100"
    arch: str                        # build_model() name
    dataset: str                     # checkpoint args["dataset"]
    dataset_title: str               # for captions
    num_classes: int
    train_size: int                  # loader uses drop_last=True
    input_hw: int
    tsrx_ckpt: Path
    decisions: Path
    static_ckpt: Path
    reference_candidates: List[Path]
    reference_accepts: Callable[[dict, dict], Tuple[bool, str]]
    labeler: Callable[[object, nn.Module], Tuple[str, str]]
    loaders: Callable[..., tuple]
    out_dir: Path
    fig_prefix: str
    # Worked exchange for the exchange figures; None = the first exchange logged.
    featured_exchange_step: Optional[int] = None
    # Representation probes: (module whose output is hooked, a producer module of
    # the group it carries or None, caption).  Order is data-flow order.
    probe_stages: List[Tuple[str, Optional[str], str]] = field(default_factory=list)
    reference_note: str = ""

    def fig(self, stem: str) -> str:
        return f"{self.fig_prefix}_{stem}.jpg"


CASES: Dict[str, CaseSpec] = {
    "resnet18_cifar100": CaseSpec(
        name="resnet18_cifar100",
        title="ResNet-18 / CIFAR-100",
        arch="resnet18", dataset="cifar100", dataset_title="CIFAR-100",
        num_classes=100, train_size=50_000, input_hw=32,
        tsrx_ckpt=ROOT / "results" / "tsrx" / "resnet18_cifar100_two_regime.pt",
        decisions=ROOT / "results" / "tsrx" / "resnet18_cifar100_two_regime_decisions.jsonl",
        static_ckpt=ROOT / "results" / "static_matched" / "resnet18_cifar100_two_regime.pt",
        # results/reference/resnet18_cifar100.pt is a stale epoch-1 abort carrying
        # an ImageNet 7x7 stem (22.31% top-1); the paper's reference arm is the
        # CIFAR-stem checkpoint. Selection inspects the stem, not the filename.
        reference_candidates=[
            ROOT / "results" / "reference" / "resnet18_cifar100_stem.pt",
            ROOT / "results" / "reference" / "resnet18_cifar100.pt",
        ],
        reference_accepts=accept_resnet_reference,
        labeler=label_group_resnet,
        loaders=cifar100_loaders,
        out_dir=CASE_ROOT,
        fig_prefix="appendix_resnet_cifar100",
        featured_exchange_step=3000,
        probe_stages=[
            ("bn1", "conv1", "stem"),
            ("layer1.1.bn1", "layer1.1.conv1", "layer1.1 inner"),
            ("layer1", "layer1.1.conv2", "layer1 out"),
            ("layer2", "layer2.1.conv2", "layer2 out"),
            ("layer3", "layer3.1.conv2", "layer3 out"),
            ("layer4.1.bn1", "layer4.1.conv1", "layer4.1 inner"),
            ("layer4", "layer4.1.conv2", "layer4 out"),
        ],
    ),
    "vgg16bn_cifar100": CaseSpec(
        name="vgg16bn_cifar100",
        title="VGG-16-BN / CIFAR-100",
        arch="vgg16_bn", dataset="cifar100", dataset_title="CIFAR-100",
        num_classes=100, train_size=50_000, input_hw=32,
        tsrx_ckpt=ROOT / "results" / "tsrx" / "vgg16bn_cifar100_two_regime.pt",
        decisions=ROOT / "results" / "tsrx" / "vgg16bn_cifar100_two_regime_decisions.jsonl",
        static_ckpt=ROOT / "results" / "static_matched" / "vgg16bn_cifar100_two_regime.pt",
        reference_candidates=[ROOT / "results" / "reference" / "vgg16bn_cifar100.pt"],
        reference_accepts=accept_complete_reference,
        labeler=label_group_vgg,
        loaders=cifar100_loaders,
        out_dir=CASE_ROOT / "vgg16bn_cifar100",
        fig_prefix="appendix_vgg16bn_cifar100",
        probe_stages=[
            ("features.1", "features.0", "conv1.1"),
            ("features.4", "features.3", "conv1.2"),
            ("features.11", "features.10", "conv2.2"),
            ("features.21", "features.20", "conv3.3"),
            ("features.28", "features.27", "conv4.2"),
            ("features.35", "features.34", "conv5.1"),
            ("features.41", "features.40", "conv5.3"),
        ],
    ),
}


def add_case_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--case", choices=sorted(CASES), default="resnet18_cifar100",
                        help="which archived run to draw (default: resnet18_cifar100)")


def case_from_argv(argv=None) -> CaseSpec:
    parser = argparse.ArgumentParser()
    add_case_argument(parser)
    return CASES[parser.parse_args(argv).case]
