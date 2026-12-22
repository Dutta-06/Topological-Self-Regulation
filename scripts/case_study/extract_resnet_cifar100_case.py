"""Case-study extractor for the ResNet-18 / CIFAR-100 discovery run.

Thin entry point over extract_case.py (the verified replay lives there and is
shared with the other baselines); products land in results/case_study/.
The names re-exported below keep the older figure scripts importing from
this module working unchanged.

Usage:
    python scripts/case_study/extract_resnet_cifar100_case.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from case_specs import CASES, ROOT, CaseExtractionError  # noqa: F401
from extract_case import (  # noqa: F401
    Case, ExactCost, exchange_examples as _exchange_examples, extract,
    build_case as _build_case, load_reference as _load_reference_for,
)

SPEC = CASES["resnet18_cifar100"]
OUT_DIR = SPEC.out_dir
TSRX_CKPT = SPEC.tsrx_ckpt
DECISIONS = SPEC.decisions
STATIC_CKPT = SPEC.static_ckpt
REFERENCE_CANDIDATES = SPEC.reference_candidates
FEATURED_EXCHANGE_STEP = SPEC.featured_exchange_step


def build_case(verbose: bool = True) -> Case:
    return _build_case(SPEC, verbose=verbose)


def exchange_examples(case: Case, featured_step: int = FEATURED_EXCHANGE_STEP,
                      n_alternates: int = 4):
    _step, examples = _exchange_examples(case, featured_step, n_alternates)
    return examples


def _load_reference(expect_cifar_stem: bool):
    return _load_reference_for(SPEC, {"cifar_stem": expect_cifar_stem, "arch": SPEC.arch})


def main() -> None:
    extract(SPEC)


if __name__ == "__main__":
    main()
