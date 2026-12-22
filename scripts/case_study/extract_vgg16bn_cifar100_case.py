"""Case-study extractor for the VGG-16-BN / CIFAR-100 discovery run.

Thin entry point over extract_case.py; products land in
results/case_study/vgg16bn_cifar100/.

Usage:
    python scripts/case_study/extract_vgg16bn_cifar100_case.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from case_specs import CASES
from extract_case import extract

SPEC = CASES["vgg16bn_cifar100"]


def main() -> None:
    extract(SPEC)


if __name__ == "__main__":
    main()
