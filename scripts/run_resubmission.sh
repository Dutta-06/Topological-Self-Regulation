#!/usr/bin/env bash
# Post-review experiments, in the order their answers are needed. Every job is
# resumable, so the script can be stopped and rerun; finished jobs are skipped.
#
#   bash scripts/run_resubmission.sh              # all stages
#   STAGES="1 3" bash scripts/run_resubmission.sh
#   CONC=6 WORKERS=6 SEEDS="42 43 44" bash scripts/run_resubmission.sh
#
# CONC is the number of jobs sharing the GPU (one 48 GB card holds several of
# these CIFAR runs; the data-loader CPUs are usually the limit: CONC * WORKERS
# should not exceed the core count). The OTOv2 arm needs `pip install
# only_train_once==2.0.16`; without it those chains fail and the rest runs.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
CONC=${CONC:-4}
WORKERS=${WORKERS:-4}
SEEDS=${SEEDS:-"42 43 44"}
STAGES=${STAGES:-"1 2 3 4 5"}
DATA=${DATA:-./data}
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has 1; then
  echo "=== 1. uniform / random width controls at 85% (18 retrains) ==="
  $PY scripts/run_c2_from.py --specs results/sweep/specs/b85/*/*.json \
      --concurrent "$CONC" --num-workers "$WORKERS" --data-root "$DATA"
fi

if has 2; then
  echo "=== 2. budget sweep at 70 / 50 / 30% ==="
  $PY scripts/run_budget_sweep.py --seeds $SEEDS \
      --concurrent "$CONC" --num-workers "$WORKERS" --data-root "$DATA"
fi

if has 3; then
  echo "=== 3. growth where only growth can help: mis-allocated start, and a budget at the dense count ==="
  $PY scripts/run_ablations.py --cells resnet18/cifar100 --seeds $SEEDS \
      --arms calibrated misalloc_calibrated --c2-arms calibrated misalloc_calibrated \
      --concurrent "$CONC" --num-workers "$WORKERS" --data-root "$DATA"
  $PY scripts/run_ablations.py --cells resnet18/cifar100 --seeds $SEEDS --budget-ratio 1.0 \
      --arms calibrated --c2-arms calibrated --out-root results/ablations_b100 \
      --concurrent "$CONC" --num-workers "$WORKERS" --data-root "$DATA"
fi

if has 4; then
  echo "=== 4. budget-free prototype, then controls at the size each run chose ==="
  $PY scripts/run_ablations.py --cells resnet18/cifar100 mobilenet_v2/cifar100 --seeds $SEEDS \
      --arms free --c2-arms free \
      --concurrent "$CONC" --num-workers "$WORKERS" --data-root "$DATA"
  # the mis-allocated start exists for ResNet-18 only (results/misalloc/resnet18_cifar100.json)
  $PY scripts/run_ablations.py --cells resnet18/cifar100 --seeds $SEEDS \
      --arms misalloc_free --c2-arms misalloc_free \
      --concurrent "$CONC" --num-workers "$WORKERS" --data-root "$DATA"
  if ls results/ablations/*/free_s*.json >/dev/null 2>&1; then
    $PY scripts/make_width_controls.py --match results/ablations/*/free_s*.json
    $PY scripts/run_c2_from.py --specs results/sweep/specs/match/*/*.json \
        --concurrent "$CONC" --num-workers "$WORKERS" --data-root "$DATA"
  fi
fi

if has 5; then
  echo "=== 5. tables ==="
  $PY scripts/eval_ablations.py --metric final --markdown reports/ABLATIONS_WITH_CONTROLS.md > /dev/null
  $PY scripts/eval_budget_sweep.py --metric final --markdown reports/BUDGET_SWEEP.md
  echo "wrote reports/ABLATIONS_WITH_CONTROLS.md and reports/BUDGET_SWEEP.md"
fi
