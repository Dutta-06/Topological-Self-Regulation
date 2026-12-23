#!/usr/bin/env bash
# Post-review experiments, in the order their answers are needed. Every job is
# resumable, so the script can be stopped and rerun; finished jobs are skipped.
#
#   bash scripts/run_resubmission.sh              # all stages (tables, stage 5, run last)
#   STAGES="1 3" bash scripts/run_resubmission.sh
#   CONC=6 WORKERS=6 SEEDS="42 43 44" bash scripts/run_resubmission.sh
#
# Stages 7 (ImageNet-100), 8 (forecasting) and 9 (training-time measurement) are opt-in: STAGES="7".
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
STAGES=${STAGES:-"1 2 3 4 6 5"}
DATA=${DATA:-./data}
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has 1; then
  echo "=== 1. uniform / random width controls at 85% (18 retrains) ==="
  $PY scripts/run_c2_from.py --specs results/sweep/specs/b85/*/*.json \
      --concurrent "$CONC" --num-workers "$WORKERS" --data-root "$DATA"
  # MobileNetV2's removal-only widths were never retrained at 85%; the table has that cell
  if ls results/ablations/mobilenetv2_cifar100/nobank_s4[234].pt >/dev/null 2>&1; then
    $PY scripts/run_c2_from.py --arm nobank --ckpts results/ablations/mobilenetv2_cifar100/nobank_s4[234].pt \
        --concurrent "$CONC" --num-workers "$WORKERS" --data-root "$DATA"
  else
    echo "  (no MobileNetV2 nobank checkpoints here: that retrained cell stays pending)"
  fi
fi

if has 2; then
  echo "=== 2. budget sweep at 70 / 50 / 30% ==="
  $PY scripts/run_budget_sweep.py --seeds $SEEDS \
      --concurrent "$CONC" --num-workers "$WORKERS" --data-root "$DATA"
  # MobileNetV2 at 85% again, with a removal cap that keeps pace with the schedule. The archived
  # runs (cap 4) stayed above their budget until step 30,100 of 39,100, so "online beats dense and
  # its own retrain" there may be an effect of training oversized. This run reaches the budget on time.
  $PY scripts/run_budget_sweep.py --seeds $SEEDS --budgets 0.85 --cells mobilenet_v2/cifar100 --arms ref nobank \
      --concurrent "$CONC" --num-workers "$WORKERS" --data-root "$DATA"
fi

if has 3; then
  echo "=== 3. growth where only growth can help: mis-allocated start, and a budget at the dense count ==="
  # measured growth at 85% on all three backbones (a row of the 85% table; ResNet-18 is also a gate regime)
  $PY scripts/run_ablations.py --cells resnet18/cifar100 vgg16_bn/cifar100 mobilenet_v2/cifar100 --seeds $SEEDS \
      --arms calibrated --c2-arms calibrated \
      --concurrent "$CONC" --num-workers "$WORKERS" --data-root "$DATA"
  $PY scripts/run_ablations.py --cells resnet18/cifar100 --seeds $SEEDS \
      --arms misalloc_calibrated --c2-arms misalloc_calibrated \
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

if has 6; then
  echo "=== 6. recent baselines at the sweep budgets: HESSO (2024) and Isomorphic Pruning (ECCV 2024) ==="
  if [ ! -d third_party/oto3 ]; then
    echo "  HESSO needs only_train_once 3.x in its own folder; installing it there"
    $PY -m pip install -q --target third_party/oto3 --no-deps only_train_once==3.0.1 || true
    $PY -m pip install -q onnx pydot graphviz torch-pruning || true
  fi
  $PY scripts/run_budget_sweep.py --seeds $SEEDS --arms ref hesso isotaylor_scratch \
      --concurrent "$CONC" --num-workers "$WORKERS" --data-root "$DATA"
fi

if has 7; then
  # Opt-in (not in the default STAGES): the larger-scale cell. ResNet-50 at 224 px on ImageNet-100,
  # one seed, 9 full training runs per budget. OTOv2 has no driver for it; HESSO does.
  echo "=== 7. larger scale: ResNet-50 on ImageNet-100 ==="
  $PY scripts/run_budget_sweep.py --cells resnet50/imagenet100 --seeds ${IN100_SEEDS:-42} \
      --budgets ${IN100_BUDGETS:-0.5} --arms ref nobank hesso taylor_scratch isotaylor_scratch uniform randw \
      --concurrent "${IN100_CONC:-2}" --num-workers "${IN100_WORKERS:-8}" --data-root "$DATA"
fi

if has 9; then
  # Opt-in, and only when NOTHING else is using the GPU: training time of every arm, one job at a
  # time, ten epochs each. The campaign's own timings are useless for this because jobs share the GPU.
  echo "=== 9. training-time measurement (run alone on the GPU) ==="
  $PY scripts/run_ablations.py --cells resnet18/cifar100 mobilenet_v2/cifar100 --seeds 42 --epochs 10 \
      --arms ref nobank off released calibrated free --c2-arms --out-root results/timing \
      --concurrent 1 --num-workers "$WORKERS" --data-root "$DATA"
  $PY scripts/run_budget_sweep.py --cells resnet18/cifar100 mobilenet_v2/cifar100 --seeds 42 --epochs 10 \
      --budgets 0.85 --arms hesso oto --out-root results/timing/sweep --ref-root results/timing \
      --concurrent 1 --num-workers "$WORKERS" --data-root "$DATA"
fi

if has 8; then
  # Opt-in: forecasting. Needs the stage-1 forecasting sweep (results/ts_sweep, results/ts_reference)
  # on this machine. Re-reads every budget's knee on VALIDATION error, then runs the extra seeds and
  # random-width draws at any knee that moved; runs at knees that did not move are reused.
  echo "=== 8. forecasting: knees chosen on validation error ==="
  $PY -m analysis.paper_tables --knee-report || true
  KNEE_ON=val STAGES="2 3" PY="$PY" bash scripts/campaign.sh
fi

if has 5; then
  echo "=== 5. tables ==="
  $PY scripts/eval_ablations.py --metric final --markdown reports/ABLATIONS_WITH_CONTROLS.md > /dev/null
  $PY scripts/eval_budget_sweep.py --metric final --markdown reports/BUDGET_SWEEP.md
  $PY scripts/eval_growth_logs.py --root results/ablations results/ablations_b100 --markdown reports/GROWTH_LOGS.md > /dev/null
  $PY scripts/plot_budget_sweep.py --metric final --also results/ablations:85 || true
  $PY scripts/make_paper_tables.py > /dev/null     # the draft's tables (paper/icml2027/tables)
  $PY scripts/gate_report.py --markdown reports/GATE_REPORT.md | tail -4   # criteria: reports/GATE_CRITERIA.md
  echo "wrote reports/ABLATIONS_WITH_CONTROLS.md, BUDGET_SWEEP.md, GROWTH_LOGS.md and paper/figures/frontier.pdf"
fi
