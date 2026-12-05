#!/usr/bin/env bash
# Experiment 027 end to end: #017f recipe on the mania timing view.
# Every step is resumable; rerun the script after an interruption.
#
#   bash osu/taiko2/experiments/027-mania-timing-baseline/run_027.sh      # steps 0-4
#   bash osu/taiko2/experiments/027-mania-timing-baseline/run_027.sh 2    # from step 2
#   bash osu/taiko2/experiments/027-mania-timing-baseline/run_027.sh 0 0  # only step 0
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$REPO"
# fix.sh equivalents (fish-only file): CUDA_VISIBLE_DEVICES must be unset,
# open-file limit raised for the per-eval corpus pass.
unset CUDA_VISIBLE_DEVICES
ulimit -n 65536

PY=osu/taiko2/.venv/bin/python
EXP=osu/taiko2/experiments/027-mania-timing-baseline
RUN_NAME=exp_027_mania_timing_baseline
RUN=osu/taiko2/runs/$RUN_NAME
REF_RUN=osu/taiko2/runs/exp_017f_framewise_bce_metrics_rerun
POST=$RUN/post
FROM="${1:-0}"
TO="${2:-4}"
want() { [ "$FROM" -le "$1" ] && [ "$1" -le "$TO" ]; }

if want 0; then
  echo "== 0/4 #017f full-val reference (taiko2_v1, eval_289436, tau 0.3)"
  if [ ! -f "$POST/017f_full_val/gt_cond/comparisons.csv" ]; then
    "$PY" -m osu.taiko2.cli.infer_corpus \
        --config "$EXP/config/infer_017f_reference.json" \
        --corpus-config "$EXP/config/infer_corpus_full.json" \
        --dataset taiko2_v1 --out-dir "$POST/017f_full_val"
  fi
  "$PY" -m osu.taiko2.cli.analyze_timing_breakdown \
      --dataset taiko2_v1 --corpus-dir "$POST/017f_full_val/gt_cond"
fi

if want 1; then
  echo "== 1/4 train (stops itself after the eval at step 289,436)"
  RESUME=()
  if ls "$RUN"/eval_*/checkpoint.pt >/dev/null 2>&1; then RESUME=(--resume); fi
  "$PY" -m osu.taiko2.cli.train \
      --run-name "$RUN_NAME" \
      --config-dir "$EXP/config" \
      --dataset mania_v1 --device cuda \
      --time-stretch-prob 0.3 --time-stretch-max-scale 1.4 \
      --train-noaug-fraction 0.05 \
      --benchmarks all \
      --compile \
      --infer-corpus-spec "$EXP/config/infer.json" \
      --infer-corpus-config osu/taiko2/configs/infer_corpus_per_eval.json \
      --timing-breakdown \
      "${RESUME[@]}"
fi

if want 2; then
  echo "== 2/4 breakdown trajectory over every per-eval corpus pass"
  "$PY" -m osu.taiko2.cli.analyze_timing_breakdown \
      --dataset mania_v1 \
      --corpus-dir "$RUN"/infer_corpus/eval_*/gt_cond \
      --trajectory "$POST/breakdown_trajectory.csv"
fi

if want 3; then
  echo "== 3/4 threshold sweep (all eval checkpoints, 10 % of val)"
  if [ ! -f "$EXP/threshold_sweep.json" ]; then
    "$PY" -m osu.taiko2.cli.threshold_sweep \
        --config "$EXP/config/infer.json" \
        --checkpoints all \
        --dataset mania_v1 \
        --thresholds 0.1,0.2,0.3,0.4,0.5,0.6,0.7 \
        --fraction 0.1 --seed 42 \
        --experiment-dir "$EXP"
  fi
fi

if want 4; then
  echo "== 4/4 #027 full-val corpus pass (eval_289436, tau 0.3) + breakdown"
  if [ ! -f "$POST/027_full_val/gt_cond/comparisons.csv" ]; then
    "$PY" -m osu.taiko2.cli.infer_corpus \
        --config "$EXP/config/infer.json" \
        --checkpoint "$RUN/eval_289436/checkpoint.pt" \
        --corpus-config "$EXP/config/infer_corpus_full.json" \
        --dataset mania_v1 --out-dir "$POST/027_full_val"
  fi
  "$PY" -m osu.taiko2.cli.analyze_timing_breakdown \
      --dataset mania_v1 --corpus-dir "$POST/027_full_val/gt_cond"
fi

echo "done: $RUN"
