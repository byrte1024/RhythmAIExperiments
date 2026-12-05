# #017f reference breakdown (taiko)

`cli/analyze_timing_breakdown` run on #017f's per-eval corpus pass at
step 289,436 (`runs/exp_017f_framewise_bce_metrics_rerun/infer_corpus/eval_289436/gt_cond`,
96 val charts, tau 0.3, GT conditioning), 2026-12-05:

```bash
osu/taiko2/.venv/bin/python -m osu.taiko2.cli.analyze_timing_breakdown \
    --dataset taiko2_v1 \
    --corpus-dir osu/taiko2/runs/exp_017f_framewise_bce_metrics_rerun/infer_corpus/eval_289436/gt_cond \
    --output osu/taiko2/experiments/027-mania-timing-baseline/custom/017f-reference-breakdown
```

On taiko the composition of an event is its onset kind (don, ka, ...) and
every chord size is 1. Its per-chart F1 reproduces the logged
`comparisons.csv` F1 exactly on all 96 charts. Files: `summary.json`
(groups, chance F1s, chance-normalized F1, FP attribution), `charts.csv`,
`events.csv.gz`, `fps.csv.gz`, `graphs/`. The full-val #017f reference is
produced by step 0 of the #027 procedure and lands under the #027 run dir.
