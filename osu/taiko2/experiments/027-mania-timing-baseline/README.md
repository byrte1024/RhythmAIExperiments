# Experiment 027 -- osu!mania timing baseline (#017f recipe on mania_v1)

## Status

`Planned`

## Context

The taiko onset model [#017f](../017f-framewise-bce-metrics-rerun/) (the
metrics rerun of [#017e](../017e-framewise-bce-regularized/), the most
stable framewise model) is to be ported to osu!mania. In the port the
timing model predicts one event per unique timestamp: chords collapse,
and hold presses and hold releases are both timing events that the model
does not tell apart. Lane assignment and hold start / end are left to a
later typing model.

This experiment is the baseline for that port: the #017f recipe run
unchanged on the mania timing view of `mania_v1`
([#026](../026-mania-corpus-release-acoustics/)). Results decide whether
the recipe transfers and, through a per-category hit / miss breakdown,
which mania events it fails on.

Two properties of mania make the task plausibly harder than taiko:

1. **Source.** Taiko notes follow percussion almost exclusively. Mania
   notes follow vocals, leads, bass, anything; the audio-to-event mapping
   is less consistent and needs more generic features.
2. **Releases.** #026 found clean hold releases sit on an energy *fall*
   (energy `delta50` d = -0.510 vs random) with no onset signature
   (`flux_pos` `peak10` d = -0.461), while taps are onsets (`flux_pos`
   d = +0.580) [026/results/acoustics/summary.json]. A single output for
   both may be confused by targets with opposite audio signatures.

## Citations

- Recipe and reference run: [#017f](../017f-framewise-bce-metrics-rerun/),
  config [017f/config/](../017f-framewise-bce-metrics-rerun/config/),
  run `runs/exp_017f_framewise_bce_metrics_rerun`. Its last eval is at
  step 289,436 in epoch index 3, after which training was stopped by
  hand at step 300,862 [runs/exp_017f_framewise_bce_metrics_rerun/metrics.jsonl].
- #017f at step 289,436 [same file, eval row]:
  `val/single/frame/mini/τ50/fps_50/binary_f1` 0.7410,
  `val/single/frame/f1_τ_50_tol_2` 0.8205,
  `val/single/corpus/gt_cond_cmp/f1_mean` 0.7784,
  `val/single/corpus/gt_cond_cmp/density_ratio_mean` 1.1401,
  `val/single/bench/normal/frame/f1_τ_50_tol_2` 0.8210,
  `val/single/bench/no_context/frame/f1_τ_50_tol_2` 0.7641
  (-6.9 %: (0.7641 - 0.8210) / 0.8210),
  `val/single/bench/no_future_audio/frame/f1_τ_50_tol_2` 0.0000.
- #017f threshold sweep: best AR F1 0.7822 at eval_289436, tau 0.3
  [017f threshold_sweep.json]. Identical-config noise: #017e vs #017f best
  AR F1 0.787 vs 0.782, a 0.005 difference [017f README, threshold sweep
  table].
- Audio-driven timing: [#017d](../017d-framewise-bce-noweight/)
  (`no_future_audio` F1 = 0.000).
- Dense-window capacity: in activation maximization, a dreamed 50-onset
  window (gap 10 bins) reached only 0.889 confidence vs 0.968 for 13
  onsets at gap 40 [#020](../020-activation-maximization/), Takeaways.
- mania_v1 corpus and release acoustics:
  [#026](../026-mania-corpus-release-acoustics/). Per-chart
  `release_on_press_frac` median 0.8621; isolated release timestamps are
  627,565 / 10,503,129 = 0.060 of timing events
  [026/results/mania_v1/metrics.csv, 026/results/acoustics/summary.json,
  026/results/mania_v1/summary.json].
- Chance baselines, computed for this experiment
  ([custom/chance-baselines/](custom/chance-baselines/)): mean per-chart
  AR F1 at 25 ms of the ground truth circularly shifted by 100-1000 ms
  (rhythm kept, audio sync broken) against itself. taiko2_v1 val: 0.2239
  on the 96 per-eval corpus charts, 0.2385 on all 958 val charts.
  mania_v1 val: 0.3712 on the 109 per-eval corpus charts, 0.3386 on all
  1,088 val charts [custom/chance-baselines/chance_baselines.json].
- #017f chance-normalized F1 on its per-eval corpus at step 289,436:
  (0.7784 - 0.2239) / (1 - 0.2239) = 0.7144
  [custom/017f-reference-breakdown/eval_289436/summary.json: chart_mean].
- Window statistics on the train splits (500-bin windows at the sampler's
  cursors): median GT onsets per window 17 (taiko2_v1) vs 21
  (mania_v1); windows with >= 50 onsets 0.05 % vs 3.04 %
  [custom/chance-baselines/window_stats.json].
- Train samples: taiko2_v1 5,292,713 (82,699 steps / epoch at batch 64);
  mania_v1 (all key counts, timing view) 7,874,227 (123,035 steps / epoch)
  [sampler count with 017f/config/data.json, 2026-12-05].

---
<!--
Everything between the two dividers is PRE-RUN. Do not edit it after
the run -- use the amendment rule.
-->
---

## Hypothesis

### Claim

If the #017f recipe is trained on the mania timing view with compute
matched step for step, its chance-normalized AR F1 will be lower than
#017f's on taiko (by >= ~0.02), because mania events follow many audio
sources rather than mostly percussion, and hold releases add targets
whose audio signature is an energy fall instead of an onset.

### Mechanism

The #017f model is almost entirely audio-driven (`no_future_audio` F1
0.000 at step 289,436). On taiko the audio cue is a percussive onset that
a mel front end isolates well. On mania the cue can be a vocal syllable,
a synth lead or a bass note, so the same capacity must cover a wider set
of patterns; where audio is ambiguous the model should lean more on the
rhythm context, visible as a larger `no_context` drop. Releases that
coincide with a press (86 % of releases, per-chart median, #026) inherit
the press onset and should be detected like presses. Isolated releases
(about 6 % of timing events) carry the opposite cue and are expected to
be detected worse and later. Counterpoint: the trunk has about 21.9 M
parameters and mania has 49 % more training samples (7,874,227 vs
5,292,713), so the recipe might transfer without loss.

### Predicted numbers

Raw F1 numbers are inflated on mania by density (chance F1 0.37 vs 0.22
on the per-eval charts), so the verdict uses chance-normalized F1:
`F1n = (F1 - F1_shift) / (1 - F1_shift)`, both terms chart means on the
same charts. All thresholds below are approximate: a result close to a
boundary is judged with the full breakdown, and any such judgement is
recorded as a dated amendment, not a silent reinterpretation.

| Metric | #017f (taiko) | #027 predicted | Use |
|---|---:|---:|---|
| **F1n, full val, eval_289436, tau 0.3** | computed in step 0 of the run script | **0.62-0.70** | **primary** |
| F1n, per-eval corpus, step 289,436 | 0.7144 | 0.62-0.70 | per-eval trend |
| `corpus/gt_cond_cmp/f1_mean`, step 289,436 (raw) | 0.7784 | 0.76-0.81 | report (density-inflated) |
| `frame/mini/τ50/fps_50/binary_f1`, step 289,436 | 0.7410 | 0.70-0.76 | report |
| `frame/f1_τ_50_tol_2`, step 289,436 | 0.8205 | 0.79-0.85 | report (density-inflated) |
| `corpus/gt_cond_cmp/density_ratio_mean`, step 289,436 | 1.1401 | 1.00-1.25 | report |
| `bench/no_future_audio/frame/f1_τ_50_tol_2` | 0.0000 | <= 0.01 | sanity: still audio-driven |
| `bench/no_context` drop vs `bench/normal` | -6.9 % | -8 % to -15 % | mechanism 1 |
| breakdown recall@25, `rollup:press_any` (full val) | -- | 0.83-0.90 | -- |
| recall, chord >= 2 vs chord 1 | -- | chord >= 2 higher by >= ~0.03 | chords are louder |
| recall, `press_with_release` vs `press_any` | -- | within ~0.03 | press dominates |
| recall, `rollup:release_isolated` | -- | 0.35-0.65 | mechanism 2 |
| recall, `composition:release_clean` | -- | 0.25-0.55 | mechanism 2 |
| median signed error of hit clean releases | -- | magnitude >= ~10 ms | releases timed off the fall |
| recall in chart-density bucket 4.5-6 ev/s (taiko vs mania) | 0.8592 (per-eval) | <= taiko - ~0.03 | density-matched |

The #017f per-eval density bucket value is
[custom/017f-reference-breakdown/eval_289436/summary.json:
groups."chart_density:4.5-6".recall_25ms]; the full-val taiko values come
from step 0 of the run script.

### Decision rules (pre-registered, approximate)

- **Verdict on the claim** (full val, eval_289436, tau 0.3, both runs):
  confirmed if mania F1n <= taiko F1n - ~0.02 and the density-matched
  press recall (4.5-6 ev/s bucket) is <= taiko - ~0.02; refuted if mania
  F1n >= taiko F1n; otherwise inconclusive, which calls for a
  data-matched control (train subsampled to 2,490 sets) and a second
  seed. The ~0.02 margin is 4x the #017e / #017f rerun noise of 0.005.
- **Release ladder trigger (step A):** full-val recall(`press_any`) -
  recall(`release_isolated`) >= ~0.15 with non-overlapping 95 % Wilson
  intervals. Step A = same recipe with `event_view: timing_presses`
  (release-only timestamps dropped from targets and context, density
  recomputed). Below the trigger, releases are considered handled.
- **Step B trigger:** step A's press-F1 (recall over press timestamps;
  precision ignoring predictions that land within 25 ms of a release-only
  timestamp) >= baseline press-F1 + ~0.015 with press recall not lower.
  Step B = two output heads (presses / hold starts, releases) on the
  shared trunk; success if press-F1 is within ~0.005 of step A and
  `release_isolated` recall is >= the baseline's. If step A does not
  gain, releases are a coverage problem rather than interference and the
  shared head stays.

## Success criteria

- **Must have:** the run reaches step 289,436 with every per-eval output
  #017f produced (frame metrics, all benchmark modes, train-noaug, the
  per-eval corpus pass in gt and fixed conditioning) plus the timing
  breakdown at every eval; the threshold sweep over all eval checkpoints;
  full-val corpus passes with breakdowns for #027 and for the #017f
  reference.
- **Nice-to-have:** a decisive verdict (confirmed or refuted) and a
  decision on the release ladder.
- **Fails if:** `bench/no_future_audio` frame F1 > 0.05 at the final eval
  (the model is no longer audio-driven, which would point at a pipeline
  error rather than a property of mania), or the run cannot reach step
  289,436.

## Changes from baseline

Baseline: [#017f](../017f-framewise-bce-metrics-rerun/).

- Data: `mania_v1` instead of `taiko2_v1`, all key counts (the timing
  view ignores key count; non-4K charts are 888 of 10,936).
- Event view (new, `data_samplers/event_views.py`):
  `TaikoDetectionSamplerConfig.event_view` (default `auto`: `timing` for
  mania charts, `raw` otherwise, so taiko runs are unchanged). `timing`
  keeps one event per unique ms, then one per unique 5 ms bin.
  `timing_presses` additionally drops release-only timestamps and
  recomputes the density conditioning (step A).
- Feature rows (new): `TaikoDetectionSamplerConfig.feature_rows = [0, 80]`
  slices the mel rows of the 177-row `mel_octopus` features before
  augmentation, so the model input is the same 80-band mel as #017f and
  frequency roll / SpecAug never touch octopus rows.
- Trainer (new optional fields): `eval_every_steps` (20,674, #017f's
  cadence), `stop_after_step` (289,436, #017f's last eval). `epochs` 15 ->
  10 so the cosine schedule length (10 x 123,035 = 1,230,350 steps) is
  within 0.8 % of #017f's (15 x 82,699 = 1,240,485). `metrics.jsonl`
  gains a `train_start` row (samples, steps per epoch, total steps, eval
  interval) and `epoch_frac` on eval / train_end rows, so both the step
  and the epoch axis are recoverable.
- Diagnostics (new): `analysis/timing_breakdown.py`,
  `analysis/timing_breakdown_run.py`, `cli/analyze_timing_breakdown.py`,
  and `training/hooks.TimingBreakdownHook` (enabled by
  `cli/train --timing-breakdown`), writing a per-category breakdown after
  every per-eval corpus pass and logging headline values as
  `corpus/gt_cond_breakdown/*`.
- Inference: `infer.json` uses `MelOctopusSampler` with
  `output_rows [0, 80]` so dataset features are sliced to the mel rows;
  predictor, decoder (threshold 0.3, NMS 3) and builder unchanged.
- Unchanged: model, loss, adapter, augmentations, CLI flags
  (time stretch 0.3 / 1.4, train-noaug 0.05, all benchmarks, compile,
  per-eval corpus config `configs/infer_corpus_per_eval.json`).
- Tests: `tests/test_timing_view.py`, `tests/test_timing_breakdown.py`,
  one added to `tests/test_cli_train.py`.

Not applicable on a mel-only model: the `no_coincidence` benchmark (it
zeroes rows 80 and up) is a no-op, and `no_mel` equals `no_audio`. Both
still run and are reported for completeness. `dc_human`, `oc_human`,
`fixed_cond` metrics (taiko density priors), `don_ratio` and
`streak_fraction_delta` (#026 footnote) are reported but not compared
across modes.

## Run config

- Run name: `exp_027_mania_timing_baseline`
- Config snapshots: [`config/`](./config/)
- Dataset: `mania_v1`, split `train` / `val` (0.9 / 0.1 by
  beatmapset, seed 42): 9,848 / 1,088 charts.
- Script: [`run_027.sh`](./run_027.sh), resumable per step:
  ```bash
  bash osu/taiko2/experiments/027-mania-timing-baseline/run_027.sh      # all steps
  bash osu/taiko2/experiments/027-mania-timing-baseline/run_027.sh 2    # from step 2
  ```
  0. #017f full-val reference: `infer_corpus` on
     `exp_017f.../eval_289436/checkpoint.pt` over all taiko2_v1 val charts
     (tau 0.3), then the breakdown.
  1. Train (the #017f command plus `--timing-breakdown`; resumes from the
     last eval checkpoint if the run exists).
  2. Breakdown trajectory over every per-eval corpus pass (reruns any
     eval whose in-training breakdown failed).
  3. Threshold sweep, all eval checkpoints, tau 0.1-0.7, 10 % of val.
  4. #027 full-val corpus pass at eval_289436, tau 0.3, then the breakdown.

---
<!-- POST-RUN. Do not fill until the run completes. -->
---

## Results summary

{Pending.}

## Visualizations

{Pending.}

## Custom analyses

- [chance-baselines](custom/chance-baselines/) -- pre-run chance F1 and
  window statistics for both datasets.
- [017f-reference-breakdown](custom/017f-reference-breakdown/) -- the
  breakdown run on #017f's per-eval corpus at step 289,436.

## Vs prediction

{Pending.}

## Takeaways

{Pending.}

## Followup questions

{Pending.}
