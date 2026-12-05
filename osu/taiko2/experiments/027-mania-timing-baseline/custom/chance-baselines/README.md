# Chance baselines and window statistics (pre-run)

Computed 2026-12-05 before the #027 run, to set the predicted numbers.

- `chance_baselines.json` -- per dataset (taiko2_v1, mania_v1), on the
  val split (0.9 / 0.1 by beatmapset, seed 42) with the sampler's default
  event view (mania collapsed to one event per unique timestamp):
  - `shift_f1_mean`: mean per-chart AR F1 at 25 ms (nearest-neighbour
    rule of `gt_match_metrics`) of the ground truth circularly shifted by
    a random 100-1000 ms (either sign, seeded by crc32 of the chart id)
    against the unshifted ground truth. Keeps the rhythm, breaks the
    audio sync.
  - `poisson_f1_mean`: same with uniformly random times at the chart's
    onset count over its span.
  - `full_val` = every val chart; `per_eval_subset` = the 10 % (seed 42)
    the per-eval corpus pass uses.
  The same functions (`analysis/timing_breakdown._chance_f1`) produce the
  `shift_f1` / `poisson_f1` fields of every breakdown summary, so these
  values reproduce exactly there.
- `window_stats.json` -- train split, at the sampler's cursor grid with
  the #017f data config: GT positive rate (unique event bins / feature
  frames), median GT onsets in the 500-bin future window (capped at the
  adapter's 100), fraction of windows with >= 50 and with >= 100 onsets.
