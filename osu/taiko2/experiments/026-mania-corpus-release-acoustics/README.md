# Experiment 026 -- osu!mania corpus and release acoustics

## Status

`Complete`

## Context

The onset ([#017e](../017e-framewise-bce-regularized/),
[#022b](../022b-dual-channel/)) and typing
([#024d](../024d-typing-ctx64/)) models are to be ported from osu!taiko
to osu!mania. In the planned port the timing model predicts one event per
unique timestamp: chords collapse, and hold presses and hold releases are
both timing events that the timing model does not tell apart. The typing
model then assigns lanes and starts / ends holds.

Two things are unknown before any mania model is trained:

1. **What the mania corpus looks like** next to `taiko2_v1` -- density,
   gaps, chord sizes, hold usage, and how much the timing view compresses
   the lane view.
2. **Whether hold releases are audible.** The timing model in
   [#017d](../017d-framewise-bce-noweight/) was found to be 99 %
   audio-driven (`no_future_audio` F1 = 0.000). If releases carry no
   audio signature, folding them into the timing events adds targets the
   audio cannot predict. The design intent of a release is that it lands
   where sound energy is *released* (a sustained sound ends), which
   predicts a negative energy change at the release rather than an
   onset-like rise.

This experiment builds the first full mania dataset (`mania_v1`) and
answers both questions with corpus analysis. No model is trained.

## Citations

- Taiko reference corpus: `taiko2_v1`, 10,048 charts / 2,490
  beatmapsets / 2,453 songs [taiko2_v1/manifest.json];
  `density_mean` median 4.33, `median_gap_ms` median 185.0
  [analysis/taiko2_v1/summary.json:stats.*.median].
- Prior acoustic corpus analysis on taiko kinds:
  [#023](../023-kind-acoustics/) (D vs K Fisher LDA 0.000105).
- Octopus representation and its contribution to onset detection:
  [#022](../022-octopus-input/), [#022b](../022b-dual-channel/)
  (zeroing octopus costs 0.7 % in #022b).
- Pilot data used to set the predictions below: `mania_tiny`, 20 ranked
  beatmapsets / 78 charts (71 4K, 7 5K) from the 2026-05 archive
  [datasets/raw_mania/tiny_osz/SELECTION.txt], built with `mel_octopus`
  on 2026-11-14. Its `analyze_dataset` output: `density_mean` median
  6.33, `median_gap_ms` median 148.5, lane events per timing event
  1.599 [analysis/mania_tiny/summary.json], per-chart
  `release_on_press_frac` median 0.651 [analysis/mania_tiny/metrics.csv].
  Hold-note share of hit objects over the whole 2026-05 ranked archive:
  160,507 / 828,031 = 0.194 [datasets/raw_mania/inventory_2026-05.json].
  Only corpus statistics of the pilot were inspected before writing the
  predictions; the pilot's acoustic outcomes were not.
- Data source: mirror.nekoha.moe monthly mania archives (ranked, approved
  and loved beatmapsets per month; filtered to `ranked` here).

---
<!--
Everything between the two dividers is PRE-RUN. Do not edit it after
the run -- use the amendment rule.
-->
---

## Hypothesis

### Claim

If hold releases are placed where sound energy is released, then audio
energy around isolated releases falls across the release (energy
`delta50` Cohen's d vs random <= -0.15) without an onset-like rise
(`flux_pos` and `octopus` peak d vs random < 0.2), because a release
marks the end of a sustained sound rather than the start of a new one.

### Mechanism

A hold note in mania asks the player to sustain a key for the length of
a sustained sound -- a held synth, vocal note, or bass tone. Its end is
the moment that sound decays or is cut. Spectral energy should therefore
drop across the release (negative `delta50`) and negative spectral flux
should peak near it. Onset detectors (positive flux, octopus cells,
which fire only on cross-frequency coincident rises) should see nothing
special at a clean release. Releases that coincide with a press inherit
the press's onset signature and are analysed separately so they cannot
mask the effect. Taps and hold starts are onsets and should look like
the taiko onsets the existing models detect.

### Predicted numbers

Corpus (from `analyze_dataset` on `mania_v1`, timing view):

| Metric | taiko2_v1 | Predicted mania_v1 | Notes |
|---|---:|---:|---|
| 4K charts | -- | >= 10,048 | by construction of the selection |
| `density_mean` median (unique timestamps / s) | 4.33 | 5.0 to 7.5 | pilot 6.33 |
| `median_gap_ms` median | 185.0 | 120 to 170 | pilot 148.5 |
| lane events per timing event (corpus) | 1.0 | 1.4 to 1.8 | pilot 1.60 |
| hold starts / notes (corpus) | -- | 0.10 to 0.25 | 2026-05 archive 0.194 |
| per-chart `release_on_press_frac` median | -- | 0.50 to 0.75 | pilot 0.651 |

Acoustics (from `analyze_mania_acoustics`, Cohen's d vs the `random`
group, all signals z-scored per song):

| Metric | Predicted | Notes |
|---|---:|---|
| `tap` `flux_pos` `peak10` d | >= 0.5 | taps are onsets |
| `tap` `octopus` `peak10` d | >= 0.5 | octopus fires on onsets |
| `hold_start` `flux_pos` `peak10` d | >= 0.9 x tap's | holds start on attacks |
| `hold_start` `energy` `delta50` d | > tap's | sound sustains after a hold start |
| `release_on_press` `flux_pos` `peak10` d | within 0.2 of tap's | press dominates |
| `release_clean` `energy` `delta50` d | <= -0.15 | **main claim** |
| `release_clean` `flux_neg` `peak10` d | >= +0.15 | energy falling at the release |
| `release_clean` `flux_pos` `peak10` d | < 0.2 | not an onset |
| `release_clean` `octopus` `peak10` d | < 0.2 | not an onset |
| chart-level `release_clean` `energy` `delta50` below random | >= 0.60 of charts | charts with >= 20 clean releases |
| \|`release_clean` energy `delta50` d\| / `hold_start` `flux_pos` `peak10` d | >= 0.5 | release timing is audio-synced, if more weakly than starts |

## Success criteria

- **Must have:** `mania_v1` built with the `mel_octopus` sampler and
  containing >= 10,048 ranked 4K charts; `analyze_dataset` outputs
  (summary.json, metrics.csv, graphs 01-24 minus star rating) under
  `results/mania_v1/`.
- **Must have:** `results/acoustics/summary.json` covering all 6 groups x
  7 signals x 4 scalars, with >= 50,000 `release_clean` events, plus
  graphs 01-10.
- **Nice-to-have:** the main claim holds (`release_clean` energy
  `delta50` d <= -0.15 and >= 60 % of charts below random).
- **Fails if:** `release_clean` energy `delta50` d > -0.05 -- releases
  show no energy fall beyond chance, i.e. release timing is not tied to
  the audio in the way the claim describes.

## Changes from baseline

No model baseline; first mania data and first mania analysis.

- Parsing: `parsing/mania.py` (new), `parsing/osu.py` split into a
  mode-agnostic reader plus per-mode onset builders, `parsing/osz.py`
  `load_pack(modes=..., key_counts=...)`.
- Domain: `OnsetKind.MANIA_TAP / MANIA_HOLD_START / MANIA_HOLD_END`
  (kind ids 7-9), keyword-only `Onset.column`, `Track.mode` /
  `Track.key_count`, `ChartEntry.mode` / `ChartEntry.key_count`.
- Persistence: optional `columns` (int8) array in `events/*.npz`.
- CLI: `prepare_dataset --mode mania [--key-count K ...]`;
  `analyze_dataset` mania branch (`analysis/mania_stats.py`); new
  `cli/analyze_mania_acoustics.py` (`analysis/mania_acoustics.py`,
  `analysis/mania_acoustics_report.py`).
- Tests: `tests/test_mania.py`, `tests/test_mania_acoustics.py`.

## Run config

- Dataset: `mania_v1` -- ranked beatmapsets drawn in a seeded random
  order (seed 0) until the 4K chart count reaches 10,048; every key count
  of the drawn sets is built. Sampler `mel_octopus` (177 rows).
  **Amendment 2026-12-05:** sets with any hit object after 2,100 s are
  skipped (just above the longest `taiko2_v1` audio, 2,033 s
  [taiko2_v1/manifest.json: max n_frames x 5 ms]), after the first build
  was killed by the out-of-memory handler on a 1,800 s track. This
  dropped one set (2378534, 4,057.6 s); the selection is 3,215 sets /
  10,050 4K charts [datasets/raw_mania/selection.json]. Feature
  extraction was made memory-bounded with bit-identical output (see the
  ARCHITECTURE.md addendum of the same date).
  **Amendment 2026-12-05 (2):** the first complete build had 10,016 4K
  charts [datasets/mania_v1/manifest.json, first build]: 11 sets were
  skipped because their audio filename differs in letter case from the
  archive entry, and set 92190 has no backing track (`AudioFilename:
  virtual`). The audio lookup now falls back to a case-insensitive match;
  8 charts whose difficulty name clashed within their set shared an events
  file and now get unique ids. Expected 4K charts: 10,050 - 2 = 10,048.
- Steps (the full script is kept outside git with the downloader):
  ```bash
  # 1. download + extract + status + selection  (about 76 GB network)
  osu/taiko2/.venv/bin/python osu/taiko2/datasets/raw_mania/download_mania.py
  # 2. build  (about 3 s per beatmapset audio)
  osu/taiko2/.venv/bin/python -m osu.taiko2.cli.prepare_dataset \
      --name mania_v1 --mode mania --audio-sampler mel_octopus \
      --charts-dir osu/taiko2/datasets/raw_mania/selected
  # 3. corpus statistics
  osu/taiko2/.venv/bin/python -m osu.taiko2.cli.analyze_dataset \
      --dataset mania_v1 \
      --out-dir osu/taiko2/experiments/026-mania-corpus-release-acoustics/results
  # 4. acoustics
  osu/taiko2/.venv/bin/python -m osu.taiko2.cli.analyze_mania_acoustics \
      --dataset mania_v1 \
      --output osu/taiko2/experiments/026-mania-corpus-release-acoustics/results/acoustics
  ```

---
<!-- POST-RUN. Do not fill until the run completes. -->
---

## Results summary

Both analyses ran over the full dataset with zero errors: 10,936 charts /
3,220 audio files [results/acoustics/summary.json: n_charts, n_audio_files, errors].

### Corpus (timing view unless stated)

| Metric | taiko2_v1 | mania_v1 | Source |
|---|---:|---:|---|
| charts | 10,048 | 10,936 | [results/mania_v1/summary.json: n_charts] |
| 4K / 7K / 6K / 5K / 8K charts | -- | 10,048 / 517 / 148 / 141 / 47 | [results/mania_v1/summary.json: mania.charts_by_key_count] |
| `density_mean` median | 4.33 | 5.791 | [results/mania_v1/summary.json: stats.density_mean.median] |
| `median_gap_ms` median | 185.0 | 158.0 | [results/mania_v1/summary.json: stats.median_gap_ms.median] |
| `duration_s` median | -- | 121.23 | [results/mania_v1/summary.json: stats.duration_s.median] |
| lane events / timing events | 1.0 | 17,271,220 / 10,503,129 = 1.6444 | [results/mania_v1/summary.json: mania.n_lane_events, n_timing_events, lane_events_per_timing_event] |
| taps / hold starts / hold ends | -- | 11,524,992 / 2,873,114 / 2,873,114 | [results/mania_v1/summary.json: mania.kind_totals] |
| hold starts / notes | -- | 2,873,114 / (11,524,992 + 2,873,114) = 0.1995 | [results/mania_v1/summary.json: mania.kind_totals] |
| per-chart `release_on_press_frac` median | -- | 0.8621 (4K only: 0.8584) | [results/mania_v1/metrics.csv] |
| per-chart `hold_fraction` median | -- | 0.1459; 855 charts without holds | [results/mania_v1/metrics.csv] |
| chord size 1 / 2 / 3 / 4 (share of timing events) | 1 / 0 / 0 / 0 | 0.62257 / 0.30367 / 0.06714 / 0.00599 | [results/mania_v1/summary.json: mania.chord_size_fractions] |
| 4K lane press shares | -- | 0.24628 / 0.25362 / 0.25403 / 0.24607 | [results/mania_v1/summary.json: mania.column_press_fractions.4] |
| hold length median (p10, p90) ms | -- | 171 (77, 448) | [results/mania_v1/summary.json: mania.hold_len_ms] |

### Acoustic groups

Events whose +-200 ms window fits inside the audio [results/acoustics/summary.json: groups.*.n_events, n_charts]:

| Group | Events | Charts |
|---|---:|---:|
| tap | 6,927,612 | 10,899 |
| hold_start | 1,219,822 | 10,077 |
| release_on_press | 1,722,367 | 9,998 |
| release_isolated | 627,565 | 8,960 |
| release_clean | 360,343 | 8,893 |
| random | 10,502,045 | 10,936 |

Isolated-release timestamps are 627,565 / 10,503,129 = 0.060 of all timing
events (numerator excludes edge windows, so this is a slight undercount)
[results/acoustics/summary.json: groups.release_isolated.n_events; results/mania_v1/summary.json: mania.n_timing_events].

### Cohen's d vs random

All values [results/acoustics/summary.json: groups.<group>.signals.<signal>.<scalar>.d_vs_random].

| Signal . scalar | tap | hold_start | release_on_press | release_isolated | release_clean |
|---|---:|---:|---:|---:|---:|
| energy . level | 0.064 | -0.015 | 0.093 | 0.103 | -0.046 |
| energy . peak10 | 0.165 | 0.135 | 0.197 | 0.083 | -0.069 |
| energy . delta50 | 0.542 | 0.828 | 0.682 | -0.456 | **-0.510** |
| energy . delta100 | 0.325 | 0.617 | 0.417 | -0.441 | -0.646 |
| flux_pos . level | 0.532 | 0.766 | 0.637 | -0.348 | -0.343 |
| flux_pos . peak10 | 0.580 | 0.803 | 0.696 | -0.433 | -0.461 |
| flux_pos . delta50 | 0.521 | 0.597 | 0.648 | -0.087 | 0.041 |
| flux_neg . level | -0.378 | -0.552 | -0.510 | 0.154 | 0.072 |
| flux_neg . peak10 | -0.249 | -0.378 | -0.402 | 0.089 | -0.008 |
| flux_neg . delta50 | -0.397 | -0.401 | -0.328 | -0.021 | -0.129 |
| octopus . level | -0.114 | -0.055 | -0.159 | -0.105 | -0.183 |
| octopus . peak10 | -0.223 | -0.147 | -0.305 | -0.205 | -0.375 |
| octopus . delta50 | 0.480 | 0.745 | 0.631 | -0.327 | -0.292 |
| octopus . delta100 | 0.236 | 0.475 | 0.408 | -0.337 | -0.428 |

### Chart level (charts with >= 20 events of the group)

Share of charts whose median energy `delta50` lies below the random group's
[results/acoustics/summary.json: chart_level_vs_random.<group>__energy__delta50]:

| Group | Charts | Below random | Median diff (z) |
|---|---:|---:|---:|
| tap | 10,828 | 0.0042 | +0.2215 |
| hold_start | 8,212 | 0.0012 | +0.3566 |
| release_on_press | 8,877 | 0.0056 | +0.2484 |
| release_isolated | 3,722 | 0.8974 | -0.1189 |
| release_clean | 3,310 | 0.8776 | -0.1173 |

### Mean curve peaks (z, offset relative to the event)

[results/acoustics/curves.npz: curve_mean, offsets_ms]

| Group | energy max | flux_pos max | flux_neg max | octopus max |
|---|---|---|---|---|
| tap | +0.427 @ +35 ms | +1.051 @ +10 ms | +0.768 @ +60 ms | +0.912 @ +40 ms |
| hold_start | +0.476 @ +35 ms | +1.510 @ +10 ms | +0.821 @ +60 ms | +1.206 @ +40 ms |
| release_on_press | +0.468 @ +35 ms | +1.177 @ +10 ms | +0.878 @ +60 ms | +0.967 @ +40 ms |
| release_clean | +0.303 @ -55 ms | +0.634 @ +100 ms | +0.411 @ -25 ms | +0.398 @ +125 ms |
| random | +0.140 (flat) | +0.022 (flat) | +0.030 (flat) | +0.008 (flat) |

`release_clean` energy falls from +0.303 at -55 ms to its minimum -0.105 at
+75 ms, below the random level of +0.140 [results/acoustics/curves.npz].

## Visualizations

Corpus graphs (`results/mania_v1/graphs/`):

![Chord sizes](results/mania_v1/graphs/19_chord_size.png)
*Lane onsets per timing event; 62 % of timing events are single notes, 30 % two-note chords.*

![4K lane usage](results/mania_v1/graphs/20_column_usage_4k.png)
*4K press share per lane; the four lanes are within 0.008 of uniform.*

![Hold length](results/mania_v1/graphs/21_hold_length.png)
*Hold-length distribution; median 171 ms, long right tail.*

![Hold fraction](results/mania_v1/graphs/22_hold_fraction.png)
*Per-chart share of notes that are holds; median 0.146.*

![Lane per timing event](results/mania_v1/graphs/23_lane_per_timing_event.png)
*Per-chart compression of the lane view into the timing view.*

![Release on press](results/mania_v1/graphs/24_release_on_press.png)
*Per-chart share of releases landing within 10 ms of a press; median 0.862.*

![Density](results/mania_v1/graphs/03_density_mean.png)
*Unique timestamps per second per chart (median 5.79 vs 4.33 for taiko2_v1).*

![Gap histogram](results/mania_v1/graphs/11_gap_ms_hist.png)
*Inter-timing-event gaps over the corpus.*

Acoustic graphs (`results/acoustics/graphs/`):

![Curves grid](results/acoustics/graphs/01_curves_grid.png)
*Mean z-scored signal around each event group, all seven signals.*

![Energy curve](results/acoustics/graphs/02_curve_energy.png)
*Energy: onsets rise after the event; clean releases fall from a bump at -55 ms into a dip below random at +75 ms.*

![Positive flux](results/acoustics/graphs/03_curve_flux_pos.png)
*Positive flux peaks at +10 ms for onsets; clean releases sit below random at 0 and show the next press near +100 ms.*

![Negative flux](results/acoustics/graphs/04_curve_flux_neg.png)
*Negative flux at clean releases peaks at -25 ms, outside the +-10 ms `peak10` window.*

![Octopus curve](results/acoustics/graphs/05_curve_octopus.png)
*Octopus peaks at +40 ms after onsets, which places its `peak10` window on the pre-peak trough.*

![Energy delta50 histogram](results/acoustics/graphs/06_energy_delta50_hist.png)
*Distribution of energy `delta50` per group; clean releases shift left of random.*

![Effect sizes](results/acoustics/graphs/07_effect_sizes.png)
*Cohen's d vs random for every group x signal x scalar.*

![Mel map](results/acoustics/graphs/08_mel_map_vs_random.png)
*Mean mel spectrogram around each group minus random.*

![Octopus map](results/acoustics/graphs/09_octopus_map_vs_random.png)
*Mean octopus cells around each group minus random.*

![Chart-level release delta](results/acoustics/graphs/10_chart_release_delta.png)
*Per-chart median energy `delta50` of clean releases minus random; 87.8 % of charts below zero.*

## Vs prediction

- **4K charts:** predicted >= 10,048 -> 10,048 [results/mania_v1/summary.json: mania.charts_by_key_count.4] -> **match**
- **`density_mean` median:** predicted 5.0-7.5 -> 5.791 -> **match**
- **`median_gap_ms` median:** predicted 120-170 -> 158.0 -> **match**
- **lane / timing events:** predicted 1.4-1.8 -> 1.6444 -> **match**
- **hold starts / notes:** predicted 0.10-0.25 -> 0.1995 -> **match**
- **`release_on_press_frac` median:** predicted 0.50-0.75 -> 0.8621 -> **miss** (higher; pilot 0.651 came from 78 charts)
- **`tap` `flux_pos` `peak10` d:** predicted >= 0.5 -> 0.580 -> **match**
- **`tap` `octopus` `peak10` d:** predicted >= 0.5 -> -0.223 -> **wrong direction** (octopus peaks at +40 ms, outside the +-10 ms window; `octopus` `delta50` d = 0.480)
- **`hold_start` `flux_pos` `peak10` d:** predicted >= 0.9 x 0.580 = 0.522 -> 0.803 -> **beat**
- **`hold_start` energy `delta50` d:** predicted > 0.542 -> 0.828 -> **match**
- **`release_on_press` `flux_pos` `peak10` d:** predicted within 0.2 of 0.580 -> 0.696 (diff 0.116) -> **match**
- **`release_clean` energy `delta50` d (main claim):** predicted <= -0.15 -> -0.510 -> **beat**
- **`release_clean` `flux_neg` `peak10` d:** predicted >= +0.15 -> -0.008 -> **miss** (negative flux peaks at -25 ms)
- **`release_clean` `flux_pos` `peak10` d:** predicted < 0.2 -> -0.461 -> **match**
- **`release_clean` `octopus` `peak10` d:** predicted < 0.2 -> -0.375 -> **match**
- **chart-level `release_clean` below random:** predicted >= 0.60 -> 0.8776 of 3,310 charts -> **beat**
- **\|release_clean energy d\| / hold_start flux_pos d:** predicted >= 0.5 -> 0.510 / 0.803 = 0.635 -> **match**

Success criteria: both must-haves met (>= 10,048 4K charts; 360,343 >= 50,000
clean releases, all 6 groups x 7 signals x 4 scalars, graphs 01-10); the
nice-to-have holds (d = -0.510, 87.8 % of charts below random); the failure
condition (d > -0.05) did not occur. The hypothesis is **confirmed**, with
one deviation from the stated mechanism: the energy fall at clean releases
is a level transition into a quieter-than-random region, not a sharp
negative-flux transient at the release timestamp.

## Takeaways

- **Clean hold releases are audio-synced.** Energy `delta50` d = -0.510 and
  `delta100` d = -0.646 for `release_clean` [results/acoustics/summary.json], with 87.8 % of charts
  below random [results/acoustics/summary.json: chart_level_vs_random.release_clean__energy__delta50].
  The magnitude is 0.635 of the hold-start onset effect. Folding releases
  into timing events does not add audio-blind targets the way
  [#017d](../017d-framewise-bce-noweight/)'s finding would have made
  costly.
- **Releases are mostly not a separate timing problem.** 86 % of releases
  (per-chart median) land within 10 ms of a press [results/mania_v1/metrics.csv],
  and isolated release timestamps are about 6 % of timing events
  (627,565 / 10,503,129). The timing model sees mostly onsets; the release
  signature it must learn for the remaining 6 % is a falling energy level
  rather than an onset.
- **The release fall is gradual and early.** `release_clean` energy peaks
  at -55 ms, negative flux at -25 ms, and energy bottoms at +75 ms [results/acoustics/curves.npz].
  Onset signals peak after the event (`flux_pos` +10 ms), so relative to
  onset alignment the decay starts roughly 35 ms before the release mark.
  `peak10` (+-10 ms) was too narrow to see either the negative-flux peak
  or the octopus peak.
- **Octopus lags events by about 40 ms in the `mel_octopus` features.**
  Tap / hold-start / release-on-press octopus curves all peak at +40 ms
  while `flux_pos` peaks at +10 ms [results/acoustics/curves.npz]. This is relevant to the octopus
  channel used in [#022](../022-octopus-input/) and
  [#022b](../022b-dual-channel/): a model must look about 8 frames ahead
  to use it.
- **Mania timing is denser and more chord-heavy than taiko.** `density_mean`
  median 5.79 vs 4.33, `median_gap_ms` 158 vs 185 [results/mania_v1/summary.json; analysis/taiko2_v1/summary.json],
  and 38 % of timing events are chords [results/mania_v1/summary.json: mania.chord_size_fractions].
  The typing model has to emit sets of lanes, not one class per event.
- **4K lanes are balanced.** All four within 0.008 of 0.25
  [results/mania_v1/summary.json: mania.column_press_fractions.4]; no lane prior is needed.
- **Pre-existing analyzer bug, not fixed here.** `streak_event_fraction`
  exceeds 1 in 7,428 mania charts (max 1.3881) [results/mania_v1/metrics.csv],
  and in taiko2_v1 too (max 1.339), because adjacent streaks share their
  boundary event and both count it. Graph 18 and the streak-fraction
  statistic should not be read as fractions until fixed.

## Followup questions

- Does a `peak` scalar with an asymmetric window (for example -50..+50 ms)
  show the clean-release negative-flux peak at -25 ms as a significant
  effect?
- Is the +40 ms octopus lag a property of the group-delay compensation in
  the octopus filterbank, and does shifting the channel by 8 frames
  change [#022b](../022b-dual-channel/)'s octopus contribution?
- How does a [#017e](../017e-framewise-bce-regularized/)-style timing
  model trained on `mania_v1` score on clean releases separately from
  presses, given their weaker (d -0.51 vs +0.80) audio signature?
- Typing head design: chord-set prediction (multi-label over lanes) vs a
  per-lane head, given 62 / 30 / 7 % chord sizes 1 / 2 / 3.
