# Experiment 026 -- osu!mania corpus and release acoustics · Architecture

> **This document is self-contained.** It describes everything needed to
> reproduce the experiment from scratch: data acquisition, parsing, audio
> features, event encoding, corpus statistics and the acoustic analysis.
> No model is trained.

---

## Task

Build an osu!mania dataset whose 4K chart count matches a 10,048-chart
reference corpus, then measure (1) corpus statistics of the charts and
(2) per-song-normalized audio signals in a +-200 ms window around six
groups of timestamps: taps, hold starts, releases that coincide with a
press, isolated releases, clean releases, and uniformly random times.

## Data acquisition

| Param | Value |
|---|---|
| Source | mirror.nekoha.moe, `GET /api/archive` (list) and `GET /api/archive/{YYYY}/{MM}/mania` (one zip per month of every ranked, approved and loved mania beatmapset ranked that month, UTC) |
| Months | every mania month the listing returns (165 months, 76.0 GB, 8,904 beatmapsets on 2026-11-14) |
| Status filter | `GET /api/beatmapset/{id}` per set; keep `status == "ranked"` only |
| Status lookup rate | 5 requests / s |
| Download | HTTP Range resume; zip deleted after its `.osz` members are extracted |
| Selection pool | ranked sets with >= 1 chart that parses as mania with key count 4 (parser below) |
| Selection order | Python `random.Random(0).shuffle` over the pool sorted by integer set id |
| Selection stop | take sets in that order until the summed 4K chart count >= 10,048 |
| Charts built | every mania chart of every selected set, all key counts |

## Parsing (.osu, mania)

| Field | Rule |
|---|---|
| Mode | `[General] Mode: 3`; any other mode is skipped |
| Key count K | `round([Difficulty] CircleSize)`; missing or < 1 -> chart skipped |
| Lane | `clamp(floor(x * K / 512), 0, K - 1)` with `x` the first hit-object field |
| Tap | hit object without type bit 128 -> one onset `MANIA_TAP` at `time` |
| Hold | type bit 128, `endTime` = integer before the first `:` of field 6; if `endTime > time`: onsets `MANIA_HOLD_START` at `time` and `MANIA_HOLD_END` at `endTime`, same lane; otherwise a `MANIA_TAP` |
| Order | sort by (time, lane, kind) with `HOLD_END` before `TAP` / `HOLD_START` at the same ms and lane |
| Audio | `[General] AudioFilename`; chart skipped if empty |
| Density | per-second bucket statistics over **unique onset times** (chords and same-ms press/release count once): `mean = n_unique / (last - first) s`; peak = max count in 1 s buckets; std over non-empty buckets |

## Audio features

One feature matrix per distinct audio file, shared by every chart of the
set. Mono, resampled to 22,000 Hz.

### Log-mel (rows 0-79)

| Param | Value |
|---|---|
| Transform | torchaudio `MelSpectrogram` -> `AmplitudeToDB(stype="power", top_db=80)` |
| n_fft | 2048 |
| Hop | 110 samples = 5.000 ms (200 frames / s), centered frames |
| Mel bands | 80, 20-8,000 Hz, power 2.0 |

### Octopus gradient (rows 80-176)

| Step | Value |
|---|---|
| Filterbank | 128 gammatone channels, ERB-spaced 50-8,000 Hz (Q 9.26449, min bandwidth 24.7 Hz, bandwidth coefficient 1.019), order 4; scipy IIR gammatone for centre frequencies >= 220 Hz, 25 ms FIR impulse response below |
| Envelope | full-wave rectify, max-pool to 1 ms frames |
| Onset function | `max(0, log(E[t] + 1e-10) - log(E[t-3] + 1e-10))` per channel |
| Group delay | each channel shifted later by `round(max_delay - delay_c)` ms, `delay_c = (order - 1) / (2 pi * 1.019 * ERB(cf))`, `ERB(cf) = ((cf / 9.26449)^4 + 24.7^4)^(1/4)` |
| Peaks | per channel: above its 90th percentile AND a local maximum; dilated by +-1 frame (1.5 ms sync window), clipped to 1 |
| Cells | 97 cells: windows of 32 consecutive channels, stride 1 |
| Cell value | `(active_channels / 32) ^ 1.5 * sum(onset function over the 32 channels)` |
| Normalization | each cell divided by its 99.5th percentile, clipped to [0, 1] |
| Frame rate | max-pooled 1 ms -> 5 ms, truncated / zero-padded to the mel frame count |

Stored as float16, shape (177, T).

### Event encoding

| Param | Value |
|---|---|
| Bin | `floor(time_ms / 5)` (5.000 ms, 200 bins / s) |
| Stored arrays | `bins` int32, `times_ms` int32, `kind_ids` uint8, `columns` int8 (lane) |

| kind_id | Kind |
|---|---|
| 7 | MANIA_TAP |
| 8 | MANIA_HOLD_START |
| 9 | MANIA_HOLD_END |

## Corpus statistics

Per chart, over the **timing view** (sorted unique onset times):

- inter-onset gaps (ms, gaps > 0): median, min, max, p95; breaks > 1 s;
  same-gap streaks (consecutive gaps within 5 % of the run's first gap,
  length >= 2): longest, mean length, fraction of events in streaks;
  per-second density profile over the first 300 s.

Per chart, over the **lane view** (all onsets):

- counts of taps, hold starts, hold ends; notes = taps + hold starts;
  `hold_fraction = hold starts / notes`;
  `lane_events_per_timing_event = onsets / unique times`;
- chord sizes: number of presses (taps + hold starts) at each unique press
  time; fractions for sizes 1, 2, 3, >= 4; mean chord size;
- per-lane press fractions `col_frac_c`;
- hold lengths (each HOLD_START paired with the next HOLD_END on its lane):
  median and p90;
- `release_on_press_frac`: fraction of releases within 10 ms of any press
  on any lane.

Corpus aggregates: per-key-count chart counts, kind totals, corpus-wide
lane / timing ratio, chord size distribution, per-key-count lane usage,
hold length median / p10 / p90.

## Acoustic analysis

### Event groups (per chart, in ms)

Let `P` = unique press times (taps + hold starts), `S` = unique hold-start
times, `R` = unique release times. `near(a, B, tol)` = some `b` in `B` has
`|a - b| <= tol`.

| Group | Definition |
|---|---|
| tap | `p` in `P`, `p` not in `S`, not `near(p, R, 10)` |
| hold_start | `p` in `P`, `p` in `S`, not `near(p, R, 10)` |
| release_on_press | `r` in `R`, `near(r, P, 10)` |
| release_isolated | `r` in `R`, not `near(r, P, 10)` |
| release_clean | `r` in `R`, not `near(r, P, 75)` (a subset of release_isolated) |
| random | `n` = number of unique onset times; `n` integers uniform on [first onset, last onset] ms, `random.Random(crc32(chart_id))`, sorted |

Event frame = `floor(ms / 5)`. Events whose window [frame - 40,
frame + 40] leaves the feature matrix are dropped.

### Signals (per audio file, each z-scored over all frames of the file)

| Signal | Definition (mel in dB, rows 0-79) |
|---|---|
| energy | mean over 80 bands |
| energy_low | mean over bands 0-25 |
| energy_mid | mean over bands 26-51 |
| energy_high | mean over bands 52-79 |
| flux_pos | mean over bands of `max(0, mel[t] - mel[t-1])` (first frame diff 0) |
| flux_neg | mean over bands of `max(0, mel[t-1] - mel[t])` |
| octopus | mean over the 97 octopus rows |

z-score: `(x - mean(x)) / std(x)`; a constant signal becomes 0.

### Per-event scalars (per signal, window index c = event frame)

| Scalar | Definition |
|---|---|
| level | `x[c]` |
| peak10 | `max(x[c-2 .. c+2])` (+-10 ms) |
| delta50 | `mean(x[c+1 .. c+10]) - mean(x[c-10 .. c-1])` |
| delta100 | `mean(x[c+1 .. c+20]) - mean(x[c-20 .. c-1])` |

### Accumulation (streaming over the corpus)

Per group g, signal s, offset o in [-40, 40] frames: sum and sum of
squares of the window values (mean curve and SEM). Per group and feature
row (80 mel rows each minus that band's song mean in dB, plus 97 raw
octopus rows) and offset: sum (spectral maps). Per group, signal and
scalar: count, sum, sum of squares, and a 240-bin histogram over
[-6, 6] (values clipped into range). Medians are read from the histogram
(resolution 0.05).

Effect size vs random: Cohen's d, `(m_g - m_random) / sqrt((sd_g^2 +
sd_random^2) / 2)`, pooled over all events.

Chart-level comparison: for each chart with >= 20 events in both the
group and random, `mean_group(scalar) - mean_random(scalar)`; reported as
the median difference and the fraction of charts below / above zero.

### Outputs

| File | Content |
|---|---|
| summary.json | config; per group: n_events, n_charts; per signal and scalar: mean, std, median, d_vs_random; per signal: offset and value of the largest mean-curve deviation from random; chart-level comparisons |
| curves.npz | `curve_mean`, `curve_sem` (6 x 7 x 81), `spectral_map_mean` (6 x 177 x 81), counts, scalar histograms |
| per_chart.csv | chart_id; `n_{group}`; `{group}__{signal}__{peak10 / delta50}` means |
| graphs | 01 all curves; 02-05 energy / flux_pos / flux_neg / octopus curves with SEM; 06 energy delta50 distributions; 07 Cohen's d heatmaps (peak10, delta50); 08 mel and 09 octopus maps (group minus random) for tap, hold_start, release_isolated, release_clean; 10 chart-level release_clean energy delta50 minus random |

Execution: one task per audio file (features loaded once for all its
charts), 8 worker processes, partial sums merged in the parent.

## Environment

Python 3.13 (uv-managed venv), torch / torchaudio for mel, scipy for the
gammatone filterbank, numpy, matplotlib, tqdm. Linux (CachyOS), CPU only.

---

## Addendum 2026-12-05 -- length cap and memory-bounded feature extraction

The first build attempt was killed by the out-of-memory handler on a
1,800 s track: the log-mel step peaked at about +6.1 GB (full-length
complex STFT) and the octopus step at about +7.4 GB (concurrent
full-length float64 filter outputs plus seven (128, T) float32 arrays at
1 ms frames).

### Selection

| Param | Value |
|---|---|
| Length cap | skip a set if any of its mania charts has a hit object later than 2,100 s |
| Cap position | applied while walking the seeded order; the shuffle still runs over the uncapped pool, so the order of the remaining sets is unchanged |
| Effect | 1 set skipped (2378534, last hit object at 4,057.6 s); selection 3,215 sets, 10,050 4K charts |

All other selection parameters are unchanged.

### Feature extraction (values unchanged, bit-identical)

- **Log-mel:** the power spectrogram is computed in chunks of 24,000
  frames from the waveform reflect-padded by 1,024 samples per side
  (exactly the padding of a centered STFT), each chunk with an
  uncentered STFT, and written into one full-length (1025, T) float32
  buffer. The mel projection and the dB conversion with top_db = 80 then
  run once on the full buffer. Per-frame FFT values do not depend on the
  chunk; the mel projection is a matrix product whose rounding does
  depend on its input shape, which is why it is not chunked.
- **Octopus:** the gammatone filterbank runs at most
  `floor(2 GiB / (2.5 * 8 bytes * n_samples))` channel filters at once
  (at most 8; 8 for audio up to about 610 s); rectification is in place.
  The onset function, group-delay shift, peak picking (per channel) and
  the cumulative sums over channels reuse buffers so at most three
  (128, T) arrays are alive at once.
- Equivalence against the previous implementation was checked on two
  songs (156 s and 1,801 s, `np.array_equal` on the float32 outputs) and
  is enforced by unit tests that keep the previous implementation as a
  reference.
- Build loop: beatmapsets are parsed one at a time while building
  instead of all being held in memory first (about 1.7 GB for the
  selection).

Measured peak for the 1,801 s track, full mel + octopus sampler: 4.30 GB
process RSS, of which 1.64 GB is the decoded audio.

## Addendum 2026-12-05 (2) -- audio lookup and chart ids

The first complete build held 10,016 4K charts instead of the 10,050
selected, and 8 chart ids appeared twice.

- **Audio lookup:** `AudioFilename` is matched against the archive's
  entries exactly first, then case-insensitively if exactly one entry
  matches (osu! resolves the name case-insensitively). 11 selected sets
  named their audio with different letter case than the archive and had
  been skipped.
- **Unbuildable set:** set 92190 (2 4K charts) has `AudioFilename: virtual`
  and no backing track (keysound samples only); it is skipped by the build.
  Expected 4K charts after both changes: 10,050 - 2 = 10,048.
- **Chart ids:** `"{set id} [{difficulty name}]"`. When two charts of one
  set share a difficulty name, each of them gets ` #{beatmap id}` appended
  (or ` #{n}`, its 1-based position among the clashing charts, when beatmap
  ids are missing or equal). Previously both charts wrote one events file.

