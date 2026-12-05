# Experiment 027 -- osu!mania timing baseline -- Architecture

> **This document is self-contained.** It describes everything needed to
> reproduce the experiment from scratch: data pipeline, model, loss,
> training schedule, every evaluation pass (validation, train-noaug,
> benchmarks, AR corpus, timing breakdown), every metric definition,
> post-run passes, artifacts and environment. No cross-references to
> other experiments, other documents, or external URLs. Links and
> citations belong in `README.md`.

---

## Task

Predict a per-bin activation map over 500 future-time bins (2.5 s at
5 ms/bin) given the current cursor position, 500 bins of past audio,
500 bins of future audio, and up to 128 past timing events, on
osu!mania charts. A timing event is a unique timestamp at which at least
one lane has a tap, a hold start or a hold release; chords and a release
coinciding with a press in the same millisecond are one event. Each bin
is independently classified as event-present (1) or event-absent (0) in
a single forward pass. No STOP class, no lanes, no event kinds.

## Inputs

| Name | Shape | Dtype | Description |
|---|---|---|---|
| mel | (B, 80, 1000) | float32 | Log-mel spectrogram; 80 bands, 1000 time frames at 5 ms/frame (500 past + 500 future). Frame 500 is the cursor. |
| event_offsets | (B, 128) | int64 | Last 128 timing-event bin positions relative to the cursor (<= 0 = past). Real events are right-aligned (newest in slot 127); padding slots hold 0. |
| event_mask | (B, 128) | bool | True = padding, False = real event. |
| conditioning | (B, 3) | float32 | [density_mean, density_peak, density_std] of the chart's timing events. |

## Outputs

| Name | Shape | Dtype | Description |
|---|---|---|---|
| logits | (B, 500) | float32 | Raw pre-sigmoid logits; one per future-time bin (offset 0..499 from the cursor). |
| confidence_map | (B, 500) | float32 | sigmoid(logits), detached. Values in [0, 1]. |

---

## Data pipeline

### Audio preprocessing

Features on disk have 177 rows: rows 0-79 are the log-mel spectrogram
below, rows 80-176 are 97 cross-frequency coincidence ("octopus") cells.
Only rows 0-79 are used. In training the sampler slices `[0, 80)` from
the memory-mapped array before any augmentation, so every augmentation
sees exactly 80 rows and the octopus rows never reach the model. In
inference the same slice is applied when the per-chart feature file is
loaded.

| Param | Value |
|---|---|
| Sample rate | 22 000 Hz, mono |
| FFT size | 2048 samples |
| Hop length | 110 samples = 5.000 ms/frame |
| Mel bands | 80 (rows 0-79 of the 177-row feature array) |
| Frequency range | 20 Hz - 8 000 Hz |
| Power spectrum | power=2.0 |
| Amplitude to dB | top_db=80 |
| On-disk dtype | float16, shape (177, T) |
| Served dtype | float32 |

One feature frame equals one event bin (5 ms), so frame index and bin
index are interchangeable.

### Chart encoding (osu!mania)

| Param | Value |
|---|---|
| Key count K | round(CircleSize) |
| Lane of a hit object | clamp(floor(x * K / 512), 0, K - 1) |
| Tap | hit object without hold flag; one onset (kind 7) at its time |
| Hold | hold flag (type bit 128); start onset (kind 8) at its time, release onset (kind 9) at the integer before ':' in field 6 |
| Zero-length hold | stored as a tap |
| Stored order | (time, lane, kind), release before press at equal time and lane |

Stored kind codes: 0 DON, 1 KA, 2 BIG_DON, 3 BIG_KA, 4 DRUMROLL,
5 SPINNER, 6 UNKNOWN, 7 MANIA_TAP, 8 MANIA_HOLD_START,
9 MANIA_HOLD_END. Every stored onset also carries its lane (int8).

### Event encoding (timing view)

| Param | Value |
|---|---|
| Bin duration | 5.000 ms |
| Grid rate | 200 bins/second |
| Bin index formula | floor(time_ms / bin_ms) |
| Collapse step 1 | stable sort by time; keep one event per unique time_ms (first stored onset's kind) |
| Collapse step 2 | keep one event per unique bin (first by time) |
| Lanes and kinds | discarded by the model (only bin offsets are used) |

Releases are kept: a timestamp consisting only of hold releases is a
timing event like any other. The density conditioning per chart is
computed on the collapsed events: duration = (last - first event time)
/ 1000 s; mean = events / duration; per-second buckets
floor((t - first) / 1000) give peak (max bucket count) and std
(population std over non-empty buckets); values rounded to 3 decimals.

The ground-truth chart used by every inference-time comparison
(per-eval corpus pass, threshold sweep, full-val passes, timing
breakdown) is this same collapsed timing view, with the density above.

### Sample construction

| Param | Value |
|---|---|
| Past audio bins (A_BINS) | 500 |
| Future audio bins (B_BINS) | 500 |
| Past events (C_EVENTS) | 128 |
| Future events (D_EVENTS) | 100 |
| Min cursor bin | 6000 |
| Allowed overlap forward | 0 |
| Allowed overlap backward | 0 |
| Subsample | 1 |

One sample per (chart, event index i), i = 0..N. Cursor: i = 0 ->
max(0, first event bin - 500); 1 <= i <= N - 1 -> bin of event i - 1;
i = N -> bin of the last event. Samples with cursor < 6000 (30 s) are
dropped. Audio outside the feature array is zero-padded. Past events
are events i - 128 .. i - 1 (by index; the newest sits at offset 0 for
i >= 1, older ones may lie before -500), left-padded to 128 slots.
Future events are events i .. i + 99 (by index); only those at offset
0..499 enter the target.

Sample counts: train 7,874,227; val 915,676.

### Target construction

Binary activation map (B, 500) with value 1.0 at each bin where a
collapsed timing event falls (offset 0..499 from the cursor, at most 100
events per window), 0.0 elsewhere. No Gaussian smoothing. Label smoothing
at loss time maps targets to 0.05 / 0.95. Windows with more than 100
events lose the excess: 0.026 % of train windows.

### Train/val split

- Song-level grouping by beatmapset_id (every difficulty of a set lands
  in the same split).
- Split seed: 42.
- Ratios: train = 0.9, val = 0.1.
- All key counts are included (4K, 5K, 6K, 7K, 8K and a few 9K-18K
  charts; the 9K+ charts all fall into train).

### Augmentations

Applied to training samples only (never to validation, train-noaug or
benchmark samples). Each augmentation owns a private `random.Random`
whose seed is drawn, in the order listed, by `randint(0, 2**31 - 1)`
from a master `random.Random(42)`. Time stretch has its own
`random.Random(42)`. The generators are created once when the pipeline
is built and advance with every training sample. Their states are saved
in every checkpoint and restored on resume, so a resumed run continues
the same augmentation stream as an uninterrupted one.

Order: time stretch, then the rows below top to bottom (audio, then
events, then conditioning). "reals" = number of real (unmasked) past
events. Integer ranges are inclusive.

| # | Augmentation | Prob | Exact behaviour |
|---|---|---|---|
| 0 | Time stretch | 0.30 | s = exp(U(-ln 1.4, ln 1.4)). Audio: the 1000 concatenated frames are resampled by linear interpolation around the cursor (frame 500): output frame o reads source position 500 + (o - 500) / s; positions outside [0, 999] become 0. Past offsets: round(offset * s); events with new offset > 0 or <= -500 are dropped, duplicate offsets keep the older event, the list is re-padded on the left. Future offsets: round(offset * s), mask unchanged. |
| 1 | Mel gain | 0.30 | Add one value U(-2, +2) dB to every past and future mel cell. |
| 2 | Mel noise | 0.15 | sigma = U(0.1, 0.3); add i.i.d. N(0, sigma^2) to every mel cell. |
| 3 | Frequency roll | 0.15 | shift = randint(-3, 3); np.roll along the 80 mel rows (wrapping), past and future together. |
| 4 | SpecAug freq mask | 0.20 | width = randint(1, 10); start = randint(0, 80 - width); zero those rows in past and future. |
| 5 | SpecAug time mask | 0.20 | Pick past or future with probability 0.5 each; width = randint(1, 30); start = randint(0, 500 - width); zero frames [start, start + width) of that half. |
| 6 | Event jitter | 1.00 | Global shift g = randint(-3, 3) added to every real past offset; each real event additionally gets round(randint(-3, 3) * scale), scale = linspace(1.0, 2.0) from oldest to newest real event. Events are then re-sorted and re-packed. |
| 7 | Event deletion | 0.05 | Needs reals > 3; drop randint(1, 2) random real events. |
| 8 | Event insertion | 0.03 | Insert one event at a uniform random offset strictly between the oldest and newest real offsets (oldest + 1 .. newest - 1). |
| 9 | Partial metronome | 0.02 | Needs reals >= 8; the most recent half is replaced by evenly spaced events ending at the newest offset with gap = randint(10, 80) bins. |
| 10 | Partial adv metronome | 0.02 | Needs reals >= 8; dominant gap = mode of the consecutive gaps quantized to multiples of 3, at least 5; the older half is replaced by events starting at the oldest offset, each step = dominant + randint(-1, 1). |
| 11 | Large time shift | 0.02 | Needs reals > 2; the newest randint(2, min(4, reals)) events are shifted by one value randint(-50, 50). |
| 12 | Context truncation | 0.05 | Needs reals > 8; keep only the newest randint(8, min(32, reals)) events. |
| 13 | Conditioning jitter | 0.10 | Each of density_mean, density_peak, density_std multiplied by an independent U(0.98, 1.02); density_peak rounded to an integer. |

---

## Model architecture

Total parameters: ~21.89 M. Weights use PyTorch default initialisation
after seeding the global RNGs with the trainer seed (42): `random.seed`,
`np.random.seed`, `torch.manual_seed` (CPU and CUDA), immediately before
the model is built. See "Determinism" for the full rule.

### 1. Conditioning MLP

```
conditioning (B, 3) -> Linear(3, 64) -> GELU -> Linear(64, 64) -> cond (B, 64)
```

### 2. Conv stem

4x downsample; 1000 mel frames -> 250 tokens.

```
mel (B, 80, 1000)
  -> Conv1d(in=80, out=192, kernel=7, stride=2, padding=3)
  -> GELU -> GroupNorm(1, 192)
  -> Conv1d(in=192, out=384, kernel=7, stride=2, padding=3)
  -> GELU -> transpose -> (B, 250, 384)
  -> LayerNorm(384) + SinusoidalPosEmb(0..249) + FiLM(cond)
```

Cursor at token index 125 (= frame 500 / 4).

### 3. Event embeddings

5-component feature vectors per event:

| Component | Dim | Description |
|---|---|---|
| presence | 384 | Learned parameter broadcast to every slot |
| gap_before | 384 | SinusoidalPosEmb of inter-onset gap, clamped >= 1 |
| gap_after | 384 | SinusoidalPosEmb of next gap; last valid uses gap_before as proxy |
| gap_ratio_before | 384 | SinusoidalPosEmb of ratio * 50, ratio clamped [0.1, 10] |
| gap_ratio_after | 384 | SinusoidalPosEmb of ratio * 50, ratio clamped [0.1, 10] |

Concatenated: (B, 128, 1920) -> Linear(1920, 384) -> GELU ->
Linear(384, 384). Each real event with offset in [-500, -1] has its
embedding scatter-added onto audio token floor((500 + offset) / 4)
(0..124). Padded slots, events older than -500 and the event at offset 0
are not scattered; they still enter the gap / ratio features of their
neighbours.

### 4. Transformer trunk

8 layers of pre-norm encoder blocks:

```
for each of 8 layers:
    x = TransformerEncoderLayer(
            d_model=384, nhead=8, dim_feedforward=1536,
            dropout=0.1, activation="gelu",
            batch_first=True, norm_first=True,
        )(x)
    x = FiLM(cond)(x)
```

No attention mask: all 250 tokens attend to each other.

### 5. Output head -- Conv1D-on-bin-axis

head_dropout = 0.2. Each Dropout layer between Conv1D blocks uses
p=0.2.

```
cursor_token = x[:, 125, :]           (B, 384)
audio_features = x[:, 125:, :]        (B, 125, 384)

Per-bin channels:
  pos_embed:       (B, 32, 500)   sinusoidal over bin positions
  audio_features:  (B, 384, 500)  linearly interpolated from 125 tokens
  cursor_broadcast:(B, 32, 500)   Linear(384, 32) broadcast

h: (B, 448, 500)
  -> Conv1d(448, 256, k=31, p=15) -> GroupNorm(8) -> SiLU -> Dropout(0.2)
  -> Conv1d(256, 256, k=15, p=7)  -> GroupNorm(8) -> SiLU -> Dropout(0.2)
  -> Conv1d(256, 256, k=15, p=7)  -> GroupNorm(8) -> SiLU -> Dropout(0.2)
  -> Conv1d(256, 1, k=1)
  -> logits: (B, 500)
```

confidence_map = sigmoid(logits).detach()

### FiLM module

```
cond (B, 64) -> Linear(64, 768) -> split (gamma, beta) each (B, 384)
output = x * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
```

Weight + bias initialized to zero (identity at init).

---

## Loss

**Binary cross-entropy with logits**, per-bin, with **no**
positive-class upweighting and **label smoothing (eps=0.05)**.

### Target after smoothing

```
smoothed_target = target * (1 - eps) + (1 - target) * eps
                = target * 0.95 + (1 - target) * 0.05
```

### Positive-class weight

Per-sample: `pos_weight = clamp(n_neg / max(n_gt, 1), min=1, max=1)`.
The clamp always returns 1.0, so `weight_map` is all ones.

### Loss formula

```
smoothed = target * 0.95 + (1 - target) * 0.05
per_bin = F.binary_cross_entropy_with_logits(
    logits, smoothed, weight=weight_map, reduction="none",
)
loss = per_bin.mean()          # over B x 500
```

### Loss diagnostics (logged, not optimised)

| Key | Definition |
|---|---|
| loss | the loss above |
| loss/pos_only | mean unsmoothed, unweighted BCE over GT-positive bins (0 if none) |
| loss/neg_only | same over GT-negative bins |
| loss/pos_neg_ratio | pos_only / neg_only (0 if neg_only = 0) |
| frame/pos_rate_pred_50 | fraction of bins with confidence > 0.5 |
| frame/pos_rate_target | fraction of GT-positive bins |

### Hyperparameters

| Param | Value |
|---|---|
| pos_weight_clamp_min | 1.0 |
| pos_weight_clamp_max | 1.0 |
| label_smoothing | 0.05 |
| canonical_threshold | 0.5 |
| canonical_tolerance_frames | 2 |

---

## Training

| Param | Value |
|---|---|
| Optimizer | AdamW, lr=3e-4, wd=0.01, betas (0.9, 0.999), eps 1e-8 |
| Gradient clip | global L2 norm 1.0 |
| Batch size | 64 |
| Mixed precision | off (float32) |
| Data loader workers | 0 |
| Train samples | 7,874,227 |
| Steps per epoch | ceil(7,874,227 / 64) = 123,035 (last batch partial) |
| Epochs (schedule length) | 10 -> cosine T_max = 10 x 123,035 = 1,230,350 steps |
| Scheduler | CosineAnnealingLR(T_max=1,230,350, eta_min=0), stepped every optimizer step |
| Learning rate at the stop step | 3e-4 x 0.5 x (1 + cos(pi x 289,436 / 1,230,350)) = 2.609e-4 |
| Eval cadence | every 20,674 optimizer steps (steps 20,674, 41,348, ..., 289,436) |
| Stop | after the eval at step 289,436 (14 evals; 289,436 / 123,035 = 2.35 epochs) |
| torch.compile | on (inductor, triton backend) |
| Train order | epoch e visits np.random.default_rng(42 + e).permutation(7,874,227) in contiguous batches of 64 |
| Balanced / weighted sampling | off |
| Watched metric | frame/mini/tau50/fps_50/binary_f1 (higher is better); `best.pt` is rewritten whenever it improves |
| Seed | 42 |

The schedule is set by step, not by epoch: at every step the learning
rate equals that of a 15-epoch cosine schedule on a dataset of
82,699 steps per epoch (T_max 1,240,485) to within 0.8 %.

`metrics.jsonl` starts with a `train_start` row (train samples, steps
per epoch, total steps, eval interval). Training loss and its loss
diagnostics are logged every step; the learning rate is not logged.
Every eval row carries `epoch_frac` = step / 123,035.

Checkpoints: `checkpoints/latest.pt` after every eval,
`eval_{step}/checkpoint.pt` for every eval, `checkpoints/best.pt` on
watched-metric improvement. Checkpoints hold model, optimizer,
scheduler and training state, the global Python / NumPy / PyTorch CPU /
CUDA RNG states, and the RNG state of every training augmentation (pre-
then post-sample order).

### Determinism

| Source of randomness | Rule |
|---|---|
| Model init | global RNGs seeded with 42 before the model is built |
| Dropout, other global-RNG draws in the loop | global RNGs re-seeded with 42 at the start of a fresh run; restored from the checkpoint on resume |
| Train order | np.random.default_rng(42 + epoch).permutation; a mid-epoch resume skips the batches already trained |
| Augmentations | private `random.Random` per augmentation, seeds as listed; states checkpointed and restored |
| Train-noaug subset | np.random.default_rng(42 + step) |
| Benchmark subset and perturbations | np.random.default_rng(42) subset; per-mode `random.Random(42 XOR crc32(name))` |
| Corpus and sweep chart subsets | `random.Random(42).shuffle` |
| Breakdown chance F1 | np.random.default_rng(crc32(chart id)) |
| AR decoding | deterministic (threshold, no sampling) |

On CPU, an interrupted-and-resumed run reproduces the uninterrupted run
bit for bit, and two fresh runs are identical. On CUDA, some kernels
(`scatter_add_` of the event embeddings, the backward pass of linear
interpolation in the head, cuBLAS reductions) are non-deterministic and
`torch.use_deterministic_algorithms` is not enabled, so GPU runs agree
only up to floating-point accumulation order.

---

## Evaluation passes (run at every eval, in this order)

All passes run the model in eval mode (dropout off), with no
augmentation, in contiguous batches of 64, and accumulate the full
frame-level metric set defined under "Frame-level metrics" below.

| # | Pass | Samples | Metric prefix | Artifacts |
|---|---|---|---|---|
| 1 | Validation | all 915,676 val samples, in index order | (none): `frame/...`, `loss...` | yes, under `eval_{step}/` |
| 2 | Train-noaug | round(7,874,227 x 0.05) = 393,711 train samples drawn by np.random.default_rng(42 + step).choice(7,874,227, 393,711, replace=False), sorted; a different subset every eval | `train_noaug/` | yes, under `eval_{step}/train_noaug/` |
| 3 | Benchmarks (12 modes) | round(915,676 x 0.05) = 45,784 val samples drawn by np.random.default_rng(42).choice(915,676, 45,784, replace=False), sorted; the same subset every eval and every mode | `bench/{mode}/` | none |
| 4 | AR corpus | 109 val charts, see "AR corpus pass" | `corpus/...` | yes, under `infer_corpus/eval_{step}/` |
| 5 | Timing breakdown | the gt-conditioning output of pass 4 | `corpus/gt_cond_breakdown/` | yes |

### Benchmarks

Each mode transforms the raw (unaugmented) val sample before it is
converted to model input. Each mode gets a `random.Random` seeded with
`(42 XOR crc32(mode_name as UTF-8)) & 0xFFFFFFFF`, created fresh at every
eval, so every eval, process and resume sees identical perturbations
(noise, random offsets, metronome gaps, shift factors) on the identical
sample subset.

| Mode | Transform |
|---|---|
| normal | identity |
| no_audio | past and future mel set to 0 |
| no_future_audio | future 500 frames set to 0 |
| no_past_audio | past 500 frames set to 0 |
| static_audio | past and future mel replaced by i.i.d. N(0, 1) noise from np.random.default_rng(rng.randint(0, 2**31 - 1)) |
| no_context | all 128 event slots masked (padding) |
| random_context | 128 offsets drawn uniformly from randint(-6400, -1) (lower bound = -max(128 x 50, 100)), sorted, all unmasked |
| metronome | gap = randint(20, 200); offsets -gap, -2 gap, ..., -128 gap, all unmasked |
| advanced_metronome | skipped (sample kept unchanged) if there is no future event or fewer than 2 real past events. Dominant gap = modal 5-bin bucket of the absolute consecutive real past gaps (> 0), returned as bucket start + 2. Also skipped when the first future offset is within 5 bins of the dominant gap. Otherwise the context is replaced by a metronome at the dominant gap. |
| context_time_shifted | every real past offset multiplied by a factor drawn from {1/2, 1/3, 1/4, 1/6, 1/8, 2, 3, 4, 6, 8}, rounded, mask unchanged |
| no_coincidence | feature rows 80 and above set to 0; identity here because the model input has exactly 80 rows |
| no_mel | rows 0-79 set to 0 (whole input when it has only 80 rows); equal to no_audio here |

### AR corpus pass (per eval)

Runs the autoregressive decoder below with the in-memory model at the
eval step.

| Param | Value |
|---|---|
| Chart selection | n = max(1, round(1,088 x 0.1)) = 109; `random.Random(42).shuffle(list(range(1,088)))`, first 109, sorted (the same charts every eval) |
| Conditioning modes | `gt` (the chart's own density_mean, density_peak, density_std) and `fixed` (5.0, 10, 2.2) |
| Decode threshold | 0.3 |
| Features | the chart's feature file, rows 0-79 |
| Ground truth | collapsed timing view of the chart |
| Output dirs | `infer_corpus/eval_{step}/gt_cond/` and `.../fixed_cond/` |

Per chart: the generated chart's self-metrics and the comparison against
GT (definitions below). Aggregation per mode: `metrics_summary.json` and
`comparisons_summary.json` hold n, min, p25, median, p75, p95, max and
mean of every scalar field; `fps_summary.json` holds the same stats per
(metric, fps) pair. Logged keys:

- `corpus/{mode}_cond/{name}_mean` for the self-metrics total_events,
  events_per_sec, density_mean, ioi_mean_ms, ioi_median_ms, don_ratio,
  gap_peak_count, gap_peak_mass_total, gap_metronome_distance,
  gap_random_distance, ratio_peak_count, ratio_peak_mass_total,
  ratio_metronome_distance, ratio_random_distance.
- `corpus/{mode}_cond_cmp/{name}_mean` for the comparison fields
  matched_rate, close_rate, far_rate, hallucination_rate, error_mean_ms,
  error_median_ms, density_ratio, precision, recall, f1,
  over_pspace_self, over_pspace_other, hi_pspace, dc_human, oc_human,
  gap_hist_tvd, ratio_hist_tvd, density_corr, density_mae,
  silence_overlap_f1, dense_overlap_f1, gap_peak_iou, ioi_mean_ratio,
  ioi_std_ratio, streak_fraction_delta, bpm_ratio.
- `corpus/{mode}_cond_cmp/{metric}_at_{fps}fps_median` for metric in
  binary_f1, count_mae, count_corr and fps in 1, 2, 4, 10, 20, 50, 100,
  200.

All means are unweighted chart means.

---

## Inference (autoregressive)

State: cursor = 0, empty context, step = 0. max_bin = number of feature
frames. Loop while cursor < max_bin and step < 10,000:

1. Build the input: mel frames [cursor - 500, cursor + 500) of the
   80-row features (zero-padded outside the array); the last 128
   emitted events as offsets (event bin - cursor), right-aligned, the
   rest masked; the conditioning vector.
2. Forward pass -> confidence_map (500 values).
3. NMS: a bin is a local maximum if its score >= max_pool1d(kernel=3,
   stride=1, padding=1) - 1e-9.
4. Candidates: local maxima with score > 0.3, ascending; keep a bin only
   if it is >= 1 bin after the previously kept one.
5. No candidates -> cursor += 20 bins.
6. Otherwise, for each candidate offset in order: skip offset 0; new bin
   = cursor_before + offset; skip if new bin <= current cursor; else
   emit an event at new bin (time = round(bin x 5) ms) and set cursor =
   new bin. If nothing was emitted, cursor = cursor_before + 20.
7. step += 1.

The output chart's density is recomputed from the emitted events with
the density rule above. Every AR step appends one JSON line to
`steps/{chart}.jsonl` (cursor before/after, emitted offsets and
confidences, top-5 bins and scores, mean/max activation, number above
threshold, and the full 500-value confidence map).

| Param | Value |
|---|---|
| decode_threshold | 0.3 |
| nms_kernel | 3 |
| hop on empty step | 20 bins (100 ms) |
| min_emit_gap_bins | 1 |
| max_notes_per_step | 0 (unlimited) |
| max AR steps | 10,000 |
| sampling temperature | 0 (deterministic threshold) |

Training cursors start at bin 6000; AR inference starts at bin 0.

---

## Metrics

Keys below write `tau` where the logged key contains the Greek letter
tau (U+03C4), e.g. `frame/mini/tau50/...` is logged as
`frame/mini/<U+03C4>50/...`. Threshold keys are round(100 x threshold).

### Frame-level metrics (validation, train-noaug, every benchmark)

Canonical threshold 0.5, tolerance 2 frames. pred = confidence > 0.5;
gt = target > 0.5; dilation = max-pool with window 5 (+/-2 bins).

| Key | Definition |
|---|---|
| frame/precision_tau_50_tol_2, recall, f1 | TP = pred AND dilated(gt); FP = pred AND NOT dilated(gt); FN = gt AND NOT dilated(pred); summed over the pass, then P = TP/(TP+FP), R = TP/(TP+FN), F1 harmonic mean |
| frame/auc_pr | per batch: sort confidences descending, precision/recall at each cut, prepend (recall 0, first precision), trapezoid over recall; mean over batches |
| frame/auc_roc | per batch trapezoidal ROC AUC; mean over batches |
| frame/mean_act_pos, mean_act_neg | per batch mean confidence on GT-positive / negative bins; mean over batches |
| frame/separation | mean_act_pos - mean_act_neg (per batch, averaged) |
| frame/pred_hedge_frac | fraction of all bins with 0.2 < confidence < 0.8 |
| frame/brier | mean (confidence - target)^2 over all bins |
| frame/cal/ece | 10 equal-width confidence buckets; sum over buckets of (n_b / N) x abs(mean conf_b - positive rate_b) |
| frame/cal/brier | binned reliability term: sum over buckets of n_b x (mean conf_b - positive rate_b)^2 / N |
| frame/cal/alignment | mean abs(mean conf_b - positive rate_b) over populated buckets |
| frame/cal/pos_rate_at_XX, count_at_XX | positive rate and bin count of the bucket starting at XX/100 (XX = 00, 10, ..., 90) |
| frame/conf_{tp,fn,fp,tn}_median | median confidence of the first 50,000 bins seen in each outcome class (threshold 0.5, no tolerance) |
| frame/conf_tp_p10, conf_fp_p90 | 10th / 90th percentile of the same TP / FP reservoirs |
| frame/mass/mean, median, p95, std | per-window sum of confidences, over windows with >= 1 GT event |
| frame/mass/corr_f1, corr_matched, corr_halluc | Pearson correlation of per-window mass with per-window frame F1 (canonical), matched_rate and hallucination_rate (unsuppressed bins above 0.5, 25 ms) |
| frame/adj_drop/mean_at_XX, count_at_XX | for bins with confidence >= 0.05: confidence minus mean of its 1-2 neighbours, averaged per confidence band [XX/100, XX/100 + 0.1) |
| frame/first_note/tau{T}/hit, good, miss, n | first bin with confidence > T in each window with >= 1 GT event; distance to the nearest GT bin <= 2 bins = hit, <= 7 = good, else miss; fractions of n; T in 30, 40, 50, 60, 70 |

### Frame-level mini-chart metrics

Per window and per threshold T in {0.3, 0.4, 0.5, 0.6, 0.7}: predicted
bins = NMS local maxima (kernel 3) with score > T. Predicted and GT bins
are converted to ms (x 5) and compared with the GT-match rule below at
tolerances 5, 10, 25, 50, 100 ms. Each value is the mean over all
windows (windows with no prediction or no GT score 0 on every field).

Keys `frame/mini/tau{T}/{name}` for name in matched_rate, close_rate,
far_rate, hallucination_rate, error_mean_ms, error_median_ms,
density_ratio, precision, recall, f1, and for each tolerance t
matched_rate_at_tol_t, halluc_rate_at_tol_t, precision_at_tol_t,
recall_at_tol_t, f1_at_tol_t.

Keys `frame/mini/tau{T}/fps_{F}/{name}` with the FPS comparison below
at F in 1, 2, 4, 10, 20, 50, 100, 200.

The watched metric is `frame/mini/tau50/fps_50/binary_f1`.

### GT-match rule (used by mini-chart, corpus comparison)

For predicted times P and GT times G (ms); if either is empty every
field is 0.

| Field | Definition |
|---|---|
| gt_err | for each GT event, abs distance to the nearest prediction |
| pe_err | for each prediction, abs distance to the nearest GT event |
| matched_rate = recall | mean(gt_err <= 25) |
| close_rate | mean(gt_err <= 50) |
| far_rate | mean(gt_err > 100) |
| hallucination_rate | mean(pe_err > 100) |
| precision | mean(pe_err <= 25) |
| f1 | 2PR / (P + R) |
| error_mean_ms, error_median_ms | mean / median of gt_err |
| density_ratio | (abs(P) / span_P) / (abs(G) / span_G), span = max(last - first, 100 ms) in s |
| per tolerance t | matched_rate_at_tol_t = recall_at_tol_t = mean(gt_err <= t); halluc_rate_at_tol_t = mean(pe_err > t); precision_at_tol_t = mean(pe_err <= t); f1_at_tol_t |

Matching is nearest-neighbour, not one-to-one: one prediction can match
several GT events.

### FPS resolution comparison

At F frames per second, frame width 1000 / F ms over the span of both
series; both series are binned into per-frame counts.

| Field | Definition |
|---|---|
| binary_precision, binary_recall, binary_f1 | over active frames (count > 0) |
| count_mae | mean abs(count difference) per frame |
| count_corr | Pearson correlation of the count series (0 if either has zero std) |
| count_accuracy | fraction of frames with equal counts |

### AR corpus comparison (per chart)

GT-match fields above plus:

| Field | Definition |
|---|---|
| over_pspace_self, over_pspace_other | onsets binarized on a 23 ms grid; both series padded to equal length (>= 16 steps required); distinct 8-step patterns / 256 x 100, for the prediction and for GT |
| hi_pspace | abs(patterns(pred) AND patterns(GT)) / abs(patterns(GT)) x 100 |
| dc_human | exact per-step agreement (%) from the first GT hit on |
| oc_human | per-step agreement (%) from the first GT hit on, where a predicted hit counts if any GT hit lies within +/-1 step |
| gap_hist_tvd | total variation distance of inter-onset-gap histograms, 200 buckets of 10 ms over 0-2000 ms |
| ratio_hist_tvd | same for log2(consecutive gap ratio), 200 buckets of 0.03 over [-3, 3) |
| density_corr, density_mae | Pearson correlation / MAE of per-second onset counts, truncated to the shorter series |
| silence_overlap_f1 | region-overlap F1 (1 s tolerance) of silence regions = runs of >= 2 zero-count seconds |
| dense_overlap_f1 | same for dense regions = runs of >= 3 seconds with count > 2 x mean |
| gap_peak_iou | IoU of gap-histogram peak sets, peaks matching within 20 ms; peaks = local maxima (radius 2 buckets) with height >= max(5 % of max, 3), min separation 3 buckets |
| ioi_mean_ratio, ioi_std_ratio | pred / GT mean and std of inter-onset intervals, clamped to [0, 10] |
| bpm_ratio | pred / GT BPM, clamped [0, 10]; BPM = 60000 / modal IOI among IOIs in 100-1500 ms rounded to 5 ms, doubled or halved into 60-240 |
| streak_fraction_delta | pred - GT fraction of events in equal-gap streaks (5 % tolerance); events_in_streaks = sum(streak length + 1) / n, which can exceed 1 |
| fps_comparisons | FPS comparison at the 8 rates |

### Per-chart self-metrics

total_events; events_per_sec = events / (last - first) s; density_mean;
ioi_mean_ms; ioi_median_ms; don_ratio (kind share; constant here since
every emitted event has kind DON); dense 200-bucket gap and ratio
histograms (definitions as above); gap_peak_count and
ratio_peak_count (peak rule as above); gap_peak_mass_total and
ratio_peak_mass_total (sum of counts at kept peaks);
gap_random_distance and ratio_random_distance (TVD from uniform over
the 200 buckets); gap_metronome_distance and ratio_metronome_distance
(1 - modal bucket share).

### Collapse sentinels

| Metric | Collapse threshold | Description |
|---|---|---|
| frame/pos_rate_pred_50 | < 0.001 | all-zeros output if below this at every eval |
| frame/recall_tau_50_tol_2 | < 0.50 | class imbalance killed learning |

### Timing breakdown (per eval and post run)

After every per-eval corpus pass (gt conditioning only), and on the
post-run full-val passes, each GT timing event is tagged using the raw
lane onsets of the chart and scored against the predicted times:

| Tag | Values |
|---|---|
| composition | tap_only, hold_start_only, mixed_press (taps + hold starts), press_with_release (any press plus a release at the same ms), release_near_press (release only, nearest press <= 10 ms), release_semi_isolated (10 < nearest press <= 75 ms), release_clean (nearest press > 75 ms) |
| rollups | press_any (the four press compositions), release_only_any (the three release compositions), release_isolated (semi-isolated + clean) |
| chord size | number of press onsets at that ms (0 for release-only), 4+ grouped |
| lanes | every lane with any onset at that ms, per key count |
| key count | the chart's K |
| chart density bucket | density_mean < 3, 3-4.5, 4.5-6, 6-8, >= 8 events/s |
| local density bucket | events within +/-1 s, divided by 2 s: < 3, 3-5, 5-7, 7-10, >= 10 |

An event is hit at tolerance t if some prediction lies within t ms (the
nearest-neighbour rule of the corpus F1); recall is reported at 10, 25
and 50 ms with a 95 % Wilson interval (lower bound clipped at 0 in
plots), plus the median signed error (prediction - GT) of hits at
25 ms. Predictions with no GT within 25 ms are false positives,
labelled `near:<composition>` when the nearest GT event is within
100 ms, `inside_hold_body` when they fall strictly inside a hold's span,
and `far` otherwise, and counted per 1,000 GT events.

Per chart: F1 at 25 ms; two chance F1s from
`np.random.default_rng(crc32(chart_id as UTF-8))`, with lo / hi = first /
last GT time and span = max(hi - lo, 1 ms): `shift_f1` = F1 of
lo + ((GT - lo + d) mod span) against GT, d = U(100, 1000) ms times a
random sign; `poisson_f1` = F1 of the GT count of U(lo, hi) times
against GT (both NaN for charts with < 2 GT events, ignored by the
means); press recall
(over press timestamps) and press precision (predictions within 25 ms
of a press, over all predictions minus those that are not within 25 ms
of a press but are within 25 ms of a release-only timestamp). Corpus
level: chart means and the chance-normalized F1 = (mean F1 - mean shift
F1) / (1 - mean shift F1).

Logged per eval as `corpus/gt_cond_breakdown/<name>`: chart means,
recall at 25 ms and count for the all / rollup / composition / chord /
key count groups, and false positives per 1,000 GT events per category.
A failure in the breakdown writes `breakdown/error.txt` and does not
stop training.

---

## Procedure

Environment: `CUDA_VISIBLE_DEVICES` unset, open-file limit 65536,
repository root as working directory, Python from the pinned venv.
Datasets: `taiko2_v1` (taiko reference) and `mania_v1`, both under
`osu/taiko2/datasets/`. Experiment dir
`osu/taiko2/experiments/027-mania-timing-baseline`, run dir
`osu/taiko2/runs/exp_027_mania_timing_baseline`.

| Step | Purpose | Command (module `osu.taiko2.cli.*`) |
|---|---|---|
| 0 | Taiko reference: full-val AR pass + breakdown of the identical-architecture taiko model (15-epoch schedule, 82,699 steps/epoch) at step 289,436, threshold 0.3, mel sampler (80 mels from audio parameters above) | `infer_corpus --config config/infer_017f_reference.json --corpus-config config/infer_corpus_full.json --dataset taiko2_v1 --out-dir {run}/post/017f_full_val`, then `analyze_timing_breakdown --dataset taiko2_v1 --corpus-dir {run}/post/017f_full_val/gt_cond` |
| 1 | Train | `train --run-name exp_027_mania_timing_baseline --config-dir config --dataset mania_v1 --device cuda --time-stretch-prob 0.3 --time-stretch-max-scale 1.4 --train-noaug-fraction 0.05 --benchmarks all --compile --infer-corpus-spec config/infer.json --infer-corpus-config osu/taiko2/configs/infer_corpus_per_eval.json --timing-breakdown` (add `--resume` to continue from the newest `eval_{step}/checkpoint.pt`) |
| 2 | Breakdown trajectory | `analyze_timing_breakdown --dataset mania_v1 --corpus-dir {run}/infer_corpus/eval_*/gt_cond --trajectory {run}/post/breakdown_trajectory.csv` |
| 3 | Threshold sweep | `threshold_sweep --config config/infer.json --checkpoints all --dataset mania_v1 --thresholds 0.1,0.2,0.3,0.4,0.5,0.6,0.7 --fraction 0.1 --seed 42 --experiment-dir {exp}` |
| 4 | Full-val AR pass + breakdown | `infer_corpus --config config/infer.json --checkpoint {run}/eval_289436/checkpoint.pt --corpus-config config/infer_corpus_full.json --dataset mania_v1 --out-dir {run}/post/027_full_val`, then `analyze_timing_breakdown --dataset mania_v1 --corpus-dir {run}/post/027_full_val/gt_cond` |

### Post-run pass details

| Pass | Checkpoints | Charts | Conditioning | Threshold | Output |
|---|---|---|---|---|---|
| Threshold sweep | every `eval_*/checkpoint.pt` plus `best.pt` | the same 109 charts as the per-eval corpus pass (`random.Random(42).shuffle`, first 109, sorted) | gt | 0.1 to 0.7 step 0.1, NMS 3, unlimited notes per step | `threshold_sweep.json`: per (checkpoint, threshold) the chart mean of every comparison field (`cmp/...`) and numeric self-metric (`pred/...`), plus ar_recall = mean matched_rate, ar_precision = ar_recall / mean density_ratio, ar_f1 from those two |
| Full-val corpus + breakdown (mania) | step 289,436 | all 1,088 val charts | gt only | 0.3 | `post/027_full_val/gt_cond/` with bundles, per-chart JSONs, CSVs, summaries, `breakdown/` |
| Full-val corpus + breakdown (taiko reference) | taiko model at step 289,436 | all 958 taiko val charts | gt only | 0.3 | `post/017f_full_val/gt_cond/` |

Full-val chart selection: fraction 1.0 keeps every chart (the shuffle
is sorted back to index order).

---

## Per-eval artifacts

Saved under `runs/exp_027_mania_timing_baseline/eval_{step}/` (val
pass) and `eval_{step}/train_noaug/` (train-noaug pass, same png/npz files, no eval.json):

| Artifact | Description |
|---|---|
| framewise_heatmap.png/.npz | confidence map vs GT for 64 windows chosen by reservoir sampling over the pass (replacement index from `random.Random(n_seen)`); npz holds `pred`, `target` |
| framewise_distribution.png/.npz | confidence histograms (50 bins on [0, 1]) at GT-positive vs GT-negative bins; at most 200,000 values per class, subsampled with `random.Random(0)`; npz holds `pos_vals`, `neg_vals` |
| per_bin_rate.png/.npz | per offset 0..499: P(target = 1), recall and false-positive rate at threshold 0.5 |
| value_hist_target.png/.npz | histogram (50 bins) of target values, linear + log y |
| value_hist_pred.png/.npz | histogram (101 bins) of confidences, linear + log y |
| value_hist_combined.png | 2x2 grid: target vs prediction, linear vs log |
| confidence_by_outcome.png/.npz | confidence histograms (50 bins) for TP / FN / FP / TN at threshold 0.5 |
| calibration.png/.npz | exact 10-bucket calibration curve + bucket populations |
| eval.json | every metric of the eval |

The value and outcome histograms use the first 500,000 values seen per
reservoir (not random samples). `curves/{metric}.png` (one time series
per logged metric) is refreshed after every eval.

AR corpus artifacts per eval, under `infer_corpus/eval_{step}/{gt,fixed}_cond/`
(written for every eval regardless of the `save_bundles` /
`save_per_chart_jsons` flags):

| Artifact | Description |
|---|---|
| generated/{stem}.zip | generated chart bundle |
| metrics/{stem}.json | per-chart self-metrics (includes dense histograms) |
| comparisons/{stem}.json | per-chart comparison (includes FPS comparisons) |
| steps/{stem}.jsonl | per-step AR log including the 500-value confidence map |
| metrics.csv, comparisons.csv | one row per chart, scalar fields |
| metrics_summary.json, comparisons_summary.json, fps_summary.json | percentile summaries |
| ../summary.json | step, chart count, modes, elapsed seconds, every logged corpus mean |

Per-eval timing breakdown under
`infer_corpus/eval_{step}/gt_cond/breakdown/`:

| Artifact | Description |
|---|---|
| summary.json | all groups (recall @ 10/25/50 ms, CI, signed error), chance F1s, normalized F1, press F1, FP attribution |
| events.csv.gz | one row per GT timing event with its tags and signed error |
| fps.csv.gz | one row per false positive with its category |
| charts.csv | one row per chart: counts, F1, chance F1s, press recall / precision |
| graphs/*.png | recall by composition, chord, chart density, local density, key count, lane; signed error per composition; FP categories |

---

## Dataset

- Name: mania_v1
- Source: ranked osu!mania beatmapsets (monthly archives), drawn in a
  seeded random order (seed 0) until 10,048 4K charts; sets with any hit
  object after 2,100 s skipped.
- Charts: 10,936 (4K 10,048; 7K 517; 6K 148; 5K 141; 8K 47; 9K-18K 35)
  from 3,220 audio files.
- Train / val charts: 9,848 / 1,088.
- Train / val samples: 7,874,227 / 915,676.
- Timing events: 10,503,129 unique timestamps from 17,271,220 lane onsets.
- Timing-event density: median chart density_mean 5.79 events/s.
- GT positive rate (train): 3.20 % of bins (unique event bins / feature
  frames).
- Median GT events per 500-bin window (train cursors): 21; windows with
  >= 50 events: 3.04 %.
- Features: 177 x T float16, of which rows 0-79 are used.

Taiko reference dataset (step 0 only): taiko2_v1, same audio
parameters, 80-row mel features, 958 val charts, events = one per taiko
hit object.

---

## Environment

| Component | Version |
|---|---|
| Python | 3.13.13 |
| PyTorch | 2.12.0.dev20260307+cu128 (nightly) |
| torchaudio | 2.11.0.dev20260227+cu128 (nightly) |
| CUDA | 12.8 |
| GPU | NVIDIA GeForce RTX 5070, 11.5 GB VRAM |
| OS | CachyOS Linux (Arch-based), kernel 7.3.0-5-cachyos |
| numpy | 2.4.2 |
| librosa | 0.11.0 |
| matplotlib | 3.10.8 |
| PYTHONHASHSEED | not set (no seed depends on it) |

---

## Addenda

(None yet.)
