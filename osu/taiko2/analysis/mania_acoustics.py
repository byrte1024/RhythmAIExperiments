"""Audio signals around osu!mania event groups (#026).

For every chart, timing events are split into groups (taps, hold starts,
releases that coincide with a press, isolated releases, and a uniformly
random control), and a bank of per-frame audio signals is read in a
window around each event. Everything accumulates as streaming sums so the
whole corpus fits in memory:

  * mean curves   -- group x signal x offset
  * spectral maps -- group x feature-row x offset (mel bands + octopus cells)
  * scalar stats  -- group x signal x scalar: count / sum / sumsq / histogram

Signals are z-scored per audio file, so loud and quiet songs contribute on
the same scale and a value of 0 means "the song's average frame".
"""
from __future__ import annotations

import random
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..domain.beatmap import Onset, OnsetKind

GROUPS: tuple[str, ...] = (
    "tap",               # press timestamp with only taps, no release within tol
    "hold_start",        # press timestamp with >= 1 hold start, no release within tol
    "release_on_press",  # release timestamp with a press within tol
    "release_isolated",  # release timestamp with no press within tol
    "release_clean",     # isolated release with no press within clean_ms either
    "random",            # uniform random ms over the chart's event span
)
SCALARS: tuple[str, ...] = ("level", "peak10", "delta50", "delta100")
N_MEL_DEFAULT = 80
HIST_RANGE = (-6.0, 6.0)
HIST_BINS = 240

_PRESS = (OnsetKind.MANIA_TAP, OnsetKind.MANIA_HOLD_START)


@dataclass(frozen=True, slots=True)
class AcousticsConfig:
    frame_ms: float = 5.0
    half_window: int = 40     # frames each side (40 * 5 ms = 200 ms)
    coincide_ms: int = 10     # release <-> press "same moment" tolerance
    clean_ms: int = 75        # release_clean: no press within this
    n_mels: int = N_MEL_DEFAULT


@dataclass(frozen=True, slots=True)
class EventGroups:
    """Event times (ms) per group for one chart. Random is excluded."""
    times: dict[str, np.ndarray]


def _near(sorted_ref: np.ndarray, t: np.ndarray, tol: int) -> np.ndarray:
    """Bool mask: is each t within tol ms of any value in sorted_ref."""
    if not len(sorted_ref) or not len(t):
        return np.zeros(len(t), dtype=bool)
    i = np.searchsorted(sorted_ref, t)
    lo = np.abs(t - sorted_ref[np.clip(i - 1, 0, len(sorted_ref) - 1)])
    hi = np.abs(sorted_ref[np.clip(i, 0, len(sorted_ref) - 1)] - t)
    return np.minimum(lo, hi) <= tol


def classify_events(onsets: Sequence[Onset], cfg: AcousticsConfig) -> EventGroups:
    press_t = np.unique([o.time_ms for o in onsets if o.kind in _PRESS]).astype(np.int64)
    start_t = np.unique([o.time_ms for o in onsets
                         if o.kind is OnsetKind.MANIA_HOLD_START]).astype(np.int64)
    rel_t = np.unique([o.time_ms for o in onsets
                       if o.kind is OnsetKind.MANIA_HOLD_END]).astype(np.int64)

    press_has_rel = _near(rel_t, press_t, cfg.coincide_ms)
    press_is_start = np.isin(press_t, start_t)
    rel_on_press = _near(press_t, rel_t, cfg.coincide_ms)
    rel_clean = ~_near(press_t, rel_t, cfg.clean_ms)

    return EventGroups(times={
        "tap": press_t[~press_has_rel & ~press_is_start],
        "hold_start": press_t[~press_has_rel & press_is_start],
        "release_on_press": rel_t[rel_on_press],
        "release_isolated": rel_t[~rel_on_press],
        "release_clean": rel_t[rel_clean],
    })


def random_times(first_ms: int, last_ms: int, n: int, seed_key: str) -> np.ndarray:
    """Deterministic uniform control times (seeded from the chart id)."""
    if n <= 0 or last_ms <= first_ms:
        return np.zeros(0, dtype=np.int64)
    rng = random.Random(zlib.crc32(seed_key.encode("utf-8")))
    return np.sort(np.asarray([rng.randint(first_ms, last_ms) for _ in range(n)],
                              dtype=np.int64))


@dataclass(frozen=True, slots=True)
class SignalBank:
    """Per-frame signals, each z-scored over the whole audio file."""
    names: tuple[str, ...]
    values: np.ndarray  # (S, T) float32


def _zscore(x: np.ndarray) -> np.ndarray:
    sd = float(x.std())
    return ((x - float(x.mean())) / sd if sd > 1e-8 else x * 0.0).astype(np.float32)


def compute_signals(features: np.ndarray, n_mels: int) -> SignalBank:
    """Scalar signals from a (F, T) feature matrix.

    Rows [0, n_mels) are log-mel dB; rows beyond (if any) are octopus
    cells in [0, 1]. flux_pos / flux_neg are the band-mean rectified
    frame-to-frame rise / fall of the mel spectrum.
    """
    mel = features[:n_mels].astype(np.float32)
    third = n_mels // 3
    diff = np.diff(mel, axis=1, prepend=mel[:, :1])
    sig = {
        "energy": mel.mean(axis=0),
        "energy_low": mel[:third].mean(axis=0),
        "energy_mid": mel[third:2 * third].mean(axis=0),
        "energy_high": mel[2 * third:].mean(axis=0),
        "flux_pos": np.maximum(diff, 0).mean(axis=0),
        "flux_neg": np.maximum(-diff, 0).mean(axis=0),
    }
    if features.shape[0] > n_mels:
        sig["octopus"] = features[n_mels:].astype(np.float32).mean(axis=0)
    names = tuple(sig)
    return SignalBank(names=names, values=np.stack([_zscore(sig[n]) for n in names]))


def frames_of(times_ms: np.ndarray, frame_ms: float) -> np.ndarray:
    """Same quantization as the event sampler: floor(ms / frame_ms)."""
    return np.floor(times_ms / frame_ms).astype(np.int64)


def gather_windows(x: np.ndarray, frames: np.ndarray, half: int) -> np.ndarray:
    """(R, T) rows x frames -> (N, R, 2*half+1); events whose window leaves
    the audio are dropped by the caller via `valid_frames`."""
    offs = np.arange(-half, half + 1)
    return x[:, frames[:, None] + offs[None, :]].transpose(1, 0, 2)


def valid_frames(frames: np.ndarray, n_frames: int, half: int) -> np.ndarray:
    return frames[(frames - half >= 0) & (frames + half < n_frames)]


def window_scalars(win: np.ndarray, half: int) -> np.ndarray:
    """(N, S, W) windows -> (N, S, len(SCALARS)).

    level    -- value at the event frame
    peak10   -- max within +-2 frames (+-10 ms), tolerant of timing jitter
    delta50  -- mean(next 10 frames) - mean(previous 10 frames)
    delta100 -- same with 20 frames
    """
    c = half
    level = win[:, :, c]
    peak = win[:, :, c - 2:c + 3].max(axis=2)
    d50 = win[:, :, c + 1:c + 11].mean(axis=2) - win[:, :, c - 10:c].mean(axis=2)
    d100 = win[:, :, c + 1:c + 21].mean(axis=2) - win[:, :, c - 20:c].mean(axis=2)
    return np.stack([level, peak, d50, d100], axis=2)


@dataclass(frozen=True, slots=True)
class ScalarMoments:
    """(G, S, len(SCALARS)) mean and std of the per-event scalars."""
    mean: np.ndarray
    std: np.ndarray


@dataclass(slots=True)
class AcousticsAccumulator:
    """Streaming corpus sums. Mutable by design: filled chart by chart and
    merged across worker processes."""
    signal_names: tuple[str, ...]
    n_rows: int        # feature rows in the spectral maps (mel + octopus)
    half: int
    curve_sum: np.ndarray = field(init=False)
    curve_sumsq: np.ndarray = field(init=False)
    map_sum: np.ndarray = field(init=False)
    count: np.ndarray = field(init=False)
    scalar_sum: np.ndarray = field(init=False)
    scalar_sumsq: np.ndarray = field(init=False)
    scalar_hist: np.ndarray = field(init=False)
    charts_with_group: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        g, s, w = len(GROUPS), len(self.signal_names), 2 * self.half + 1
        self.curve_sum = np.zeros((g, s, w))
        self.curve_sumsq = np.zeros((g, s, w))
        self.map_sum = np.zeros((g, self.n_rows, w))
        self.count = np.zeros(g, dtype=np.int64)
        self.scalar_sum = np.zeros((g, s, len(SCALARS)))
        self.scalar_sumsq = np.zeros((g, s, len(SCALARS)))
        self.scalar_hist = np.zeros((g, s, len(SCALARS), HIST_BINS), dtype=np.int64)
        self.charts_with_group = np.zeros(g, dtype=np.int64)

    def add(self, gi: int, win: np.ndarray, spec_win: np.ndarray,
            scalars: np.ndarray) -> None:
        if not len(win):
            return
        self.curve_sum[gi] += win.sum(axis=0)
        self.curve_sumsq[gi] += (win.astype(np.float64) ** 2).sum(axis=0)
        self.map_sum[gi] += spec_win.sum(axis=0)
        self.count[gi] += len(win)
        self.scalar_sum[gi] += scalars.sum(axis=0)
        self.scalar_sumsq[gi] += (scalars.astype(np.float64) ** 2).sum(axis=0)
        edges = np.linspace(*HIST_RANGE, HIST_BINS + 1)
        clipped = np.clip(scalars, HIST_RANGE[0], HIST_RANGE[1] - 1e-6)
        idx = np.searchsorted(edges, clipped, side="right") - 1
        for si in range(scalars.shape[1]):
            for ki in range(scalars.shape[2]):
                self.scalar_hist[gi, si, ki] += np.bincount(idx[:, si, ki], minlength=HIST_BINS)
        self.charts_with_group[gi] += 1

    def merge(self, other: AcousticsAccumulator) -> None:
        for name in ("curve_sum", "curve_sumsq", "map_sum", "count", "scalar_sum",
                     "scalar_sumsq", "scalar_hist", "charts_with_group"):
            getattr(self, name).__iadd__(getattr(other, name))

    def scalar_moments(self) -> ScalarMoments:
        n = np.maximum(self.count, 1)[:, None, None]
        mean = self.scalar_sum / n
        var = np.maximum(self.scalar_sumsq / n - mean ** 2, 0.0)
        return ScalarMoments(mean=mean, std=np.sqrt(var))


@dataclass(frozen=True, slots=True)
class ChartResult:
    """Per-chart output of `analyze_chart`: corpus sums + one CSV row."""
    acc: AcousticsAccumulator
    row: dict[str, float | int | str]


def analyze_chart(
    onsets: Sequence[Onset],
    features: np.ndarray,
    bank: SignalBank,
    chart_id: str,
    cfg: AcousticsConfig,
    spec_rows: np.ndarray,
) -> ChartResult:
    """Accumulate all groups for one chart.

    `spec_rows` is the (R, T) matrix used for the spectral maps: mel rows
    centered per band plus octopus rows, prepared once per audio file.
    """
    acc = AcousticsAccumulator(bank.names, spec_rows.shape[0], cfg.half_window)
    groups = classify_events(onsets, cfg).times
    all_t = np.unique([o.time_ms for o in onsets]).astype(np.int64)
    groups["random"] = random_times(
        int(all_t[0]) if len(all_t) else 0, int(all_t[-1]) if len(all_t) else 0,
        len(all_t), chart_id,
    )
    n_frames = bank.values.shape[1]
    row: dict[str, float | int | str] = {"chart_id": chart_id}
    for gi, g in enumerate(GROUPS):
        fr = valid_frames(frames_of(groups[g], cfg.frame_ms), n_frames, cfg.half_window)
        row[f"n_{g}"] = int(len(fr))
        if not len(fr):
            continue
        win = gather_windows(bank.values, fr, cfg.half_window)
        spec = gather_windows(spec_rows, fr, cfg.half_window)
        sc = window_scalars(win, cfg.half_window)
        acc.add(gi, win, spec, sc)
        means = sc.mean(axis=0)
        for si, s in enumerate(bank.names):
            for ki, k in enumerate(SCALARS):
                if k in ("peak10", "delta50"):
                    row[f"{g}__{s}__{k}"] = round(float(means[si, ki]), 4)
    return ChartResult(acc=acc, row=row)


def spectral_rows(features: np.ndarray, n_mels: int) -> np.ndarray:
    """Mel rows minus each band's song mean (dB) + raw octopus rows."""
    mel = features[:n_mels].astype(np.float32)
    mel = mel - mel.mean(axis=1, keepdims=True)
    if features.shape[0] > n_mels:
        return np.concatenate([mel, features[n_mels:].astype(np.float32)], axis=0)
    return mel
