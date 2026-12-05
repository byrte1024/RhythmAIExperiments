"""Memory-lean feature extraction must match the original outputs exactly.

The octopus pipeline and the mel sampler were rewritten to bound peak
memory on long songs (a 30-minute track peaked at ~9 GB). The reference
implementation below is the pre-rewrite octopus code, kept verbatim
(renamed) so any future change that alters values fails here.
"""
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch

import osu.taiko2.domain.octopus as octopus
from osu.taiko2.domain.octopus import (
    compute_gradient,
    compute_group_delays,
    erb_space,
    gammatone_ir,
)
from osu.taiko2.samplers.mel import MelSampler, MelSamplerConfig


# ---- reference: original implementation (git HEAD before 2026-11-15) ----

def _ref_group_delay(
    onset_fn: np.ndarray, cfs: np.ndarray, hop_ms: float = 1.0,
    order: int = 4, erb_q: float = 9.26449, erb_min_bw: float = 24.7,
    erb_bw_coeff: float = 1.019,
) -> np.ndarray:
    """Shift each channel forward to align broadband transients."""
    delays_ms = compute_group_delays(cfs, order, erb_q, erb_min_bw, erb_bw_coeff)
    max_delay = delays_ms.max()
    compensated = np.zeros_like(onset_fn)
    for ch in range(onset_fn.shape[0]):
        shift = int(round((max_delay - delays_ms[ch]) / hop_ms))
        if shift > 0:
            compensated[ch, shift:] = onset_fn[ch, :-shift]
        else:
            compensated[ch] = onset_fn[ch]
    return compensated


def _ref_filterbank(
    audio: np.ndarray, sr: int,
    n_filters: int = 128, low_freq: float = 50.0, high_freq: float = 8000.0,
    order: int = 4, ir_duration: float = 0.025, iir_stable_hz: float = 220.0,
    hop_ms: float = 1.0, max_workers: int = 8,
    erb_q: float = 9.26449, erb_min_bw: float = 24.7,
    erb_bw_coeff: float = 1.019,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Hybrid IIR/FIR gammatone -> rectify -> max-pool downsample.

    Returns (envelopes, center_freqs, n_frames).
    envelopes: (n_filters, n_frames) float32 at hop_ms resolution.
    """
    from scipy.signal import lfilter, gammatone, oaconvolve

    high = min(high_freq, sr // 2 - 100)
    cfs = erb_space(low_freq, high, n_filters, erb_q, erb_min_bw)
    n = len(audio)
    hop_samples = max(1, int(sr * hop_ms / 1000))
    n_frames = n // hop_samples
    trim = n_frames * hop_samples

    env_ds = np.zeros((n_filters, n_frames), dtype=np.float32)

    iir_idx = [i for i, cf in enumerate(cfs) if cf >= iir_stable_hz]
    fir_idx = [i for i, cf in enumerate(cfs) if cf < iir_stable_hz]

    iir_coeffs = {i: gammatone(cfs[i], 'iir', fs=sr) for i in iir_idx}
    fir_irs = {
        i: gammatone_ir(sr, cfs[i], order, ir_duration, erb_q, erb_min_bw, erb_bw_coeff)
        for i in fir_idx
    }

    audio_f64 = audio.astype(np.float64)

    def process_iir(i: int) -> tuple[int, np.ndarray]:
        b, a = iir_coeffs[i]
        filtered = lfilter(b, a, audio_f64)
        return i, np.abs(filtered[:trim]).reshape(n_frames, hop_samples).max(axis=1).astype(np.float32)

    def process_fir(i: int) -> tuple[int, np.ndarray]:
        filtered = oaconvolve(audio, fir_irs[i], mode='same')
        return i, np.abs(filtered[:trim]).reshape(n_frames, hop_samples).max(axis=1).astype(np.float32)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for i, env in pool.map(process_iir, iir_idx):
            env_ds[i] = env
        for i, env in pool.map(process_fir, fir_idx):
            env_ds[i] = env

    return env_ds, cfs, n_frames


def _ref_compute_gradient(
    audio: np.ndarray, sr: int,
    n_filters: int = 128, low_freq: float = 50.0, high_freq: float = 8000.0,
    order: int = 4, ir_duration: float = 0.025, iir_stable_hz: float = 220.0,
    hop_ms: float = 1.0, max_workers: int = 8,
    onset_lookback: int = 3,
    sync_window_ms: float = 1.5, peak_percentile: float = 90.0,
    gradient_step: int = 1, gradient_cell_width_frac: float = 0.25,
    gradient_nonlinearity_exp: float = 1.5,
    compensate_group_delay: bool = True, norm_percentile: float = 99.9,
    erb_q: float = 9.26449, erb_min_bw: float = 24.7,
    erb_bw_coeff: float = 1.019,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Full octopus gradient pipeline.

    Returns (gradient, center_freqs, n_cells).
    gradient: (n_cells, n_frames) float32 normalized [0, 1] per cell.
    """
    env_ds, cfs, n_frames = _ref_filterbank(
        audio, sr, n_filters, low_freq, high_freq, order, ir_duration,
        iir_stable_hz, hop_ms, max_workers, erb_q, erb_min_bw, erb_bw_coeff,
    )

    # Onset function: log-domain derivative.
    eps = 1e-10
    log_env = np.log(env_ds + eps)
    k = onset_lookback
    onset_fn = np.zeros_like(log_env)
    onset_fn[:, k:] = np.maximum(0, log_env[:, k:] - log_env[:, :-k])

    # Group delay compensation.
    if compensate_group_delay:
        onset_fn = _ref_group_delay(
            onset_fn, cfs, hop_ms, order, erb_q, erb_min_bw, erb_bw_coeff,
        )

    # Dense cell ranges.
    w = max(4, int(n_filters * gradient_cell_width_frac))
    step = gradient_step
    cell_ranges: list[tuple[int, int]] = []
    lo = 0
    while lo + w <= n_filters:
        cell_ranges.append((lo, lo + w))
        lo += step
    if cell_ranges and cell_ranges[-1][1] < n_filters:
        cell_ranges.append((n_filters - w, n_filters))
    n_cells = len(cell_ranges)

    # Peak detection: vectorized across all channels.
    sync_half = max(1, int(sync_window_ms / hop_ms))
    thresh = np.percentile(onset_fn, peak_percentile, axis=1, keepdims=True)
    above = onset_fn > thresh
    local_max = np.zeros_like(above)
    local_max[:, 1:-1] = (
        (onset_fn[:, 1:-1] > onset_fn[:, :-2]) &
        (onset_fn[:, 1:-1] >= onset_fn[:, 2:])
    )
    peak_map = (above & local_max).astype(np.float32)

    win = np.ones(2 * sync_half + 1, dtype=np.float32)
    peak_windowed = np.zeros_like(peak_map)
    for ch in range(n_filters):
        peak_windowed[ch] = np.convolve(peak_map[ch], win, mode='same')
    peak_windowed = np.clip(peak_windowed, 0, 1)

    # Cumulative sums for O(1) per-cell computation.
    pw_cumsum = np.vstack([
        np.zeros((1, n_frames), dtype=np.float32),
        np.cumsum(peak_windowed, axis=0),
    ])
    onset_cumsum = np.vstack([
        np.zeros((1, n_frames), dtype=np.float32),
        np.cumsum(onset_fn, axis=0),
    ])

    octopus = np.zeros((n_cells, n_frames), dtype=np.float32)
    for ci, (lo, hi) in enumerate(cell_ranges):
        n_chan = hi - lo
        n_active = pw_cumsum[hi] - pw_cumsum[lo]
        magnitude = onset_cumsum[hi] - onset_cumsum[lo]
        octopus[ci] = (n_active / n_chan) ** gradient_nonlinearity_exp * magnitude

    # Per-cell normalization to [0, 1].
    for ci in range(n_cells):
        mx = np.percentile(octopus[ci], norm_percentile - 0.4)
        if mx > 0:
            octopus[ci] = np.clip(octopus[ci] / mx, 0, 1)

    return octopus, cfs, n_cells


# ---- tests ----

def _audio(seconds: float, sr: int = 22000, seed: int = 0) -> np.ndarray:
    """Clicks + decaying tones + noise, so peaks and onsets exist."""
    rng = random.Random(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    y = np.zeros(n, dtype=np.float64)
    for k in range(int(seconds * 4)):
        start = rng.randint(0, n - 1)
        f = rng.choice((110.0, 440.0, 1760.0, 3500.0))
        seg = slice(start, min(n, start + sr // 4))
        tt = t[seg] - t[start]
        y[seg] += np.sin(2 * np.pi * f * tt) * np.exp(-tt * 12)
    y += np.asarray([rng.uniform(-0.01, 0.01) for _ in range(n)])
    return y.astype(np.float32)


@pytest.mark.parametrize("seconds", [3.0, 7.3])
def test_octopus_matches_reference(seconds):
    y = _audio(seconds)
    ref, ref_cfs, ref_n = _ref_compute_gradient(y, 22000)
    new, cfs, n = compute_gradient(y, 22000)
    assert n == ref_n and np.array_equal(cfs, ref_cfs)
    assert new.dtype == ref.dtype and np.array_equal(new, ref)


def test_octopus_worker_cap_does_not_change_values(monkeypatch):
    y = _audio(3.0, seed=1)
    ref, _, _ = _ref_compute_gradient(y, 22000)
    monkeypatch.setattr(octopus, "FILTER_MEMORY_BUDGET_BYTES", 1)  # forces 1 worker
    new, _, _ = compute_gradient(y, 22000)
    assert np.array_equal(new, ref)


def test_group_delay_inplace_matches_copy():
    y = _audio(2.0, seed=2)
    rng = random.Random(3)
    onset = np.asarray([[rng.random() for _ in range(500)] for _ in range(16)], dtype=np.float32)
    cfs = erb_space(50.0, 8000.0, 16)
    expected = _ref_group_delay(onset, cfs)
    work = onset.copy()
    out = octopus.apply_group_delay_compensation(work, cfs, inplace=True)
    assert out is work and np.array_equal(work, expected)
    assert np.array_equal(octopus.apply_group_delay_compensation(onset, cfs), expected)


@pytest.mark.parametrize("chunk", [24_000, 997, 200, 8, 1])
def test_mel_chunked_matches_torchaudio(chunk):
    y = _audio(6.0, seed=4)
    m = MelSampler(MelSamplerConfig(hop_divisor=200))
    m.chunk_frames = chunk
    new = m._transform(y)
    with torch.no_grad():
        ref = m._amp_to_db(m._mel_transform(torch.from_numpy(y))).numpy().astype(np.float32)
    assert new.shape == ref.shape and np.array_equal(new, ref)


def test_prepare_dataset_streams_packs(tmp_path: Path):
    from osu.taiko2.cli.prepare_dataset import ScanStats, _iter_packs
    osu = """osu file format v14
[General]
AudioFilename: a.mp3
Mode: 3
[Metadata]
Title: T
Version: V
[Difficulty]
CircleSize:4
[HitObjects]
64,192,1000,1,0,0:0:0:0:
"""
    paths = []
    for i in range(3):
        p = tmp_path / f"{i}.osz"
        with zipfile.ZipFile(p, "w") as z:
            if i != 1:
                z.writestr("c.osu", osu)
            z.writestr("a.mp3", b"")
        paths.append(p)
    stats = ScanStats()
    it = _iter_packs(paths, ("mania",), None, stats)
    assert stats.packs == 0  # nothing parsed before iteration starts
    first = next(it)
    assert first.basename == "0" and stats.packs == 1
    rest = list(it)
    assert [p.basename for p in rest] == ["2"]
    assert (stats.packs, stats.tracks, stats.skipped) == (2, 2, 1)
