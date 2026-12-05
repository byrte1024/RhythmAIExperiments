"""#026 analyzer: event grouping, windows, scalars, accumulation, report."""
import numpy as np
import pytest

from osu.taiko2.analysis.mania_acoustics import (
    GROUPS,
    SCALARS,
    AcousticsAccumulator,
    AcousticsConfig,
    analyze_chart,
    classify_events,
    compute_signals,
    gather_windows,
    random_times,
    spectral_rows,
    valid_frames,
    window_scalars,
)
from osu.taiko2.analysis.mania_acoustics_report import (
    chart_level,
    cohens_d,
    hist_median,
    summarize,
)
from osu.taiko2.domain.beatmap import Onset, OnsetKind

TAP = OnsetKind.MANIA_TAP
START = OnsetKind.MANIA_HOLD_START
END = OnsetKind.MANIA_HOLD_END
CFG = AcousticsConfig()


def _o(t, k, c):
    return Onset(time_ms=t, kind=k, column=c)


class TestClassify:
    def test_groups(self):
        onsets = [
            _o(1000, TAP, 0), _o(1000, TAP, 1),           # tap chord
            _o(2000, START, 0),                            # hold start
            _o(2500, END, 0), _o(2505, TAP, 1),            # release 5 ms from a press
            _o(3000, START, 2), _o(3600, END, 2),          # isolated, clean release
            _o(4000, START, 3), _o(4400, END, 3), _o(4450, TAP, 0),  # isolated, not clean
            _o(5000, TAP, 1), _o(5000, END, 2),            # press with a release: not a tap
        ]
        g = classify_events(onsets, CFG).times
        assert list(g["tap"]) == [1000, 4450]  # 2505 sits 5 ms from a release
        assert list(g["hold_start"]) == [2000, 3000, 4000]
        assert list(g["release_on_press"]) == [2500, 5000]
        assert list(g["release_isolated"]) == [3600, 4400]
        assert list(g["release_clean"]) == [3600]

    def test_same_ms_releases_count_once(self):
        onsets = [_o(0, START, 0), _o(0, START, 1), _o(500, END, 0), _o(500, END, 1)]
        g = classify_events(onsets, CFG).times
        assert list(g["release_clean"]) == [500]


def test_random_times_deterministic_and_bounded():
    a = random_times(1000, 5000, 50, "chart A")
    assert np.array_equal(a, random_times(1000, 5000, 50, "chart A"))
    assert not np.array_equal(a, random_times(1000, 5000, 50, "chart B"))
    assert a.min() >= 1000 and a.max() <= 5000 and list(a) == sorted(a)
    assert len(random_times(10, 5, 3, "x")) == 0


class TestWindows:
    def test_gather_and_valid(self):
        x = np.arange(20, dtype=np.float32)[None, :]
        fr = valid_frames(np.array([1, 5, 18]), 20, 2)
        assert list(fr) == [5]
        assert gather_windows(x, fr, 2)[0, 0].tolist() == [3, 4, 5, 6, 7]

    def test_scalars_on_step_down(self):
        half = 40
        w = np.ones((1, 1, 2 * half + 1), dtype=np.float32)
        w[0, 0, half + 1:] = -1.0  # energy drops right after the event
        sc = window_scalars(w, half)[0, 0]
        assert sc[SCALARS.index("level")] == 1.0
        assert sc[SCALARS.index("delta50")] == pytest.approx(-2.0)
        assert sc[SCALARS.index("delta100")] == pytest.approx(-2.0)


def test_signals_shape_and_zscore():
    feats = np.zeros((90, 300), dtype=np.float16)
    feats[:80, 100:] = 10.0
    feats[80:, 100] = 1.0
    bank = compute_signals(feats, 80)
    assert bank.names[-1] == "octopus" and bank.values.shape == (7, 300)
    assert abs(float(bank.values[0].mean())) < 1e-5
    assert int(np.argmax(bank.values[bank.names.index("flux_pos")])) == 100
    assert compute_signals(feats[:80], 80).names[-1] == "flux_neg"


def _synthetic_chart():
    """Loud plateaus that start at hold starts and end at releases."""
    n_frames = 4000
    feats = np.full((90, n_frames), -40.0, dtype=np.float32)
    feats[80:] = 0.0
    onsets = []
    for k in range(10):
        start_ms, end_ms = 2000 + k * 1500, 2000 + k * 1500 + 600
        a, b = start_ms // 5, end_ms // 5
        feats[:80, a:b] = 0.0
        feats[80:, a] = 1.0
        onsets += [_o(start_ms, START, k % 4), _o(end_ms, END, k % 4)]
    return onsets, feats


def test_analyze_chart_release_energy_falls():
    onsets, feats = _synthetic_chart()
    bank = compute_signals(feats, 80)
    res = analyze_chart(onsets, feats, bank, "synthetic", CFG, spectral_rows(feats, 80))
    assert res.row["n_release_clean"] == 10 and res.row["n_hold_start"] == 10
    assert res.row["release_clean__energy__delta50"] < -1.0
    assert res.row["hold_start__energy__delta50"] > 1.0
    assert res.row["hold_start__octopus__peak10"] > res.row["release_clean__octopus__peak10"]

    summary = summarize(res.acc, [res.row], CFG)
    rel = summary["groups"]["release_clean"]["signals"]["energy"]["delta50"]
    assert rel["d_vs_random"] < 0
    assert summary["groups"]["release_clean"]["n_events"] == 10


def test_accumulator_merge_adds():
    onsets, feats = _synthetic_chart()
    bank = compute_signals(feats, 80)
    spec = spectral_rows(feats, 80)
    a = analyze_chart(onsets, feats, bank, "a", CFG, spec).acc
    b = analyze_chart(onsets, feats, bank, "a", CFG, spec).acc
    count = a.count.copy()
    curve = a.curve_sum.copy()
    a.merge(b)
    assert np.array_equal(a.count, 2 * count)
    assert np.allclose(a.curve_sum, 2 * curve)


def test_report_helpers():
    assert cohens_d(1.0, 1.0, 0.0, 1.0) == 1.0
    acc = AcousticsAccumulator(("energy",), 1, 2)
    h = acc.scalar_hist[0, 0, 0]
    h[120] = 10  # bin [0.0, 0.05)
    assert hist_median(h) == pytest.approx(0.025)
    rows = [{"n_tap": 30, "n_random": 30, "tap__energy__delta50": -1.0,
             "random__energy__delta50": 0.0},
            {"n_tap": 5, "n_random": 30, "tap__energy__delta50": 5.0,
             "random__energy__delta50": 0.0}]
    out = chart_level(rows, "tap", "energy", "delta50")
    assert out["n_charts"] == 1 and out["frac_charts_below_random"] == 1.0
    assert len(GROUPS) == 6
