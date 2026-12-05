"""#027 plumbing: the mania timing view, sampler-side feature row slicing,
and step-based eval cadence + epoch logging in the trainer."""
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from osu.taiko2.data_samplers import TaikoDetectionSampler, TaikoDetectionSamplerConfig
from osu.taiko2.data_samplers.event_views import (
    EventArrays,
    apply_event_view,
    resolve_event_view,
    timing_view,
)
from osu.taiko2.dataset import _safe_filename
from osu.taiko2.domain.beatmap import Onset, OnsetBinned, OnsetKind
from osu.taiko2.domain.dataset import ChartEntry, DatasetManifest, MelSamplerConfig
from osu.taiko2.domain.training import RunSpec, TrainerConfig
from osu.taiko2.parsing.mania import collapse_times
from osu.taiko2.persistence.events import _KIND_ORDER, save_events
from osu.taiko2.persistence.features import save_features
from osu.taiko2.persistence.manifest import save_manifest
from osu.taiko2.training.loop import eval_interval_steps

TAP = OnsetKind.MANIA_TAP
START = OnsetKind.MANIA_HOLD_START
END = OnsetKind.MANIA_HOLD_END


def _arrays(rows: list[tuple[int, OnsetKind]]) -> EventArrays:
    """rows of (time_ms, kind); bin = time_ms // 5."""
    return EventArrays(
        bins=np.array([t // 5 for t, _ in rows], dtype=np.int64),
        times_ms=np.array([t for t, _ in rows], dtype=np.int64),
        kind_ids=np.array([_KIND_ORDER.index(k) for _, k in rows], dtype=np.uint8),
    )


class TestTimingView:
    def test_chord_collapses_to_one_event(self):
        ev = timing_view(_arrays([(1000, TAP), (1000, TAP), (1000, START), (1500, TAP)]))
        assert list(ev.times_ms) == [1000, 1500]
        assert list(ev.bins) == [200, 300]

    def test_press_and_release_same_ms_is_one_event(self):
        ev = timing_view(_arrays([(2000, END), (2000, TAP)]))
        assert list(ev.times_ms) == [2000]

    def test_distinct_ms_in_same_bin_dedupes(self):
        ev = timing_view(_arrays([(1000, TAP), (1003, END), (1005, TAP)]))
        assert list(ev.bins) == [200, 201]
        assert list(ev.times_ms) == [1000, 1005]

    def test_drop_release_only(self):
        rows = [(1000, START), (1400, END), (2000, END), (2000, TAP), (2500, TAP)]
        ev = timing_view(_arrays(rows), drop_release_only=True)
        # 1400 is release-only -> dropped; 2000 has a press -> kept
        assert list(ev.times_ms) == [1000, 2000, 2500]

    def test_empty(self):
        ev = timing_view(_arrays([]))
        assert ev.bins.size == 0

    def test_matches_collapse_times_on_random_charts(self):
        rng = random.Random(7)
        kinds = (TAP, START, END)
        for _ in range(50):
            rows = sorted(
                ((rng.randrange(0, 5000) * 5, rng.choice(kinds))
                 for _ in range(rng.randrange(1, 60))),
                key=lambda r: r[0],
            )
            onsets = tuple(Onset(time_ms=t, kind=k, column=0) for t, k in rows)
            want = [o.time_ms for o in collapse_times(onsets)]
            got = list(timing_view(_arrays(rows)).times_ms)
            assert got == want  # times are multiples of 5 ms -> no bin dedupe

    def test_resolve(self):
        assert resolve_event_view("auto", "mania") == "timing"
        assert resolve_event_view("auto", "taiko") == "raw"
        assert resolve_event_view("timing_presses", "taiko") == "timing_presses"
        with pytest.raises(ValueError):
            resolve_event_view("bogus", "mania")
        with pytest.raises(ValueError):
            apply_event_view(_arrays([(0, TAP)]), "auto")


# ─────────────────────────── sampler ──────────────────────────────────

N_FRAMES = 4_000
MANIA_ROWS = [  # (time_ms, column, kind)
    (1000, 0, TAP), (1000, 3, TAP),
    (1500, 1, START), (2000, 1, END), (2000, 2, TAP),
    (2600, 0, START), (3000, 0, END),
    (3500, 1, TAP),
]


def _entry(chart_id: str, bset: str, mode: str, n_events: int) -> ChartEntry:
    return ChartEntry(
        chart_id=chart_id, beatmap_id=chart_id, beatmapset_id=bset,
        artist="a", title="t", difficulty_version="d",
        overall_difficulty=5.0, star_rating=None,
        density_mean=2.4, density_peak=3, density_std=0.5,
        duration_s=2.5, total_events=n_events,
        audio_filename="a.mp3", features_path=Path("features") / f"{bset}.npy",
        n_frames=N_FRAMES, mode=mode, key_count=4 if mode == "mania" else None,
    )


@pytest.fixture
def mixed_dataset(tmp_path: Path) -> Path:
    """One mania chart and one taiko chart, 177-row features whose value
    equals the row index (so slicing is visible)."""
    ds = tmp_path / "ds"
    (ds / "events").mkdir(parents=True)
    feat = np.repeat(np.arange(177, dtype=np.float32)[:, None], N_FRAMES, axis=1)
    entries = []
    for bset in ("m", "t"):
        save_features(feat, ds / "features" / f"{bset}.npy")
    mania = tuple(OnsetBinned(time_ms=t, kind=k, bin=t // 5, column=c) for t, c, k in MANIA_ROWS)
    save_events(mania, ds / "events" / f"{_safe_filename('m [d]')}.npz")
    entries.append(_entry("m [d]", "m", "mania", 6))
    taiko = tuple(OnsetBinned(time_ms=t, kind=OnsetKind.DON, bin=t // 5)
                  for t in (1000, 1000, 1500))  # duplicate kept in raw view
    save_events(taiko, ds / "events" / f"{_safe_filename('t [d]')}.npz")
    entries.append(_entry("t [d]", "t", "taiko", 3))
    save_manifest(DatasetManifest(name="x", created_at="t", sampler_config=MelSamplerConfig(),
                                  charts=tuple(entries)), ds / "manifest.json")
    return ds


def _sampler(ds: Path, **kw) -> TaikoDetectionSampler:
    s = TaikoDetectionSampler(TaikoDetectionSamplerConfig(
        batch_size=4, dataset_root=ds, a_bins=50, b_bins=50, c_events=8, d_events=8,
        min_cursor_bin=0, allowed_overlap_forward=0, allowed_overlap_back=0, **kw,
    ))
    s.load_data()
    return s


class TestSamplerViews:
    def test_auto_collapses_mania_and_keeps_taiko(self, mixed_dataset: Path):
        s = _sampler(mixed_dataset)
        mania = s.get_chart_by_id("m [d]")
        assert [o.time_ms for o in mania.track.onsets] == [1000, 1500, 2000, 2600, 3000, 3500]
        assert mania.track.mode == "mania" and mania.track.key_count == 4
        taiko = s.get_chart_by_id("t [d]")
        assert [o.time_ms for o in taiko.track.onsets] == [1000, 1000, 1500]

    def test_raw_view_keeps_lane_events(self, mixed_dataset: Path):
        s = _sampler(mixed_dataset, event_view="raw")
        assert len(s.get_chart_by_id("m [d]").track.onsets) == len(MANIA_ROWS)

    def test_auto_equals_raw_for_taiko(self, mixed_dataset: Path):
        a, r = _sampler(mixed_dataset), _sampler(mixed_dataset, event_view="raw")
        ia, ir = a.chart_ids().index("t [d]"), r.chart_ids().index("t [d]")
        sa = [x for x in a._samples if x[0] == ia]
        sr = [x for x in r._samples if x[0] == ir]
        assert [e for _, e in sa] == [e for _, e in sr]
        for (ca, ea), (cr, er) in zip(sa, sr):
            x = a._build_sample(sample_id=0, ctx=a._build_context(ca, ea))
            y = r._build_sample(sample_id=0, ctx=r._build_context(cr, er))
            assert x.past_events == y.past_events and x.future_events == y.future_events
            assert np.array_equal(x.audio_past, y.audio_past)

    def test_sample_grid_uses_collapsed_events(self, mixed_dataset: Path):
        s = _sampler(mixed_dataset)
        idx = s.chart_ids().index("m [d]")
        assert len([1 for c, _ in s._samples if c == idx]) == 6 + 1

    def test_timing_presses_drops_release_only_and_recomputes_density(self, mixed_dataset: Path):
        s = _sampler(mixed_dataset, event_view="timing_presses")
        chart = s.get_chart_by_id("m [d]")
        # 3000 is release-only; 2000 has a tap
        assert [o.time_ms for o in chart.track.onsets] == [1000, 1500, 2000, 2600, 3500]
        assert chart.track.density.total_events == 5
        assert chart.track.density.mean == round(5 / 2.5, 3)

    def test_timing_keeps_manifest_density(self, mixed_dataset: Path):
        chart = _sampler(mixed_dataset).get_chart_by_id("m [d]")
        assert chart.track.density.mean == 2.4

    def test_feature_rows_slice(self, mixed_dataset: Path):
        s = _sampler(mixed_dataset, feature_rows=(0, 80))
        x = s.raw_sample(3)
        assert x.audio_past.shape == (80, 50) and x.audio_future.shape == (80, 50)
        assert x.audio_future[:, 0].tolist() == list(range(80))
        full = _sampler(mixed_dataset).raw_sample(3)
        assert full.audio_past.shape[0] == 177

    def test_feature_rows_validated(self):
        with pytest.raises(ValueError):
            TaikoDetectionSamplerConfig(batch_size=4, feature_rows=(80, 80))

    def test_freq_roll_only_touches_sliced_rows(self, mixed_dataset: Path):
        from osu.taiko2.domain.augmentation import AugmentationPipeline
        from osu.taiko2.training.augmentations import build_exp45_post_augs
        post = build_exp45_post_augs(seed=0, freq_roll_section_boundary=None)
        s = TaikoDetectionSampler(TaikoDetectionSamplerConfig(
            batch_size=4, dataset_root=mixed_dataset, a_bins=50, b_bins=50, c_events=8, d_events=8,
            min_cursor_bin=0, allowed_overlap_forward=0, allowed_overlap_back=0,
            feature_rows=(0, 80),
        ), pipeline=AugmentationPipeline(post=tuple(post)))
        s.load_data()
        for n in range(s.count_samples()):
            x = s.augment_sample(n)
            assert x.audio_past.shape[0] == 80
            assert float(x.audio_past.max()) < 80.0  # no octopus row leaked in


# ─────────────────────────── trainer ──────────────────────────────────

class TestEvalCadence:
    def test_eval_every_steps_overrides(self):
        cfg = TrainerConfig(evals_per_epoch=4, eval_every_steps=20_674)
        assert eval_interval_steps(cfg, 123_188) == 20_674

    def test_falls_back_to_evals_per_epoch(self):
        assert eval_interval_steps(TrainerConfig(evals_per_epoch=4), 82_696) == 20_674
        assert eval_interval_steps(TrainerConfig(evals_per_epoch=0.5), 100) == 200

    def test_loop_logs_schedule_and_epoch_frac(self, tmp_path: Path):
        from osu.taiko2.domain.metrics import MetricSet
        from osu.taiko2.training import OnsetMetric, OnsetMetricConfig, train
        from osu.taiko2.tests.test_training import TestEndToEndLoop

        _, train_s, val_s, model, loss, adapter = TestEndToEndLoop()._make_all(tmp_path)
        spec = RunSpec(root=tmp_path / "runs", name="r")
        n_train = train_s.count_samples()
        steps_per_epoch = -(-n_train // 4)
        cfg = TrainerConfig(
            epochs=2, batch_size=4, learning_rate=1e-3, weight_decay=0.0,
            evals_per_epoch=1, eval_every_steps=3, metric_to_watch="onset/miss",
            metric_lower_is_better=True,
        )
        train(spec=spec, trainer_config=cfg, model=model, loss=loss, adapter=adapter,
              train_sampler=train_s, val_sampler=val_s,
              val_metrics=MetricSet(OnsetMetric(OnsetMetricConfig(b_pred=40))),
              device=torch.device("cpu"))
        rows = [json.loads(l) for l in spec.metrics_path.read_text().splitlines() if l]
        start = [r for r in rows if r["event"] == "train_start"]
        assert len(start) == 1
        assert start[0]["steps_per_epoch"] == steps_per_epoch
        assert start[0]["total_steps"] == 2 * steps_per_epoch
        assert start[0]["eval_every_steps"] == 3
        evals = [r for r in rows if r["event"] == "eval"]
        assert evals and all(r["step"] % 3 == 0 for r in evals)
        for r in evals:
            assert r["epoch_frac"] == pytest.approx(r["step"] / steps_per_epoch, abs=1e-6)
        assert "epoch_frac" in [r for r in rows if r["event"] == "train_end"][0]


def test_stop_after_step_ends_after_that_eval(tmp_path: Path):
    from osu.taiko2.domain.metrics import MetricSet
    from osu.taiko2.tests.test_training import TestEndToEndLoop
    from osu.taiko2.training import OnsetMetric, OnsetMetricConfig, train

    _, train_s, val_s, model, loss, adapter = TestEndToEndLoop()._make_all(tmp_path)
    spec = RunSpec(root=tmp_path / "runs", name="s")
    cfg = TrainerConfig(
        epochs=50, batch_size=4, learning_rate=1e-3, weight_decay=0.0,
        eval_every_steps=2, stop_after_step=4, metric_to_watch="onset/miss",
        metric_lower_is_better=True,
    )
    state = train(spec=spec, trainer_config=cfg, model=model, loss=loss, adapter=adapter,
                  train_sampler=train_s, val_sampler=val_s,
                  val_metrics=MetricSet(OnsetMetric(OnsetMetricConfig(b_pred=40))),
                  device=torch.device("cpu"))
    assert state.step == 4
    rows = [json.loads(l) for l in spec.metrics_path.read_text().splitlines() if l]
    assert [r["step"] for r in rows if r["event"] == "eval"] == [2, 4]
    start = [r for r in rows if r["event"] == "train_start"][0]
    assert start["total_steps"] == 50 * start["steps_per_epoch"]  # LR schedule untouched
