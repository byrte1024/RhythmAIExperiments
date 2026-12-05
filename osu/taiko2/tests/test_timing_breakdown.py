"""#027 hit / miss breakdown: event classification, scoring, FP attribution,
and the CLI end to end on a synthetic dataset + prediction bundles."""
import csv
import gzip
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from osu.taiko2.analysis.timing_breakdown import (
    BreakdownAccumulator,
    HoldSpan,
    analyze_chart,
    classify_timing_events,
    hold_spans,
    nearest_signed,
    wilson,
)
from osu.taiko2.domain.beatmap import OnsetBinned, OnsetKind
from osu.taiko2.domain.chart import gt_match_metrics
from osu.taiko2.persistence.events import _KIND_ORDER

TAP, START, END = (_KIND_ORDER.index(k) for k in
                   (OnsetKind.MANIA_TAP, OnsetKind.MANIA_HOLD_START, OnsetKind.MANIA_HOLD_END))
DON, KA = _KIND_ORDER.index(OnsetKind.DON), _KIND_ORDER.index(OnsetKind.KA)

# (time_ms, kind_id, column)
ROWS = [
    (1000, TAP, 0), (1000, TAP, 3),            # chord of 2 taps
    (1500, START, 1),                          # hold start
    (2000, END, 1), (2000, TAP, 2),            # press with release
    (2500, START, 0), (2500, TAP, 1),          # mixed press
    (3000, END, 0),                            # release, next press 3005 -> near
    (3005, TAP, 3),
    (3500, START, 2), (4000, END, 2),          # release, next press 4050 -> semi isolated
    (4050, TAP, 0),
    (5000, START, 1), (6000, END, 1),          # release, nothing near -> clean
]


def _cols():
    t = np.array([r[0] for r in ROWS]); k = np.array([r[1] for r in ROWS]); c = np.array([r[2] for r in ROWS])
    return t, k, c


class TestClassify:
    def test_compositions(self):
        ev = classify_timing_events(*_cols())
        got = dict(zip(ev.time_ms.tolist(), ev.composition))
        assert got == {
            1000: "tap_only", 1500: "hold_start_only", 2000: "press_with_release",
            2500: "mixed_press", 3000: "release_near_press", 3005: "tap_only",
            3500: "hold_start_only", 4000: "release_semi_isolated", 4050: "tap_only",
            5000: "hold_start_only", 6000: "release_clean",
        }

    def test_chord_and_lanes(self):
        ev = classify_timing_events(*_cols())
        i = list(ev.time_ms).index(1000)
        assert ev.chord_size[i] == 2 and ev.lane_mask[i] == 0b1001
        j = list(ev.time_ms).index(6000)
        assert ev.chord_size[j] == 0 and ev.lane_mask[j] == 0b0010

    def test_keep_times_restricts_output(self):
        ev = classify_timing_events(*_cols(), keep_times=np.array([1000, 6000]))
        assert ev.time_ms.tolist() == [1000, 6000]
        assert ev.composition == ("tap_only", "release_clean")

    def test_local_density(self):
        ev = classify_timing_events(*_cols())
        # events within +-1 s of 1000: 1000, 1500, 2000 -> 3 / 2 s
        assert ev.local_density[0] == pytest.approx(1.5)

    def test_taiko_composition_is_kind(self):
        ev = classify_timing_events(np.array([100, 200]), np.array([DON, KA]), None)
        assert ev.composition == ("don", "ka") and ev.chord_size.tolist() == [1, 1]

    def test_hold_spans(self):
        spans = hold_spans(*_cols())
        assert HoldSpan(5000, 6000) in spans and HoldSpan(1500, 2000) in spans


def test_nearest_signed():
    ref = np.array([100.0, 200.0])
    assert nearest_signed(ref, np.array([90.0, 160.0, 250.0])).tolist() == [10.0, 40.0, -50.0]
    assert np.isinf(nearest_signed(np.array([]), np.array([1.0]))).all()


class TestAnalyzeChart:
    def _ev(self):
        return classify_timing_events(*_cols())

    def test_25ms_boundary_and_recall_matches_gt_match_metrics(self):
        ev = self._ev()
        gt = ev.time_ms.astype(float)
        pred = gt.copy()
        pred[0] += 25.0     # exactly on the tolerance -> hit
        pred[1] += 25.5     # just outside -> miss
        cb = analyze_chart("c", ev, pred, key_count=4, chart_density=5.0)
        hits = np.abs(cb.signed_err_ms) <= 25
        assert hits[0] and not hits[1]
        m = gt_match_metrics(np.sort(pred), gt)
        assert cb.model_recall == pytest.approx(m["recall"])
        assert hits.mean() == pytest.approx(m["recall"])
        assert cb.model_f1 == pytest.approx(m["f1"])

    def test_fp_attribution(self):
        ev = self._ev()
        pred = np.array([1060.0,   # 60 ms from 1000 (tap_only) -> near
                         5500.0,   # inside hold 5000-6000, >100 ms from GT -> hold body
                         9000.0])  # far
        cb = analyze_chart("c", ev, pred, key_count=4, chart_density=5.0,
                           holds=hold_spans(*_cols()))
        assert cb.fp_category == ("near:tap_only", "inside_hold_body", "far")

    def test_press_precision_ignores_release_hits(self):
        ev = self._ev()
        gt = ev.time_ms.astype(float)
        cb = analyze_chart("c", ev, gt, key_count=4, chart_density=5.0)  # perfect
        assert cb.press_recall == 1.0 and cb.press_precision == 1.0
        # predicting only on the clean release: neutral, not counted against precision
        cb2 = analyze_chart("c", ev, np.array([6000.0, 1000.0]), key_count=4, chart_density=5.0)
        assert cb2.press_precision == 1.0

    def test_chance_baselines_are_deterministic(self):
        ev = self._ev()
        a = analyze_chart("x", ev, ev.time_ms, key_count=4, chart_density=5.0)
        b = analyze_chart("x", ev, ev.time_ms, key_count=4, chart_density=5.0)
        assert a.shift_f1 == b.shift_f1 and 0.0 <= a.shift_f1 <= 1.0


def test_accumulator_groups():
    ev = classify_timing_events(*_cols())
    acc = BreakdownAccumulator()
    acc.add(analyze_chart("c", ev, ev.time_ms, key_count=4, chart_density=5.0))
    s = acc.summary()
    g = s["groups"]
    assert g["all"]["n"] == 11 and g["all"]["recall_25ms"] == 1.0
    assert g["rollup:press_any"]["n"] == 8
    assert g["rollup:release_isolated"]["n"] == 2
    assert g["chord:2"]["n"] == 2          # 1000 and 2500
    assert g["lane:4K|0"]["n"] == 4        # 1000, 2500, 3000, 4050
    assert "chart_density:4.5-6" in g
    assert s["chart_mean"]["f1"] == 1.0
    assert acc.signed_errors()["tap_only"] == [0.0, 0.0, 0.0]


def test_wilson():
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and hi - lo == pytest.approx(0.192, abs=0.002)
    assert np.isnan(wilson(0, 0)[0])


CID = "1 A - B [4K]"


def _write_dataset(ds: Path) -> None:
    from osu.taiko2.dataset import _safe_filename
    from osu.taiko2.domain.dataset import ChartEntry, DatasetManifest, MelSamplerConfig
    from osu.taiko2.persistence.events import save_events
    from osu.taiko2.persistence.manifest import save_manifest

    onsets = tuple(OnsetBinned(time_ms=t, kind=_KIND_ORDER[k], bin=t // 5, column=c) for t, k, c in ROWS)
    save_events(onsets, ds / "events" / f"{_safe_filename(CID)}.npz")
    save_manifest(DatasetManifest(name="m", created_at="t", sampler_config=MelSamplerConfig(), charts=(
        ChartEntry(chart_id=CID, beatmap_id="1", beatmapset_id="1", artist="A", title="B",
                   difficulty_version="4K", overall_difficulty=5.0, star_rating=None,
                   density_mean=2.2, density_peak=3, density_std=0.5, duration_s=5.0,
                   total_events=11, audio_filename="a.mp3", features_path=Path("features/x.npy"),
                   n_frames=2000, mode="mania", key_count=4),
    )), ds / "manifest.json")


def _write_corpus_dir(cd: Path, preds: list[int]) -> None:
    from osu.taiko2.inference.corpus import _safe_chart_stem
    (cd / "generated").mkdir(parents=True)
    (cd / "comparisons.csv").write_text(f"chart_id,f1\n\"{CID}\",0\n", encoding="utf-8")
    with zipfile.ZipFile(cd / "generated" / f"{_safe_chart_stem(CID)}.zip", "w") as z:
        z.writestr("track.json", json.dumps({"onsets": [[t, "don"] for t in preds]}))


class TestBreakdownHook:
    def _hook(self, tmp_path: Path):
        from osu.taiko2.domain.training import RunSpec
        from osu.taiko2.training.hooks import TimingBreakdownHook
        ds = tmp_path / "ds"
        _write_dataset(ds)
        spec = RunSpec(root=tmp_path / "runs", name="r")
        return spec, TimingBreakdownHook(spec=spec, ds_root=ds)

    def test_merges_headline_metrics(self, tmp_path: Path):
        from osu.taiko2.domain.training import TrainingState
        spec, hook = self._hook(tmp_path)
        cd = spec.run_dir / "infer_corpus" / "eval_7" / "gt_cond"
        _write_corpus_dir(cd, [r[0] for r in ROWS])
        metrics: dict[str, float] = {"loss": 1.0}
        hook.on_eval_end(TrainingState(step=7), metrics)
        p = "corpus/gt_cond_breakdown"
        assert metrics[f"{p}/all/recall_25ms"] == 1.0
        assert metrics[f"{p}/rollup_release_isolated/n"] == 2.0
        assert f"{p}/f1_chance_normalized" in metrics and f"{p}/press_recall_mean" in metrics
        assert not any(":" in k or "|" in k for k in metrics)
        assert not any("lane" in k for k in metrics)
        assert (cd / "breakdown" / "summary.json").exists()

    def test_skips_eval_without_corpus_pass(self, tmp_path: Path):
        from osu.taiko2.domain.training import TrainingState
        _, hook = self._hook(tmp_path)
        metrics: dict[str, float] = {}
        hook.on_eval_end(TrainingState(step=3), metrics)
        assert metrics == {}

    def test_failure_is_saved_not_raised(self, tmp_path: Path):
        from osu.taiko2.domain.training import TrainingState
        spec, hook = self._hook(tmp_path)
        cd = spec.run_dir / "infer_corpus" / "eval_9" / "gt_cond"
        _write_corpus_dir(cd, [1000])
        (cd / "generated" / next(iter(p.name for p in (cd / "generated").iterdir()))).write_bytes(b"bad")
        metrics: dict[str, float] = {}
        hook.on_eval_end(TrainingState(step=9), metrics)
        assert metrics == {} and (cd / "breakdown" / "error.txt").exists()


def test_cli_end_to_end(tmp_path: Path):
    from osu.taiko2.cli.analyze_timing_breakdown import main
    from osu.taiko2.dataset import _safe_filename
    from osu.taiko2.domain.dataset import ChartEntry, DatasetManifest, MelSamplerConfig
    from osu.taiko2.inference.corpus import _safe_chart_stem
    from osu.taiko2.persistence.events import save_events
    from osu.taiko2.persistence.manifest import save_manifest

    ds = tmp_path / "datasets" / "m"
    cid = "1 A - B [4K]"
    onsets = tuple(OnsetBinned(time_ms=t, kind=_KIND_ORDER[k], bin=t // 5, column=c) for t, k, c in ROWS)
    save_events(onsets, ds / "events" / f"{_safe_filename(cid)}.npz")
    save_manifest(DatasetManifest(name="m", created_at="t", sampler_config=MelSamplerConfig(), charts=(
        ChartEntry(chart_id=cid, beatmap_id="1", beatmapset_id="1", artist="A", title="B",
                   difficulty_version="4K", overall_difficulty=5.0, star_rating=None,
                   density_mean=2.2, density_peak=3, density_std=0.5, duration_s=5.0,
                   total_events=11, audio_filename="a.mp3", features_path=Path("features/x.npy"),
                   n_frames=2000, mode="mania", key_count=4),
    )), ds / "manifest.json")

    run = tmp_path / "run" / "infer_corpus"
    for step, preds in ((100, [1000, 1500, 2000]), (200, [r[0] for r in ROWS])):
        cd = run / f"eval_{step}" / "gt_cond"
        (cd / "generated").mkdir(parents=True)
        (cd / "comparisons.csv").write_text(f"chart_id,f1\n\"{cid}\",0\n", encoding="utf-8")
        with zipfile.ZipFile(cd / "generated" / f"{_safe_chart_stem(cid)}.zip", "w") as z:
            z.writestr("track.json", json.dumps({"onsets": [[t, "don"] for t in preds]}))

    traj = tmp_path / "traj.csv"
    dirs = [str(run / "eval_200" / "gt_cond"), str(run / "eval_100" / "gt_cond")]
    assert main(["--dataset", "m", "--datasets-dir", str(tmp_path / "datasets"),
                 "--corpus-dir", *dirs, "--trajectory", str(traj)]) == 0

    out = run / "eval_200" / "gt_cond" / "breakdown"
    s = json.loads((out / "summary.json").read_text())
    assert s["groups"]["all"]["recall_25ms"] == 1.0 and s["missing_charts"] == []
    with gzip.open(out / "events.csv.gz", "rt") as f:
        assert len(list(csv.DictReader(f))) == 11
    assert (out / "charts.csv").exists() and (out / "graphs" / "01_recall_composition.png").exists()
    rows = list(csv.DictReader(traj.open()))
    assert [int(r["step"]) for r in rows] == [100, 200]
    assert float(rows[0]["all/recall_25ms"]) == pytest.approx(3 / 11)
