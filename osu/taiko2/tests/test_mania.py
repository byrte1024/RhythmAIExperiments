"""osu!mania support: parsing, event persistence, manifest compat, pack
filtering, and the analyzer's mania statistics."""
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from osu.taiko2.analysis.mania_stats import (
    ManiaCorpus,
    chord_sizes,
    hold_lengths_ms,
    mania_chart_metrics,
    release_coincidence,
    timing_times,
)
from osu.taiko2.domain.beatmap import Onset, OnsetBinned, OnsetKind
from osu.taiko2.parsing.mania import collapse_times, mania_column
from osu.taiko2.parsing.osu import parse_osu_text
from osu.taiko2.parsing.osz import load_pack
from osu.taiko2.persistence.events import load_events, save_events
from osu.taiko2.persistence.manifest import load_manifest

TAP = OnsetKind.MANIA_TAP
START = OnsetKind.MANIA_HOLD_START
END = OnsetKind.MANIA_HOLD_END


def _mania_osu(key_count: int = 4, objects: str = "", mode: int = 3) -> str:
    return f"""osu file format v14
[General]
AudioFilename: audio.mp3
Mode: {mode}
[Metadata]
Title: Song
Artist: Artist
Version: Hard
BeatmapID: 10
BeatmapSetID: 20
[Difficulty]
CircleSize:{key_count}
OverallDifficulty:8
[HitObjects]
{objects}"""


# 4K lane x-centres: 64, 192, 320, 448
_OBJECTS_4K = """64,192,1000,1,0,0:0:0:0:
448,192,1000,1,0,0:0:0:0:
192,192,1500,128,0,2000:0:0:0:0:
320,192,2000,1,0,0:0:0:0:
192,192,2000,1,0,0:0:0:0:
64,192,2500,128,0,2500:0:0:0:0:
"""


class TestManiaParsing:
    def test_columns_from_x(self):
        assert [mania_column(x, 4) for x in (64, 192, 320, 448)] == [0, 1, 2, 3]
        assert [mania_column(x, 7) for x in (36, 475)] == [0, 6]
        assert mania_column(512, 4) == 3  # right edge clamps

    def test_track_fields(self):
        track = parse_osu_text(_mania_osu(objects=_OBJECTS_4K), modes=("mania",))
        assert track is not None
        assert track.mode == "mania"
        assert track.key_count == 4
        assert track.difficulty.overall_difficulty == 8.0

    def test_onsets_chords_holds_and_tie_order(self):
        track = parse_osu_text(_mania_osu(objects=_OBJECTS_4K), modes=("mania",))
        got = [(o.time_ms, o.column, o.kind) for o in track.onsets]
        assert got == [
            (1000, 0, TAP),
            (1000, 3, TAP),
            (1500, 1, START),
            # Hold on lane 1 ends exactly where a tap on lane 1 starts:
            # release sorts before the press.
            (2000, 1, END),
            (2000, 1, TAP),
            (2000, 2, TAP),
            # Zero-length hold degrades to a tap.
            (2500, 0, TAP),
        ]

    def test_density_counts_unique_times(self):
        track = parse_osu_text(_mania_osu(objects=_OBJECTS_4K), modes=("mania",))
        # unique times 1000, 1500, 2000, 2500
        assert track.density.total_events == 4

    def test_mode_filtering(self):
        text = _mania_osu(objects=_OBJECTS_4K)
        assert parse_osu_text(text) is None  # default is taiko-only
        taiko = _mania_osu(objects="0,0,1000,1,0,0:0:0:0:\n", mode=1)
        assert parse_osu_text(taiko, modes=("mania",)) is None
        assert parse_osu_text(taiko).mode == "taiko"

    def test_missing_circle_size_rejected(self):
        text = _mania_osu(objects=_OBJECTS_4K).replace("CircleSize:4\n", "")
        assert parse_osu_text(text, modes=("mania",)) is None

    def test_collapse_times(self):
        onsets = (Onset(time_ms=5, kind=TAP, column=0), Onset(time_ms=5, kind=TAP, column=1),
                  Onset(time_ms=9, kind=END, column=2))
        assert [o.time_ms for o in collapse_times(onsets)] == [5, 9]
        assert all(o.column is None for o in collapse_times(onsets))


class TestOnsetColumnField:
    def test_positional_construction_unchanged(self):
        o = OnsetBinned(100, OnsetKind.DON, 20)
        assert o.bin == 20 and o.column is None

    def test_column_is_keyword_only(self):
        with pytest.raises(TypeError):
            Onset(100, TAP, 2)  # type: ignore[misc]


class TestEventsPersistence:
    def test_mania_round_trip_with_columns(self, tmp_path: Path):
        onsets = (
            OnsetBinned(time_ms=1000, kind=TAP, bin=200, column=0),
            OnsetBinned(time_ms=1500, kind=START, bin=300, column=3),
            OnsetBinned(time_ms=2000, kind=END, bin=400, column=3),
        )
        path = tmp_path / "m.npz"
        save_events(onsets, path)
        with np.load(path) as d:
            assert d["columns"].dtype == np.int8
            assert list(d["kind_ids"]) == [7, 8, 9]
        assert load_events(path) == onsets

    def test_taiko_file_has_no_columns_key(self, tmp_path: Path):
        path = tmp_path / "t.npz"
        save_events((OnsetBinned(time_ms=5, kind=OnsetKind.KA, bin=1),), path)
        with np.load(path) as d:
            assert set(d.files) == {"bins", "times_ms", "kind_ids"}
        assert load_events(path)[0].column is None

    def test_mixed_columns_rejected(self, tmp_path: Path):
        onsets = (OnsetBinned(time_ms=1, kind=TAP, bin=0, column=0),
                  OnsetBinned(time_ms=2, kind=TAP, bin=0))
        with pytest.raises(ValueError):
            save_events(onsets, tmp_path / "x.npz")


def test_old_manifest_without_mode_loads_as_taiko(tmp_path: Path):
    old = {
        "name": "old", "created_at": "2026-01-01",
        "sampler_config": {"type": "MelSamplerConfig"},
        "charts": [{
            "chart_id": "c", "beatmap_id": "1", "beatmapset_id": "2",
            "artist": "a", "title": "t", "difficulty_version": "v",
            "overall_difficulty": 5.0, "star_rating": None,
            "density_mean": 1.0, "density_peak": 1, "density_std": 0.0,
            "duration_s": 1.0, "total_events": 2, "audio_filename": "x.mp3",
            "features_path": "features\\x.npy", "n_frames": 10,
        }],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(old))
    entry = load_manifest(path).charts[0]
    assert entry.mode == "taiko" and entry.key_count is None


def test_load_pack_mode_and_key_filter(tmp_path: Path):
    osz = tmp_path / "set.osz"
    with zipfile.ZipFile(osz, "w") as z:
        z.writestr("4k.osu", _mania_osu(4, _OBJECTS_4K))
        z.writestr("7k.osu", _mania_osu(7, "36,192,1000,1,0,0:0:0:0:\n"))
        z.writestr("taiko.osu", _mania_osu(objects="0,0,1000,1,0,0:0:0:0:\n", mode=1))
        z.writestr("audio.mp3", b"")
    assert [t.mode for t in load_pack(osz).tracks] == ["taiko"]
    assert sorted(t.key_count for t in load_pack(osz, modes=("mania",)).tracks) == [4, 7]
    assert [t.key_count for t in load_pack(osz, ("mania",), key_counts=(4,)).tracks] == [4]
    assert load_pack(osz, ("mania",), key_counts=(5,)) is None


class TestManiaStats:
    ONSETS = (
        Onset(time_ms=1000, kind=TAP, column=0),
        Onset(time_ms=1000, kind=TAP, column=3),
        Onset(time_ms=1500, kind=START, column=1),
        Onset(time_ms=2000, kind=END, column=1),
        Onset(time_ms=2000, kind=TAP, column=2),
        Onset(time_ms=2400, kind=START, column=0),
        Onset(time_ms=2800, kind=END, column=0),
    )

    def test_timing_times(self):
        assert list(timing_times(self.ONSETS)) == [1000, 1500, 2000, 2400, 2800]

    def test_chord_sizes(self):
        assert chord_sizes(self.ONSETS) == [2, 1, 1, 1]

    def test_hold_lengths(self):
        assert hold_lengths_ms(self.ONSETS) == [500, 400]

    def test_release_coincidence(self):
        # release at 2000 lands on a press; release at 2800 does not
        assert release_coincidence(self.ONSETS) == 0.5

    def test_chart_metrics(self):
        row = mania_chart_metrics(self.ONSETS, 4)
        assert row["n_notes"] == 5
        assert row["n_timing_events"] == 5
        assert row["n_lane_events"] == 7
        assert row["hold_fraction"] == 0.4
        assert row["chord_frac_1"] == 0.75 and row["chord_frac_2"] == 0.25
        assert row["col_frac_0"] == 0.4

    def test_corpus_summary(self):
        corpus = ManiaCorpus()
        corpus.add(self.ONSETS, 4)
        corpus.add(self.ONSETS, 4)
        s = corpus.summary()
        assert s["charts_by_key_count"] == {"4": 2}
        assert s["n_lane_events"] == 14 and s["n_timing_events"] == 10
        assert s["hold_len_ms"]["n"] == 4


def test_metrics_csv_handles_mixed_key_counts(tmp_path: Path):
    import csv
    from osu.taiko2.cli.analyze_dataset import _write_metrics_csv
    rows = [{"chart_id": "a", "col_frac_0": 0.5}, {"chart_id": "b", "col_frac_0": 0.2,
                                                   "col_frac_4": 0.1}]
    path = tmp_path / "m.csv"
    _write_metrics_csv(rows, path)
    got = list(csv.DictReader(path.open()))
    assert list(got[0]) == ["chart_id", "col_frac_0", "col_frac_4"]
    assert got[0]["col_frac_4"] == "" and got[1]["col_frac_4"] == "0.1"


def test_audio_lookup_is_case_insensitive(tmp_path: Path):
    from osu.taiko2.parsing.osz import extract_audio_bytes
    osz = tmp_path / "s.osz"
    with zipfile.ZipFile(osz, "w") as z:
        z.writestr("Audio.mp3", b"song")
        z.writestr("exact.ogg", b"exact")
        z.writestr("EXACT.ogg", b"upper")
        z.writestr("dup.WAV", b"a")
        z.writestr("DUP.wav", b"b")
    assert extract_audio_bytes(osz, "audio.mp3") == b"song"
    assert extract_audio_bytes(osz, "exact.ogg") == b"exact"   # exact match wins
    with pytest.raises(FileNotFoundError):
        extract_audio_bytes(osz, "dup.wav")                     # ambiguous fold
    with pytest.raises(FileNotFoundError):
        extract_audio_bytes(osz, "virtual")


def test_chart_ids_unique_only_when_clashing():
    from osu.taiko2.dataset import _pack_chart_ids
    from osu.taiko2.domain.beatmap import AudioRef, Density, Difficulty, Pack, Track

    def tr(version, bid):
        return Track(beatmap_id=bid, beatmapset_id="1", artist="a", title="t",
                     difficulty=Difficulty(version=version, overall_difficulty=5.0),
                     audio=AudioRef(filename="a.mp3", format="mp3"), onsets=(),
                     density=Density(0.0, 0, 0.0, 0.0, 0))

    def pack(*tracks):
        return Pack(source_path=Path("x.osz"), basename="99", beatmapset_id="1",
                    tracks=tracks, audio_files=())

    assert _pack_chart_ids(pack(tr("Easy", "1"), tr("Hard", "2"))) == ("99 [Easy]", "99 [Hard]")
    assert _pack_chart_ids(pack(tr("4K HD", "7"), tr("Easy", "8"), tr("4K HD", "9"))) == (
        "99 [4K HD] #7", "99 [Easy]", "99 [4K HD] #9")
    assert _pack_chart_ids(pack(tr("X", ""), tr("X", ""))) == ("99 [X] #1", "99 [X] #2")
