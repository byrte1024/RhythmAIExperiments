"""osu!mania per-chart and corpus statistics for `cli.analyze_dataset`.

Two event views are used throughout:
  * lane view  -- one onset per lane per event (what the typing model sees);
  * timing view -- one event per unique ms (what a lane-agnostic timing
    model sees; chords and same-ms press/release collapse).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..domain.beatmap import Onset, OnsetKind

PRESS_KINDS: frozenset[OnsetKind] = frozenset(
    {OnsetKind.MANIA_TAP, OnsetKind.MANIA_HOLD_START}
)
MAX_CHORD_BUCKET = 4  # chord sizes >= this are pooled in the "4+" bucket
RELEASE_COINCIDE_MS = 10  # a release within this of a press counts as "on a note"


def timing_times(onsets: Sequence[Onset]) -> np.ndarray:
    """Sorted unique event times (ms) -- the timing-model view."""
    return np.unique(np.asarray([o.time_ms for o in onsets], dtype=np.int64))


def chord_sizes(onsets: Sequence[Onset]) -> list[int]:
    """Number of presses (taps + hold starts) at each unique press time."""
    counts = Counter(o.time_ms for o in onsets if o.kind in PRESS_KINDS)
    return [counts[t] for t in sorted(counts)]


def hold_lengths_ms(onsets: Sequence[Onset]) -> list[int]:
    """Pair each HOLD_START with the next HOLD_END on the same lane."""
    open_start: dict[int | None, int] = {}
    lengths: list[int] = []
    for o in sorted(onsets, key=lambda o: o.time_ms):
        if o.kind is OnsetKind.MANIA_HOLD_START:
            open_start[o.column] = o.time_ms
        elif o.kind is OnsetKind.MANIA_HOLD_END and o.column in open_start:
            lengths.append(o.time_ms - open_start.pop(o.column))
    return lengths


def release_coincidence(onsets: Sequence[Onset], tol_ms: int = RELEASE_COINCIDE_MS) -> float:
    """Fraction of releases within `tol_ms` of any press (any lane).

    Releases that coincide with a press add no new timing event; the rest
    are timing events that exist only because of a release.
    """
    presses = np.asarray(sorted(o.time_ms for o in onsets if o.kind in PRESS_KINDS),
                         dtype=np.int64)
    releases = [o.time_ms for o in onsets if o.kind is OnsetKind.MANIA_HOLD_END]
    if not releases:
        return 0.0
    if not len(presses):
        return 0.0
    hit = 0
    for r in releases:
        i = int(np.searchsorted(presses, r))
        near = [abs(int(presses[j]) - r) for j in (i - 1, i) if 0 <= j < len(presses)]
        if near and min(near) <= tol_ms:
            hit += 1
    return hit / len(releases)


def mania_chart_metrics(onsets: Sequence[Onset], key_count: int) -> dict[str, float | int]:
    """Flat per-chart mania metrics, merged into the analyzer's CSV row."""
    kinds = Counter(o.kind for o in onsets)
    n_tap = kinds.get(OnsetKind.MANIA_TAP, 0)
    n_start = kinds.get(OnsetKind.MANIA_HOLD_START, 0)
    n_end = kinds.get(OnsetKind.MANIA_HOLD_END, 0)
    n_notes = n_tap + n_start
    n_times = int(len(timing_times(onsets)))

    chords = chord_sizes(onsets)
    chord_hist = Counter(min(c, MAX_CHORD_BUCKET) for c in chords)
    n_press_times = len(chords)

    col_counts = Counter(o.column for o in onsets if o.kind in PRESS_KINDS)
    holds = hold_lengths_ms(onsets)

    row: dict[str, float | int] = {
        "key_count": key_count,
        "count_tap": n_tap,
        "count_hold_start": n_start,
        "count_hold_end": n_end,
        "n_notes": n_notes,
        "n_lane_events": len(onsets),
        "n_timing_events": n_times,
        "hold_fraction": round(n_start / n_notes, 4) if n_notes else 0.0,
        "lane_events_per_timing_event": round(len(onsets) / n_times, 4) if n_times else 0.0,
        "mean_chord_size": round(float(np.mean(chords)), 4) if chords else 0.0,
        "release_on_press_frac": round(release_coincidence(onsets), 4),
        "hold_len_median_ms": float(np.median(holds)) if holds else 0.0,
        "hold_len_p90_ms": float(np.percentile(holds, 90)) if holds else 0.0,
    }
    for size in range(1, MAX_CHORD_BUCKET + 1):
        label = f"{size}+" if size == MAX_CHORD_BUCKET else str(size)
        row[f"chord_frac_{label}"] = (
            round(chord_hist.get(size, 0) / n_press_times, 4) if n_press_times else 0.0
        )
    for c in range(key_count):
        row[f"col_frac_{c}"] = round(col_counts.get(c, 0) / n_notes, 4) if n_notes else 0.0
    return row


@dataclass(slots=True)
class ManiaCorpus:
    """Corpus-wide accumulator. Mutable by design: filled chart by chart."""
    key_counts: Counter[int] = field(default_factory=Counter)
    chord_sizes: Counter[int] = field(default_factory=Counter)
    column_presses: dict[int, Counter[int]] = field(default_factory=dict)
    hold_lengths_ms: list[int] = field(default_factory=list)
    kind_totals: Counter[str] = field(default_factory=Counter)
    n_lane_events: int = 0
    n_timing_events: int = 0

    def add(self, onsets: Sequence[Onset], key_count: int) -> None:
        self.key_counts[key_count] += 1
        self.chord_sizes.update(chord_sizes(onsets))
        cols = self.column_presses.setdefault(key_count, Counter())
        cols.update(o.column for o in onsets if o.kind in PRESS_KINDS)
        self.hold_lengths_ms.extend(hold_lengths_ms(onsets))
        self.kind_totals.update(o.kind.value for o in onsets)
        self.n_lane_events += len(onsets)
        self.n_timing_events += int(len(timing_times(onsets)))

    def summary(self) -> dict[str, object]:
        holds = np.asarray(self.hold_lengths_ms, dtype=float)
        n_chord_times = sum(self.chord_sizes.values())
        return {
            "charts_by_key_count": {str(k): v for k, v in sorted(self.key_counts.items())},
            "kind_totals": dict(self.kind_totals),
            "n_lane_events": self.n_lane_events,
            "n_timing_events": self.n_timing_events,
            "lane_events_per_timing_event": (
                round(self.n_lane_events / self.n_timing_events, 4)
                if self.n_timing_events else 0.0
            ),
            "chord_size_fractions": {
                str(k): round(v / n_chord_times, 5)
                for k, v in sorted(self.chord_sizes.items())
            } if n_chord_times else {},
            "column_press_fractions": {
                str(k): {
                    str(c): round(n / sum(cnt.values()), 5)
                    for c, n in sorted(cnt.items())
                }
                for k, cnt in sorted(self.column_presses.items())
            },
            "hold_len_ms": {
                "n": int(len(holds)),
                "median": float(np.median(holds)) if len(holds) else 0.0,
                "p10": float(np.percentile(holds, 10)) if len(holds) else 0.0,
                "p90": float(np.percentile(holds, 90)) if len(holds) else 0.0,
            },
        }


def plot_mania(corpus: ManiaCorpus, rows: Sequence[dict[str, object]], graphs_dir: Path) -> None:
    """Mania-only graphs, numbered after the shared 01-18 set."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graphs_dir.mkdir(parents=True, exist_ok=True)

    def _save(fig, name: str) -> None:
        fig.tight_layout()
        fig.savefig(graphs_dir / name, dpi=150)
        plt.close(fig)

    # 19 -- chord size distribution (per press timestamp)
    fig, ax = plt.subplots(figsize=(8, 5))
    sizes = sorted(corpus.chord_sizes)
    total = sum(corpus.chord_sizes.values()) or 1
    ax.bar([str(s) for s in sizes], [corpus.chord_sizes[s] / total for s in sizes],
           color="#4a90d9", edgecolor="black", linewidth=0.3)
    ax.set_xlabel("Presses at the same timestamp")
    ax.set_ylabel("Fraction of press timestamps")
    ax.set_title("Chord Size Distribution")
    _save(fig, "19_chord_size.png")

    # 20 -- column usage per key count
    for k, cnt in sorted(corpus.column_presses.items()):
        fig, ax = plt.subplots(figsize=(8, 5))
        tot = sum(cnt.values()) or 1
        ax.bar([str(c) for c in range(k)], [cnt.get(c, 0) / tot for c in range(k)],
               color="#6bc46d", edgecolor="black", linewidth=0.3)
        ax.set_xlabel("Column")
        ax.set_ylabel("Fraction of presses")
        ax.set_title(f"Column Usage ({k}K)")
        _save(fig, f"20_column_usage_{k}k.png")

    # 21 -- hold length distribution
    if corpus.hold_lengths_ms:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(np.clip(corpus.hold_lengths_ms, 0, 3000), bins=120, color="#e8834a",
                edgecolor="black", linewidth=0.3)
        ax.set_xlabel("Hold length (ms, clipped at 3000)")
        ax.set_ylabel("Number of holds")
        ax.set_title("Hold Length Distribution")
        _save(fig, "21_hold_length.png")

    # 22 -- per-chart hold fraction
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist([float(r["hold_fraction"]) for r in rows], bins=50, range=(0, 1),
            color="#c76dba", edgecolor="black", linewidth=0.3)
    ax.set_xlabel("Holds / notes")
    ax.set_ylabel("Number of Charts")
    ax.set_title("Hold Fraction per Chart")
    _save(fig, "22_hold_fraction.png")

    # 23 -- lane events per timing event (how much collapsing compresses)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist([float(r["lane_events_per_timing_event"]) for r in rows], bins=50,
            color="#ff7b6b", edgecolor="black", linewidth=0.3)
    ax.set_xlabel("Lane events / unique timestamps")
    ax.set_ylabel("Number of Charts")
    ax.set_title("Timing-View Compression per Chart")
    _save(fig, "23_lane_per_timing_event.png")

    # 24 -- release coincidence with presses
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist([float(r["release_on_press_frac"]) for r in rows if int(r["count_hold_end"]) > 0],
            bins=50, range=(0, 1), color="#64c864", edgecolor="black", linewidth=0.3)
    ax.set_xlabel(f"Releases within {RELEASE_COINCIDE_MS} ms of a press")
    ax.set_ylabel("Number of Charts (with holds)")
    ax.set_title("Release / Press Coincidence per Chart")
    _save(fig, "24_release_on_press.png")
