"""Event views: how a chart's stored onsets become detection targets.

osu!mania events store one onset per lane (chords are several onsets at
the same ms; hold releases are their own onsets). The timing model of
#027 predicts one event per unique timestamp instead, matching the
manifest's density definition (`parsing/mania.collapse_times`). Taiko
charts already have one onset per timestamp, so the raw view is used for
them unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..domain.beatmap import OnsetKind
from ..persistence.events import _KIND_ORDER

EVENT_VIEWS: tuple[str, ...] = ("auto", "raw", "timing", "timing_presses")

_HOLD_END_ID = _KIND_ORDER.index(OnsetKind.MANIA_HOLD_END)


@dataclass(frozen=True, slots=True)
class EventArrays:
    """Parallel per-chart event arrays, sorted by time."""
    bins: np.ndarray       # (N,) int64
    times_ms: np.ndarray   # (N,) int64
    kind_ids: np.ndarray   # (N,) uint8


def resolve_event_view(view: str, mode: str) -> str:
    """`auto` picks `timing` for mania charts and `raw` for everything else."""
    if view not in EVENT_VIEWS:
        raise ValueError(f"unknown event_view {view!r}; expected one of {EVENT_VIEWS}")
    if view != "auto":
        return view
    return "timing" if mode == "mania" else "raw"


def timing_view(events: EventArrays, *, drop_release_only: bool = False) -> EventArrays:
    """Collapse to one event per unique timestamp, then one per unique bin.

    The kind kept per timestamp is the first stored onset's (the model of
    #017f ignores kinds). With `drop_release_only`, timestamps whose only
    onsets are hold releases are removed (release + press at the same ms
    stays, as a press).
    """
    times = np.asarray(events.times_ms, dtype=np.int64)
    if times.size == 0:
        return events
    order = np.argsort(times, kind="stable")
    times = times[order]
    bins = np.asarray(events.bins, dtype=np.int64)[order]
    kinds = np.asarray(events.kind_ids, dtype=np.uint8)[order]

    uniq_times, first_idx, inverse = np.unique(times, return_index=True, return_inverse=True)
    keep = first_idx
    if drop_release_only:
        not_release = (kinds != _HOLD_END_ID).astype(np.int64)
        has_press = np.bincount(inverse, weights=not_release, minlength=uniq_times.size) > 0
        keep = first_idx[has_press]
    out_bins = bins[keep]
    out_times = times[keep]
    out_kinds = kinds[keep]

    # Distinct ms can still share a bin; one target per bin.
    if out_bins.size:
        new_bin = np.ones(out_bins.size, dtype=bool)
        new_bin[1:] = out_bins[1:] != out_bins[:-1]
        out_bins, out_times, out_kinds = out_bins[new_bin], out_times[new_bin], out_kinds[new_bin]
    return EventArrays(bins=out_bins, times_ms=out_times, kind_ids=out_kinds)


def apply_event_view(events: EventArrays, view: str) -> EventArrays:
    """Apply an already-resolved view (`raw`, `timing`, `timing_presses`)."""
    if view == "raw":
        return events
    if view == "timing":
        return timing_view(events)
    if view == "timing_presses":
        return timing_view(events, drop_release_only=True)
    raise ValueError(f"event view {view!r} must be resolved first (got auto?)")
