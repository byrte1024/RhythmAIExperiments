"""Save/load binned onset sequences.

Stored as .npz with three parallel arrays: `bins` (int32), `times_ms`
(int32), `kind_ids` (uint8 enum index). Keeping all three preserves enough
information to re-bin under a different EventSampler framerate without
losing kind data, while still allowing a fast `bins`-only load for models
that don't need kind.

osu!mania files add a fourth array, `columns` (int8, lane index). It is
written only when every onset has a column, so taiko files are
byte-identical to before and files without it load with `column=None`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..domain.beatmap import OnsetBinned, OnsetKind

_KIND_ORDER: tuple[OnsetKind, ...] = (
    OnsetKind.DON,
    OnsetKind.KA,
    OnsetKind.BIG_DON,
    OnsetKind.BIG_KA,
    OnsetKind.DRUMROLL,
    OnsetKind.SPINNER,
    OnsetKind.UNKNOWN,
    # Appended 2026-11: osu!mania. Never reorder; ids are on disk.
    OnsetKind.MANIA_TAP,
    OnsetKind.MANIA_HOLD_START,
    OnsetKind.MANIA_HOLD_END,
)
_KIND_TO_ID: dict[OnsetKind, int] = {k: i for i, k in enumerate(_KIND_ORDER)}


def save_events(onsets: tuple[OnsetBinned, ...], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not onsets:
        bins = np.zeros((0,), dtype=np.int32)
        times = np.zeros((0,), dtype=np.int32)
        kinds = np.zeros((0,), dtype=np.uint8)
    else:
        bins = np.asarray([o.bin for o in onsets], dtype=np.int32)
        times = np.asarray([o.time_ms for o in onsets], dtype=np.int32)
        kinds = np.asarray([_KIND_TO_ID[o.kind] for o in onsets], dtype=np.uint8)
    arrays: dict[str, np.ndarray] = {"bins": bins, "times_ms": times, "kind_ids": kinds}
    has_columns = [o.column is not None for o in onsets]
    if onsets and all(has_columns):
        arrays["columns"] = np.asarray([o.column for o in onsets], dtype=np.int8)
    elif any(has_columns):
        raise ValueError("save_events: column must be set on all onsets or none")
    np.savez(path, **arrays)


def load_events(path: Path) -> tuple[OnsetBinned, ...]:
    with np.load(Path(path)) as data:
        bins = data["bins"]
        times = data["times_ms"]
        kinds = data["kind_ids"]
        columns = data["columns"] if "columns" in data.files else None
    cols: list[int | None] = (
        [int(c) for c in columns] if columns is not None else [None] * len(bins)
    )
    return tuple(
        OnsetBinned(
            time_ms=int(t),
            kind=_KIND_ORDER[int(k)],
            bin=int(b),
            column=c,
        )
        for b, t, k, c in zip(bins, times, kinds, cols)
    )


def load_event_bins(path: Path) -> np.ndarray:
    """Fast path for training: only return the bin array (int32)."""
    with np.load(Path(path)) as data:
        return data["bins"]
