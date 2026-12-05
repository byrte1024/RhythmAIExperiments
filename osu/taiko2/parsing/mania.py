"""osu!mania hit objects -> per-lane onsets.

Hit object format (osu! file format v14):
  tap:  x,y,time,type,hitSound,hitSample
  hold: x,y,time,type,hitSound,endTime:hitSample   (type bit 7 = 128)

Lane is `floor(x * K / 512)` with K = CircleSize. A hold becomes two
onsets, MANIA_HOLD_START at `time` and MANIA_HOLD_END at `endTime`, both
on the hold's lane. Chords are kept as separate onsets (one per lane);
collapsing them into timing events is a sampling concern, not a parsing one.
"""
from __future__ import annotations

from ..domain.beatmap import Density, Onset, OnsetKind, Track
from .osu import HitObjectLine, RawOsu, build_track, compute_density

MANIA_HOLD_BIT = 128
PLAYFIELD_WIDTH = 512

# Tie-break order for onsets at the same ms on the same lane: a hold that
# ends exactly where the next note starts is released before it is pressed.
_KIND_SORT: dict[OnsetKind, int] = {
    OnsetKind.MANIA_HOLD_END: 0,
    OnsetKind.MANIA_TAP: 1,
    OnsetKind.MANIA_HOLD_START: 1,
}


def mania_column(x: int, key_count: int) -> int:
    return min(max(x * key_count // PLAYFIELD_WIDTH, 0), key_count - 1)


def _hold_end_ms(h: HitObjectLine) -> int | None:
    """End time of a hold, or None if the params are missing or malformed."""
    if not h.params:
        return None
    try:
        return int(float(h.params[0].split(":", 1)[0]))
    except ValueError:
        return None


def mania_onsets(raw: RawOsu, key_count: int) -> tuple[Onset, ...]:
    """Expand hit objects into onsets sorted by (time, lane, kind).

    A hold with a missing or non-positive length degrades to a tap rather
    than producing a zero-length START/END pair.
    """
    out: list[Onset] = []
    for h in raw.hit_objects:
        col = mania_column(h.x, key_count)
        end = _hold_end_ms(h) if h.obj_type & MANIA_HOLD_BIT else None
        if end is not None and end > h.time_ms:
            out.append(Onset(time_ms=h.time_ms, kind=OnsetKind.MANIA_HOLD_START, column=col))
            out.append(Onset(time_ms=end, kind=OnsetKind.MANIA_HOLD_END, column=col))
        else:
            out.append(Onset(time_ms=h.time_ms, kind=OnsetKind.MANIA_TAP, column=col))
    out.sort(key=lambda o: (o.time_ms, o.column, _KIND_SORT[o.kind]))
    return tuple(out)


def collapse_times(onsets: tuple[Onset, ...]) -> tuple[Onset, ...]:
    """One onset per unique ms, as seen by a lane-agnostic timing model.

    The kind of the first onset at each ms is kept only as a placeholder;
    callers that care about kinds should use the uncollapsed onsets.
    """
    out: list[Onset] = []
    last: int | None = None
    for o in onsets:
        if o.time_ms != last:
            out.append(Onset(time_ms=o.time_ms, kind=o.kind))
            last = o.time_ms
    return tuple(out)


def mania_density(onsets: tuple[Onset, ...]) -> Density:
    """Density over unique event timestamps (chords and same-ms
    press/release count once), matching the timing model's event stream.
    """
    return compute_density(collapse_times(onsets))


def parse_mania(raw: RawOsu) -> Track | None:
    if raw.circle_size is None or raw.circle_size < 1:
        return None
    key_count = int(round(raw.circle_size))
    onsets = mania_onsets(raw, key_count)
    if not onsets:
        return None
    return build_track(raw, onsets, mania_density(onsets), key_count=key_count)
