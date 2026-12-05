"""Parse a single .osu file's text into a Track.

Referenced against the working logic in osu/taiko/create_dataset.py:
same section parser, same hit-object bitmask rules, same density formula.

Section reading is mode-agnostic (`read_osu_text`); each supported mode
turns the raw hit-object fields into onsets. Taiko lives here, mania in
`parsing/mania.py`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from ..domain.beatmap import (
    AudioRef,
    Density,
    Difficulty,
    Onset,
    OnsetKind,
    Track,
)

TAIKO_MODE = 1
MANIA_MODE = 3
MODE_NAMES: dict[int, str] = {TAIKO_MODE: "taiko", MANIA_MODE: "mania"}


@dataclass(frozen=True, slots=True)
class HitObjectLine:
    """The fields of one [HitObjects] line every mode needs."""
    x: int
    time_ms: int
    obj_type: int
    hit_sound: int
    params: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RawOsu:
    """Mode-agnostic contents of a .osu file before onset extraction."""
    mode: int | None
    audio_filename: str
    title: str
    artist: str
    version: str
    beatmap_id: str
    beatmapset_id: str
    overall_difficulty: float
    circle_size: float | None
    hit_objects: tuple[HitObjectLine, ...]


def _classify_hit_object(obj_type: int, hit_sound: int) -> OnsetKind:
    """Decode an osu! hit object's type+sound bits into an OnsetKind.

    Type bitmask: bit0=circle, bit1=slider (drumroll), bit3=spinner (denden).
    For circles, the hit-sound bitmask distinguishes don/ka and big (finish).
    """
    if obj_type & 1:
        is_ka = (hit_sound & 0x0A) != 0  # whistle (2) or clap (8)
        is_big = bool(hit_sound & 4)      # finish
        if is_big and is_ka:
            return OnsetKind.BIG_KA
        if is_big:
            return OnsetKind.BIG_DON
        return OnsetKind.KA if is_ka else OnsetKind.DON
    if obj_type & 2:
        return OnsetKind.DRUMROLL
    if obj_type & 8:
        return OnsetKind.SPINNER
    return OnsetKind.UNKNOWN


def compute_density(onsets: tuple[Onset, ...]) -> Density:
    """Per-second bucket density summary. Matches create_dataset.compute_density_stats.

    Only circle-type onsets (don/ka/big) contribute to density; drumrolls and
    spinners are included in `total_events` but not used to shape peak/std.
    Zero-duration or empty inputs return an all-zero Density.
    """
    if len(onsets) < 2:
        return Density(mean=0.0, peak=0, std=0.0, duration_s=0.0,
                       total_events=len(onsets))

    first_ms = onsets[0].time_ms
    last_ms = onsets[-1].time_ms
    duration_s = (last_ms - first_ms) / 1000.0
    if duration_s <= 0:
        return Density(mean=0.0, peak=0, std=0.0, duration_s=0.0,
                       total_events=len(onsets))

    n = len(onsets)
    mean = n / duration_s

    n_buckets = last_ms // 1000 + 1
    buckets = [0] * n_buckets
    for o in onsets:
        buckets[o.time_ms // 1000] += 1
    active = [b for b in buckets if b > 0]
    peak = max(buckets)
    if active:
        avg_active = sum(active) / len(active)
        var = sum((v - avg_active) ** 2 for v in active) / len(active)
        std = var ** 0.5
    else:
        std = 0.0

    return Density(
        mean=round(mean, 3),
        peak=peak,
        std=round(std, 3),
        duration_s=round(duration_s, 2),
        total_events=n,
    )


def read_osu_text(text: str) -> RawOsu:
    """Read the sections of a .osu file without interpreting hit objects."""
    meta: dict[str, str | float | int] = {}
    objects: list[HitObjectLine] = []
    section: str | None = None

    def _val(line: str) -> str:
        return line.split(":", 1)[1].strip()

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line
            continue

        if section == "[General]":
            if line.startswith("Mode:"):
                try:
                    meta["mode"] = int(_val(line))
                except ValueError:
                    pass
            elif line.startswith("AudioFilename:"):
                meta["audio"] = _val(line)

        elif section == "[Metadata]":
            for key, field_name in (
                ("Title:", "title"), ("Artist:", "artist"),
                ("Version:", "difficulty"), ("BeatmapID:", "beatmap_id"),
                ("BeatmapSetID:", "beatmapset_id"),
            ):
                if line.startswith(key):
                    meta[field_name] = _val(line)
                    break

        elif section == "[Difficulty]":
            for key, field_name in (
                ("OverallDifficulty:", "od"), ("CircleSize:", "cs"),
            ):
                if line.startswith(key):
                    try:
                        meta[field_name] = float(_val(line))
                    except ValueError:
                        pass
                    break

        elif section == "[HitObjects]":
            parts = line.split(",")
            if len(parts) < 5:
                continue
            try:
                objects.append(HitObjectLine(
                    x=int(float(parts[0])),
                    time_ms=int(parts[2]),
                    obj_type=int(parts[3]),
                    hit_sound=int(parts[4]),
                    params=tuple(parts[5:]),
                ))
            except ValueError:
                continue

    mode = meta.get("mode")
    cs = meta.get("cs")
    return RawOsu(
        mode=int(mode) if mode is not None else None,
        audio_filename=str(meta.get("audio", "")).strip(),
        title=str(meta.get("title", "")),
        artist=str(meta.get("artist", "")),
        version=str(meta.get("difficulty", "")),
        beatmap_id=str(meta.get("beatmap_id", "")),
        beatmapset_id=str(meta.get("beatmapset_id", "")),
        overall_difficulty=float(meta.get("od", 0.0)),
        circle_size=float(cs) if cs is not None else None,
        hit_objects=tuple(objects),
    )


def taiko_onsets(raw: RawOsu) -> tuple[Onset, ...]:
    return tuple(
        Onset(time_ms=h.time_ms, kind=_classify_hit_object(h.obj_type, h.hit_sound))
        for h in raw.hit_objects
    )


def build_track(
    raw: RawOsu,
    onsets: tuple[Onset, ...],
    density: Density,
    key_count: int | None = None,
) -> Track:
    """Assemble a Track from a RawOsu plus mode-specific onsets."""
    audio_ext = os.path.splitext(raw.audio_filename)[1].lstrip(".").lower()
    return Track(
        beatmap_id=raw.beatmap_id,
        beatmapset_id=raw.beatmapset_id,
        artist=raw.artist,
        title=raw.title,
        difficulty=Difficulty(
            version=raw.version,
            overall_difficulty=raw.overall_difficulty,
            star_rating=None,
        ),
        audio=AudioRef(filename=raw.audio_filename, format=audio_ext),
        onsets=onsets,
        density=density,
        mode=MODE_NAMES[raw.mode] if raw.mode in MODE_NAMES else str(raw.mode),
        key_count=key_count,
    )


def parse_osu_text(text: str, modes: tuple[str, ...] = ("taiko",)) -> Track | None:
    """Parse one .osu file's text into a Track if its mode is in `modes`.

    Returns `None` for any other mode, malformed files, missing audio, or
    empty charts. The default keeps the historical taiko-only behaviour.

    `Track.difficulty.star_rating` is `None`; star ratings come from a
    separate scraper and are merged in later.
    """
    raw = read_osu_text(text)
    if raw.mode not in MODE_NAMES or MODE_NAMES[raw.mode] not in modes:
        return None
    if not raw.audio_filename or not raw.hit_objects:
        return None

    if raw.mode == TAIKO_MODE:
        onsets = taiko_onsets(raw)
        return build_track(raw, onsets, compute_density(onsets))

    from .mania import parse_mania
    return parse_mania(raw)
