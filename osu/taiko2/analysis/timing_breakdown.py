"""Hit / miss breakdown of a timing model's predictions per event category.

Answers "which events does the model hit or miss" for #027: every ground
truth timing event (one per unique timestamp) is tagged with what it is
made of (taps, hold starts, releases, how isolated a release is), chord
size, lanes, key count and density, then scored with the same nearest-
neighbour rule as `domain/chart.gt_match_metrics` (a GT event is hit when
some prediction lies within the tolerance). Works on taiko charts too
(composition = onset kind), so a taiko run can be bucketed the same way.

Predictions are untyped, so precision cannot be split by category; false
positives are attributed to the nearest GT event's category instead.
"""
from __future__ import annotations

import math
import zlib
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..domain.beatmap import OnsetKind
from ..domain.chart import gt_match_metrics
from ..persistence.events import _KIND_ORDER

TOLERANCES_MS: tuple[int, ...] = (10, 25, 50)
MAIN_TOL_MS = 25
COINCIDE_MS = 10      # #026: a release within 10 ms of a press "lands on" it
CLEAN_MS = 75         # #026: no press within 75 ms = clean release
FP_NEAR_MS = 100      # an FP within this of a GT event is attributed to it
LOCAL_WINDOW_MS = 1000

TAP_ID = _KIND_ORDER.index(OnsetKind.MANIA_TAP)
START_ID = _KIND_ORDER.index(OnsetKind.MANIA_HOLD_START)
END_ID = _KIND_ORDER.index(OnsetKind.MANIA_HOLD_END)

PRESS_COMPOSITIONS = ("tap_only", "hold_start_only", "mixed_press", "press_with_release")
RELEASE_COMPOSITIONS = ("release_near_press", "release_semi_isolated", "release_clean")
ROLLUPS: dict[str, tuple[str, ...]] = {
    "press_any": PRESS_COMPOSITIONS,
    "release_only_any": RELEASE_COMPOSITIONS,
    # #026's `release_isolated`: no press within 10 ms (clean is nested).
    "release_isolated": ("release_semi_isolated", "release_clean"),
}
CHART_DENSITY_EDGES = (3.0, 4.5, 6.0, 8.0)
LOCAL_DENSITY_EDGES = (3.0, 5.0, 7.0, 10.0)


@dataclass(frozen=True, slots=True)
class TimingEvents:
    """One row per GT timing event of a chart (parallel arrays, sorted)."""
    time_ms: np.ndarray          # (N,) int64
    composition: tuple[str, ...]
    chord_size: np.ndarray       # (N,) int: press lanes at that ms (0 = release only)
    lane_mask: np.ndarray        # (N,) int64 bitmask of lanes with any onset
    local_density: np.ndarray    # (N,) float: GT events/s within +-1 s


@dataclass(frozen=True, slots=True)
class HoldSpan:
    start_ms: int
    end_ms: int


def _bucket(value: float, edges: Sequence[float]) -> str:
    lo = None
    for e in edges:
        if value < e:
            return f"<{e:g}" if lo is None else f"{lo:g}-{e:g}"
        lo = e
    return f">={edges[-1]:g}"


def classify_timing_events(
    times_ms: np.ndarray,
    kind_ids: np.ndarray,
    columns: np.ndarray | None,
    *,
    keep_times: np.ndarray | None = None,
) -> TimingEvents:
    """Tag every unique timestamp of a chart's raw (per-lane) onsets.

    `keep_times` restricts the output to the timestamps the evaluator
    actually used as GT (the sampler's event view also merges distinct ms
    that share a bin); categories still come from the onsets at that ms.
    """
    times_ms = np.asarray(times_ms, dtype=np.int64)
    kind_ids = np.asarray(kind_ids, dtype=np.int64)
    uniq, inverse = np.unique(times_ms, return_inverse=True)
    n = uniq.size
    mania = bool(np.isin(kind_ids, (TAP_ID, START_ID, END_ID)).any())

    taps = np.bincount(inverse, weights=(kind_ids == TAP_ID), minlength=n)
    starts = np.bincount(inverse, weights=(kind_ids == START_ID), minlength=n)
    ends = np.bincount(inverse, weights=(kind_ids == END_ID), minlength=n)
    presses = taps + starts
    lane_mask = np.zeros(n, dtype=np.int64)
    if columns is not None:
        np.bitwise_or.at(lane_mask, inverse, np.left_shift(1, np.asarray(columns, dtype=np.int64)))

    press_times = uniq[presses > 0]
    comps: list[str] = []
    for i in range(n):
        if not mania:
            first = int(kind_ids[inverse == i][0])
            comps.append(_KIND_ORDER[first].value if first < len(_KIND_ORDER) else "unknown")
            continue
        if presses[i] > 0:
            if ends[i] > 0:
                comps.append("press_with_release")
            elif taps[i] > 0 and starts[i] > 0:
                comps.append("mixed_press")
            elif taps[i] > 0:
                comps.append("tap_only")
            else:
                comps.append("hold_start_only")
            continue
        d = _nearest_distance(press_times, int(uniq[i]))
        if d <= COINCIDE_MS:
            comps.append("release_near_press")
        elif d <= CLEAN_MS:
            comps.append("release_semi_isolated")
        else:
            comps.append("release_clean")

    chord = presses.astype(np.int64) if mania else np.ones(n, dtype=np.int64)

    if keep_times is not None:
        sel = np.isin(uniq, np.asarray(keep_times, dtype=np.int64))
        uniq, chord, lane_mask = uniq[sel], chord[sel], lane_mask[sel]
        comps = [c for c, s in zip(comps, sel) if s]

    lo = np.searchsorted(uniq, uniq - LOCAL_WINDOW_MS, side="left")
    hi = np.searchsorted(uniq, uniq + LOCAL_WINDOW_MS, side="right")
    local = (hi - lo) / (2 * LOCAL_WINDOW_MS / 1000.0)
    return TimingEvents(time_ms=uniq, composition=tuple(comps), chord_size=chord,
                        lane_mask=lane_mask, local_density=local.astype(np.float64))


def hold_spans(times_ms: np.ndarray, kind_ids: np.ndarray, columns: np.ndarray | None) -> tuple[HoldSpan, ...]:
    """Pair each hold start with the next release on the same lane."""
    if columns is None:
        return ()
    open_at: dict[int, int] = {}
    spans: list[HoldSpan] = []
    for t, k, c in zip(times_ms, kind_ids, columns):
        if k == START_ID:
            open_at[int(c)] = int(t)
        elif k == END_ID and int(c) in open_at:
            spans.append(HoldSpan(open_at.pop(int(c)), int(t)))
    return tuple(spans)


def _nearest_distance(sorted_arr: np.ndarray, v: int) -> float:
    if sorted_arr.size == 0:
        return math.inf
    i = int(np.searchsorted(sorted_arr, v))
    best = math.inf
    for j in (i - 1, i):
        if 0 <= j < sorted_arr.size:
            best = min(best, abs(float(sorted_arr[j]) - v))
    return best


def nearest_signed(ref_sorted: np.ndarray, query: np.ndarray) -> np.ndarray:
    """For each query value, (nearest ref - query); +inf if ref is empty.
    Ties pick the earlier ref, matching `gt_match_metrics`' absolute error."""
    query = np.asarray(query, dtype=np.float64)
    ref = np.asarray(ref_sorted, dtype=np.float64)
    if ref.size == 0:
        return np.full(query.shape, np.inf)
    if ref.size == 1:
        return ref[0] - query
    i = np.clip(np.searchsorted(ref, query), 1, ref.size - 1)
    left, right = ref[i - 1] - query, ref[i] - query
    return np.where(np.abs(left) <= np.abs(right), left, right)


# ─────────────────────────── per chart ────────────────────────────────

@dataclass(frozen=True, slots=True)
class ChartBreakdown:
    chart_id: str
    key_count: int | None
    chart_density: float
    events: TimingEvents
    signed_err_ms: np.ndarray     # (N,) nearest prediction - GT (inf when no predictions)
    fp_time_ms: np.ndarray        # predictions with no GT within MAIN_TOL_MS
    fp_category: tuple[str, ...]
    n_pred: int
    model_f1: float               # gt_match_metrics f1 at 25 ms
    model_recall: float
    shift_f1: float               # chance: GT circularly shifted 100-1000 ms
    poisson_f1: float             # chance: uniform times at GT count and span
    press_recall: float           # mania only (nan otherwise)
    press_precision: float


def _chance_f1(gt_ms: np.ndarray, chart_id: str) -> tuple[float, float]:
    if gt_ms.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(zlib.crc32(chart_id.encode("utf-8")))
    lo, hi = float(gt_ms[0]), float(gt_ms[-1])
    span = max(hi - lo, 1.0)
    offset = rng.uniform(100.0, 1000.0) * rng.choice((-1.0, 1.0))
    shifted = lo + np.mod(gt_ms - lo + offset, span)
    poisson = rng.uniform(lo, hi, size=gt_ms.size)
    f_shift = gt_match_metrics(np.sort(shifted), gt_ms)["f1"]
    f_pois = gt_match_metrics(np.sort(poisson), gt_ms)["f1"]
    return float(f_shift), float(f_pois)


def analyze_chart(
    chart_id: str,
    events: TimingEvents,
    pred_ms: np.ndarray,
    *,
    key_count: int | None,
    chart_density: float,
    holds: Sequence[HoldSpan] = (),
) -> ChartBreakdown:
    gt = events.time_ms.astype(np.float64)
    pred = np.sort(np.asarray(pred_ms, dtype=np.float64))
    signed = nearest_signed(pred, gt)

    pe_signed = nearest_signed(gt, pred)  # nearest GT - pred
    fp_mask = np.abs(pe_signed) > MAIN_TOL_MS
    fp_times = pred[fp_mask]
    comps = np.array(events.composition, dtype=object)
    cats: list[str] = []
    for p, e in zip(fp_times, pe_signed[fp_mask]):
        if abs(e) <= FP_NEAR_MS:
            j = int(np.searchsorted(gt, p + e))
            j = min(max(j, 0), gt.size - 1)
            cats.append(f"near:{comps[j]}")
        elif any(h.start_ms < p < h.end_ms for h in holds):
            cats.append("inside_hold_body")
        else:
            cats.append("far")

    m = gt_match_metrics(pred, gt)
    shift_f1, pois_f1 = _chance_f1(gt, chart_id)

    press_recall = press_precision = float("nan")
    is_press = np.isin(comps, PRESS_COMPOSITIONS)
    if is_press.any():  # only mania compositions are press categories
        press_gt = gt[is_press]
        press_recall = float((np.abs(signed[is_press]) <= MAIN_TOL_MS).mean())
        if pred.size:
            to_press = np.abs(nearest_signed(press_gt, pred))
            release_gt = gt[~is_press]
            to_release = np.abs(nearest_signed(release_gt, pred))
            neutral = (to_press > MAIN_TOL_MS) & (to_release <= MAIN_TOL_MS)
            denom = int(pred.size - neutral.sum())
            press_precision = float((to_press <= MAIN_TOL_MS).sum() / denom) if denom else 0.0
    return ChartBreakdown(
        chart_id=chart_id, key_count=key_count, chart_density=chart_density,
        events=events, signed_err_ms=signed, fp_time_ms=fp_times, fp_category=tuple(cats),
        n_pred=int(pred.size), model_f1=float(m["f1"]), model_recall=float(m["recall"]),
        shift_f1=shift_f1, poisson_f1=pois_f1,
        press_recall=press_recall, press_precision=press_precision,
    )


# ─────────────────────────── aggregation ──────────────────────────────

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


@dataclass(slots=True)
class _Group:
    """Mutable accumulator for one group; see `BreakdownAccumulator`."""
    n: int = 0
    hits: dict[int, int] = field(default_factory=lambda: {t: 0 for t in TOLERANCES_MS})
    signed_hit: list[float] = field(default_factory=list)


def _event_groups(cb: ChartBreakdown, i: int) -> list[str]:
    ev = cb.events
    comp = ev.composition[i]
    groups = ["all", f"composition:{comp}"]
    groups += [f"rollup:{name}" for name, members in ROLLUPS.items() if comp in members]
    chord = int(ev.chord_size[i])
    chord_key = "4+" if chord >= 4 else str(chord)
    groups.append(f"chord:{chord_key}")
    groups.append(f"composition_x_chord:{comp}|{chord_key}")
    kc = cb.key_count
    if kc is not None:
        groups.append(f"key_count:{kc}")
        mask = int(ev.lane_mask[i])
        groups += [f"lane:{kc}K|{j}" for j in range(kc) if mask >> j & 1]
    cd = _bucket(cb.chart_density, CHART_DENSITY_EDGES)
    ld = _bucket(float(ev.local_density[i]), LOCAL_DENSITY_EDGES)
    groups += [f"chart_density:{cd}", f"local_density:{ld}",
               f"composition_x_chart_density:{comp}|{cd}"]
    if comp in PRESS_COMPOSITIONS:
        groups.append(f"press_x_local_density:{ld}")
    return groups


class BreakdownAccumulator:
    """Mutable: folds `ChartBreakdown`s into per-group counts."""

    def __init__(self) -> None:
        self._groups: dict[str, _Group] = defaultdict(_Group)
        self._fp: dict[str, int] = defaultdict(int)
        self._n_gt = 0
        self._n_pred = 0
        self._charts: list[dict[str, float | str | int | None]] = []

    def add(self, cb: ChartBreakdown) -> None:
        err = np.abs(cb.signed_err_ms)
        for i in range(cb.events.time_ms.size):
            for g in _event_groups(cb, i):
                grp = self._groups[g]
                grp.n += 1
                for t in TOLERANCES_MS:
                    grp.hits[t] += int(err[i] <= t)
                if err[i] <= MAIN_TOL_MS:
                    grp.signed_hit.append(float(cb.signed_err_ms[i]))
        for c in cb.fp_category:
            self._fp[c] += 1
        self._n_gt += int(cb.events.time_ms.size)
        self._n_pred += cb.n_pred
        self._charts.append(dict(
            chart_id=cb.chart_id, key_count=cb.key_count, chart_density=cb.chart_density,
            n_gt=int(cb.events.time_ms.size), n_pred=cb.n_pred, n_fp=len(cb.fp_category),
            f1=cb.model_f1, recall=cb.model_recall, shift_f1=cb.shift_f1,
            poisson_f1=cb.poisson_f1, press_recall=cb.press_recall,
            press_precision=cb.press_precision,
        ))

    def signed_errors(self, prefix: str = "composition:") -> dict[str, list[float]]:
        """Signed errors of hits (pred - GT) per group with this prefix."""
        return {g[len(prefix):]: list(v.signed_hit) for g, v in sorted(self._groups.items())
                if g.startswith(prefix)}

    @property
    def charts(self) -> list[dict[str, float | str | int | None]]:
        return list(self._charts)

    def summary(self) -> dict[str, object]:
        groups: dict[str, dict[str, float | int]] = {}
        for name in sorted(self._groups):
            g = self._groups[name]
            row: dict[str, float | int] = {"n": g.n}
            for t in TOLERANCES_MS:
                row[f"recall_{t}ms"] = g.hits[t] / g.n if g.n else float("nan")
            lo, hi = wilson(g.hits[MAIN_TOL_MS], g.n)
            row["recall_25ms_ci_lo"], row["recall_25ms_ci_hi"] = lo, hi
            row["signed_err_median_ms"] = float(np.median(g.signed_hit)) if g.signed_hit else float("nan")
            groups[name] = row
        f1 = np.array([c["f1"] for c in self._charts], dtype=np.float64)
        shift = np.array([c["shift_f1"] for c in self._charts], dtype=np.float64)
        pois = np.array([c["poisson_f1"] for c in self._charts], dtype=np.float64)
        f1_mean, shift_mean = float(np.nanmean(f1)), float(np.nanmean(shift))
        press_r = np.array([c["press_recall"] for c in self._charts], dtype=np.float64)
        press_p = np.array([c["press_precision"] for c in self._charts], dtype=np.float64)
        press = {}
        if np.isfinite(press_r).any():
            pr, pp = float(np.nanmean(press_r)), float(np.nanmean(press_p))
            press = {"press_recall_mean": pr, "press_precision_mean": pp,
                     "press_f1_of_means": 2 * pr * pp / (pr + pp) if pr + pp else 0.0}
        per_1000 = 1000.0 / self._n_gt if self._n_gt else float("nan")
        return {
            "n_charts": len(self._charts), "n_gt_events": self._n_gt, "n_pred": self._n_pred,
            "tolerance_ms": MAIN_TOL_MS,
            "chart_mean": {
                "f1": f1_mean, "shift_f1": shift_mean, "poisson_f1": float(np.nanmean(pois)),
                # (F1 - F1_shift) / (1 - F1_shift): what rhythm alone does not explain.
                "f1_chance_normalized": (f1_mean - shift_mean) / (1 - shift_mean) if shift_mean < 1 else float("nan"),
                **press,
            },
            "groups": groups,
            "false_positives": {
                "n": int(sum(self._fp.values())),
                "per_1000_gt": {k: v * per_1000 for k, v in sorted(self._fp.items())},
                "counts": dict(sorted(self._fp.items())),
            },
        }


def iter_event_rows(cb: ChartBreakdown) -> Iterable[dict[str, object]]:
    ev = cb.events
    for i in range(ev.time_ms.size):
        yield dict(
            chart_id=cb.chart_id, time_ms=int(ev.time_ms[i]), composition=ev.composition[i],
            chord_size=int(ev.chord_size[i]), lane_mask=int(ev.lane_mask[i]),
            key_count=cb.key_count if cb.key_count is not None else "",
            chart_density=cb.chart_density, local_density=round(float(ev.local_density[i]), 3),
            signed_err_ms=float(cb.signed_err_ms[i]),
        )


def iter_fp_rows(cb: ChartBreakdown) -> Iterable[dict[str, object]]:
    for t, c in zip(cb.fp_time_ms, cb.fp_category):
        yield dict(chart_id=cb.chart_id, time_ms=float(t), category=c)


# ─────────────────────────── graphs ───────────────────────────────────

def plot_summary(summary: dict[str, object], signed_by_comp: dict[str, list[float]], out_dir) -> list[str]:
    """Recall bars (95 % Wilson CI) per group family + signed-error histograms."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    groups: dict[str, dict[str, float]] = summary["groups"]  # type: ignore[assignment]
    written: list[str] = []
    families = (
        ("01_recall_composition", ("composition:", "rollup:")),
        ("02_recall_chord", ("chord:",)),
        ("03_recall_chart_density", ("chart_density:",)),
        ("04_recall_local_density", ("local_density:",)),
        ("05_recall_key_count", ("key_count:",)),
        ("06_recall_lane", ("lane:",)),
    )
    for stem, prefixes in families:
        names = [g for g in groups if g.startswith(prefixes)]
        if not names:
            continue
        rec = [groups[g]["recall_25ms"] for g in names]
        lo = [max(0.0, groups[g]["recall_25ms"] - groups[g]["recall_25ms_ci_lo"]) for g in names]
        hi = [max(0.0, groups[g]["recall_25ms_ci_hi"] - groups[g]["recall_25ms"]) for g in names]
        fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(names) + 2), 4.5))
        x = np.arange(len(names))
        ax.bar(x, rec, yerr=[lo, hi], color="#4a90d9", capsize=3)
        overall = groups.get("all", {}).get("recall_25ms")
        if overall is not None:
            ax.axhline(overall, color="#7f7f7f", ls="--", lw=1, label=f"all = {overall:.3f}")
            ax.legend(loc="lower right")
        labels = [f"{g.split(':', 1)[1]}\nn={groups[g]['n']:,}" for g in names]
        ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"recall @ {MAIN_TOL_MS} ms")
        ax.set_title(stem.split("_", 1)[1].replace("_", " "))
        fig.tight_layout()
        path = out / f"{stem}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path.name)

    comps = [c for c in signed_by_comp if signed_by_comp[c]]
    if comps:
        fig, axes = plt.subplots(len(comps), 1, figsize=(7, 1.6 * len(comps) + 1), sharex=True, squeeze=False)
        edges = np.arange(-MAIN_TOL_MS, MAIN_TOL_MS + 2.5, 2.5)
        for ax, c in zip(axes[:, 0], comps):
            v = np.asarray(signed_by_comp[c])
            ax.hist(v, bins=edges, color="#6bc46d")
            ax.axvline(0, color="k", lw=0.8)
            ax.set_ylabel(c, rotation=0, ha="right", fontsize=8)
        axes[-1, 0].set_xlabel("prediction - GT (ms), hits only")
        fig.tight_layout()
        path = out / "07_signed_error_by_composition.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path.name)

    fps: dict[str, float] = summary["false_positives"]["per_1000_gt"]  # type: ignore[index]
    if fps:
        fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(fps) + 2), 4))
        ax.bar(range(len(fps)), list(fps.values()), color="#e8834a")
        ax.set_xticks(range(len(fps)), list(fps), rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("false positives per 1,000 GT events")
        fig.tight_layout()
        path = out / "08_false_positives.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path.name)
    return written
