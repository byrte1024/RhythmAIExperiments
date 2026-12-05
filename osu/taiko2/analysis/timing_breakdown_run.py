"""Corpus-directory runner for the #027 timing breakdown.

Shared by `cli/analyze_timing_breakdown.py` (post hoc, any run) and
`training/hooks.TimingBreakdownHook` (every eval, after the corpus pass).
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from ..data_samplers.event_views import EventArrays, apply_event_view, resolve_event_view
from ..dataset import _safe_filename
from ..domain.dataset import ChartEntry
from ..inference.corpus import _safe_chart_stem
from ..persistence.manifest import load_manifest
from .timing_breakdown import (
    BreakdownAccumulator,
    ChartBreakdown,
    analyze_chart,
    classify_timing_events,
    hold_spans,
    iter_event_rows,
    iter_fp_rows,
    plot_summary,
)

TRAJECTORY_GROUPS = (
    "all", "rollup:press_any", "rollup:release_only_any", "rollup:release_isolated",
    "composition:release_clean", "chord:1", "chord:2", "chord:3",
)


def load_predictions(bundle: Path) -> np.ndarray:
    """Onset times (ms) from a `Chart.save` bundle's track.json."""
    with zipfile.ZipFile(bundle) as z:
        track = json.loads(z.read("track.json"))
    return np.array([float(o[0]) for o in track["onsets"]], dtype=np.float64)


def chart_breakdown(entry: ChartEntry, events_path: Path, bundle: Path, event_view: str) -> ChartBreakdown:
    with np.load(events_path) as d:
        bins = np.asarray(d["bins"], dtype=np.int64)
        times = np.asarray(d["times_ms"], dtype=np.int64)
        kinds = np.asarray(d["kind_ids"], dtype=np.uint8)
        columns = np.asarray(d["columns"], dtype=np.int64) if "columns" in d.files else None
    view = resolve_event_view(event_view, entry.mode)
    gt = apply_event_view(EventArrays(bins, times, kinds), view)
    events = classify_timing_events(times, kinds, columns, keep_times=gt.times_ms)
    return analyze_chart(
        entry.chart_id, events, load_predictions(bundle),
        key_count=entry.key_count, chart_density=float(entry.density_mean),
        holds=hold_spans(times, kinds, columns),
    )


def _write_csv_gz(path: Path, rows, fields: list[str]) -> None:
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def analyze_corpus_dir(
    corpus_dir: Path, ds_root: Path, out_dir: Path, event_view: str, *, progress: bool = True,
) -> dict[str, object]:
    manifest = load_manifest(ds_root / "manifest.json")
    by_id = {c.chart_id: c for c in manifest.charts}
    with (corpus_dir / "comparisons.csv").open(encoding="utf-8") as f:
        chart_ids = [r["chart_id"] for r in csv.DictReader(f)]
    out_dir.mkdir(parents=True, exist_ok=True)

    acc = BreakdownAccumulator()
    missing: list[str] = []
    ev_rows: list[dict[str, object]] = []
    fp_rows: list[dict[str, object]] = []
    it = chart_ids
    if progress:
        from tqdm import tqdm
        it = tqdm(chart_ids, desc=corpus_dir.parent.name, unit="chart", leave=False)
    for cid in it:
        bundle = corpus_dir / "generated" / f"{_safe_chart_stem(cid)}.zip"
        entry = by_id.get(cid)
        events_path = ds_root / "events" / f"{_safe_filename(cid)}.npz"
        if entry is None or not bundle.exists() or not events_path.exists():
            missing.append(cid)
            continue
        cb = chart_breakdown(entry, events_path, bundle, event_view)
        acc.add(cb)
        ev_rows.extend(iter_event_rows(cb))
        fp_rows.extend(iter_fp_rows(cb))

    summary = acc.summary()
    summary.update(corpus_dir=str(corpus_dir), dataset=str(ds_root), event_view=event_view,
                   missing_charts=missing)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv_gz(out_dir / "events.csv.gz", ev_rows,
                  ["chart_id", "time_ms", "composition", "chord_size", "lane_mask", "key_count",
                   "chart_density", "local_density", "signed_err_ms"])
    _write_csv_gz(out_dir / "fps.csv.gz", fp_rows, ["chart_id", "time_ms", "category"])
    charts = acc.charts
    if charts:
        with (out_dir / "charts.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(charts[0]))
            w.writeheader()
            w.writerows(charts)
    plot_summary(summary, acc.signed_errors(), out_dir / "graphs")
    return summary


def step_of(path: Path) -> int | None:
    m = re.search(r"eval_(\d+)", str(path))
    return int(m.group(1)) if m else None


def trajectory_row(corpus_dir: Path, summary: dict[str, object]) -> dict[str, object]:
    row: dict[str, object] = {"corpus_dir": str(corpus_dir), "step": step_of(corpus_dir)}
    row.update({f"chart_mean/{k}": v for k, v in summary["chart_mean"].items()})  # type: ignore[union-attr]
    groups = summary["groups"]  # type: ignore[assignment]
    for g in TRAJECTORY_GROUPS:
        if g in groups:
            row[f"{g}/recall_25ms"] = groups[g]["recall_25ms"]
            row[f"{g}/n"] = groups[g]["n"]
    return row




def headline_metrics(summary: dict[str, object], prefix: str) -> dict[str, float]:
    """Flat scalars for `metrics.jsonl`: chart means + recall of the main
    groups (no lane / crossing groups). Keys avoid ':' and '|'."""
    out = {f"{prefix}/{k}": float(v) for k, v in summary["chart_mean"].items()}  # type: ignore[union-attr]
    groups = summary["groups"]  # type: ignore[assignment]
    for g, row in groups.items():
        if not g.startswith(("all", "rollup:", "composition:", "chord:", "key_count:")):
            continue
        name = g.replace(":", "_")
        out[f"{prefix}/{name}/recall_25ms"] = float(row["recall_25ms"])
        out[f"{prefix}/{name}/n"] = float(row["n"])
    fp = summary["false_positives"]["per_1000_gt"]  # type: ignore[index]
    for k, v in fp.items():
        out[f"{prefix}/fp_per_1000/{k.replace(':', '_')}"] = float(v)
    return out
