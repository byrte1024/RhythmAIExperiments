"""#026: audio signals around osu!mania taps, hold starts and releases.

Reads a mania dataset built with any mel-family sampler (mel_octopus adds
the octopus signal) and writes, under --output:

    summary.json        per-group / per-signal stats, effect sizes vs random
    curves.npz          mean curves, SEM, spectral maps, scalar histograms
    per_chart.csv       one row per chart: group counts + per-group means
    graphs/*.png

Usage::

    python -m osu.taiko2.cli.analyze_mania_acoustics \\
        --dataset mania_v1 \\
        --output osu/taiko2/experiments/026-mania-corpus-release-acoustics/results
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ..analysis.mania_acoustics import (
    AcousticsAccumulator,
    AcousticsConfig,
    ChartResult,
    analyze_chart,
    compute_signals,
    spectral_rows,
)
from ..analysis.mania_acoustics_report import plot_all, save_curves, summarize
from ..dataset import _safe_filename
from ..persistence.events import load_events
from ..persistence.manifest import load_manifest


@dataclass(frozen=True, slots=True)
class ChartRef:
    chart_id: str
    events_path: Path


@dataclass(frozen=True, slots=True)
class AudioJob:
    """All charts sharing one audio file: features are loaded once."""
    features_path: Path
    charts: tuple[ChartRef, ...]


@dataclass(frozen=True, slots=True)
class AudioResult:
    acc: AcousticsAccumulator | None
    rows: tuple[dict[str, object], ...]
    error: str | None = None


def _run_job(job: AudioJob, cfg: AcousticsConfig) -> AudioResult:
    try:
        feats = np.load(job.features_path)
        bank = compute_signals(feats, cfg.n_mels)
        spec = spectral_rows(feats, cfg.n_mels)
        acc: AcousticsAccumulator | None = None
        rows: list[dict[str, object]] = []
        for ref in job.charts:
            res: ChartResult = analyze_chart(
                load_events(ref.events_path), feats, bank, ref.chart_id, cfg, spec,
            )
            if acc is None:
                acc = res.acc
            else:
                acc.merge(res.acc)
            rows.append(res.row)
        return AudioResult(acc=acc, rows=tuple(rows))
    except Exception as e:  # one bad file must not kill a multi-hour run
        return AudioResult(acc=None, rows=(), error=f"{job.features_path.name}: {e!r}")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audio around mania event groups (#026).")
    p.add_argument("--dataset", required=True)
    p.add_argument("--datasets-dir", type=Path,
                   default=Path(__file__).resolve().parent.parent / "datasets")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--key-counts", type=int, nargs="+", default=None,
                   help="Only charts with these lane counts (default: all).")
    p.add_argument("--max-charts", type=int, default=None, help="Smoke-test cap.")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--half-window", type=int, default=40, help="frames each side")
    p.add_argument("--coincide-ms", type=int, default=10)
    p.add_argument("--clean-ms", type=int, default=75)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    ds = args.datasets_dir / args.dataset
    manifest = load_manifest(ds / "manifest.json")
    if any(c.mode != "mania" for c in manifest.charts):
        print("ERROR: dataset is not a mania dataset", file=sys.stderr)
        return 2
    n_mels = int(getattr(manifest.sampler_config, "n_mels", 80))
    frame_ms = 1000.0 / int(getattr(manifest.sampler_config, "hop_divisor", None) or 200)
    cfg = AcousticsConfig(frame_ms=frame_ms, half_window=args.half_window,
                          coincide_ms=args.coincide_ms, clean_ms=args.clean_ms,
                          n_mels=n_mels)

    charts = [c for c in manifest.charts
              if args.key_counts is None or c.key_count in args.key_counts]
    if args.max_charts is not None:
        charts = charts[: args.max_charts]
    by_audio: dict[Path, list[ChartRef]] = defaultdict(list)
    for c in charts:
        by_audio[ds / c.features_path].append(ChartRef(
            chart_id=c.chart_id,
            events_path=ds / "events" / f"{_safe_filename(c.chart_id)}.npz",
        ))
    jobs = [AudioJob(features_path=fp, charts=tuple(v)) for fp, v in by_audio.items()]

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(charts)} charts over {len(jobs)} audio files; output {out}")

    acc: AcousticsAccumulator | None = None
    rows: list[dict[str, object]] = []
    errors: list[str] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_job, j, cfg) for j in jobs]
        for f in tqdm(as_completed(futs), total=len(futs), desc="Audio files", unit="file"):
            r = f.result()
            if r.error:
                errors.append(r.error)
                tqdm.write(f"  failed: {r.error}")
                continue
            if r.acc is None:
                continue
            if acc is None:
                acc = r.acc
            else:
                acc.merge(r.acc)
            rows.extend(r.rows)

    if acc is None:
        print("No charts analyzed.", file=sys.stderr)
        return 1

    rows.sort(key=lambda r: str(r["chart_id"]))
    summary = summarize(acc, rows, cfg)
    summary["dataset"] = args.dataset
    summary["n_audio_files"] = len(jobs)
    summary["errors"] = errors
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    save_curves(acc, cfg, out / "curves.npz")
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "chart_id", k))
    with (out / "per_chart.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    plot_all(acc, rows, cfg, out / "graphs")
    print(f"Wrote summary.json, curves.npz, per_chart.csv, graphs/ to {out}")
    if errors:
        print(f"{len(errors)} audio files failed (listed in summary.json errors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
