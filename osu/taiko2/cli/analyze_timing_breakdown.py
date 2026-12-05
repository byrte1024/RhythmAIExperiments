"""#027: per-category hit / miss breakdown of a timing model's corpus run.

Reads one or more `infer_corpus` output directories (each holding
`comparisons.csv` and `generated/*.zip` prediction bundles, e.g.
`runs/<run>/infer_corpus/eval_<step>/gt_cond`) plus the dataset's raw
per-lane events, and writes under each directory's `breakdown/` (or
`--output/<n>/` when given):

    summary.json      recall @ 10/25/50 ms + 95 % CI per group, chance F1s,
                      chance-normalized F1, press-F1 (mania), FP attribution
    events.csv.gz     one row per GT timing event
    fps.csv.gz        one row per false positive
    charts.csv        one row per chart
    graphs/*.png

With several directories, `--trajectory` also writes one CSV row per
directory with the headline groups. The run's corpus config must have
`save_bundles: true`.

Usage::

    python -m osu.taiko2.cli.analyze_timing_breakdown --dataset mania_v1 \\
        --corpus-dir osu/taiko2/runs/exp_027/infer_corpus/eval_*/gt_cond \\
        --trajectory osu/taiko2/runs/exp_027/breakdown_trajectory.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from ..analysis.timing_breakdown_run import analyze_corpus_dir, step_of, trajectory_row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--datasets-dir", type=Path, default=Path("osu/taiko2/datasets"))
    ap.add_argument("--corpus-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--event-view", default="auto",
                    help="GT view (auto/raw/timing/timing_presses); auto = what the sampler used")
    ap.add_argument("--output", type=Path, default=None,
                    help="write under OUTPUT/<eval dir name>/ instead of <corpus-dir>/breakdown/")
    ap.add_argument("--trajectory", type=Path, default=None)
    args = ap.parse_args(argv)

    ds_root = args.datasets_dir / args.dataset
    if not (ds_root / "manifest.json").exists():
        print(f"ERROR: no manifest under {ds_root}", file=sys.stderr)
        return 2
    rows: list[dict[str, object]] = []
    for cd in sorted(args.corpus_dir, key=lambda p: (step_of(p) or 0, str(p))):
        if not (cd / "comparisons.csv").exists():
            print(f"skip {cd}: no comparisons.csv", file=sys.stderr)
            continue
        out = (args.output / cd.parent.name) if args.output else cd / "breakdown"
        summary = analyze_corpus_dir(cd, ds_root, out, args.event_view)
        rows.append(trajectory_row(cd, summary))
        cm = summary["chart_mean"]
        print(f"{cd}: charts={summary['n_charts']} f1={cm['f1']:.4f} "  # type: ignore[index]
              f"f1n={cm['f1_chance_normalized']:.4f} -> {out}")  # type: ignore[index]
    if args.trajectory and rows:
        args.trajectory.parent.mkdir(parents=True, exist_ok=True)
        fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("step", "corpus_dir"), k))
        with args.trajectory.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(rows)
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
