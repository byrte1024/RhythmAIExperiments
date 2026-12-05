"""Summaries and graphs from an `AcousticsAccumulator` (#026)."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .mania_acoustics import (
    GROUPS,
    HIST_BINS,
    HIST_RANGE,
    SCALARS,
    AcousticsAccumulator,
    AcousticsConfig,
)

MIN_CHART_EVENTS = 20  # chart-level stats only use charts with this many events
_COLORS = {
    "tap": "#4a90d9", "hold_start": "#6bc46d", "release_on_press": "#c76dba",
    "release_isolated": "#e8834a", "release_clean": "#d62728", "random": "#7f7f7f",
}


def hist_median(hist: np.ndarray) -> float:
    """Median from a fixed-bin histogram (resolution = bin width, 0.05 z)."""
    total = hist.sum()
    if not total:
        return float("nan")
    edges = np.linspace(*HIST_RANGE, HIST_BINS + 1)
    i = int(np.searchsorted(np.cumsum(hist), total / 2))
    return float((edges[i] + edges[i + 1]) / 2)


def cohens_d(m1: float, s1: float, m2: float, s2: float) -> float:
    pooled = np.sqrt((s1 ** 2 + s2 ** 2) / 2)
    return float((m1 - m2) / pooled) if pooled > 1e-12 else 0.0


def chart_level(rows: Sequence[dict[str, object]], group: str, signal: str,
                scalar: str) -> dict[str, float | int]:
    """Per chart: group mean minus random mean; distribution over charts."""
    diffs = []
    for r in rows:
        if int(r.get(f"n_{group}", 0)) < MIN_CHART_EVENTS or int(r.get("n_random", 0)) < MIN_CHART_EVENTS:
            continue
        g = r.get(f"{group}__{signal}__{scalar}")
        b = r.get(f"random__{signal}__{scalar}")
        if g is None or b is None:
            continue
        diffs.append(float(g) - float(b))
    if not diffs:
        return {"n_charts": 0}
    d = np.asarray(diffs)
    return {
        "n_charts": int(len(d)),
        "median_diff": round(float(np.median(d)), 4),
        "frac_charts_below_random": round(float((d < 0).mean()), 4),
        "frac_charts_above_random": round(float((d > 0).mean()), 4),
    }


def summarize(acc: AcousticsAccumulator, rows: Sequence[dict[str, object]],
              cfg: AcousticsConfig) -> dict[str, object]:
    mom = acc.scalar_moments()
    mean, std = mom.mean, mom.std
    ri = GROUPS.index("random")
    n = np.maximum(acc.count, 1)[:, None, None]
    curves = acc.curve_sum / n
    offsets_ms = (np.arange(-acc.half, acc.half + 1) * cfg.frame_ms).tolist()

    groups: dict[str, object] = {}
    for gi, g in enumerate(GROUPS):
        sig: dict[str, object] = {}
        for si, s in enumerate(acc.signal_names):
            sc: dict[str, object] = {}
            for ki, k in enumerate(SCALARS):
                sc[k] = {
                    "mean": round(float(mean[gi, si, ki]), 4),
                    "std": round(float(std[gi, si, ki]), 4),
                    "median": round(hist_median(acc.scalar_hist[gi, si, ki]), 4),
                    "d_vs_random": round(cohens_d(mean[gi, si, ki], std[gi, si, ki],
                                                  mean[ri, si, ki], std[ri, si, ki]), 4),
                }
            dev = curves[gi, si] - curves[ri, si]
            j = int(np.argmax(np.abs(dev)))
            sc["curve_max_dev_vs_random"] = {
                "offset_ms": offsets_ms[j], "value": round(float(dev[j]), 4),
            }
            sig[s] = sc
        groups[g] = {
            "n_events": int(acc.count[gi]),
            "n_charts": int(acc.charts_with_group[gi]),
            "signals": sig,
        }

    chart = {
        f"{g}__{s}__{k}": chart_level(rows, g, s, k)
        for g in GROUPS if g != "random"
        for s in acc.signal_names
        for k in ("peak10", "delta50")
    }
    return {
        "config": {
            "frame_ms": cfg.frame_ms, "half_window_frames": cfg.half_window,
            "coincide_ms": cfg.coincide_ms, "clean_ms": cfg.clean_ms,
            "n_mels": cfg.n_mels, "min_chart_events": MIN_CHART_EVENTS,
        },
        "n_charts": len(rows),
        "signals": list(acc.signal_names),
        "groups": groups,
        "chart_level_vs_random": chart,
    }


def save_curves(acc: AcousticsAccumulator, cfg: AcousticsConfig, path: Path) -> None:
    n = np.maximum(acc.count, 1)
    mean = acc.curve_sum / n[:, None, None]
    var = np.maximum(acc.curve_sumsq / n[:, None, None] - mean ** 2, 0)
    np.savez_compressed(
        path,
        groups=np.asarray(GROUPS), signals=np.asarray(acc.signal_names),
        offsets_ms=np.arange(-acc.half, acc.half + 1) * cfg.frame_ms,
        curve_mean=mean, curve_sem=np.sqrt(var) / np.sqrt(n)[:, None, None],
        spectral_map_mean=acc.map_sum / n[:, None, None],
        count=acc.count,
        scalar_hist=acc.scalar_hist, scalar_names=np.asarray(SCALARS),
        hist_range=np.asarray(HIST_RANGE),
    )


def plot_all(acc: AcousticsAccumulator, rows: Sequence[dict[str, object]],
             cfg: AcousticsConfig, graphs_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graphs_dir.mkdir(parents=True, exist_ok=True)
    n = np.maximum(acc.count, 1)
    curves = acc.curve_sum / n[:, None, None]
    sem = np.sqrt(np.maximum(acc.curve_sumsq / n[:, None, None] - curves ** 2, 0)) / np.sqrt(n)[:, None, None]
    off = np.arange(-acc.half, acc.half + 1) * cfg.frame_ms
    names = acc.signal_names

    def _save(fig, name: str) -> None:
        fig.tight_layout()
        fig.savefig(graphs_dir / name, dpi=150)
        plt.close(fig)

    # 01 -- every signal, every group
    cols = 4
    rws = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(4.5 * cols, 3.4 * rws), squeeze=False)
    for si, s in enumerate(names):
        ax = axes[si // cols][si % cols]
        for gi, g in enumerate(GROUPS):
            if acc.count[gi]:
                ax.plot(off, curves[gi, si], color=_COLORS[g], lw=1.2, label=g)
        ax.axvline(0, color="black", lw=0.5)
        ax.set_title(s)
        ax.set_xlabel("ms from event")
        ax.set_ylabel("z")
    for k in range(len(names), rws * cols):
        axes[k // cols][k % cols].axis("off")
    axes[0][0].legend(fontsize=7)
    _save(fig, "01_curves_grid.png")

    # 02..05 -- headline signals, larger, with SEM bands
    for num, s in enumerate(("energy", "flux_pos", "flux_neg", "octopus"), start=2):
        if s not in names:
            continue
        si = names.index(s)
        fig, ax = plt.subplots(figsize=(10, 5))
        for gi, g in enumerate(GROUPS):
            if not acc.count[gi]:
                continue
            ax.plot(off, curves[gi, si], color=_COLORS[g], lw=1.5,
                    label=f"{g} (n={acc.count[gi]:,})")
            ax.fill_between(off, curves[gi, si] - sem[gi, si], curves[gi, si] + sem[gi, si],
                            color=_COLORS[g], alpha=0.2)
        ax.axvline(0, color="black", lw=0.5)
        ax.set_xlabel("ms from event")
        ax.set_ylabel(f"{s} (z, per-song)")
        ax.set_title(f"Mean {s} around events")
        ax.legend(fontsize=8)
        _save(fig, f"{num:02d}_curve_{s}.png")

    # 06 -- energy delta50 distribution per group
    si, ki = names.index("energy"), SCALARS.index("delta50")
    centers = np.linspace(*HIST_RANGE, HIST_BINS + 1)
    centers = (centers[:-1] + centers[1:]) / 2
    fig, ax = plt.subplots(figsize=(10, 5))
    for gi, g in enumerate(GROUPS):
        h = acc.scalar_hist[gi, si, ki]
        if h.sum():
            ax.plot(centers, h / h.sum(), color=_COLORS[g], lw=1.3, label=g)
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlim(-3, 3)
    ax.set_xlabel("energy delta50: mean(+5..+50 ms) - mean(-50..-5 ms), z")
    ax.set_ylabel("fraction of events")
    ax.set_title("Energy change across the event")
    ax.legend(fontsize=8)
    _save(fig, "06_energy_delta50_hist.png")

    # 07 -- Cohen's d vs random for peak10 and delta50
    mom = acc.scalar_moments()
    mean, std = mom.mean, mom.std
    ri = GROUPS.index("random")
    gs = [g for g in GROUPS if g != "random"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, k in zip(axes, ("peak10", "delta50")):
        ki = SCALARS.index(k)
        d = np.array([[cohens_d(mean[GROUPS.index(g), si2, ki], std[GROUPS.index(g), si2, ki],
                                mean[ri, si2, ki], std[ri, si2, ki])
                       for si2 in range(len(names))] for g in gs])
        lim = max(0.5, float(np.abs(d).max()))
        im = ax.imshow(d, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(gs)), gs)
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                ax.text(j, i, f"{d[i, j]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"Cohen's d vs random: {k}")
        fig.colorbar(im, ax=ax)
    _save(fig, "07_effect_sizes.png")

    # 08 / 09 -- spectral maps minus random (mel bands, octopus cells)
    maps = acc.map_sum / n[:, None, None]
    diff = maps - maps[ri][None]
    show = ("tap", "hold_start", "release_isolated", "release_clean")
    parts = [("mel", 0, cfg.n_mels, "08")]
    if acc.n_rows > cfg.n_mels:
        parts.append(("octopus", cfg.n_mels, acc.n_rows, "09"))
    for label, lo, hi, num in parts:
        fig, axes = plt.subplots(1, len(show), figsize=(4.5 * len(show), 4.5), squeeze=False)
        lim = max(1e-6, float(np.abs(diff[[GROUPS.index(g) for g in show], lo:hi]).max()))
        for ax, g in zip(axes[0], show):
            im = ax.imshow(diff[GROUPS.index(g), lo:hi], origin="lower", aspect="auto",
                           cmap="RdBu_r", vmin=-lim, vmax=lim,
                           extent=(off[0], off[-1], 0, hi - lo))
            ax.axvline(0, color="black", lw=0.5)
            ax.set_title(f"{g} - random")
            ax.set_xlabel("ms from event")
            ax.set_ylabel("mel band" if label == "mel" else "octopus cell")
        fig.colorbar(im, ax=axes[0].tolist())
        fig.savefig(graphs_dir / f"{num}_{label}_map_vs_random.png", dpi=150)
        plt.close(fig)

    # 10 -- chart-level release energy delta vs random
    diffs = [float(r["release_clean__energy__delta50"]) - float(r["random__energy__delta50"])
             for r in rows
             if int(r.get("n_release_clean", 0)) >= MIN_CHART_EVENTS
             and "release_clean__energy__delta50" in r and "random__energy__delta50" in r]
    if diffs:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(diffs, bins=60, color=_COLORS["release_clean"], edgecolor="black", linewidth=0.3)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("per-chart mean energy delta50: release_clean - random (z)")
        ax.set_ylabel(f"charts (>= {MIN_CHART_EVENTS} clean releases)")
        ax.set_title("Chart-level release energy change vs random")
        _save(fig, "10_chart_release_delta.png")
