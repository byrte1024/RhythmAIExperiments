"""Run-to-run determinism: stable name seeds, seeded init, augmentation
RNG state carried through checkpoints so resume == uninterrupted (#027)."""
from __future__ import annotations

import io
import os
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch

from osu.taiko2.data_samplers import TaikoDetectionSampler, TaikoDetectionSamplerConfig
from osu.taiko2.domain.augmentation import AugmentationPipeline
from osu.taiko2.domain.metrics import MetricSet
from osu.taiko2.domain.training import RunSpec, TrainerConfig
from osu.taiko2.models.event_embedding import EventEmbeddingConfig, EventEmbeddingDetector
from osu.taiko2.training import OnsetMetric, OnsetMetricConfig, train
from osu.taiko2.training.augmentations import CursorShift, TimeStretch, build_exp45_post_augs
from osu.taiko2.training.reproducibility import name_seed, seed_everything

REPO_ROOT = Path(__file__).resolve().parents[3]


# ─────────────────────────── name_seed ────────────────────────────────

def test_name_seed_is_crc32_xor():
    assert name_seed(42, "no_audio") == (42 ^ zlib.crc32(b"no_audio")) & 0xFFFFFFFF
    assert name_seed(42, "a") != name_seed(42, "b")
    assert 0 <= name_seed(2**40, "x") < 2**32


def test_name_seed_identical_across_hash_salts():
    code = ("from osu.taiko2.training.reproducibility import name_seed;"
            "print(name_seed(42, 'static_audio'), hash('static_audio'))")
    outs = []
    for salt in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": salt}
        r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env,
                           capture_output=True, text=True, check=True)
        outs.append(r.stdout.split())
    assert outs[0][0] == outs[1][0]          # stable seed
    assert outs[0][1] != outs[1][1]          # while hash() does change


def test_loop_benchmarks_do_not_use_builtin_hash():
    src = (REPO_ROOT / "osu/taiko2/training/loop.py").read_text(encoding="utf-8")
    assert "hash(mode.name)" not in src
    assert "name_seed(benchmark_seed, mode.name)" in src


# ─────────────────────────── seeded init ──────────────────────────────

def _tiny_model(dropout: float = 0.0) -> EventEmbeddingDetector:
    return EventEmbeddingDetector(EventEmbeddingConfig(
        n_mels=16, d_model=32, n_layers=2, n_heads=4,
        c_events=8, a_bins=40, b_bins=40, b_pred=40, dropout=dropout,
    ))


def _state_equal(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_seed_everything_makes_init_identical():
    seed_everything(7)
    a = _tiny_model().state_dict()
    seed_everything(7)
    b = _tiny_model().state_dict()
    seed_everything(8)
    c = _tiny_model().state_dict()
    assert _state_equal(a, b)
    assert not _state_equal(a, c)


def test_train_cli_seeds_before_model_build():
    src = (REPO_ROOT / "osu/taiko2/cli/train.py").read_text(encoding="utf-8")
    assert src.index("seed_everything(trainer_cfg.seed)") < src.index("model = FramewiseDetector(model_cfg)")


def test_threshold_sweep_uses_corpus_chart_picker():
    from osu.taiko2.cli import threshold_sweep
    from osu.taiko2.inference import corpus
    assert threshold_sweep.pick_chart_indices is corpus.pick_chart_indices


# ─────────────────────────── augmentation RNG state ───────────────────

def _pipeline(seed: int = 42) -> AugmentationPipeline:
    return AugmentationPipeline(
        pre=(CursorShift(prob=0.3, seed=seed),),
        post=(TimeStretch(prob=0.3, max_scale=1.4, seed=seed), *build_exp45_post_augs(seed=seed)),
    )


def _sampler(ds_root: Path, split: str, pipeline: AugmentationPipeline | None = None) -> TaikoDetectionSampler:
    s = TaikoDetectionSampler(TaikoDetectionSamplerConfig(
        batch_size=4, dataset_root=ds_root,
        a_bins=40, b_bins=40, c_events=8, d_events=3, min_cursor_bin=0,
        allowed_overlap_forward=0, allowed_overlap_back=0,
        split_ratios=(("train", 0.5), ("val", 0.5)), split=split, split_seed=0,
    ), pipeline=pipeline)
    s.load_data()
    return s


@pytest.fixture
def ds_root(tmp_path: Path) -> Path:
    from osu.taiko2.tests.test_training import _build_tiny_dataset
    return _build_tiny_dataset(tmp_path)


def _sample_key(s) -> tuple:
    return (s.audio_past.tobytes(), s.audio_future.tobytes(),
            tuple(e.cursor_offset for e in s.past_events), s.past_events_mask.tobytes(),
            s.density_mean, s.density_peak, s.density_std)


def test_pipeline_rng_state_round_trip_through_torch_save(ds_root: Path):
    sampler = _sampler(ds_root, "train", _pipeline())
    n = sampler.count_samples()
    for i in range(min(n, 50)):
        sampler.augment_sample(i % n)
    states = list(sampler.pipeline.get_rng_states())
    assert all(st is not None for st in states)
    buf = io.BytesIO()
    torch.save({"augmentations": states}, buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only=False)["augmentations"]

    after = [_sample_key(sampler.augment_sample(i % n)) for i in range(40)]
    fresh = _sampler(ds_root, "train", _pipeline())
    fresh.pipeline.set_rng_states(loaded)
    replay = [_sample_key(fresh.augment_sample(i % n)) for i in range(40)]
    assert after == replay


def test_set_rng_states_length_mismatch():
    with pytest.raises(ValueError, match="RNG states"):
        _pipeline().set_rng_states([None])


# ─────────────────────────── resume == uninterrupted ──────────────────

def _run(tmp_path: Path, ds_root: Path, name: str, stop: int, resume: bool) -> dict:
    from osu.taiko2.training import (
        DetectionSampleAdapter, DetectionSampleAdapterConfig, OnsetLoss, OnsetLossConfig,
    )
    train_s = _sampler(ds_root, "train", _pipeline())
    val_s = _sampler(ds_root, "val")
    seed_everything(0)  # init; train() reseeds the global RNGs on fresh start
    model = _tiny_model(dropout=0.2)
    cfg = TrainerConfig(
        epochs=50, batch_size=4, learning_rate=1e-3, weight_decay=0.0, seed=42,
        eval_every_steps=2, stop_after_step=stop, metric_to_watch="onset/miss",
        metric_lower_is_better=True,
    )
    train(spec=RunSpec(root=tmp_path / "runs", name=name), trainer_config=cfg,
          model=model, loss=OnsetLoss(OnsetLossConfig(stop_weight=1.0)),
          adapter=DetectionSampleAdapter(DetectionSampleAdapterConfig(b_pred=40)),
          train_sampler=train_s, val_sampler=val_s,
          val_metrics=MetricSet(OnsetMetric(OnsetMetricConfig(b_pred=40))),
          device=torch.device("cpu"), resume=resume)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def test_resume_matches_uninterrupted_run(tmp_path: Path, ds_root: Path):
    full = _run(tmp_path, ds_root, "full", stop=6, resume=False)
    _run(tmp_path, ds_root, "split", stop=2, resume=False)
    resumed = _run(tmp_path, ds_root, "split", stop=6, resume=True)
    assert _state_equal(full, resumed)


def test_fresh_runs_are_identical(tmp_path: Path, ds_root: Path):
    a = _run(tmp_path, ds_root, "a", stop=4, resume=False)
    b = _run(tmp_path, ds_root, "b", stop=4, resume=False)
    assert _state_equal(a, b)
