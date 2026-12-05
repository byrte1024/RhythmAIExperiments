"""Seeding helpers that give the same result in every process.

Python's built-in `hash(str)` is salted per process unless PYTHONHASHSEED
is set, so it must never feed an RNG seed. `name_seed` uses CRC-32
instead (#027).
"""
from __future__ import annotations

import random
import zlib

import numpy as np
import torch


def name_seed(base_seed: int, name: str) -> int:
    """Derive a per-name 32-bit seed that is stable across processes."""
    return (int(base_seed) ^ zlib.crc32(name.encode("utf-8"))) & 0xFFFFFFFF


def seed_everything(seed: int) -> None:
    """Seed the global Python, NumPy and PyTorch (CPU + CUDA) RNGs.

    Covers model weight init and dropout masks. GPU kernels with
    non-deterministic reductions (e.g. CUDA `scatter_add_`) are not
    made deterministic by this.
    """
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
