"""Hierarchical, reproducible seeds.

Every random component receives its own independent stream derived from a
root seed plus a sequence of string keys (e.g. an artifact ID and a purpose).
Streams for different keys are statistically independent (SeedSequence), and
no component depends on global RNG state.
"""

from __future__ import annotations

import hashlib

import numpy as np


def _key_to_ints(key: str) -> list[int]:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 16, 4)]


def seed_sequence(root_seed: int, *keys: str) -> np.random.SeedSequence:
    if root_seed < 0:
        raise ValueError("root_seed must be non-negative")
    entropy = [int(root_seed)]
    for key in keys:
        entropy.extend(_key_to_ints(key))
    return np.random.SeedSequence(entropy)


def derive_seed(root_seed: int, *keys: str) -> int:
    """A 32-bit integer seed (for APIs such as scikit-learn ``random_state``)."""
    return int(seed_sequence(root_seed, *keys).generate_state(1, dtype=np.uint32)[0])


def make_rng(root_seed: int, *keys: str) -> np.random.Generator:
    return np.random.default_rng(seed_sequence(root_seed, *keys))
