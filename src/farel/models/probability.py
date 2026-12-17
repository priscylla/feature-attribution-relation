"""Numerically stable quantities derived from stored logits (float64).

Only logits are stored (ADR-011). Probabilities are derived here so that
confident predictions keep their precision: for z = 40, 1 - p1 is about 4e-18,
which float32 probabilities would round to 0.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit


def _z(z: np.ndarray) -> np.ndarray:
    return np.asarray(z, dtype=np.float64)


def p1(z: np.ndarray) -> np.ndarray:
    """P(y = 1 | x) = sigmoid(z)."""
    return expit(_z(z))


def p0(z: np.ndarray) -> np.ndarray:
    """P(y = 0 | x) = sigmoid(-z) (computed directly, not as 1 - p1)."""
    return expit(-_z(z))


def log_p1(z: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -_z(z))


def log_p0(z: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, _z(z))


def p_true(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Probability assigned to the true class."""
    z = _z(z)
    return expit(np.where(np.asarray(y) == 1, z, -z))


def confidence(z: np.ndarray) -> np.ndarray:
    """max(p1, 1 - p1) = sigmoid(|z|)."""
    return expit(np.abs(_z(z)))


def bce_per_instance(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """-[y log p1 + (1 - y) log(1 - p1)] = log(1 + e^z) - y z, computed stably."""
    z = _z(z)
    return np.logaddexp(0.0, z) - np.asarray(y, dtype=np.float64) * z


def bce(z: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(bce_per_instance(z, y)))
