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


# --------------------------------------------------------------------------- logit-scale quantities
# Rank-based analyses should use these logit-scale quantities: they preserve the order
# of predictions where float64 probabilities saturate (|z| >~ 36.7 gives p1 == 1.0).

SATURATION_LOGIT = 36.73680056967711  # smallest |z| (to float precision) with sigmoid == 1.0


def positive_class_logit(z: np.ndarray) -> np.ndarray:
    """The stored logit z = log(p1 / p0) (the primary attribution target, ADR-010)."""
    return _z(z)


def abs_logit(z: np.ndarray) -> np.ndarray:
    """|z|: a monotone transform of confidence that does not saturate."""
    return np.abs(_z(z))


def true_class_logit(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Signed logit of the true class, (2y - 1) z = log(p_true / (1 - p_true)).

    Monotone in p_true; positive exactly when p_true > 0.5 (z = 0 gives 0).
    """
    return np.where(np.asarray(y) == 1, 1.0, -1.0) * _z(z)


def log_p_true(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -true_class_logit(z, y))


def confidence_saturated(z: np.ndarray) -> np.ndarray:
    """True where the float64 confidence sigmoid(|z|) rounds to exactly 1.0."""
    return confidence(z) == 1.0


def prediction_quantities(z: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per-instance quantities derived from logits (for M4; no threshold-based correctness)."""
    return {
        "logit": positive_class_logit(z),
        "abs_logit": abs_logit(z),
        "true_class_logit": true_class_logit(z, y),
        "p1": p1(z),
        "p_true": p_true(z, y),
        "log_p_true": log_p_true(z, y),
        "confidence": confidence(z),
        "confidence_saturated": confidence_saturated(z),
    }
