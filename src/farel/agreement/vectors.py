"""Attribution-vector status and diagnostics (SAP v2.0 §3.3).

Statuses are mutually exclusive and assigned in this order: ``non_finite``, ``all_zero``,
``constant_nonzero``, ``constant_magnitude``, ``valid``. Only ``valid`` vectors enter
ranking-based agreement metrics. Diagnostics are kept for every vector, independently of
agreement eligibility.
"""

from __future__ import annotations

import numpy as np

VALID, NON_FINITE, ALL_ZERO, CONSTANT_NONZERO, CONSTANT_MAGNITUDE = 0, 1, 2, 3, 4
STATUS_NAMES = {VALID: "valid", NON_FINITE: "non_finite", ALL_ZERO: "all_zero",
                CONSTANT_NONZERO: "constant_nonzero", CONSTANT_MAGNITUDE: "constant_magnitude"}


def vector_status(A: np.ndarray) -> np.ndarray:
    """Status code of each row of ``A`` (n, d)."""
    A = np.asarray(A, dtype=np.float64)
    finite = np.isfinite(A).all(axis=1)
    Af = np.where(np.isfinite(A), A, 0.0)
    M = np.abs(Af)
    all_zero = (M == 0).all(axis=1)
    const = (Af == Af[:, :1]).all(axis=1)
    const_mag = (M[:, :1] == M).all(axis=1)
    out = np.full(len(A), VALID, dtype=np.uint8)
    out[const_mag & ~all_zero] = CONSTANT_MAGNITUDE
    out[const & ~all_zero] = CONSTANT_NONZERO
    out[all_zero] = ALL_ZERO
    out[~finite] = NON_FINITE
    return out


def _n_unique(S: np.ndarray) -> np.ndarray:
    """Number of distinct values per row of an already row-sorted array."""
    if S.shape[1] == 0:
        return np.zeros(len(S), dtype=np.int32)
    return (1 + (S[:, 1:] != S[:, :-1]).sum(axis=1)).astype(np.int32)


def sorted_tie_structure(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Descending sort of magnitudes with the tie group of every sorted position.

    Returns ``order`` (feature at each sorted position), ``S`` (sorted magnitudes), and for
    each sorted position the 0-based ``start`` and ``end`` (inclusive) of its tie group.
    Ties are exact equalities; the order within a group is irrelevant to every result.
    """
    n, d = M.shape
    order = np.argsort(-M, axis=1, kind="stable")
    S = np.take_along_axis(M, order, axis=1)
    pos = np.broadcast_to(np.arange(d), (n, d))
    new = np.ones((n, d), dtype=bool)
    new[:, 1:] = S[:, 1:] != S[:, :-1]
    start = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    last = np.ones((n, d), dtype=bool)
    last[:, :-1] = new[:, 1:]
    end = np.minimum.accumulate(np.where(last, pos, d - 1)[:, ::-1], axis=1)[:, ::-1]
    return order, S, start, end


def vector_diagnostics(A: np.ndarray, ks: tuple[int, ...] = (3, 5, 10)) -> dict[str, np.ndarray]:
    """Per-row diagnostics of ``A`` (n, d), including tie diagnostics at each k < d."""
    A = np.asarray(A, dtype=np.float64)
    n, d = A.shape
    finite_row = np.isfinite(A).all(axis=1)
    Af = np.where(np.isfinite(A), A, 0.0)
    M = np.abs(Af)
    out: dict[str, np.ndarray] = {
        "vector_status": vector_status(A),
        "n_features": np.full(n, d, dtype=np.int32),
        "n_non_finite": (~np.isfinite(A)).sum(axis=1).astype(np.int32),
        "n_zero": (A == 0).sum(axis=1).astype(np.int32),
    }
    out["zero_fraction"] = out["n_zero"] / d
    out["n_unique_values"] = np.where(finite_row, _n_unique(np.sort(Af, axis=1)), -1)
    out["n_unique_magnitudes"] = np.where(finite_row, _n_unique(np.sort(M, axis=1)), -1)
    nan = np.where(finite_row, 0.0, np.nan)
    out["l1_norm"] = M.sum(axis=1) + nan
    out["l2_norm"] = np.sqrt((Af ** 2).sum(axis=1)) + nan
    out["max_abs"] = M.max(axis=1) + nan
    out["magnitude_range"] = M.max(axis=1) - M.min(axis=1) + nan
    _, S, start, end = sorted_tie_structure(M)
    for k in ks:
        if k >= d:
            continue
        g_start, g_end = start[:, k - 1], end[:, k - 1]
        out[f"tie_group_size_k{k}"] = (g_end - g_start + 1).astype(np.int32)
        out[f"tie_crosses_k{k}"] = g_end >= k  # the group at position k spills past it
        with np.errstate(invalid="ignore", divide="ignore"):
            gap = (S[:, k - 1] - S[:, k]) / S[:, 0]
        out[f"boundary_gap_rel_k{k}"] = np.where(finite_row & (S[:, 0] > 0), gap, np.nan)
    return out
