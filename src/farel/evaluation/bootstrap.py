"""Duplicate-group-aware stratified bootstrap and paired comparisons.

Identical feature vectors form a *duplicate group* (stored with the split; grouped
splitting keeps each group in one partition). Instances of a group are not
independent, so the bootstrap resamples **groups**, stratified by the group's
label composition (all negative, all positive, mixed), keeping class proportions
approximately fixed. Paired comparisons (two checkpoints or two models evaluated
on the same instances) apply the *same* resampled groups to both score vectors.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

Metric = Callable[[np.ndarray, np.ndarray], float]


def _strata(y: np.ndarray, groups: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Group codes per stratum (label composition) and the group code of each instance."""
    _, codes = np.unique(groups, return_inverse=True)
    n_groups = codes.max() + 1 if len(codes) else 0
    pos = np.bincount(codes, weights=(y == 1).astype(float), minlength=n_groups)
    size = np.bincount(codes, minlength=n_groups)
    comp = np.where(pos == 0, 0, np.where(pos == size, 1, 2))
    return [np.flatnonzero(comp == c) for c in (0, 1, 2) if (comp == c).any()], codes


def bootstrap_indices(y: np.ndarray, groups: np.ndarray, n_boot: int,
                      rng: np.random.Generator) -> list[np.ndarray]:
    """``n_boot`` arrays of instance indices (whole groups, stratified by composition)."""
    y = np.asarray(y)
    strata, codes = _strata(y, np.asarray(groups))
    members = np.split(np.argsort(codes, kind="stable"),
                       np.cumsum(np.bincount(codes))[:-1])
    out = []
    for _ in range(n_boot):
        chosen = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        out.append(np.concatenate([members[g] for g in chosen]))
    return out


def _interval(values: np.ndarray, level: float) -> tuple[float, float, int]:
    v = values[np.isfinite(values)]
    if not len(v):
        return float("nan"), float("nan"), 0
    a = (1 - level) / 2
    return float(np.quantile(v, a)), float(np.quantile(v, 1 - a)), len(v)


def bootstrap_metrics(z: np.ndarray, y: np.ndarray, groups: np.ndarray,
                      metrics: Mapping[str, Metric], indices: list[np.ndarray],
                      level: float = 0.95) -> dict[str, dict[str, float]]:
    """Point estimate and percentile interval per metric (undefined resamples skipped)."""
    z, y = np.asarray(z, dtype=np.float64), np.asarray(y)
    out = {}
    for name, f in metrics.items():
        vals = np.array([f(z[i], y[i]) for i in indices])
        lo, hi, n_ok = _interval(vals, level)
        out[name] = {"estimate": f(z, y), "ci_low": lo, "ci_high": hi, "n_valid": n_ok}
    return out


def paired_bootstrap_difference(z_a: np.ndarray, z_b: np.ndarray, y: np.ndarray,
                                metrics: Mapping[str, Metric], indices: list[np.ndarray],
                                level: float = 0.95) -> dict[str, dict[str, float]]:
    """Difference metric(a) - metric(b) on the same instances and the same resamples."""
    za, zb = np.asarray(z_a, dtype=np.float64), np.asarray(z_b, dtype=np.float64)
    y = np.asarray(y)
    out = {}
    for name, f in metrics.items():
        diffs = np.array([f(za[i], y[i]) - f(zb[i], y[i]) for i in indices])
        lo, hi, n_ok = _interval(diffs, level)
        out[name] = {"estimate": f(za, y) - f(zb, y), "ci_low": lo, "ci_high": hi,
                     "n_valid": n_ok}
    return out
