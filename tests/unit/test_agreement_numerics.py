"""Scale-safe norms and cosine (M6 correction): no underflow for non-zero vectors, no
overflow for large finite vectors, exact scale invariance, unchanged ranking metrics."""

from __future__ import annotations

import numpy as np
import pytest

from farel.agreement.metrics import PAIR_OK, ZERO_NORM, metric_columns, pairwise_agreement
from farel.agreement.pairs import N_PAIRS, PAIRS
from farel.agreement.vectors import (
    ALL_ZERO,
    VALID,
    l1_norms,
    l2_norms,
    pow2_rescale,
    vector_diagnostics,
    vector_status,
)

SCALES = [1e-200, 1e-170, 1e-160, 2.0 ** -1000, 1e-30, 1.0, 1e30, 2.0 ** 900, 1e200]
TINY = np.finfo(np.float64).tiny


def _batch(seed: int = 0, n: int = 6, d: int = 12) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n, 10, d))


def _naive_cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.sqrt(a @ a) * np.sqrt(b @ b)))


# --------------------------------------------------------------------------- norms


@pytest.mark.parametrize("scale", SCALES)
def test_l2_and_l1_norm_scale_safe(scale: float) -> None:
    x = np.array([[3.0, -4.0, 0.0]]) * scale
    assert l2_norms(x)[0] == pytest.approx(5.0 * scale, rel=1e-15)
    assert l1_norms(x)[0] == pytest.approx(7.0 * scale, rel=1e-15)


def test_plain_norm_fails_where_scale_safe_norm_does_not() -> None:
    small, large = np.array([1e-200, 1e-200]), np.array([1e200, 1e200])
    with np.errstate(over="ignore", under="ignore"):
        assert np.sqrt((small * small).sum()) == 0.0  # the old computation underflows
        assert np.isinf(np.sqrt((large * large).sum()))  # ... and overflows
    assert l2_norms(small[None])[0] == pytest.approx(np.sqrt(2) * 1e-200, rel=1e-15)
    assert l2_norms(large[None])[0] == pytest.approx(np.sqrt(2) * 1e200, rel=1e-15)


def test_genuine_zero_versus_subnormal_vector() -> None:
    zero = np.zeros((1, 4))
    sub = np.array([[5e-324, 0.0, 0.0, 0.0]])  # smallest subnormal: non-zero
    assert l2_norms(zero)[0] == 0.0
    assert l2_norms(sub)[0] == 5e-324
    assert vector_status(zero)[0] == ALL_ZERO
    dg = vector_diagnostics(np.vstack([zero, sub, [[1e-310, 1.0, 2.0, 3.0]]]), ks=(3,))
    assert list(dg["n_subnormal"]) == [0, 1, 1]
    assert dg["l2_norm"][1] == 5e-324


def test_pow2_rescale_is_exact_and_bounded() -> None:
    X = _batch(3).reshape(-1, 12) * 1e-250
    S, e = pow2_rescale(X)
    assert np.array_equal(np.ldexp(S, e), X)  # exact round trip
    mx = np.abs(S).max(axis=1)
    assert np.all((mx >= 0.5) & (mx < 1.0))


def test_norm_overflow_only_beyond_float64_range() -> None:
    x = np.full((1, 4), 1.5e308)
    assert np.isinf(l2_norms(x)[0])  # true norm 3e308 is not representable
    assert l2_norms(np.full((1, 4), 8e307))[0] == pytest.approx(1.6e308, rel=1e-15)


def test_diagnostics_norms_at_extreme_magnitudes() -> None:
    base = np.array([[3.0, -4.0, 1.0, 0.5, 2.0]])
    for scale in (1e-200, 1e200):
        dg = vector_diagnostics(base * scale, ks=(3,))
        assert dg["l2_norm"][0] == pytest.approx(np.sqrt((base ** 2).sum()) * scale, rel=1e-14)
        assert dg["l1_norm"][0] == pytest.approx(np.abs(base).sum() * scale, rel=1e-14)
        assert dg["max_abs"][0] == pytest.approx(4.0 * scale, rel=1e-15)
        assert dg["vector_status"][0] == VALID


# --------------------------------------------------------------------------- cosine


@pytest.mark.parametrize("scale", SCALES)
def test_cosine_self_similarity_and_antiparallel(scale: float) -> None:
    rng = np.random.default_rng(1)
    v = rng.normal(size=9) * scale
    A = np.stack([v] * 5 + [-v] * 5)[None]
    res = pairwise_agreement(A, ks=(3,))
    for p, (i, j) in enumerate(PAIRS):
        expected = 1.0 if (i < 5) == (j < 5) else -1.0
        assert res["cosine"][0, p] == pytest.approx(expected, abs=1e-15)
        assert res["cosine_status"][0, p] == PAIR_OK


@pytest.mark.parametrize("scale", SCALES)
def test_cosine_scale_invariance(scale: float) -> None:
    A = _batch(2)
    ref = pairwise_agreement(A, ks=(3,))["cosine"]
    # rescale each method by a different extreme factor
    factors = np.array([scale, 1.0, scale, 3.0, 1e-5, scale, 7.0, scale, 1.0, scale])
    res = pairwise_agreement(A * factors[None, :, None], ks=(3,))
    assert np.all(res["cosine_status"] == PAIR_OK)
    np.testing.assert_allclose(res["cosine"], ref, rtol=1e-13, atol=1e-15)


def test_cosine_power_of_two_scaling_is_bitwise_identical() -> None:
    A = _batch(4)
    ref = pairwise_agreement(A, ks=(3,))
    for e in (-1000, -500, -1, 3, 700):
        res = pairwise_agreement(np.ldexp(A, e), ks=(3,))
        for c in ref:
            assert np.array_equal(res[c], ref[c], equal_nan=True), c


def test_cosine_matches_plain_formula_in_normal_range() -> None:
    A = _batch(5)
    res = pairwise_agreement(A, ks=(3,))
    for p, (i, j) in enumerate(PAIRS):
        assert res["cosine"][0, p] == pytest.approx(_naive_cos(A[0, i], A[0, j]), rel=1e-14)


def test_underflowing_valid_vector_has_defined_cosine() -> None:
    """Regression: magnitudes ~1e-170 (probability-target attributions at |z| > 380) used to
    give a zero norm, so the cosine of valid non-zero vectors was wrongly undefined."""
    A = _batch(6, n=1)
    A[0, 0] *= 1e-170
    A[0, 3] *= 1e-200
    A[0, 7] *= 1e-310  # subnormal entries
    ref = pairwise_agreement(_batch(6, n=1), ks=(3,))
    res = pairwise_agreement(A, ks=(3,))
    assert np.all(res["cosine_status"] == PAIR_OK)
    assert np.all(np.isfinite(res["cosine"]))
    np.testing.assert_allclose(res["cosine"], ref["cosine"], rtol=1e-9, atol=1e-12)


def test_zero_norm_status_only_for_genuine_zero_vectors() -> None:
    A = _batch(7, n=1)
    A[0, 2] = 0.0
    A[0, 4] = 0.0
    A[0, 4, 0] = 5e-324  # non-zero, smallest subnormal
    res = pairwise_agreement(A, ks=(3,))
    for p, (i, j) in enumerate(PAIRS):
        expected = ZERO_NORM if 2 in (i, j) else PAIR_OK
        assert res["cosine_status"][0, p] == expected
        assert np.isfinite(res["cosine"][0, p]) == (expected == PAIR_OK)


# --------------------------------------------------------------------------- rankings


@pytest.mark.parametrize("scale", [1e-200, 2.0 ** -900, 1e200, 2.0 ** 900])
def test_ranking_metrics_unchanged_by_extreme_scaling(scale: float) -> None:
    A = _batch(8, d=15)
    cols = [c for c in metric_columns(15, (3, 5, 10)) if c != "cosine"]
    ref = pairwise_agreement(A)
    res = pairwise_agreement(A * scale)
    for c in [*cols, "rank_status"]:
        assert np.array_equal(res[c], ref[c], equal_nan=True), c
    assert res["fa_k3"].shape == (6, N_PAIRS)
