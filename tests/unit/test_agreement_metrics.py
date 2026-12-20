"""Agreement metrics (SAP v2.0 §3): original definitions, tie expectations against exhaustive
enumeration, reference implementations, ranges, invariances and degenerate vectors."""

from __future__ import annotations

from itertools import permutations, product

import numpy as np
import pytest
from scipy.stats import kendalltau, spearmanr

from farel.agreement.metrics import (
    DEGENERATE_A,
    DEGENERATE_B,
    DEGENERATE_BOTH,
    PAIR_NON_FINITE,
    PAIR_OK,
    ZERO_NORM,
    chance_adjusted_fa,
    metric_columns,
    pairwise_agreement,
)
from farel.agreement.pairs import METHODS, N_PAIRS, PAIRS, method_weights, pair_table
from farel.agreement.topk import expected_topk, inclusion_probabilities
from farel.agreement.vectors import (
    ALL_ZERO,
    CONSTANT_MAGNITUDE,
    CONSTANT_NONZERO,
    NON_FINITE,
    VALID,
    vector_diagnostics,
    vector_status,
)

# --------------------------------------------------------------------------- references


def krishna(a: np.ndarray, b: np.ndarray, k: int, zero_credit: bool = True) -> dict[str, float]:
    """Krishna et al. (2024) definitions for vectors given as an explicit ordering (no ties)."""
    ra_, rb_ = list(np.argsort(-np.abs(a), kind="stable")), list(np.argsort(-np.abs(b),
                                                                            kind="stable"))
    return krishna_from_orders(a, b, ra_, rb_, k, zero_credit)


def krishna_from_orders(a, b, oa, ob, k, zero_credit=True) -> dict[str, float]:
    ta, tb = oa[:k], ob[:k]
    common = set(ta) & set(tb)

    def same_sign(j):
        return np.sign(a[j]) == np.sign(b[j]) and (zero_credit or np.sign(a[j]) != 0)

    same_rank = {j for j in common if ta.index(j) == tb.index(j)}
    return {"fa": len(common) / k,
            "sa": sum(same_sign(j) for j in common) / k,
            "ra": len(same_rank) / k,
            "sra": sum(same_sign(j) for j in same_rank) / k}


def tie_orders(a: np.ndarray):
    """Every descending ordering of |a| consistent with its exact ties (all tie-breaks)."""
    m = np.abs(a)
    groups = [sorted(np.flatnonzero(m == v).tolist()) for v in sorted(set(m), reverse=True)]
    for combo in product(*[list(permutations(g)) for g in groups]):
        yield [j for g in combo for j in g]


def enumerated(a, b, k) -> dict[str, float]:
    acc = {key: 0.0 for key in ("fa", "sa", "ra", "sra", "sa0", "sra0")}
    n = 0
    for oa in tie_orders(a):
        for ob in tie_orders(b):
            r = krishna_from_orders(a, b, oa, ob, k)
            r0 = krishna_from_orders(a, b, oa, ob, k, zero_credit=False)
            for key in ("fa", "sa", "ra", "sra"):
                acc[key] += r[key]
            acc["sa0"] += r0["sa"]
            acc["sra0"] += r0["sra"]
            n += 1
    return {key: v / n for key, v in acc.items()}


def _single_pair(a, b, k):
    out = expected_topk(np.stack([a, b])[None].astype(float), k)
    return {key: float(v[0, 0, 1]) for key, v in out.items()}


# --------------------------------------------------------------------------- definitions


def test_matches_krishna_definitions_without_ties():
    rng = np.random.default_rng(1)
    for _ in range(200):
        d = int(rng.integers(4, 12))
        k = int(rng.integers(1, d))
        a, b = rng.normal(size=d), rng.normal(size=d)
        got, ref = _single_pair(a, b, k), krishna(a, b, k)
        for key in ("fa", "sa", "ra", "sra"):
            assert got[key] == pytest.approx(ref[key], abs=1e-12)


def test_hand_computed_example():
    a = np.array([5.0, -4.0, 3.0, 0.5, 0.1])
    b = np.array([-4.0, 5.0, 0.2, 3.0, 0.1])
    r = _single_pair(a, b, 3)
    # top-3: a {0,1,2}, b {1,0,3}; common {0,1}; ranks a: 0->1,1->2; b: 1->1,0->2 (none equal)
    # signs: feature 0 (+,-) differ, feature 1 (-,+) differ
    assert r == pytest.approx({"fa": 2 / 3, "sa": 0.0, "ra": 0.0, "sra": 0.0,
                               "sa0": 0.0, "sra0": 0.0})


@pytest.mark.parametrize("seed", range(40))
def test_tie_expectations_equal_exhaustive_enumeration(seed):
    rng = np.random.default_rng(seed)
    d = int(rng.integers(3, 7))
    k = int(rng.integers(1, d))
    # small integers with signs and zeros -> frequent ties, including at the boundary
    a = rng.integers(-2, 3, size=d).astype(float)
    b = rng.integers(-2, 3, size=d).astype(float)
    got, ref = _single_pair(a, b, k), enumerated(a, b, k)
    for key in ref:
        assert got[key] == pytest.approx(ref[key], abs=1e-12), (a, b, k, key)


def test_identical_vectors_with_ambiguous_ranking_score_below_one():
    a = np.array([3.0, 2.0, 2.0, 1.0])
    r = _single_pair(a, a, 2)
    assert r["fa"] == pytest.approx(0.75) and r["ra"] == pytest.approx(0.75)
    assert r["sa"] == pytest.approx(0.75) and r["sra"] == pytest.approx(0.75)


def test_inclusion_probabilities_sum_to_k_and_ranks_are_distributions():
    rng = np.random.default_rng(3)
    M = np.abs(rng.integers(0, 3, size=(50, 7))).astype(float)
    M[:, 0] += 0.5  # keep rows non-constant
    for k in (1, 3, 6):
        P, Pi = inclusion_probabilities(M, k)
        assert np.allclose(P.sum(axis=1), k)
        assert np.allclose(Pi.sum(axis=1), 1.0)  # each rank position is filled once
        assert np.allclose(Pi.sum(axis=2), P)


def test_sign_convention_zero_matches_only_zero():
    a = np.array([3.0, 0.0, 0.0, 0.0])
    b = np.array([3.0, 0.0, 0.0, 0.0])
    r = _single_pair(a, b, 3)  # two of the three tied zeros enter the top-3 (P = 2/3 each)
    assert r["fa"] == pytest.approx((1 + 3 * 4 / 9) / 3)  # 7/9: ambiguous ranking, below 1
    assert r["sa"] == pytest.approx(r["fa"])  # 0 matches 0 (primary)
    assert r["sa0"] == pytest.approx(1 / 3)  # sensitivity: no zero-zero credit
    c = np.array([3.0, 0.0, 0.0, 0.0])
    e = np.array([3.0, 1e-9, -1e-9, 1e-9])
    assert _single_pair(c, e, 3)["sa"] == pytest.approx(1 / 3)  # 0 vs +/- never match


# --------------------------------------------------------------------------- batch metrics


def _batch(rng, n=5, d=9):
    return rng.normal(size=(n, len(METHODS), d))


def test_rank_correlations_match_scipy_including_ties():
    rng = np.random.default_rng(5)
    A = np.round(_batch(rng, n=6, d=8), 1)  # rounding creates ties in |a|
    out = pairwise_agreement(A, ks=(3,))
    for i in range(len(A)):
        for p, (a, b) in enumerate(PAIRS):
            x, y = np.abs(A[i, a]), np.abs(A[i, b])
            assert out["spearman"][i, p] == pytest.approx(spearmanr(x, y).statistic, abs=1e-12)
            assert out["kendall"][i, p] == pytest.approx(
                kendalltau(x, y, variant="b").statistic, abs=1e-12)
            cos = A[i, a] @ A[i, b] / np.linalg.norm(A[i, a]) / np.linalg.norm(A[i, b])
            assert out["cosine"][i, p] == pytest.approx(cos, abs=1e-12)


def test_kendall_chunking_is_exact():
    rng = np.random.default_rng(6)
    A = np.round(_batch(rng, n=7, d=12), 1)
    full = pairwise_agreement(A, ks=(3,))
    small = pairwise_agreement(A, ks=(3,), max_elements=1)
    for key in full:
        np.testing.assert_array_equal(full[key], small[key])


def test_symmetry_under_method_order():
    rng = np.random.default_rng(7)
    A = _batch(rng)
    B = A.copy()
    B[:, [0, 1]] = B[:, [1, 0]]  # swap the first two methods
    oa, ob = pairwise_agreement(A), pairwise_agreement(B)
    p01 = PAIRS.index((0, 1))
    for key in ("fa_k3", "ra_k5", "sra_k3", "spearman", "kendall", "cosine"):
        assert oa[key][:, p01] == pytest.approx(ob[key][:, p01])  # (a,b) vs (b,a)


def test_ranges_orderings_and_invariances():
    rng = np.random.default_rng(8)
    A = np.round(_batch(rng, n=20, d=11), 1)
    out = pairwise_agreement(A)
    for k in (3, 5, 10):
        fa, sa, ra, sra = (out[f"{m}_k{k}"] for m in ("fa", "sa", "ra", "sra"))
        assert np.all((fa >= -1e-12) & (fa <= 1 + 1e-12))
        assert np.all(sra <= ra + 1e-12) and np.all(ra <= fa + 1e-12)
        assert np.all(sra <= sa + 1e-12) and np.all(sa <= fa + 1e-12)
        assert np.all(out[f"sa0_k{k}"] <= sa + 1e-12) and np.all(out[f"sra0_k{k}"] <= sra + 1e-12)
    for key in ("spearman", "kendall", "cosine"):
        assert np.all(np.abs(out[key]) <= 1 + 1e-12)
    scale = rng.uniform(0.1, 10, size=(20, len(METHODS), 1))
    for B in (A * scale, -A):  # positive rescaling of each vector; common sign flip
        ob = pairwise_agreement(B)
        for key in out:
            np.testing.assert_allclose(ob[key], out[key], atol=1e-12)


def test_identical_and_opposed_vectors():
    rng = np.random.default_rng(9)
    v = rng.normal(size=10)
    A = np.stack([v] * len(METHODS))[None]
    A[0, 1] = -v
    out = pairwise_agreement(A, ks=(3, 5))
    same = PAIRS.index((0, 2))
    opp = PAIRS.index((0, 1))
    for key in ("fa_k3", "sa_k3", "ra_k3", "sra_k3", "spearman", "kendall", "cosine"):
        assert out[key][0, same] == pytest.approx(1.0)
    assert out["fa_k3"][0, opp] == pytest.approx(1.0)
    assert out["ra_k3"][0, opp] == pytest.approx(1.0)
    assert out["sa_k3"][0, opp] == 0.0 and out["sra_k3"][0, opp] == 0.0
    assert out["cosine"][0, opp] == pytest.approx(-1.0)
    assert out["spearman"][0, opp] == pytest.approx(1.0)


def test_degenerate_vectors_give_nan_with_status_never_imputed():
    rng = np.random.default_rng(10)
    A = rng.normal(size=(1, len(METHODS), 6))
    A[0, 0] = 0.0  # all_zero
    A[0, 1] = 2.0  # constant_nonzero
    A[0, 2] = [1, -1, 1, -1, 1, -1]  # constant_magnitude
    A[0, 3, 2] = np.nan  # non_finite
    st = vector_status(A[0])
    assert list(st[:5]) == [ALL_ZERO, CONSTANT_NONZERO, CONSTANT_MAGNITUDE, NON_FINITE, VALID]
    out = pairwise_agreement(A, ks=(3, 5, 10))
    p = {pair: i for i, pair in enumerate(PAIRS)}
    assert out["rank_status"][0, p[(0, 4)]] == DEGENERATE_A
    assert out["rank_status"][0, p[(4, 9)]] == PAIR_OK
    assert out["rank_status"][0, p[(1, 2)]] == DEGENERATE_BOTH
    assert out["rank_status"][0, p[(4, 1)] if (4, 1) in p else p[(1, 4)]] == DEGENERATE_A
    assert out["rank_status"][0, p[(5, 2)] if (5, 2) in p else p[(2, 5)]] == DEGENERATE_A
    assert out["rank_status"][0, p[(4, 5)]] == PAIR_OK
    for key in ("fa_k3", "sa_k3", "ra_k5", "sra0_k3", "spearman", "kendall"):
        assert np.isnan(out[key][0, p[(0, 4)]]) and np.isnan(out[key][0, p[(1, 2)]])
        assert np.isfinite(out[key][0, p[(4, 5)]])
    assert "fa_k10" not in out  # k >= d: not computed (k_ineligible)
    # cosine: defined for constant vectors, undefined for zero norm and non-finite
    assert np.isfinite(out["cosine"][0, p[(1, 2)]])
    assert out["cosine_status"][0, p[(0, 4)]] == ZERO_NORM and np.isnan(out["cosine"][0, p[(0, 4)]])
    assert out["cosine_status"][0, p[(3, 4)]] == PAIR_NON_FINITE
    assert out["rank_status"][0, p[(3, 4)]] == DEGENERATE_A
    B = rng.normal(size=(1, len(METHODS), 6))
    B[0, 9] = 0.0
    ob = pairwise_agreement(B, ks=(3,))
    assert ob["rank_status"][0, p[(4, 9)]] == DEGENERATE_B and np.isnan(ob["fa_k3"][0, p[(4, 9)]])


def test_valid_vectors_with_some_zeros_are_retained():
    A = np.zeros((1, len(METHODS), 5))
    A[0, :, 0] = 1.0
    A[0, :, 1] = np.linspace(0.1, 0.5, len(METHODS))
    out = pairwise_agreement(A, ks=(3,))
    assert (out["rank_status"] == PAIR_OK).all() and np.isfinite(out["fa_k3"]).all()


def test_metric_columns_respect_k_eligibility():
    assert metric_columns(5, (3, 5, 10)) == [
        "fa_k3", "sa_k3", "ra_k3", "sra_k3", "sa0_k3", "sra0_k3", "spearman", "kendall", "cosine"]
    assert len(metric_columns(57, (3, 5, 10))) == 3 * 6 + 3


def test_chance_adjusted_fa():
    assert chance_adjusted_fa(3 / 20, 3, 20) == pytest.approx(0.0)
    assert chance_adjusted_fa(1.0, 3, 20) == pytest.approx(1.0)
    assert chance_adjusted_fa(0.0, 3, 20) == pytest.approx(-3 / 17)
    fa = np.array([0.0, 1 / 3, 2 / 3, 1.0])
    adj = chance_adjusted_fa(fa, 3, 10)
    assert np.allclose(np.diff(adj) / np.diff(fa), 1 / (1 - 0.3))  # affine
    with pytest.raises(ValueError):
        chance_adjusted_fa(fa, 5, 5)


def test_uniform_random_rankings_have_expected_fa_k_over_d():
    rng = np.random.default_rng(11)
    d, k = 12, 3
    A = rng.normal(size=(4000, len(METHODS), d))
    fa = pairwise_agreement(A, ks=(k,))["fa_k3"]
    assert fa.mean() == pytest.approx(k / d, abs=0.005)


# --------------------------------------------------------------------------- vectors, pairs


def test_vector_diagnostics():
    A = np.array([[3.0, -3.0, 1.0, 0.0, 0.0, 2.0],
                  [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                  [2.0, 2.0, 2.0, 1.0, 0.5, 0.0]])
    dg = vector_diagnostics(A, ks=(3, 5, 10))
    assert list(dg["vector_status"]) == [VALID, CONSTANT_NONZERO, VALID]
    assert list(dg["n_zero"]) == [2, 0, 1]
    assert list(dg["n_unique_values"]) == [5, 1, 4]
    assert list(dg["n_unique_magnitudes"]) == [4, 1, 4]
    assert dg["l1_norm"][0] == 9.0 and dg["max_abs"][2] == 2.0
    assert dg["magnitude_range"][0] == 3.0
    # k=3: row 0 sorted |a| = 3,3,2,1,0,0 -> position 3 holds 2 (group size 1, no crossing)
    assert dg["tie_group_size_k3"][0] == 1 and not dg["tie_crosses_k3"][0]
    assert dg["boundary_gap_rel_k3"][0] == pytest.approx(1 / 3)
    # row 2: 2,2,2 | 1 -> group of size 3 ends exactly at k=3: no crossing
    assert dg["tie_group_size_k3"][2] == 3 and not dg["tie_crosses_k3"][2]
    # k=5 on row 0: sorted 3,3,2,1,0 | 0 -> the zero group crosses the boundary
    assert dg["tie_group_size_k5"][0] == 2 and dg["tie_crosses_k5"][0]
    assert dg["boundary_gap_rel_k5"][0] == 0.0
    assert "tie_group_size_k10" not in dg
    nf = vector_diagnostics(np.array([[1.0, np.inf, 2.0, 0.0]]))
    assert nf["vector_status"][0] == NON_FINITE and np.isnan(nf["l2_norm"][0])
    assert nf["n_non_finite"][0] == 1


def test_pair_table_and_weights():
    pt = pair_table()
    assert len(pt) == N_PAIRS == 45
    assert pt["within_family"].sum() == 8 and (~pt["within_family"]).sum() == 37
    assert pt["cell"].nunique() == 10
    assert pt["family_balanced_weight"].sum() == pytest.approx(1.0)
    w = method_weights(pt["family_balanced_weight"].to_numpy())
    assert w["saliency"] == pytest.approx(0.125) and w["lime"] == pytest.approx(0.125)
    assert w["deeplift"] == pytest.approx(1 / 12) and w["kernel_shap"] == pytest.approx(1 / 12)
    eq = method_weights(np.full(45, 1 / 45))
    assert all(v == pytest.approx(0.1) for v in eq.values())
    single = pt[pt.cell.isin(["gradient_sensitivity", "other_model_agnostic"])]
    assert np.allclose(single["family_balanced_weight"], 0.1)
