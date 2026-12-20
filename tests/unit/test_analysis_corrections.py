"""M6 corrections: matched-instance minimum in the target comparison, SAP §9.4 analysis
classes, complete-case exclusion reasons (two versus three degenerate methods) and the
partial-correlation collinearity detail."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from farel.agreement.metrics import metric_columns, pairwise_agreement
from farel.agreement.pairs import METHODS, N_PAIRS
from farel.agreement.vectors import ALL_ZERO, VALID, vector_status
from farel.analysis.aggregation import exclusion_reasons, status_matrix
from farel.analysis.classes import (
    COMPLEMENTARY,
    CONFIRMATORY,
    DESCRIPTIVE,
    EXPLORATORY,
    HETEROGENEITY,
    SECONDARY,
    SENSITIVITY,
    classify,
)
from farel.analysis.estimands import partial_spearman, trajectory_estimates
from farel.analysis.stage import SPEC_KEYS, _target_comparison, hypothesis_index, hypothesis_specs

# --------------------------------------------------------------------------- target comparison


def _res(ids: list[int], value: float, step: int = 5) -> dict:
    inst = pd.DataFrame({"step": step, "_instance_id": ids,
                         "fa_k3__cc": np.full(len(ids), value)})
    return {"instance": inst, "labelled": {"primary": step}}


@pytest.mark.parametrize("n_matched", [0, 1, 29, 30, 31])
def test_target_comparison_requires_30_matched_instances(n_matched: int) -> None:
    logit = _res(list(range(40)), 0.6)
    # probability: n_matched shared instances plus 5 the logit side does not have
    prob = _res(list(range(n_matched)) + list(range(100, 105)), 0.5)
    df = _target_comparison(logit, prob, "run-x")
    assert len(df) == 1
    row = df.iloc[0]
    assert row.n_matched == n_matched
    assert row.n_logit_eligible == 40 and row.n_probability_eligible == n_matched + 5
    if n_matched >= 30:
        assert row.status == "ok"
        assert row.mean_logit == pytest.approx(0.6)
        assert row.difference == pytest.approx(-0.1)
    else:
        assert row.status == "undefined: n_matched < 30"
        assert np.isnan(row.mean_logit) and np.isnan(row.mean_probability)
        assert np.isnan(row.difference)


def test_target_comparison_ignores_ineligible_instances() -> None:
    logit = _res(list(range(35)), 0.6)
    logit["instance"].loc[:5, "fa_k3__cc"] = np.nan  # 6 logit-ineligible instances
    df = _target_comparison(logit, _res(list(range(35)), 0.5), "run-x")
    assert df.iloc[0].n_matched == 29
    assert df.iloc[0].status == "undefined: n_matched < 30"


# --------------------------------------------------------------------------- classes


def _spec(**kw: str) -> dict[str, str]:
    base = {"model": "mlp", "target": "logit", "analysis": "trajectory", "checkpoint": "",
            "metric": "fa_k3", "policy": "complete_case", "variant": "overall",
            "estimator": "spearman", "performance": "roc_auc_test", "predictor": "",
            "measure": ""}
    return {**base, **kw}


def _cls(**kw: str) -> dict[str, str]:
    return classify(_spec(**kw), hypothesis_index(), SPEC_KEYS)


def test_every_hypothesis_spec_is_confirmatory_or_secondary() -> None:
    idx = hypothesis_index()
    for h in hypothesis_specs():
        if h["spec"] is None:
            continue
        c = classify(h["spec"], idx, SPEC_KEYS)
        assert c["class"] == (CONFIRMATORY if h["family"] == "primary" else SECONDARY)
        assert c["hypothesis"] == h["hypothesis"]
    confirm = [h for h in hypothesis_specs() if h["family"] == "primary" and h["spec"]]
    assert [h["hypothesis"] for h in confirm] == ["H1", "H3a", "H3b"]


@pytest.mark.parametrize(("kw", "expected"), [
    ({}, CONFIRMATORY),
    ({"metric": "sa_k3"}, SECONDARY),
    ({"variant": "early"}, SECONDARY),
    ({"estimator": "partial_step"}, SECONDARY),
    ({"estimator": "pearson"}, COMPLEMENTARY),
    ({"estimator": "kendall"}, COMPLEMENTARY),
    ({"metric": "spearman"}, COMPLEMENTARY),
    ({"metric": "cosine"}, COMPLEMENTARY),
    ({"metric": "fa_k5"}, SENSITIVITY),
    ({"metric": "sra0_k3"}, SENSITIVITY),
    ({"policy": "available_pairs"}, SENSITIVITY),
    ({"policy": "flag_excluded"}, SENSITIVITY),
    ({"policy": "matched_instances"}, SENSITIVITY),
    ({"variant": "init_included"}, SENSITIVITY),
    ({"variant": "first_differences"}, SENSITIVITY),
    ({"performance": "roc_auc_subset"}, SENSITIVITY),
    ({"estimator": "pearson", "policy": "available_pairs"}, SENSITIVITY),
    ({"model": "logistic"}, EXPLORATORY),
    ({"metric": "sa_k3", "variant": "early"}, EXPLORATORY),  # not listed in the SAP
    ({"analysis": "trajectory_heterogeneity", "variant": "within_family"}, HETEROGENEITY),
])
def test_trajectory_classes(kw: dict, expected: str) -> None:
    assert _cls(**kw)["class"] == expected


def _local(**kw: str) -> dict[str, str]:
    base = {"analysis": "local", "checkpoint": "primary", "variant": "",
            "estimator": "class_weighted", "performance": "", "predictor": "abs_logit"}
    return _cls(**{**base, **kw})


@pytest.mark.parametrize(("kw", "expected", "hyp"), [
    ({}, CONFIRMATORY, "H3a"),
    ({"predictor": "true_class_logit"}, CONFIRMATORY, "H3b"),
    ({"predictor": "true_class_logit", "metric": "ra_k3"}, SECONDARY, "H3b[ra_k3]"),
    ({"predictor": "logit", "estimator": "pooled"}, SECONDARY, "positive_class"),
    ({"estimator": "pooled"}, COMPLEMENTARY, ""),
    ({"estimator": "equal_weighted"}, COMPLEMENTARY, ""),
    ({"estimator": "class0"}, COMPLEMENTARY, ""),
    ({"checkpoint": "final"}, SENSITIVITY, ""),
    ({"checkpoint": "min_val_loss"}, SENSITIVITY, ""),
    ({"target": "probability"}, SENSITIVITY, ""),
    ({"policy": "flag_excluded"}, SENSITIVITY, ""),
    ({"predictor": "logit", "estimator": "class_weighted"}, EXPLORATORY, ""),
    ({"model": "logistic", "target": "probability"}, EXPLORATORY, ""),
])
def test_local_classes(kw: dict, expected: str, hyp: str) -> None:
    c = _local(**kw)
    assert c["class"] == expected
    assert c["hypothesis"] == hyp


@pytest.mark.parametrize(("kw", "expected"), [
    ({"estimator": "eligible_classes", "measure": "mean_diff"}, SECONDARY),
    ({"estimator": "eligible_classes", "measure": "median_diff"}, COMPLEMENTARY),
    ({"estimator": "eligible_classes", "measure": "cliffs_delta"}, COMPLEMENTARY),
    ({"estimator": "both_required", "measure": "mean_diff"}, SENSITIVITY),
    ({"estimator": "eligible_classes", "measure": "mean_diff", "checkpoint": "final"},
     SENSITIVITY),
])
def test_correctness_classes(kw: dict, expected: str) -> None:
    base = {"analysis": "correctness", "checkpoint": "primary", "variant": "",
            "performance": "", "predictor": ""}
    assert _cls(**{**base, **kw})["class"] == expected


def test_level_classes_and_inferential_use() -> None:
    lv = {"analysis": "level", "checkpoint": "primary", "variant": "", "estimator": "",
          "performance": ""}
    assert _cls(**lv)["class"] == DESCRIPTIVE
    assert _cls(**{**lv, "analysis": "level_fa_adj"})["class"] == COMPLEMENTARY
    assert _cls(**{**lv, "target": "probability"})["class"] == SENSITIVITY
    assert _cls()["inferential_use"] == "Holm (m = 4)"
    assert _cls(metric="sa_k3")["inferential_use"] == "BY (BH sensitivity)"
    assert _cls(**lv)["inferential_use"].startswith("none")
    tags = _cls(estimator="pearson", policy="available_pairs")["class_tags"]
    assert "sensitivity: available_pairs" in tags and "complementary: pearson association" in tags


# --------------------------------------------------------------------------- exclusions


def _batch_with_degenerate(zero_methods: list[list[int]], d: int = 12) -> np.ndarray:
    A = np.random.default_rng(0).normal(size=(len(zero_methods), 10, d))
    for r, ms in enumerate(zero_methods):
        A[r, ms] = 0.0
    return A


def _pairs_frame(A: np.ndarray, ks: tuple[int, ...] = (3,)) -> tuple[pd.DataFrame, list[str]]:
    res = pairwise_agreement(A, ks)
    n, _, d = A.shape
    cols = metric_columns(d, ks)
    df = pd.DataFrame({"step": np.zeros(n * N_PAIRS, np.int32),
                       "_instance_id": np.repeat(np.arange(n), N_PAIRS),
                       "pair": np.tile(np.arange(N_PAIRS), n)})
    for c in cols:
        df[c] = res[c].ravel()
    return df, cols


@pytest.mark.parametrize(("q", "expected_pairs"), [(1, 9), (2, 17), (3, 24), (10, 45)])
def test_undefined_pairs_by_number_of_degenerate_methods(q: int, expected_pairs: int) -> None:
    A = _batch_with_degenerate([list(range(q)), []])
    pairs, cols = _pairs_frame(A)
    status = vector_status(A.reshape(-1, A.shape[2])).reshape(2, 10)
    ex = exclusion_reasons(pairs, status, cols)
    for metric in cols:
        e = ex[ex.metric == metric]
        assert len(e) == 1  # only instance 0 is excluded
        row = e.iloc[0]
        assert row.n_instances == 1
        assert row.n_degenerate_methods == q
        assert row.n_undefined_pairs == expected_pairs
        assert row.reason == "all_zero: " + "+".join(METHODS[:q])
        assert 9 * q - q * (q - 1) // 2 == expected_pairs


def test_two_and_three_degenerate_methods_reported_separately() -> None:
    # the pilot pattern: one instance with Saliency + Input x Gradient zero, one with
    # Saliency + SmoothGrad + Input x Gradient zero
    sal, sg, ixg = (METHODS.index(m) for m in ("saliency", "smoothgrad", "input_x_gradient"))
    A = _batch_with_degenerate([[sal, ixg], [sal, sg, ixg], []])
    pairs, cols = _pairs_frame(A)
    status = vector_status(A.reshape(-1, A.shape[2])).reshape(3, 10)
    ex = exclusion_reasons(pairs, status, cols)
    fa = ex[ex.metric == "fa_k3"].sort_values("n_undefined_pairs")
    assert list(fa.n_undefined_pairs) == [17, 24]
    assert list(fa.n_degenerate_methods) == [2, 3]
    assert int(fa.n_instances.sum()) == 2
    assert not ex.reason.str.startswith("unexplained").any()


def test_cosine_exclusion_only_for_zero_or_non_finite_vectors() -> None:
    A = np.random.default_rng(1).normal(size=(2, 10, 8))
    A[0, 4] = 1.0  # constant_nonzero: rank metrics undefined, cosine defined
    A[1, 2] = 0.0  # all_zero: both undefined
    pairs, cols = _pairs_frame(A)
    status = vector_status(A.reshape(-1, 8)).reshape(2, 10)
    assert status[1, 2] == ALL_ZERO and status[0, 0] == VALID
    ex = exclusion_reasons(pairs, status, cols)
    cos = ex[ex.metric == "cosine"]
    assert len(cos) == 1 and cos.iloc[0].reason == f"all_zero: {METHODS[2]}"
    fa = ex[ex.metric == "fa_k3"]
    assert set(fa.reason) == {f"constant_nonzero: {METHODS[4]}", f"all_zero: {METHODS[2]}"}


def test_status_matrix_alignment_and_missing_rows() -> None:
    keys = pd.DataFrame({"step": [0, 0, 1], "_instance_id": [5, 6, 5]})
    frames = [keys.assign(vector_status=np.uint8(i % 2)).iloc[::-1] for i in range(10)]
    M = status_matrix(keys, frames)
    assert M.shape == (3, 10) and list(M[0]) == [i % 2 for i in range(10)]
    with pytest.raises(ValueError, match="missing rows"):
        status_matrix(keys, [f.iloc[:2] for f in frames])


# --------------------------------------------------------------------------- partial correlation


def test_partial_spearman_reports_which_variable_is_collinear() -> None:
    rng = np.random.default_rng(3)
    step = np.arange(20.0)
    noisy = rng.normal(size=20)
    cases = {"x": (step * 2, noisy), "y": (noisy, -step), "both": (step, step ** 2)}
    for expected, (x, y) in cases.items():
        r = partial_spearman(x, y, step)
        assert r["status"] == "undefined: control collinear"
        assert r["collinear"] == expected
    ok = partial_spearman(noisy, rng.normal(size=20), step)
    assert ok["status"] == "ok" and ok["collinear"] == ""
    assert abs(ok["r_xz"]) < 1 and abs(ok["r_yz"]) < 1


def test_trajectory_partial_row_carries_collinearity() -> None:
    steps = np.arange(1, 30)
    perf = pd.DataFrame({"step": steps, "roc_auc_test": np.linspace(0.6, 0.9, 29),
                         "roc_auc_subset": np.linspace(0.6, 0.9, 29)})
    state = pd.DataFrame({"step": steps,
                          "mean": np.random.default_rng(0).uniform(0.4, 0.6, 29)})
    est = trajectory_estimates(state, perf, primary_step=10)
    part = next(e for e in est if e["estimator"] == "partial_step")
    assert part["status"] == "undefined: control collinear"
    assert part["collinear"] == "x"  # performance strictly monotone in step
