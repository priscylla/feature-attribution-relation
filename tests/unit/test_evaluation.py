"""M4 metrics, calibration, bootstrap, regimes and association utilities."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.metrics import log_loss as sk_log_loss

from farel.analysis.association import (
    aggregate_levels,
    family_summary,
    fisher_mean,
    rank_association,
)
from farel.evaluation.bootstrap import (
    bootstrap_indices,
    bootstrap_metrics,
    paired_bootstrap_difference,
)
from farel.evaluation.metrics import (
    average_precision,
    brier,
    calibration_intercept_slope,
    ece_equal_mass,
    fit_temperature,
    log_loss,
    roc_auc,
    roc_auc_delong,
    threshold_metrics,
)
from farel.evaluation.stage import checkpoint_regimes


def _data(n=400, seed=0, scale=1.5):
    rng = np.random.default_rng(seed)
    z = rng.normal(scale=scale, size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(np.int8)
    return z, y


# --------------------------------------------------------------------------- metrics


def test_metrics_match_scikit_learn():
    z, y = _data()
    p = 1 / (1 + np.exp(-z))
    assert roc_auc(z, y) == pytest.approx(roc_auc_score(y, z), abs=1e-12)
    assert roc_auc_delong(z, y)[0] == pytest.approx(roc_auc_score(y, z), abs=1e-12)
    assert log_loss(z, y) == pytest.approx(sk_log_loss(y, p), rel=1e-10)
    assert brier(z, y) == pytest.approx(brier_score_loss(y, p), rel=1e-10)
    assert average_precision(z, y) == pytest.approx(average_precision_score(y, z), rel=1e-12)


def test_delong_se_agrees_with_bootstrap():
    z, y = _data(n=600, seed=3)
    _, se = roc_auc_delong(z, y)
    rng = np.random.default_rng(1)
    boots = [roc_auc(z[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(1500))]
    assert se == pytest.approx(np.std(boots), rel=0.15)


def test_undefined_metrics_are_nan_not_zero():
    z = np.array([0.1, 0.2, 0.3])
    y = np.array([1, 1, 1])
    assert math.isnan(roc_auc(z, y)) and math.isnan(roc_auc_delong(z, y)[1])
    assert math.isnan(average_precision(z, y))
    a, b, status = calibration_intercept_slope(z, y)
    assert math.isnan(a) and math.isnan(b) and status.startswith("undefined")
    assert math.isnan(threshold_metrics(z, y, 0.0)["balanced_accuracy"])
    assert math.isnan(fit_temperature(z, y)[0])


def test_calibration_slope_recovers_parameters_and_flags_separation():
    rng = np.random.default_rng(0)
    z = rng.normal(scale=2, size=20_000)
    y = (rng.random(len(z)) < 1 / (1 + np.exp(-(0.5 + 0.7 * z)))).astype(np.int8)
    a, b, status = calibration_intercept_slope(z, y)
    assert status == "ok"
    assert a == pytest.approx(0.5, abs=0.06) and b == pytest.approx(0.7, abs=0.04)
    sep = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])
    a, b, status = calibration_intercept_slope(sep, (sep > 0).astype(int))
    assert math.isnan(b) and "separation" in status


def test_ece_is_small_when_calibrated_and_large_when_not():
    z, y = _data(n=20_000, seed=2)
    assert ece_equal_mass(z, y) < 0.02
    assert ece_equal_mass(5 * z, y) > 0.1


def test_threshold_metrics_and_infinite_thresholds():
    z = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    y = np.array([0, 0, 1, 1, 0])
    m = threshold_metrics(z, y, 0.0)
    assert m["tpr"] == 1.0 and m["tnr"] == pytest.approx(2 / 3)
    assert threshold_metrics(z, y, math.inf)["frac_pred_pos"] == 0.0
    assert math.isnan(threshold_metrics(z, y, float("nan"))["accuracy"])


def test_temperature_scaling_recovers_temperature_and_preserves_ranks_and_correctness():
    rng = np.random.default_rng(5)
    true_z = rng.normal(scale=2, size=20_000)
    y = (rng.random(len(true_z)) < 1 / (1 + np.exp(-true_z))).astype(np.int8)
    z = 3.0 * true_z  # overconfident by a factor 3
    t, status = fit_temperature(z, y)
    assert status == "ok" and t == pytest.approx(3.0, rel=0.05)
    zt = z / t
    assert roc_auc(zt, y) == roc_auc(z, y)
    np.testing.assert_array_equal(np.argsort(zt, kind="stable"), np.argsort(z, kind="stable"))
    np.testing.assert_array_equal(zt >= 0, z >= 0)  # correctness at 0.5 unchanged
    assert log_loss(zt, y) < log_loss(z, y)


# --------------------------------------------------------------------------- bootstrap


def test_bootstrap_resamples_whole_duplicate_groups_and_keeps_strata():
    y = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 0])
    groups = np.array([1, 1, 2, 3, 3, 4, 5, 5, 6, 7])  # group 5 is mixed
    idx = bootstrap_indices(y, groups, 200, np.random.default_rng(0))
    sizes = {g: int((groups == g).sum()) for g in np.unique(groups)}
    for ix in idx:
        drawn = groups[ix]
        for g in np.unique(drawn):
            assert (drawn == g).sum() % sizes[g] == 0  # whole groups only
        draws = {g: int((drawn == g).sum()) // sizes[g] for g in np.unique(drawn)}
        assert sum(draws.get(g, 0) for g in (3, 4)) == 2  # all-positive stratum: 2 groups
        assert draws.get(5, 0) == 1  # mixed stratum: 1 group
        assert sum(draws.get(g, 0) for g in (1, 2, 6, 7)) == 4
    again = bootstrap_indices(y, groups, 200, np.random.default_rng(0))
    assert all(np.array_equal(a, b) for a, b in zip(idx, again, strict=True))


def test_paired_difference_of_identical_scores_is_exactly_zero():
    z, y = _data(n=300, seed=4)
    groups = np.arange(len(y))
    idx = bootstrap_indices(y, groups, 100, np.random.default_rng(0))
    res = paired_bootstrap_difference(z, z.copy(), y, {"roc_auc": roc_auc}, idx)
    assert res["roc_auc"]["estimate"] == 0 and res["roc_auc"]["ci_low"] == 0
    single = bootstrap_metrics(z, y, groups, {"roc_auc": roc_auc}, idx)
    r = single["roc_auc"]
    assert r["ci_low"] < r["estimate"] < r["ci_high"]


# --------------------------------------------------------------------------- regimes


def test_regimes_use_validation_only_and_do_not_label_overfitting():
    m = pd.DataFrame({"step": [0, 1, 10, 100, 1000], "epochs": [0, 1, 2, 3, 4],
                      "examples_seen": [0, 1, 2, 3, 4],
                      "val_roc_auc": [0.5, 0.7, 0.9, 0.89, 0.91],
                      "val_loss": [0.7, 0.6, 0.3, 0.35, 0.4]})
    r = checkpoint_regimes(m, primary_step=10)
    assert list(r.regime) == ["initial", "early", "early", "late", "late"]
    assert set(r.regime) <= {"initial", "early", "late"}
    assert r.loc[r.step == 1000, "val_roc_auc_gap_to_max"].iloc[0] == 0  # late, not worse
    assert r.loc[r.step == 10, "val_loss_excess_over_min"].iloc[0] == 0
    assert not [c for c in r.columns if "test" in c]


# --------------------------------------------------------------------------- association


def test_rank_association_flags_undefined_instead_of_zero():
    assert rank_association(np.arange(5), np.arange(5))["status"].startswith("undefined: n")
    out = rank_association(np.ones(20), np.arange(20))
    assert math.isnan(out["rho"]) and out["status"] == "undefined: constant input"
    ok = rank_association(np.arange(20), np.arange(20) ** 2)
    assert ok["rho"] == pytest.approx(1.0) and ok["status"] == "ok"


def test_hierarchical_aggregation_family_bootstrap_lofo_and_origin():
    rows = []
    for fam, origin, rho in [("f1", "empirical", 0.5), ("f2", "empirical", 0.3),
                             ("f3", "artificial", -0.1), ("f4", "simulated", 0.6)]:
        for ds in ("a", "b"):
            for run in range(3):
                rows.append({"family": fam, "origin": origin, "dataset": f"{fam}{ds}",
                             "run": run, "rho": rho})
    rows.append({"family": "f1", "origin": "empirical", "dataset": "f1a", "run": 9,
                 "rho": float("nan")})
    df = pd.DataFrame(rows)
    fam = aggregate_levels(df, "rho", ["family", "dataset", "run"])
    assert len(fam) == 4
    assert fam.loc[fam.family == "f1", "rho"].iloc[0] == pytest.approx(0.5)
    assert fam.loc[fam.family == "f1", "n_undefined"].iloc[0] == 1
    units = fam.merge(df[["family", "origin"]].drop_duplicates(), on="family")
    s = family_summary(units, "rho", n_boot=2000)
    assert s["n_units"] == 4 and s["ci_low"] <= s["estimate"] <= s["ci_high"]
    assert set(s["leave_one_out"]) == {"f1", "f2", "f3", "f4"}
    assert s["leave_one_out"]["f3"] > s["estimate"]  # dropping the negative unit
    assert set(s["by_origin"]) == {"empirical", "artificial", "simulated"}
    assert fisher_mean([0.5, float("nan")]) == pytest.approx(0.5)
    assert math.isnan(fisher_mean([float("nan")]))


def test_bootstrap_keeps_conflicting_label_groups_intact():
    """A duplicate group with conflicting labels is always drawn whole, with both labels."""
    y = np.array([0, 1, 1, 0, 0, 1, 1, 0])
    groups = np.array([9, 9, 9, 1, 2, 3, 4, 5])  # group 9: identical features, labels 0/1/1
    idx = bootstrap_indices(y, groups, 500, np.random.default_rng(3))
    seen = 0
    for ix in idx:
        labels = y[ix][groups[ix] == 9]
        assert len(labels) % 3 == 0
        if len(labels):
            seen += 1
            assert sorted(labels.tolist()) == sorted([0, 1, 1] * (len(labels) // 3))
    assert seen > 0  # the mixed stratum (a single group) is drawn in every resample
