"""Estimands (SAP v2.0 §6) and aggregation of agreement (§4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from farel.agreement.pairs import N_PAIRS, PAIRS, pair_table
from farel.analysis.aggregation import (
    heterogeneity,
    instance_agreement,
    pair_means,
    state_agreement,
    state_means_on,
)
from farel.analysis.estimands import (
    between_configuration_association,
    class_adjusted,
    cliffs_delta,
    confidence_bands,
    correctness_contrasts,
    correlation,
    matched_pair_differences,
    paired_condition_contrasts,
    partial_spearman,
    trajectory_estimates,
)

# --------------------------------------------------------------------------- correlations


def test_correlation_statuses_and_perfect_flag():
    x = np.arange(12.0)
    assert correlation(x, x)["perfect"] and correlation(x, x)["r"] == 1.0
    assert correlation(x[:9], x[:9])["status"] == "undefined: n < 10"
    assert correlation(x, np.ones(12))["status"] == "undefined: constant input"
    assert correlation(x, -x, "kendall")["r"] == pytest.approx(-1.0)
    assert correlation(x, -x, "kendall")["perfect"]
    assert correlation(x, x ** 2, "pearson")["r"] < 1


def test_partial_spearman_formula_and_collinear_control():
    rng = np.random.default_rng(0)
    z = rng.normal(size=40)
    x = z + rng.normal(size=40)
    y = z + rng.normal(size=40)
    r = partial_spearman(x, y, z)
    rx, ry, rz = (pd.Series(v).rank().to_numpy() for v in (x, y, z))
    c = np.corrcoef([rx, ry, rz])
    ref = (c[0, 1] - c[0, 2] * c[1, 2]) / np.sqrt((1 - c[0, 2] ** 2) * (1 - c[1, 2] ** 2))
    assert r["r"] == pytest.approx(ref)
    steps = np.arange(20.0)
    auc = 0.5 + 0.02 * steps  # strictly monotone in step
    assert partial_spearman(auc, rng.normal(size=20), steps)["status"] == \
        "undefined: control collinear"


def test_trajectory_variants():
    steps = np.array([0, 1, 2, 3, 4, 5, 7, 9, 13, 17, 24, 33, 45, 62, 85, 117, 161, 221])
    rng = np.random.default_rng(1)
    auc = np.clip(0.5 + 0.03 * np.log1p(steps) + rng.normal(0, 0.01, len(steps)), 0, 1)
    perf = pd.DataFrame({"step": steps, "roc_auc_test": auc, "roc_auc_subset": auc + 0.01})
    state = pd.DataFrame({"step": steps, "mean": 0.2 + 0.5 * auc + rng.normal(0, 0.01,
                                                                           len(steps))})
    est = {(e["variant"], e["estimator"], e["performance"]): e for e in
           trajectory_estimates(state, perf, primary_step=24)}
    post = steps >= 1
    ref = spearmanr(auc[post], state["mean"][post]).statistic
    assert est[("overall", "spearman", "roc_auc_test")]["r"] == pytest.approx(ref)
    assert est[("overall", "spearman", "roc_auc_test")]["n"] == post.sum()
    assert est[("init_included", "spearman", "roc_auc_test")]["n"] == len(steps)
    assert est[("early", "spearman", "roc_auc_test")]["n"] == 10  # steps 1..24
    assert est[("late", "spearman", "roc_auc_test")]["n"] == 7
    assert est[("first_differences", "spearman", "roc_auc_test")]["n"] == post.sum() - 1
    short = trajectory_estimates(state, perf, primary_step=161)  # late regime: 1 point
    late = next(e for e in short if e["variant"] == "late")
    assert late["status"] == "undefined: n < 5"


# --------------------------------------------------------------------------- RQ3


def test_class_adjusted_estimators():
    rng = np.random.default_rng(2)
    y = np.repeat([0, 1], [40, 60])
    x = rng.normal(size=100)
    a = x * np.where(y == 1, 1.0, -0.5) + rng.normal(0, 0.5, 100)
    est = {e["estimator"]: e for e in class_adjusted(a, x, y)}
    r0 = spearmanr(x[y == 0], a[y == 0]).statistic
    r1 = spearmanr(x[y == 1], a[y == 1]).statistic
    assert est["class0"]["r"] == pytest.approx(r0) and est["class1"]["r"] == pytest.approx(r1)
    assert est["class_weighted"]["r"] == pytest.approx((40 * r0 + 60 * r1) / 100)
    assert est["equal_weighted"]["r"] == pytest.approx((r0 + r1) / 2)
    assert est["pooled"]["r"] == pytest.approx(spearmanr(x, a).statistic)
    y2 = np.repeat([0, 1], [5, 95])  # class 0 below the minimum of 10
    est2 = {e["estimator"]: e for e in class_adjusted(a, x, y2)}
    assert np.isnan(est2["class_weighted"]["r"]) and "class 0" in est2["class_weighted"]["status"]
    assert np.isnan(est2["equal_weighted"]["r"]) and np.isfinite(est2["class1"]["r"])


def test_positive_class_relation_to_true_class_logit():
    rng = np.random.default_rng(3)
    y = np.repeat([0, 1], [50, 50])
    z = rng.normal(size=100) * 3
    a = rng.normal(size=100) + 0.2 * z
    tcl = (2 * y - 1) * z
    h3b = {e["estimator"]: e for e in class_adjusted(a, tcl, y)}
    pos = {e["estimator"]: e for e in class_adjusted(a, z, y)}
    assert pos["class1"]["r"] == pytest.approx(h3b["class1"]["r"])  # identical in class 1
    assert pos["class0"]["r"] == pytest.approx(-h3b["class0"]["r"])  # negated in class 0


def test_cliffs_delta_matches_brute_force():
    rng = np.random.default_rng(4)
    a, b = rng.integers(0, 5, 30).astype(float), rng.integers(0, 5, 40).astype(float)
    ref = np.mean([np.sign(x - y) for x in a for y in b])
    assert cliffs_delta(a, b) == pytest.approx(ref)


@pytest.mark.parametrize("n_inc,coverage", [((40, 40), "both"), ((10, 40), "positive_only"),
                                            ((40, 10), "negative_only"), ((5, 5), "neither")])
def test_correctness_contrasts_class_coverage(n_inc, coverage):
    rng = np.random.default_rng(5)
    parts_a, parts_c, parts_y = [], [], []
    for k, ni in zip((0, 1), n_inc, strict=True):
        parts_a += [rng.normal(0.6, 0.1, 50), rng.normal(0.4, 0.1, ni)]
        parts_c += [np.ones(50, bool), np.zeros(ni, bool)]
        parts_y += [np.full(50 + ni, k)]
    a, c, y = np.concatenate(parts_a), np.concatenate(parts_c), np.concatenate(parts_y)
    rows = {r["estimator"]: r for r in correctness_contrasts(a, c, y)}
    elig = rows["eligible_classes"]
    assert elig["class_coverage"] == coverage
    if coverage == "neither":
        assert np.isnan(elig["mean_diff"]) and elig["status"].startswith("insufficient")
    else:
        used = [k for k in (0, 1) if rows[f"class{k}"]["eligible"]]
        w = np.array([rows[f"class{k}"]["n_correct"] + rows[f"class{k}"]["n_incorrect"]
                      for k in used], float)
        ref = (w * [rows[f"class{k}"]["mean_diff"] for k in used]).sum() / w.sum()
        assert elig["mean_diff"] == pytest.approx(ref) and elig["mean_diff"] > 0
    both = rows["both_required"]
    assert np.isfinite(both["mean_diff"]) == (coverage == "both")


def test_confidence_bands_descriptive():
    rng = np.random.default_rng(6)
    n = 200
    y = np.repeat([0, 1], n // 2)
    z = np.abs(rng.normal(size=n)) * 3
    correct = rng.uniform(size=n) < 0.6
    a = rng.normal(size=n)
    rows = confidence_bands(a, z, correct, y, n_bands=5)
    summary = [r for r in rows if r["band"] == -1]
    bands = [r for r in rows if r["band"] >= 0]
    assert len(summary) == 2 and len(bands) == 10
    for k in (0, 1):
        tot = sum(r["n_correct"] + r["n_incorrect"] for r in bands if r["class"] == k)
        assert tot == n // 2
    assert all(0 <= s["share_incorrect_in_shared_bands"] <= 1 for s in summary)
    assert confidence_bands(a, z, np.ones(n, bool), y) == []  # no eligible class


def test_between_model_interfaces():
    df = pd.DataFrame({"config": np.repeat(np.arange(12), 3), "seed": np.tile([0, 1, 2], 12)})
    df["perf"] = df["config"] * 0.01 + 0.5
    df["agr"] = df["config"] * 0.02
    assert between_configuration_association(df, "config", "perf", "agr")["r"] == 1.0
    assert between_configuration_association(df[df.config < 5], "config", "perf", "agr")[
        "status"] == "undefined: n < 10"
    cond = pd.DataFrame({"condition": np.repeat(["clean", "noisy"], 3), "seed": [0, 1, 2] * 2,
                         "value": [0.5, 0.6, 0.7, 0.4, 0.4, 0.6]})
    pc = paired_condition_contrasts(cond, "condition", "seed", "value", "clean")
    assert pc.iloc[0]["mean_difference"] == pytest.approx(-0.4 / 3)  # -0.1, -0.2, -0.1
    mp = pd.DataFrame({"pair": [0, 0, 1, 1], "member": ["a", "b", "a", "b"],
                       "value": [0.1, 0.3, 0.2, 0.1]})
    assert matched_pair_differences(mp, "pair", "member", "value", ["a", "b"])[
        "difference"].tolist() == pytest.approx([0.2, -0.1])


# --------------------------------------------------------------------------- aggregation


def _pairs(n_steps=2, n_inst=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_steps):
        for i in range(n_inst):
            v = rng.uniform(size=N_PAIRS)
            rows.append(pd.DataFrame({"step": s, "_instance_id": i, "pair": np.arange(N_PAIRS),
                                      "fa_k3": v, "spearman": v * 2 - 1}))
    return pd.concat(rows, ignore_index=True)


def test_instance_and_state_aggregation_policies():
    pairs = _pairs()
    pairs.loc[(pairs.step == 0) & (pairs._instance_id == 3) & (pairs.pair == 7), "fa_k3"] = np.nan
    inst = instance_agreement(pairs, ["fa_k3", "spearman"])
    row = inst[(inst.step == 0) & (inst._instance_id == 3)].iloc[0]
    assert np.isnan(row["fa_k3__cc"]) and row["fa_k3__nvalid"] == 44 and np.isfinite(
        row["fa_k3__ap"])
    flags = inst[["step", "_instance_id"]].assign(flagged=False, float64_failure=False)
    flags.loc[(flags.step == 0) & (flags._instance_id < 5), "flagged"] = True
    st = state_agreement(inst, flags, ["fa_k3"], min_n=30).set_index(["step", "policy"])
    assert st.loc[(0, "complete_case"), "n_eligible"] == 39
    assert st.loc[(0, "complete_case"), "n_subset"] == 40
    assert st.loc[(0, "available_pairs"), "n_eligible"] == 40
    assert st.loc[(0, "flag_excluded"), "n_eligible"] == 35  # instance 3 already excluded
    assert st.loc[(0, "flag_excluded"), "n_flag_excluded"] == 4
    assert st.loc[(1, "flag_excluded"), "n_eligible"] == 40  # other checkpoints unaffected
    cc = inst[(inst.step == 0)]["fa_k3__cc"]
    assert st.loc[(0, "complete_case"), "mean"] == pytest.approx(cc.mean())
    strict = state_agreement(inst, flags, ["fa_k3"], min_n=40).set_index(["step", "policy"])
    assert np.isnan(strict.loc[(0, "complete_case"), "mean"])
    assert strict.loc[(0, "complete_case"), "status"] == "undefined: n_instances < 40"
    assert strict.loc[(0, "complete_case"), "coverage_pct"] == pytest.approx(97.5)
    flags.loc[flags.step == 1, "float64_failure"] = True
    f64 = state_agreement(inst, flags, ["fa_k3"]).set_index(["step", "policy"])
    assert f64.loc[(1, "flag_excluded"), "status"] == "excluded: float64 check"
    # flags already merged into the instance table give the same result (regression test)
    merged = inst.merge(flags.assign(float64_failure=False), on=["step", "_instance_id"])
    st2 = state_agreement(merged, None, ["fa_k3"]).set_index(["step", "policy"])
    assert st2.loc[(0, "flag_excluded"), "n_eligible"] == 35
    with pytest.raises(ValueError, match="flags given twice"):
        state_agreement(merged, flags, ["fa_k3"])
    m = state_means_on(inst, "fa_k3", set(range(0, 40, 2)), min_n=10)
    assert (m["n_subset"] == 20).all()


def test_heterogeneity_from_pair_means():
    pairs = _pairs(n_steps=1, n_inst=35)
    inst = instance_agreement(pairs, ["fa_k3"])
    pm = pair_means(pairs, inst, ["fa_k3"])
    het = heterogeneity(pm).iloc[0]
    X = pairs["fa_k3"].to_numpy().reshape(-1, N_PAIRS)
    pt = pair_table()
    assert het["all_pairs"] == pytest.approx(X.mean())
    assert het["within_family"] == pytest.approx(X[:, pt.within_family].mean())
    assert het["family_balanced"] == pytest.approx(
        (X.mean(axis=0) * pt.family_balanced_weight).sum())
    keep = [p for p, (a, b) in enumerate(PAIRS) if 0 not in (a, b)]
    assert het["lomo:saliency"] == pytest.approx(X[:, keep].mean())
    assert len([c for c in het.index if c.startswith("cell:")]) == 10
