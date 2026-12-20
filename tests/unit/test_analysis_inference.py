"""Family-level inference and multiplicity (SAP v2.0 §7-§9), including synthetic
hierarchies with known positive, negative and null relationships."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from farel.analysis.estimands import correlation
from farel.analysis.inference import (
    adjust,
    bootstrap_interval,
    family_inference,
    fisher_mean,
    hierarchy,
    sign_flip_test,
    sign_test,
)

# --------------------------------------------------------------------------- tests


def test_sign_test_matches_binomial_and_handles_zeros_and_minimum():
    e = np.array([0.2, 0.1, -0.3, 0.4, 0.5, 0.0, 0.6, 0.7, np.nan])
    r = sign_test(e, 6)
    assert r["n_nonzero"] == 7 and r["n_zero"] == 1 and r["n_positive"] == 6
    assert r["p"] == pytest.approx(binomtest(6, 7).pvalue)
    assert r["min_attainable_p"] == pytest.approx(2 * 0.5 ** 7)
    small = sign_test(np.array([0.1, 0.2, 0.3, 0.4, 0.5]), 6)
    assert small["status"].startswith("untestable") and np.isnan(small["p"])
    assert small["min_attainable_p"] == pytest.approx(0.0625)
    assert sign_test(np.ones(15), 6)["p"] == pytest.approx(2 * 0.5 ** 15)


def test_sign_flip_test_is_exact():
    rng = np.random.default_rng(0)
    e = rng.normal(0.2, 1.0, size=8)
    # brute force over all sign patterns
    obs = abs(e.mean())
    ref = np.mean([abs((np.array(s) * np.abs(e)).mean()) >= obs - 1e-12
                   for s in product((1, -1), repeat=8)])
    assert sign_flip_test(e, 6)["p"] == pytest.approx(ref)
    assert sign_flip_test(np.full(6, 0.3), 6)["p"] == pytest.approx(2 / 64)
    assert sign_flip_test(e[:5], 6)["status"].startswith("untestable")


def test_bootstrap_interval_minimum_and_determinism():
    v = np.array([0.1, 0.3, -0.2, 0.5, 0.4, 0.2, 0.0])
    a = bootstrap_interval(v, 2000, 7)
    b = bootstrap_interval(v, 2000, 7)
    assert a == b and a["mean_ci_low"] <= v.mean() <= a["mean_ci_high"]
    assert a["median_ci_low"] <= np.median(v) <= a["median_ci_high"]
    assert bootstrap_interval(v[:5], 2000, 7)["bootstrap_status"].startswith("not reported")
    # defined zero effects count towards the minimum of six
    assert bootstrap_interval(np.array([0, 0, 0, 0.1, 0.2, 0.3]), 100, 1)[
        "bootstrap_status"] == "ok"


def test_holm_reference_values_and_placeholders():
    a = adjust([0.01, 0.04, 0.03, 0.005], "holm")
    assert np.allclose(a["adjusted"], [0.03, 0.06, 0.06, 0.02])
    b = adjust([0.01, None, 0.03, 0.005], "holm")
    assert list(b["placeholder"]) == [False, True, False, False]
    assert np.isnan(b["raw"][1]) and b["used"][1] == 1.0
    # interim (p_H2 = 1) adjusted values are upper bounds on the final ones
    rng = np.random.default_rng(1)
    for _ in range(500):
        p = rng.uniform(0, 0.2, size=4)
        interim = adjust([p[0], None, p[2], p[3]], "holm")["adjusted"]
        final = adjust(list(p), "holm")["adjusted"]
        assert np.all(final[[0, 2, 3]] <= interim[[0, 2, 3]] + 1e-15)


def test_by_and_bh_reference_values():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06])
    m = len(p)
    order = np.argsort(p)
    bh = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    ref_bh = np.empty(m)
    ref_bh[order] = np.minimum(bh, 1)
    c = (1 / np.arange(1, m + 1)).sum()
    ref_by = np.minimum(ref_bh * c, 1)
    assert np.allclose(adjust(list(p), "bh")["adjusted"], ref_bh)
    assert np.allclose(adjust(list(p), "by")["adjusted"], ref_by)
    assert adjust([0.01, None], "by")["placeholder"].tolist() == [False, True]


def test_fisher_mean_clip_and_hierarchy_counts():
    assert fisher_mean(np.array([1.0, 1.0]), 1e-6) == pytest.approx(1 - 1e-6)
    runs = pd.DataFrame({
        "spec": "x", "family": ["f1"] * 4 + ["f2"] * 2, "origin": "empirical",
        "dataset_key": ["d1", "d1", "d2", "d2", "d3", "d3"],
        "run_id": [f"r{i}" for i in range(6)],
        "value": [0.2, 0.4, 1.0, np.nan, -0.5, -0.3],
        "status": ["ok", "ok", "ok", "undefined: n < 10", "ok", "ok"],
        "perfect": [False, False, True, False, False, False]})
    h = hierarchy(runs, ["spec"])
    ds = h["datasets"].set_index("dataset_key")
    assert ds.loc["d2", "n_planned"] == 2 and ds.loc["d2", "n_eligible"] == 1
    assert ds.loc["d2", "coverage_pct"] == 50.0 and ds.loc["d2", "n_perfect"] == 1
    assert "undefined: n < 10: 1" in ds.loc["d2", "exclusion_reasons"]
    assert ds.loc["d1", "mean"] == pytest.approx(0.3)
    assert not ds.loc["d2", "complete_runs"] and ds.loc["d1", "complete_runs"]
    fam = h["families"].set_index("family")
    assert fam.loc["f1", "mean"] == pytest.approx((0.3 + 1.0) / 2)  # datasets weighted equally
    assert fam.loc["f1", "mean_complete_runs"] == pytest.approx(0.3)
    assert fam.loc["f1", "n_runs_planned"] == 4 and fam.loc["f1", "n_runs_eligible"] == 3
    assert fam.loc["f2", "median"] == pytest.approx(-0.4)


def test_family_inference_summary():
    fam = pd.DataFrame({"family": [f"f{i}" for i in range(8)],
                        "origin": ["empirical"] * 6 + ["artificial"] * 2,
                        "mean": [0.3, 0.2, 0.1, 0.4, 0.0, -0.1, 0.5, np.nan]})
    r = family_inference(fam, "mean", n_boot=500, seed=0)
    assert r["n_families_planned"] == 8 and r["n_families_defined"] == 7
    assert r["n_positive"] == 5 and r["n_negative"] == 1 and r["n_zero"] == 1
    assert r["sign_test_n"] == 6 and r["sign_test_status"] == "ok"
    assert r["ineligible_families"] == "f7"
    # six empirical families, but one exact zero: five non-zero effects -> untestable
    assert r["empirical_n"] == 6 and r["empirical_sign_test_status"].startswith("untestable")
    assert len(r["leave_one_family_out"]) == 7
    assert set(r["by_origin"]) == {"empirical", "artificial"}


# --------------------------------------------------------------------------- simulations


def _simulate(effect: float, n_families: int, rng) -> pd.DataFrame:
    """Run-level trajectory correlations for a known relationship.

    Each run has 29 checkpoints; agreement = effect * performance + noise, so the true
    within-run association is positive, negative or zero (effect = 0).
    """
    rows = []
    for f in range(n_families):
        for d in range(1 + (f % 2)):
            for s in range(5):
                perf = np.sort(rng.uniform(0.5, 1.0, 29))
                agr = effect * perf + rng.normal(0, 0.05, 29)
                res = correlation(perf, agr, "spearman", 10)
                rows.append({"spec": "h", "family": f"f{f}", "origin": "empirical",
                             "dataset_key": f"f{f}d{d}", "run_id": f"f{f}d{d}s{s}",
                             "value": res["r"], "status": res["status"],
                             "perfect": res["perfect"]})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("effect,sign", [(0.3, 1), (-0.3, -1)])
def test_known_positive_and_negative_relationships_are_recovered(effect, sign):
    rng = np.random.default_rng(42)
    h = hierarchy(_simulate(effect, 15, rng), ["spec"])
    r = family_inference(h["families"], "mean", n_boot=1000, seed=0)
    assert np.sign(r["mean"]) == sign
    # the 95% interval excludes zero on the side of the true effect
    assert (r["mean_ci_low"] > 0) if sign > 0 else (r["mean_ci_high"] < 0)
    assert r["sign_test_p"] < 0.001
    assert (r["n_positive"] if sign > 0 else r["n_negative"]) == 15


def test_null_relationship_rejection_rate_at_most_alpha():
    rng = np.random.default_rng(7)
    rejections = 0
    reps = 300
    for _ in range(reps):
        fams = pd.DataFrame({"family": [f"f{i}" for i in range(15)], "origin": "empirical",
                             "mean": rng.normal(0, 0.1, 15)})
        r = family_inference(fams, "mean", n_boot=0, seed=0)
        rejections += r["sign_test_p"] <= 0.05
    assert rejections / reps <= 0.05 + 2 * np.sqrt(0.05 * 0.95 / reps)


def test_null_hierarchy_estimate_centred():
    rng = np.random.default_rng(3)
    h = hierarchy(_simulate(0.0, 15, rng), ["spec"])
    r = family_inference(h["families"], "mean", n_boot=2000, seed=0)
    assert abs(r["mean"]) < 0.1
    assert r["mean_ci_low"] < 0 < r["mean_ci_high"]
