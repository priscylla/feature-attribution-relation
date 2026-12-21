"""Matched-dataset comparison of k (SAP §3.1, §9.4) on synthetic run-level estimates:
partially eligible families, unequal numbers of datasets per family, undefined estimates,
partially defined units, restriction before aggregation, coverage reporting, no tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from farel.analysis.k_matched import (
    compared_specs,
    k_matched_analysis,
    matched_population,
    split_topk,
)
from farel.analysis.stage import NON_CORRELATION, SPEC_KEYS

# family A: one dataset eligible for every k, one only for k = 3 and 5 (partially eligible);
# family B: three datasets (unequal sizes); family C: d = 6, never matched; family D: one.
D = {"A1": 50, "A2": 8, "B1": 40, "B2": 40, "B3": 30, "C1": 6, "D1": 20}
FAM = {k: k[0] for k in D}
KS = (3, 5, 10)
H1 = {"model": "mlp", "target": "logit", "analysis": "trajectory", "checkpoint": "",
      "policy": "complete_case", "variant": "overall", "estimator": "spearman",
      "performance": "roc_auc_test", "predictor": "", "measure": ""}


def _value(ds: str, k: int, seed: int) -> float:
    if ds == "B3" and k == 10:
        return np.nan  # undefined at k = 10 only: contributors differ across k
    if ds == "B2" and k == 5 and seed == 1:
        return np.nan  # partially defined dataset (one of two runs)
    return round(0.01 * (sorted(D).index(ds) + 1) * k + 0.001 * seed, 6)


@pytest.fixture()
def inputs():
    units = pd.DataFrame({"dataset_key": list(D), "family": [FAM[k] for k in D],
                          "origin": "empirical"})
    agreements = [{"dataset_key": ds, "n_features": d, "ks": list(KS),
                   "k_eligible": {str(k): k < d for k in KS}}
                  for ds, d in D.items() for _ in range(2)]
    rows = []
    for ds, d in D.items():
        for seed in (0, 1):
            for k in KS:
                if k >= d:
                    continue  # k_ineligible: no run-level estimate (as in the pipeline)
                v = _value(ds, k, seed)
                rows.append({**H1, "metric": f"fa_k{k}", "dataset_key": ds, "family": FAM[ds],
                             "origin": "empirical", "seed": seed, "run_id": f"{ds}-s{seed}",
                             "value": v, "status": "ok" if np.isfinite(v) else
                             "undefined: n < 10", "perfect": False})
            # a specification estimated at k = 3 only is not a k comparison
            rows.append({**H1, "metric": "fa_k3", "variant": "only_k3", "dataset_key": ds,
                         "family": FAM[ds], "origin": "empirical", "seed": seed,
                         "run_id": f"{ds}-s{seed}", "value": 0.5, "status": "ok",
                         "perfect": False})
    run_est = pd.DataFrame(rows)
    all_eligible = pd.DataFrame([{**H1, "metric": f"fa_k{k}", "mean": 0.123,
                                  "n_families_defined": 4 if k < 10 else 3} for k in KS])
    return units, agreements, run_est, all_eligible


def test_split_topk():
    assert split_topk("fa_k10") == ("fa", 10) and split_topk("sra0_k3") == ("sra0", 3)
    assert split_topk("spearman") is None


def test_population_is_structural_with_reasons(inputs):
    units, agreements, _, _ = inputs
    pop, ks = matched_population(list(D), units, agreements)
    assert ks == KS
    p = pop.set_index("dataset_key")
    assert sorted(p.index[p.matched]) == ["A1", "B1", "B2", "B3", "D1"]
    assert p.loc["A2", "reason"] == "k_ineligible: k = 10 >= d = 8"
    assert p.loc["C1", "reason"] == "k_ineligible: k = 10 >= d = 6"
    assert bool(p.loc["C1", "eligible_k5"]) and not bool(p.loc["C1", "eligible_k10"])


def test_population_rejects_inconsistent_inputs(inputs):
    units, agreements, _, _ = inputs
    bad_ks = [*agreements, {**agreements[0], "ks": [3, 5]}]
    with pytest.raises(ValueError, match="configured k"):
        matched_population(list(D), units, bad_ks)
    bad_d = [*agreements, {**agreements[0], "n_features": 49,
                           "k_eligible": {"3": True, "5": True, "10": True}}]
    with pytest.raises(ValueError, match="feature counts disagree"):
        matched_population(list(D), units, bad_d)
    bad_flag = [{**a, "k_eligible": {"3": True, "5": True, "10": True}}
                if a["dataset_key"] == "C1" else a for a in agreements]
    with pytest.raises(ValueError, match="recorded k eligibility"):
        matched_population(list(D), units, bad_flag)


def test_partial_experiment_dataset_without_runs_is_excluded_with_reason(inputs):
    units, agreements, _, _ = inputs
    pop, _ = matched_population(list(D), units,
                                [a for a in agreements if a["dataset_key"] != "D1"])
    d1 = pop.set_index("dataset_key").loc["D1"]
    assert not d1.matched and d1.reason.startswith("unknown d: no available run")


def test_matched_estimates_restrict_before_aggregation(inputs):
    units, agreements, run_est, ae = inputs
    pop, ks = matched_population(list(D), units, agreements)
    res = k_matched_analysis(run_est, pop, ks, ae, SPEC_KEYS, NON_CORRELATION)
    s = res["summary"].set_index("k")
    assert set(res["summary"].variant) == {"overall"}  # only specifications compared across k

    def ds_mean(ds, k):
        v = [_value(ds, k, sd) for sd in (0, 1)]
        v = [x for x in v if np.isfinite(x)]
        return np.mean(v) if v else np.nan

    def expected(k):
        fam = {"A": ["A1"], "B": ["B1", "B2", "B3"], "D": ["D1"]}  # A2 and C1 excluded
        means = []
        for members in fam.values():
            dm = [ds_mean(x, k) for x in members]
            dm = [x for x in dm if np.isfinite(x)]
            if dm:
                means.append(np.mean(dm))  # equal dataset weights within the family
        return np.mean(means)  # equal family weights

    for k in KS:
        assert s.loc[k, "mean"] == pytest.approx(expected(k), abs=1e-12)
    # family A uses A1 only, also at k = 3 and 5 where A2 is eligible
    fa = res["families"]
    a3 = fa[(fa.family == "A") & (fa.metric == "fa_k3")].iloc[0]
    assert a3["mean"] == pytest.approx(ds_mean("A1", 3)) and a3["n_planned"] == 1
    # coverage
    assert (s.n_datasets_planned == 7).all() and (s.n_datasets_matched == 5).all()
    assert (s.n_families_planned == 4).all() and (s.n_families_matched == 3).all()
    assert s.loc[3, "n_datasets_defined"] == 5 and s.loc[10, "n_datasets_defined"] == 4
    assert s.loc[10, "n_families_defined"] == 3  # B still defined through B1, B2
    assert s.loc[5, "n_runs_planned"] == 10 and s.loc[5, "n_runs_defined"] == 9
    assert "B3 (undefined: n < 10: 2)" in s.loc[10, "undefined_datasets"]
    assert s.loc[10, "datasets_missing_vs_other_k"] == "B3"
    assert s.loc[3, "datasets_missing_vs_other_k"] == ""
    assert s["contributors_differ_across_k"].all()
    assert s.loc[3, "contributing_datasets"] == "A1;B1;B2;B3;D1"
    # the all-eligible analysis is reported alongside, unchanged
    assert (s.all_eligible_mean == 0.123).all()
    assert s.loc[10, "all_eligible_n_families_defined"] == 3
    # sensitivity only: no tests, no p-values
    assert not [c for c in res["summary"].columns if "p" in c.split("_") or "test" in c]
    assert res["summary"]["class"].str.contains("no tests").all()


def test_compared_specs_keeps_only_specifications_with_several_k(inputs):
    *_, run_est, _ = inputs
    c = compared_specs(run_est, SPEC_KEYS)
    assert set(c.variant) == {"overall"} and set(c.k) == set(KS)


def test_k_without_estimates_is_reported_not_dropped(inputs):
    units, agreements, run_est, ae = inputs
    pop, ks = matched_population(list(D), units, agreements)
    no10 = run_est[~((run_est.metric == "fa_k10") & run_est.dataset_key.isin(["A1", "B1",
                                                                               "B2", "B3",
                                                                               "D1"]))]
    s = k_matched_analysis(no10, pop, ks, ae, SPEC_KEYS, NON_CORRELATION)["summary"]
    row = s[s.k == 10].iloc[0]
    assert row.status == "not computed: no run-level estimates at this k"
    assert row.n_datasets_with_estimates == 0 and np.isnan(row["mean"])


def test_no_matched_dataset_gives_empty_tables_and_reasons(inputs):
    units, agreements, run_est, ae = inputs
    small = [{**a, "n_features": 8, "k_eligible": {"3": True, "5": True, "10": False}}
             for a in agreements]
    pop, ks = matched_population(list(D), units, small)
    assert not pop.matched.any()
    res = k_matched_analysis(run_est, pop, ks, ae, SPEC_KEYS, NON_CORRELATION)
    assert len(res["datasets"]) == 0 and len(res["families"]) == 0
    s = res["summary"]
    assert (s.n_datasets_matched == 0).all() and s["mean"].isna().all()
    assert (s.status == "not computed: no run-level estimates at this k").all()


def test_no_specification_compared_across_k_gives_an_empty_summary(inputs):
    units, agreements, run_est, ae = inputs
    only3 = run_est[run_est.metric == "fa_k3"]
    pop, ks = matched_population(list(D), units, agreements)
    s = k_matched_analysis(only3, pop, ks, ae, SPEC_KEYS, NON_CORRELATION)["summary"]
    assert len(s) == 0 and {"base", "k", "mean", "status"} <= set(s.columns)
