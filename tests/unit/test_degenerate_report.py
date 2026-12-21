"""Degenerate-vector report (SAP v2.0 §3.3; ADR-017 F4): the five vector statuses, zero-valued
features, counts, percentages, denominators, every grouping level and the unique-instance
views, independently of agreement eligibility."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from farel.agreement.experiment import GROUPINGS, confidence_bin, degenerate_report
from farel.agreement.vectors import STATUS_NAMES, vector_diagnostics

# one vector per status, plus valid vectors with zero-valued features
VECTORS = {
    "valid": [0.3, -1.2, 0.7, 2.0],
    "valid_with_zeros": [0.0, 1.5, 0.0, -0.4],
    "non_finite": [np.nan, 1.0, 2.0, 3.0],
    "all_zero": [0.0, 0.0, 0.0, 0.0],
    "constant_nonzero": [0.5, 0.5, 0.5, 0.5],
    "constant_magnitude": [0.5, -0.5, 0.5, -0.5],
}


def test_five_statuses_and_zero_valued_features():
    dg = vector_diagnostics(np.array(list(VECTORS.values())), ks=(3,))
    names = [STATUS_NAMES[int(s)] for s in dg["vector_status"]]
    assert names == ["valid", "valid", "non_finite", "all_zero", "constant_nonzero",
                     "constant_magnitude"]
    assert list(dg["n_zero"]) == [0, 2, 0, 4, 0, 0]  # zeros counted, vector still valid


def _table() -> pd.DataFrame:
    """Two runs x two methods x three instances x two steps, with known statuses."""
    rows = []
    statuses = {  # (run, method, instance, step) -> status code
        ("r0", "saliency", 0, 1): 2, ("r0", "saliency", 0, 2): 2,  # same instance twice
        ("r0", "lime", 1, 1): 1, ("r1", "saliency", 2, 2): 3, ("r1", "lime", 0, 1): 4}
    for run, ds, seed in (("r0", "dsA", 0), ("r1", "dsB", 1)):
        for method in ("saliency", "lime"):
            for inst in range(3):
                for step in (1, 2):
                    z = [-3.0, 0.5, 12.0][inst]
                    code = statuses.get((run, method, inst, step), 0)
                    rows.append({"run_id": run, "dataset_key": ds, "model": "mlp", "seed": seed,
                                 "target": "logit", "method": method, "_instance_id": inst,
                                 "step": step, "regime": "early" if step == 1 else "late",
                                 "vector_status": code, "status_name": STATUS_NAMES[code],
                                 "logit": z, "abs_logit": abs(z), "y": inst % 2,
                                 "correct_p0_5": (z >= 0) == (inst % 2 == 1),
                                 "predicted_class": int(z >= 0)})
    df = pd.DataFrame(rows)
    df["confidence_bin"] = confidence_bin(df["abs_logit"].to_numpy())
    return df


def test_counts_percentages_and_denominators_for_every_grouping():
    v = _table()
    rep = degenerate_report(v)
    obs = rep["observations"]
    assert set(obs.grouping) == set(GROUPINGS)
    for g in GROUPINGS:  # every grouping covers every vector exactly once, per status
        o = obs[obs.grouping == g]
        assert set(o.status) == set(STATUS_NAMES.values())
        den = o.groupby("value").denominator.first()
        assert den.sum() == len(v)
        assert (o.groupby("value")["count"].sum() == den).all()
        assert o["percent"].to_numpy() == pytest.approx(
            (100.0 * o["count"] / o["denominator"]).to_numpy(), nan_ok=True)
        # empty categories (e.g. a confidence bin without vectors): denominator 0, percent NaN
        assert o.loc[o.denominator == 0, "percent"].isna().all()
    m = obs[(obs.grouping == "method") & (obs.value == "saliency")].set_index("status")
    assert m.loc["all_zero", "count"] == 2 and m.loc["constant_nonzero", "count"] == 1
    assert m.loc["valid", "denominator"] == 12
    assert m.loc["all_zero", "percent"] == pytest.approx(100 * 2 / 12)
    st = obs[(obs.grouping == "step") & (obs.value == "1")].set_index("status")
    assert st.loc["non_finite", "count"] == 1 and st.loc["constant_magnitude", "count"] == 1
    assert rep["by_method"].equals(obs[obs.grouping == "method"].reset_index(drop=True))


def test_unique_instances_and_any_method_views():
    rep = degenerate_report(_table())
    u = rep["unique_instances"]
    r0s = u[(u.run_id == "r0") & (u.method == "saliency")].iloc[0]
    assert r0s.n_instances == 3 and r0s.n_affected == 1  # instance 0 counted once
    assert r0s.percent == pytest.approx(100 / 3)
    anym = u[u.method == "any"].set_index("run_id")
    assert anym.loc["r0", "n_affected"] == 2 and anym.loc["r1", "n_affected"] == 2
    assert (anym.n_instances == 3).all()


def test_report_is_independent_of_agreement_eligibility():
    """Vectors are counted whatever their agreement eligibility: the report takes no agreement
    input, and every non-valid vector (which makes its pairs undefined) is in a denominator."""
    v = _table()
    rep = degenerate_report(v)
    o = rep["observations"]
    method = o[o.grouping == "method"]
    assert method["count"].sum() == len(v)
    non_valid = method[method.status != "valid"]["count"].sum()
    assert non_valid == int((v.vector_status != 0).sum()) == 5
