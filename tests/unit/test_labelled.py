"""ADR-017: uniform labelled-checkpoint sensitivities (F1), correctness thresholds (F2),
coverage categories, fixed probability bins (F3), family-level reasons (F7) and classes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from farel.analysis.classes import classify
from farel.analysis.inference import family_inference, hierarchy
from farel.analysis.labelled import (
    CATEGORIES,
    THRESHOLDS,
    assign_bins,
    bin_edges,
    bin_label,
    label_steps,
    labelled_coverage,
    labelled_run_rows,
    local_and_correctness,
    probability_bins,
)
from farel.analysis.stage import SPEC_KEYS, families_without_estimates

METRICS = ["fa_k3", "fa_k5"]
STEPS = [0, 1, 2, 3, 4]
KEYS = {"run_id": "r0", "target": "logit"}


def _insts(n: int = 160, seed: int = 0, drop: tuple[str, ...] = ()) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for step in STEPS:
        y = (np.arange(n) % 2).astype(int)
        z = rng.normal(0, 3, n)
        df = pd.DataFrame({"step": step, "_instance_id": np.arange(n), "y": y, "logit": z,
                           "abs_logit": np.abs(z), "true_class_logit": np.where(y == 1, z, -z),
                           "flagged": rng.random(n) < 0.05})
        for m in METRICS:
            df[f"{m}__cc"] = np.where(rng.random(n) < 0.1, np.nan, rng.random(n))
            df[f"{m}__ap"] = rng.random(n)
        p1 = 1 / (1 + np.exp(-z))
        df["correct_p0_5"] = (z >= 0) == (y == 1)
        df["correct_val_balacc"] = (z >= 0.3) == (y == 1)
        df["correct_train_prior"] = (z >= -0.2) == (y == 1)
        df["p1"], df["confidence"] = p1, np.maximum(p1, 1 - p1)
        df["p_true"] = np.where(y == 1, p1, 1 - p1)
        p1t = 1 / (1 + np.exp(-z / 2))
        df["p1_ts"], df["confidence_ts"] = p1t, np.maximum(p1t, 1 - p1t)
        df["p_true_ts"] = np.where(y == 1, p1t, 1 - p1t)
        parts.append(df)
    return pd.concat(parts, ignore_index=True).drop(columns=list(drop))


DISTINCT = {"primary": 2, "min_val_loss": 3, "max_val_roc_auc": 4, "final": 4}
COINCIDING = {"primary": 3, "min_val_loss": 3, "max_val_roc_auc": 3, "final": 4}


# --------------------------------------------------------------------------- F1, F2


@pytest.mark.parametrize("labelled", [DISTINCT, COINCIDING], ids=["distinct", "coinciding"])
def test_every_policy_metric_and_threshold_at_every_labelled_step(labelled):
    local, corr = local_and_correctness(_insts(), METRICS, STEPS, labelled, 10, 30, KEYS)
    lab = set(label_steps(labelled))
    for policy in ("available_pairs", "flag_excluded"):
        got = set(local.loc[local.policy == policy, "step"])
        assert got == lab  # every labelled step, never the other checkpoints
    assert set(local.loc[local.policy == "complete_case", "step"]) == set(STEPS)
    for m in METRICS:
        c = corr[corr.metric == m]
        assert set(c.loc[c.threshold != "p0_5", "step"]) == lab
        expected = set(STEPS) if m == "fa_k3" else lab  # FA@3 at 0.5 stays at every step
        assert set(c.loc[c.threshold == "p0_5", "step"]) == expected
    # one computation per distinct step: no duplicated rows for coinciding labels
    k = ["step", "metric", "policy", "predictor", "estimator"]
    assert not local.duplicated(k).any()
    assert not corr.duplicated(["step", "metric", "threshold", "estimator"]).any()


def test_coinciding_labels_share_values_and_are_reported_separately():
    local, corr = local_and_correctness(_insts(), METRICS, STEPS, COINCIDING, 10, 30, KEYS)
    rows = pd.DataFrame(labelled_run_rows(local, corr, COINCIDING))
    assert set(rows.checkpoint) == set(COINCIDING)
    key = ["analysis", "metric", "policy", "variant", "estimator", "predictor", "measure"]
    rows = rows.fillna({"variant": "", "predictor": "", "measure": ""})
    a = rows[rows.checkpoint == "primary"].set_index(key).sort_index()
    for lab in ("min_val_loss", "max_val_roc_auc"):
        b = rows[rows.checkpoint == lab].set_index(key).sort_index()
        assert a.index.equals(b.index)
        assert np.array_equal(a.value.to_numpy(), b.value.to_numpy(), equal_nan=True)
    assert set(rows.loc[rows.analysis == "correctness", "variant"]) == set(THRESHOLDS.values())


def test_thresholds_recompute_correctness_independently():
    ins = _insts()
    _local, corr = local_and_correctness(ins, ["fa_k3"], STEPS, DISTINCT, 10, 30, KEYS)
    g = ins[(ins.step == 2)]
    for thr in THRESHOLDS:
        c = corr[(corr.step == 2) & (corr.threshold == thr)].set_index("estimator")
        ok = np.isfinite(g.fa_k3__cc)
        corr_ = g[f"correct_{thr}"].to_numpy(bool)
        for k in (0, 1):
            n_c = int((ok & corr_ & (g.y == k)).sum())
            assert c.loc[f"class{k}", "n_correct"] == n_c
    assert set(corr.threshold) == set(THRESHOLDS)


def test_threshold_not_recorded_is_skipped_and_reported_not_applicable():
    ins = _insts(drop=("correct_train_prior",))
    local, corr = local_and_correctness(ins, METRICS, STEPS, DISTINCT, 10, 30, KEYS)
    assert "train_prior" not in set(corr.threshold)
    rows = pd.DataFrame(labelled_run_rows(local, corr, DISTINCT)).fillna(
        {"variant": "", "predictor": "", "measure": ""})
    cov = labelled_coverage(rows, METRICS, (3, 5, 10), 8, ["p0_5", "val_balacc"], KEYS)
    na = cov[cov.category == "not_applicable"]
    assert len(na) and (na.variant == "threshold:train_prior").all()
    assert set(cov.category) <= set(CATEGORIES)


def test_coverage_categories_including_ineligible_and_uncomputed():
    local, corr = local_and_correctness(_insts(), METRICS, STEPS, DISTINCT, 10, 30, KEYS)
    rows = pd.DataFrame(labelled_run_rows(local, corr, DISTINCT)).fillna(
        {"variant": "", "predictor": "", "measure": ""})
    cov = labelled_coverage(rows, METRICS, (3, 5, 10), 8, list(THRESHOLDS), KEYS)
    assert (cov.loc[cov.metric == "fa_k10", "category"] == "ineligible").all()
    assert set(cov.loc[cov.metric != "fa_k10", "category"]) <= {"defined", "undefined"}
    n_per_label = len(cov) // 4
    assert (cov.groupby("checkpoint").size() == n_per_label).all()
    # an expected estimand that is absent is flagged, never silently missing
    drop = (rows.checkpoint == "final") & (rows.policy == "flag_excluded")
    cov2 = labelled_coverage(rows[~drop], METRICS, (3, 5, 10), 8, list(THRESHOLDS), KEYS)
    unc = cov2[cov2.category == "uncomputed"]
    assert len(unc) and set(unc.checkpoint) == {"final"} and set(unc.policy) == {"flag_excluded"}


# --------------------------------------------------------------------------- F3 bins


def test_bin_edges_are_exact_decimals():
    assert list(bin_edges("confidence")) == [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    assert list(bin_edges("p1")) == [j / 10 for j in range(11)]
    assert bin_edges("p_true")[3] == 0.3  # not 0.30000000000000004
    assert bin_label("confidence", 4) == "[0.9, 1.0]" and bin_label("p1", 0) == "[0.0, 0.1)"


@pytest.mark.parametrize(("q", "p", "j"), [
    ("p1", 0.0, 0), ("p1", 0.1, 1), ("p1", 0.3, 3), ("p1", 0.5, 5), ("p1", 0.7, 7),
    ("p1", np.nextafter(0.5, 0), 4), ("p1", 0.9999999999999999, 9), ("p1", 1.0, 9),
    ("p_true", 0.0, 0), ("p_true", 1.0, 9), ("p_true", 0.6, 6),
    ("confidence", 0.5, 0), ("confidence", 0.6, 1), ("confidence", np.nextafter(0.6, 0), 0),
    ("confidence", 0.9, 4), ("confidence", 1.0, 4)])
def test_left_closed_bins_with_one_in_the_final_bin(q, p, j):
    assert int(assign_bins(np.array([p]), q)[0]) == j


@pytest.mark.parametrize(("q", "p"), [("p1", -1e-12), ("p1", 1 + 1e-12), ("p1", np.nan),
                                      ("confidence", 0.4999999), ("p_true", np.inf)])
def test_values_outside_the_range_are_errors(q, p):
    with pytest.raises(ValueError):
        assign_bins(np.array([0.5, p]), q)


def test_probability_bins_counts_classes_and_identical_eligible_instances():
    ins = _insts()
    pb = probability_bins(ins, DISTINCT, KEYS)
    assert set(pb.step) == set(label_steps(DISTINCT))
    assert set(pb.loc[pb.step == 4, "checkpoints"]) == {"max_val_roc_auc+final"}
    for (_step, _scale, q), g in pb.groupby(["step", "scale", "quantity"]):
        assert len(g) == (5 if q == "confidence" else 10)
        assert g.n.sum() == g.n_state.iloc[0]  # every instance in exactly one bin
        assert g.n_defined.sum() == g.n_defined_state.iloc[0]
        assert (g.n_class0 + g.n_class1 == g.n).all()
        assert g.pct_instances.sum() == pytest.approx(100.0)
        assert ((g.status == "empty") == (g.n == 0)).all()
    # raw and temperature-scaled: same eligible instances, only the bins change
    s = pb.groupby(["step", "quantity", "scale"]).n_defined.sum().unstack()
    assert (s["raw"] == s["temperature_scaled"]).all()
    g = ins[ins.step == 2]
    v = g.loc[(g.confidence >= 0.9) & np.isfinite(g.fa_k3__cc), "fa_k3__cc"]
    row = pb[(pb.step == 2) & (pb.scale == "raw") & (pb.quantity == "confidence")
             & (pb.bin == 4)].iloc[0]
    assert row["mean"] == pytest.approx(v.mean()) and row.n_defined == len(v)
    assert row.iqr == pytest.approx(np.quantile(v, 0.75) - np.quantile(v, 0.25))


def test_missing_temperature_scaling_is_reported_not_available():
    pb = probability_bins(_insts(drop=("p1_ts", "confidence_ts", "p_true_ts")), DISTINCT, KEYS)
    ts = pb[pb.scale == "temperature_scaled"]
    assert ts.status.str.startswith("not available").all() and ts["n"].isna().all()


# --------------------------------------------------------------------------- F7


def _runs(values: dict[str, list[float]], fam: dict[str, str]) -> pd.DataFrame:
    spec = {k: "" for k in SPEC_KEYS} | {"model": "mlp", "target": "logit",
                                         "analysis": "trajectory", "metric": "fa_k10"}
    rows = []
    for ds, vs in values.items():
        for i, v in enumerate(vs):
            rows.append({**spec, "dataset_key": ds, "family": fam[ds], "origin": "empirical",
                         "run_id": f"{ds}-{i}", "value": v, "perfect": False,
                         "status": "ok" if np.isfinite(v) else "undefined: n < 10"})
    return pd.DataFrame(rows)


def test_family_level_eligibility_and_reasons():
    fam = {"A1": "A", "A2": "A", "B1": "B"}
    h = hierarchy(_runs({"A1": [0.2, np.nan], "A2": [np.nan], "B1": [np.nan, np.nan]}, fam),
                  SPEC_KEYS, "value")
    f = h["families"].set_index("family")
    assert f.loc["A", "eligibility"] == "eligible"
    assert f.loc["A", "exclusion_reasons"] == "A2 (undefined: n < 10: 1)"
    assert f.loc["B", "eligibility"] == "ineligible: no defined dataset"
    assert f.loc["B", "exclusion_reasons"] == "B1 (undefined: n < 10: 2)"
    d = h["datasets"].set_index("dataset_key")  # dataset-level reasons and counts kept
    assert d.loc["A1", "n_eligible"] == 1 and d.loc["A1", "n_excluded"] == 1
    fi = family_inference(h["families"], n_boot=0)
    assert fi["ineligible_families"] == "B"
    assert fi["ineligible_family_reasons"] == "B: B1 (undefined: n < 10: 2)"


def test_families_without_any_estimate_get_structural_reasons():
    fam = {"A1": "A", "B1": "B"}
    h = hierarchy(_runs({"A1": [0.2]}, fam), SPEC_KEYS, "value")
    inf = pd.DataFrame([{**{k: h["families"].iloc[0][k] for k in SPEC_KEYS}}])
    planned = pd.DataFrame({"family": ["A", "B", "C"], "d": [50, 8, np.nan]},
                           index=pd.Index(["A1", "B1", "C1"], name="dataset_key"))
    out = families_without_estimates(inf, h["families"], planned)
    assert out.n_families_experiment.iloc[0] == 3
    assert out.families_without_estimates.iloc[0] == (
        "B (k_ineligible: k >= d for every dataset); "
        "C (no available run (partial experiment))")


# --------------------------------------------------------------------------- classes


def test_classes_of_the_new_specifications():
    base = {k: "" for k in SPEC_KEYS} | {"model": "mlp", "target": "logit", "metric": "fa_k3",
                                         "policy": "complete_case", "checkpoint": "primary"}
    thr = classify({**base, "analysis": "correctness", "variant": "threshold:val_balacc",
                    "estimator": "eligible_classes", "measure": "mean_diff"}, {}, SPEC_KEYS)
    assert thr["class"] == "sensitivity" and "threshold val_balacc" in thr["class_tags"]
    raw = classify({**base, "analysis": "probability_bin", "variant": "raw",
                    "estimator": "bin_mean", "predictor": "confidence"}, {}, SPEC_KEYS)
    assert raw["class"] == "complementary"
    ts = classify({**base, "analysis": "probability_bin", "variant": "temperature_scaled",
                   "estimator": "bin_mean", "predictor": "confidence"}, {}, SPEC_KEYS)
    assert ts["class"] == "sensitivity" and "temperature scaling" in ts["class_tags"]
