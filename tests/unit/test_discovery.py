"""Dedup, eligibility and inventory building with an offline fake provider."""

from __future__ import annotations

import json
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from farel.data.dedup import DatasetRecord, data_fingerprint, find_related, normalize_name
from farel.data.discovery import (
    DiscoveryConfig,
    SourceEntry,
    build_inventory,
    run_data_checks,
    summarise_feature_metadata,
    write_inventory_report,
)
from farel.data.eligibility import tier1_reasons, tier2_reasons
from farel.data.feature_types import FeatureOverrides
from farel.data.specs import EligibilityCriteria, FeatureTypingConfig

# --------------------------------------------------------------------------- dedup


def test_normalize_name():
    assert normalize_name("credit-g") == normalize_name("credit_g") == "creditg"
    assert normalize_name("phoneme_v2") == "phoneme"
    assert normalize_name("Higgs2") == "higgs"


def test_fingerprint_invariant_to_row_column_order_and_int_float():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.integers(0, 5, 50), "b": rng.normal(size=50)})
    y = rng.integers(0, 2, 50)
    perm = rng.permutation(50)
    X2 = X.iloc[perm][["b", "a"]].reset_index(drop=True)
    X2["a"] = X2["a"].astype(float)
    assert data_fingerprint(X, y) == data_fingerprint(X2, y[perm])
    X3 = X.copy()
    X3.loc[0, "b"] += 1e-3
    assert data_fingerprint(X3, y) != data_fingerprint(X, y)


def test_find_related_groups_duplicates_and_keeps_distinct_apart():
    recs = [
        DatasetRecord("openml-1", "phoneme", 5404, 5, (1586, 3818), frozenset("abcde")),
        DatasetRecord("openml-2", "phoneme", 3172, 5, (1586, 1586), frozenset("abcde")),
        DatasetRecord("openml-3", "magic", 100, 10, (40, 60), frozenset("0123456789"),
                      data_hash="h1"),
        DatasetRecord("openml-4", "MagicTelescope", 100, 9, (40, 60),
                      frozenset("012345678"), data_hash="h2"),
        DatasetRecord("openml-5", "unrelated", 77, 3, (7, 70), frozenset("xyz")),
        DatasetRecord("openml-6", "copy", 77, 3, (7, 70), frozenset("uvw"), data_hash="h9"),
        DatasetRecord("openml-7", "copy2", 77, 3, (7, 70), frozenset("rst"), data_hash="h9"),
    ]
    pairs, groups = find_related(recs)
    gid = dict(zip(groups.key, groups.group_id, strict=True))
    assert gid["openml-1"] == gid["openml-2"]       # same name + same features
    assert gid["openml-3"] == gid["openml-4"]       # feature overlap 0.9
    assert gid["openml-6"] == gid["openml-7"]       # identical data
    assert "openml-5" not in gid                   # shape+target counts alone do not link
    assert len({gid["openml-1"], gid["openml-3"], gid["openml-6"]}) == 3
    reasons = pairs.set_index(["key_a", "key_b"]).reasons.to_dict()
    assert "identical_data" in reasons[("openml-6", "openml-7")]
    assert reasons[("openml-3", "openml-4")].startswith("high_feature_overlap")


# --------------------------------------------------------------------------- eligibility


def test_tier1_reasons():
    c = EligibilityCriteria(min_instances=100)
    assert tier1_reasons({"status": "active", "task_types": ["Supervised Classification"],
                          "n_classes": 2, "n_instances": 500}, c) == []
    r = tier1_reasons({"status": "deactivated", "task_types": ["Supervised Regression"],
                       "n_classes": 3, "target_is_default": True, "n_instances": 50}, c)
    assert r == ["status_not_allowed:deactivated", "not_classification_task:Supervised Regression",
                 "not_binary_target:3_classes", "too_few_instances:50"]
    # class count only trusted for the default target
    assert tier1_reasons({"n_classes": 3, "target_is_default": None}, c) == []


def test_tier2_reasons_from_feature_metadata():
    meta = {
        "default_target": "class", "row_id_attribute": "id", "ignore_attributes": ["junk"],
        "features": [
            {"name": "id", "data_type": "numeric", "n_missing": 0, "nominal_values": None},
            {"name": "junk", "data_type": "nominal", "n_missing": 0, "nominal_values": ["a"]},
            {"name": "x", "data_type": "numeric", "n_missing": 10, "nominal_values": None},
            {"name": "c", "data_type": "nominal", "n_missing": 0, "nominal_values": ["p", "q"]},
            {"name": "class", "data_type": "nominal", "n_missing": 0,
             "nominal_values": ["0", "1", "2"]},
        ],
    }
    s = summarise_feature_metadata(meta, None, 100)
    assert s["n_predictors"] == 2 and s["nominal_predictors"] == ["c"]
    assert s["target_n_classes"] == 3 and s["target_is_default"]
    assert s["predictor_missing_rate"] == pytest.approx(10 / 200)
    reasons = tier2_reasons(s, EligibilityCriteria(max_missing_rate=0.01))
    assert reasons == ["not_binary_target:3_classes", "categorical_predictors:1",
                       "missing_rate_above_max:0.050"]
    assert summarise_feature_metadata(meta, "nope", 100) == {"error": "target_not_found:nope"}


# --------------------------------------------------------------------------- inventory


class FakeProvider:
    """Three collections overlapping on dataset 1; dataset 3 has a categorical."""

    suites: ClassVar[dict[int, list[int]]] = {99: [11, 12], 337: [11, 13]}
    task_table = pd.DataFrame({
        "task_id": [11, 12, 13, 14],
        "data_id": [1, 2, 3, 4],
        "task_type": ["Supervised Classification"] * 3 + ["Supervised Regression"],
        "target": ["class"] * 4,
    })
    meta = pd.DataFrame({
        "data_id": [1, 2, 3, 4, 5],
        "name": ["alpha", "beta", "gamma", "delta", "alpha"],
        "version": [1, 1, 1, 1, 2],
        "status": ["active"] * 5,
        "n_instances": [200, 300, 400, 500, 200],
        "n_features_total": [4, 4, 4, 4, 4],
        "n_classes": [2, 3, 2, 0, 2],
        "minority_size": [80, 50, 100, np.nan, 80],
        "majority_size": [120, 150, 300, np.nan, 120],
        "n_missing_values": [0, 0, 0, 0, 0],
    })

    def suite_task_ids(self, suite_id):
        return self.suites[suite_id]

    def tasks(self, task_ids):
        return self.task_table[self.task_table.task_id.isin(task_ids)].reset_index(drop=True)

    def datasets(self, data_ids):
        return self.meta[self.meta.data_id.isin(data_ids)].reset_index(drop=True)

    def dataset_features(self, data_id):
        nominal = ["p", "q"]
        feats = [{"name": n, "data_type": "numeric", "n_missing": 0, "nominal_values": None}
                 for n in ("f1", "f2", "f3")]
        if data_id == 3:
            feats[2] = {"name": "f3", "data_type": "nominal", "n_missing": 0,
                        "nominal_values": nominal}
        n_cls = 3 if data_id == 2 else 2
        feats.append({"name": "class", "data_type": "nominal", "n_missing": 0,
                      "nominal_values": [str(i) for i in range(n_cls)]})
        return {"default_target": "class", "row_id_attribute": None, "ignore_attributes": [],
                "features": feats}


def _config(tmp_path):
    task_file = tmp_path / "list.yaml"
    task_file.write_text("commit: abc123\nentries:\n  - {task_id: 11}\n  - {task_id: 999}\n")
    return DiscoveryConfig(sources=(
        SourceEntry(label="cc18", kind="openml_suite", ids=(99,)),
        SourceEntry(label="grinsztajn", kind="openml_suite", ids=(337,)),
        SourceEntry(label="tz", kind="task_list_file", path=str(task_file)),
        SourceEntry(label="extra", kind="openml_task", ids=(14,)),
        SourceEntry(label="byid", kind="openml_dataset", ids=(5,)),
    ))


def test_build_inventory_merges_provenance_and_reports_every_candidate(tmp_path):
    result = build_inventory(_config(tmp_path), FakeProvider(), tmp_path)
    inv = result["inventory"].set_index("dataset_key", drop=False)

    assert set(inv.loc["openml-1", "source_labels"].split(";")) == {"cc18", "grinsztajn", "tz"}
    assert inv.loc["openml-1", "n_source_collections"] == 3
    assert inv.loc["openml-1", "eligibility"] == "pending_data_checks"
    assert "not_binary_target:3_classes" in inv.loc["openml-2", "reasons"]
    assert "categorical_predictors:1" in inv.loc["openml-3", "reasons"]
    assert "not_classification_task" in inv.loc["openml-4", "reasons"]
    assert inv.loc["openml-5", "eligibility"] == "pending_data_checks"

    unresolved = result["inventory"][result["inventory"].dataset_key.isna()]
    assert unresolved.task_ids.tolist() == ["999"] and unresolved.reasons.tolist() == [
        "task_not_found"]
    # every excluded row has a reason
    excl = result["inventory"][result["inventory"].eligibility == "excluded"]
    assert (excl.reasons.str.len() > 0).all()
    # dataset 1 and its version 2 (dataset 5) are reported as related, not resolved
    groups = result["related_groups"]
    g = dict(zip(groups.key, groups.group_id, strict=True))
    assert g["openml-1"] == g["openml-5"]
    assert inv.loc["openml-1", "duplicate_group"] == g["openml-1"]

    out = write_inventory_report(result, tmp_path / "report")
    assert (out / "inventory.csv").is_file() and (out / "SUMMARY.md").is_file()


def test_run_data_checks_tier3(tmp_path):
    result = build_inventory(_config(tmp_path), FakeProvider(), tmp_path)
    rng = np.random.default_rng(0)

    def load(data_id, target):
        X = pd.DataFrame({"f1": rng.normal(size=60), "f2": rng.normal(size=60),
                          "f3": rng.normal(size=60)})
        if data_id == 5:
            X["f3"] = rng.integers(1, 5, size=60)  # possible integer-coded categorical
        y = pd.Series(rng.choice(["a", "b"], size=60))
        return X, y, {c: "numeric" for c in X.columns}

    out = run_data_checks(result, load, EligibilityCriteria(), FeatureTypingConfig(),
                          FeatureOverrides())
    inv = out["inventory"].set_index("dataset_key")
    assert inv.loc["openml-1", "eligibility"] == "eligible"
    assert inv.loc["openml-5", "eligibility"] == "pending_review"
    assert "review_feature:f3:integer_low_cardinality" in inv.loc["openml-5", "review_notes"]
    assert inv.loc["openml-1", "checks_completed"] == "tier1;tier2;tier3"
    assert inv.loc["openml-2", "eligibility"] == "excluded"  # untouched
    assert isinstance(inv.loc["openml-1", "data_hash"], str)


def test_inventory_applies_unresolved_dataset_rules(tmp_path):
    from farel.data.rules import DatasetRule, DatasetRules, UnresolvedConvention

    rules = DatasetRules(rules_version=1, rules=(DatasetRule(
        dataset_key="openml-1",
        unresolved_conventions=(UnresolvedConvention(description="zeros as missing?",
                                                     evidence="undocumented"),)),))
    inv = build_inventory(_config(tmp_path), FakeProvider(), tmp_path, rules=rules)["inventory"]
    row = inv.set_index("dataset_key").loc["openml-1"]
    assert row.eligibility == "excluded"
    assert "unresolved_missing_value_convention" in row.reasons
    assert row.dataset_rule == "unresolved"


def test_inventory_tiers_funnel_sources_and_provenance(tmp_path):
    from farel.data.discovery import inventory_funnel, inventory_provenance

    config = _config(tmp_path)
    result = build_inventory(config, FakeProvider(), tmp_path)
    inv = result["inventory"].set_index("dataset_key", drop=False)
    assert inv.loc["openml-4", "excluded_at_tier"] == "tier1"   # regression task
    assert inv.loc["openml-2", "excluded_at_tier"] == "tier2"   # 3 classes (feature metadata)
    assert inv.loc["openml-3", "excluded_at_tier"] == "tier2"   # categorical predictor
    assert inv.loc["openml-1", "excluded_at_tier"] == ""
    assert inv.loc["openml-1", "n_numeric_predictors"] == 3
    assert inv.loc["openml-3", "n_nominal_predictors"] == 1
    assert inv.loc["openml-1", "minority_fraction"] == pytest.approx(0.4)

    funnel = inventory_funnel(result["inventory"]).set_index("stage")
    assert funnel.loc["candidates (unique datasets + unresolved tasks)", "remaining"] == 6
    assert funnel.loc["after resolution", "excluded"] == 1   # task 999
    assert funnel.loc["after review", "remaining"] == 2       # datasets 1 and 5

    sources = result["sources"].set_index("label")
    tz = json.loads(sources.loc["tz", "version_info"])
    assert tz["commit"] == "abc123" and len(tz["file_sha256"]) == 64 and tz["n_entries"] == 2

    prov = inventory_provenance(config, result, rules_version=3, tiers_run="tier1;tier2")
    assert prov["dataset_rules_version"] == 3 and prov["n_candidates"] == 6
    assert prov["discovery_config"]["sources"][0]["label"] == "cc18"
    out = write_inventory_report(result, tmp_path / "rep", prov)
    assert (out / "provenance.json").is_file() and (out / "funnel.csv").is_file()


def test_generic_feature_names_do_not_relate_datasets():
    from farel.data.dedup import has_generic_names

    assert has_generic_names(frozenset({"V1", "V2", "V3", "V4"}))
    assert has_generic_names(frozenset({"x001", "x002", "age"}))
    assert not has_generic_names(frozenset({"age", "income", "V1"}))
    recs = [
        DatasetRecord("openml-1", "banknote", 1372, 4, (610, 762), frozenset({"V1", "V2", "V3"})),
        DatasetRecord("openml-2", "blood", 748, 4, (178, 570), frozenset({"V1", "V2", "V3"})),
    ]
    pairs, groups = find_related(recs)
    assert pairs.empty and groups.empty


def test_run_data_checks_after_csv_roundtrip(tmp_path):
    result = build_inventory(_config(tmp_path), FakeProvider(), tmp_path)
    out = write_inventory_report(result, tmp_path / "rep")
    reloaded = {name: pd.read_csv(out / f"{name}.csv") for name in
                ("inventory", "references", "related_pairs", "related_groups")}
    rng = np.random.default_rng(1)

    def load(data_id, target):
        X = pd.DataFrame({"f1": rng.normal(size=40), "f2": rng.normal(size=40)})
        return X, pd.Series(rng.choice(["a", "b"], size=40)), {"f1": "numeric", "f2": "numeric"}

    checked = run_data_checks(reloaded, load, EligibilityCriteria(), FeatureTypingConfig(),
                              FeatureOverrides(), only_keys=["openml-1"])
    row = checked["inventory"].set_index("dataset_key").loc["openml-1"]
    assert row.eligibility == "eligible" and isinstance(row.data_hash, str)


def test_tier3_applies_rules_before_missingness_and_keeps_description_flags(tmp_path):
    from farel.data.rules import DatasetRule, DatasetRules, SentinelRule

    result = build_inventory(_config(tmp_path), FakeProvider(), tmp_path)
    inv = result["inventory"]
    inv.loc[inv.dataset_key == "openml-5", "review_notes"] = "review_provenance:temporal"
    rng = np.random.default_rng(3)

    def load(data_id, target):
        X = pd.DataFrame({"f1": rng.normal(size=400), "f2": rng.normal(size=400)})
        if data_id == 1:
            X.loc[:150, "f1"] = -999.0  # documented sentinel -> 38% of f1 missing
        y = pd.Series(np.where(np.arange(400) < 120, "a", "b"))
        return X, y, {"f1": "numeric", "f2": "numeric"}

    rules = DatasetRules(rules_version=1, rules=(DatasetRule(
        dataset_key="openml-1", missing_value_sentinels=(SentinelRule(
            features=("f1",), values=(-999.0,), source="codebook"),)),))
    criteria = EligibilityCriteria(max_missing_rate=0.1, min_minority_instances=150)
    out = run_data_checks(result, load, criteria, FeatureTypingConfig(), FeatureOverrides(),
                          rules=rules)["inventory"].set_index("dataset_key")
    r1 = out.loc["openml-1"]
    assert r1.eligibility == "excluded"
    assert "missing_rate_above_max" in r1.reasons
    assert "too_few_minority_instances:120<150" in r1.reasons
    assert r1.missing_rate_effective == pytest.approx(151 / 800)
    r5 = out.loc["openml-5"]
    assert "review_provenance:temporal" in r5.review_notes
    assert r5.positive_label == "a" and r5.positive_rule == "minority"


def test_shape_and_target_alone_do_not_link_datasets():
    recs = [DatasetRecord(f"openml-{i}", f"subsample_{i}_of_something_{i * 7}", 2000, 10,
                          (1000, 1000), frozenset({f"feat{i}_{k}a" for k in range(10)}))
            for i in range(1, 6)]
    pairs, groups = find_related(recs)
    assert pairs.empty and groups.empty


def test_fingerprint_handles_names_colliding_after_normalisation():
    X = pd.DataFrame({"saldo_var3_3": [1.0, 2.0], "saldo_var33": [3.0, 4.0], "Other": [0, 1]})
    fp = data_fingerprint(X, [0, 1])
    assert fp == data_fingerprint(X[["Other", "saldo_var33", "saldo_var3_3"]], [0, 1])
    swapped = X.rename(columns={"saldo_var3_3": "saldo_var33", "saldo_var33": "saldo_var3_3"})
    assert data_fingerprint(swapped, [0, 1]) != fp


def test_tier3_records_failed_checks_without_aborting(tmp_path):
    result = build_inventory(_config(tmp_path), FakeProvider(), tmp_path)

    def load(data_id, target):
        if data_id == 1:
            return pd.DataFrame({"f1": [1.0]}), pd.Series(["a", "b"]), {"f1": "numeric"}  # broken
        if data_id == 5:
            raise OSError("truncated download")
        X = pd.DataFrame({"f1": np.arange(300.0), "f2": np.arange(300.0) % 7})
        return X, pd.Series(np.where(np.arange(300) < 160, "a", "b")), {"f1": "numeric",
                                                                       "f2": "numeric"}

    out = run_data_checks(result, load, EligibilityCriteria(), FeatureTypingConfig(),
                          FeatureOverrides())["inventory"].set_index("dataset_key")
    assert out.loc["openml-1", "eligibility"] == "pending_review"
    assert "review_quality:check_failed" in out.loc["openml-1", "review_notes"]
    # a load failure is a tooling problem, not evidence: pending review, not excluded
    assert out.loc["openml-5", "eligibility"] == "pending_review"
    assert "review_quality:load_failed:OSError" in out.loc["openml-5", "review_notes"]
