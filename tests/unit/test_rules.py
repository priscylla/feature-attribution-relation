from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from farel.data.rules import (
    DatasetRule,
    DatasetRules,
    PositiveClassRule,
    SentinelRule,
    UnresolvedConvention,
    apply_sentinels,
)

REPO = Path(__file__).resolve().parents[2]


def test_repository_rules_file_is_valid_and_excludes_diabetes():
    rules = DatasetRules.from_yaml(REPO / "configs" / "datasets" / "dataset_rules.yaml")
    assert rules.rules_version >= 1
    diabetes = rules.for_dataset("openml-37")
    assert diabetes is not None and diabetes.excluded
    assert diabetes.positive_class.label == "tested_positive"
    assert diabetes.missing_value_sentinels == ()  # no documented sentinel
    assert rules.for_dataset("openml-1") is None


def test_missing_rules_file_means_no_rules(tmp_path):
    rules = DatasetRules.from_yaml(tmp_path / "none.yaml")
    assert rules.rules_version == 0 and rules.rules == ()


def test_duplicate_rules_rejected():
    r = DatasetRule(dataset_key="openml-1")
    with pytest.raises(ValidationError):
        DatasetRules(rules_version=1, rules=(r, r))


def test_rules_require_sources():
    with pytest.raises(ValidationError):
        PositiveClassRule(label="x", source="")
    with pytest.raises(ValidationError):
        SentinelRule(features=("a",), values=(0.0,), source="")
    with pytest.raises(ValidationError):
        UnresolvedConvention(description="zeros", evidence="")


def test_apply_sentinels_only_documented_values_and_features():
    X = pd.DataFrame({"a": [0.0, 1.0, -9.0, 0.0], "b": [0.0, 0.0, 2.0, 3.0]})
    rule = DatasetRule(dataset_key="d", missing_value_sentinels=(
        SentinelRule(features=("a",), values=(-9.0,), source="codebook p.3"),))
    out, counts = apply_sentinels(X, rule)
    assert counts == {"a": 1}
    assert np.isnan(out.loc[2, "a"]) and out.loc[0, "a"] == 0.0  # zeros untouched
    pd.testing.assert_series_equal(out["b"], X["b"])
    assert X.loc[2, "a"] == -9.0  # input not mutated
    assert apply_sentinels(X, None) == (X, {})

    bad = DatasetRule(dataset_key="d", missing_value_sentinels=(
        SentinelRule(features=("zzz",), values=(0.0,), source="codebook"),))
    with pytest.raises(ValueError, match="unknown feature"):
        apply_sentinels(X, bad)
