from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from farel.data.feature_types import (
    FLAG_CODE_LIKE_NAME,
    FLAG_INTEGER_LOW_CARDINALITY,
    FLAG_UNIQUE_PER_ROW,
    FeatureOverride,
    FeatureOverrides,
    name_tokens,
    summarise_typing,
    type_features,
)
from farel.data.specs import FeatureTypingConfig
from farel.data.target import NotBinaryTargetError, encode_binary_target

CFG = FeatureTypingConfig()

# --------------------------------------------------------------------------- target


def test_minority_class_is_positive_and_missing_dropped():
    y = pd.Series(["a", "b", "b", None, "b", "a", "b"])
    y01, keep, info = encode_binary_target(y)
    assert keep.tolist() == [True, True, True, False, True, True, True]
    assert info["positive_label"] == "a" and info["rule"] == "minority"
    assert y01.tolist() == [1, 0, 0, 0, 1, 0]
    assert info["class_counts"] == {"0": 4, "1": 2}
    assert info["n_missing_target_dropped"] == 1


def test_tie_rule_and_explicit_positive():
    y = pd.Series(["a", "ab", "a", "ab"])
    _, _, info = encode_binary_target(y)
    assert info["positive_label"] == "ab" and info["rule"] == "tie_lexicographic_max"
    y01, _, info = encode_binary_target(y, positive_class="a")
    assert info["rule"] == "explicit_spec" and y01.tolist() == [1, 0, 1, 0]
    with pytest.raises(ValueError):
        encode_binary_target(y, positive_class="zzz")


def test_non_binary_target_rejected():
    with pytest.raises(NotBinaryTargetError):
        encode_binary_target(pd.Series(["a", "b", "c"]))
    with pytest.raises(NotBinaryTargetError):
        encode_binary_target(pd.Series(["a", "a"]))


# --------------------------------------------------------------------------- typing


def _frame(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "cont": rng.normal(size=n),
        "count": rng.poisson(40, size=n),                     # many integer values
        "likert": rng.integers(1, 6, size=n),                 # 5 integer levels -> flag
        "is_member": rng.integers(0, 2, size=n),              # binary
        "region_code": rng.integers(0, 40, size=n) * 1.0 + 100,  # code-like name
        "row_number": np.arange(n),                           # unique per row
        "const": np.ones(n),
    })


def test_numeric_kinds_and_flags():
    feats = {f.name: f for f in type_features(_frame(), None, CFG)}
    assert feats["cont"].kind == "continuous" and feats["cont"].flags == ()
    assert feats["count"].kind == "discrete" and feats["count"].flags == ()
    assert feats["likert"].flags == (FLAG_INTEGER_LOW_CARDINALITY,)
    assert feats["is_member"].kind == "binary" and feats["is_member"].flags == ()
    assert FLAG_CODE_LIKE_NAME in feats["region_code"].flags
    assert FLAG_UNIQUE_PER_ROW in feats["row_number"].flags
    assert feats["const"].kind == "constant"
    summary = summarise_typing(list(feats.values()))
    assert summary.status == "pending_review"
    assert set(summary.flagged) == {"likert", "region_code", "row_number"}
    assert summary.n_binary == 1 and summary.binary_share == pytest.approx(1 / 7)


def test_nominal_and_unsupported_types():
    X = pd.DataFrame({
        "num": [1.0, 2.0, 3.0],
        "nom_int": [0, 1, 0],            # numeric storage but OpenML says nominal
        "txt": ["a", "b", "c"],          # object dtype
        "when": [1.0, 2.0, 3.0],
    })
    types = {"num": "numeric", "nom_int": "nominal", "txt": "string", "when": "date"}
    feats = {f.name: f for f in type_features(X, types, CFG)}
    assert feats["nom_int"].kind == "categorical"  # two-valued nominal is still categorical
    assert feats["txt"].kind == "unsupported"
    assert feats["when"].kind == "unsupported"
    assert summarise_typing(list(feats.values())).status == "has_unsupported"

    X2 = pd.DataFrame({"num": [1.0, 2.0], "cat": pd.Categorical(["a", "b"])})
    feats2 = type_features(X2, None, CFG)
    assert [f.kind for f in feats2] == ["binary", "categorical"]
    assert summarise_typing(feats2).status == "has_categorical"


def test_overrides_resolve_flags_and_are_validated():
    X = _frame()[["cont", "likert"]]
    ov = {"likert": FeatureOverride(dataset_id="d", feature="likert", decision="numeric",
                                    reason="ordinal scale treated as numeric")}
    feats = {f.name: f for f in type_features(X, None, CFG, ov)}
    assert feats["likert"].kind == "discrete"
    assert feats["likert"].flags == (FLAG_INTEGER_LOW_CARDINALITY,)  # kept for audit
    assert feats["likert"].unresolved_flags == ()
    assert summarise_typing(list(feats.values())).status == "numeric"

    ov_cat = {"likert": FeatureOverride(dataset_id="d", feature="likert",
                                        decision="categorical", reason="codes")}
    feats = type_features(X, None, CFG, ov_cat)
    assert summarise_typing(feats).status == "has_categorical"

    with pytest.raises(ValueError, match="unknown features"):
        type_features(X, None, CFG, {"nope": ov["likert"]})


def test_overrides_from_yaml(tmp_path):
    path = tmp_path / "o.yaml"
    path.write_text(
        "overrides:\n"
        "  - {dataset_id: openml-1, feature: f, decision: numeric, reason: count data}\n"
    )
    ov = FeatureOverrides.from_yaml(path)
    assert set(ov.for_dataset("openml-1")) == {"f"}
    assert ov.for_dataset("openml-2") == {}
    assert FeatureOverrides.from_yaml(tmp_path / "missing.yaml").overrides == ()


def test_name_tokens():
    assert name_tokens("RegionCode") == ["region", "code"]
    assert name_tokens("zip_code-2") == ["zip", "code", "2"]
    assert "id" not in name_tokens("width")


def test_missing_rate_and_integer_detection_with_nans():
    X = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0]})
    (f,) = type_features(X, None, CFG)
    assert f.missing_rate == pytest.approx(0.25)
    assert f.integer_valued and f.n_unique == 3


def test_positive_class_precedence_and_mapping():
    y = pd.Series(["neg", "neg", "neg", "pos"])  # "pos" is the minority
    _, _, info = encode_binary_target(y)
    assert info["rule"] == "minority" and info["mapping"] == {"neg": 0, "pos": 1}
    y01, _, info = encode_binary_target(y, documented_positive="neg", documented_source="doc §9")
    assert info["rule"] == "documented" and info["source"] == "doc §9"
    assert info["mapping"] == {"pos": 0, "neg": 1} and y01.tolist() == [1, 1, 1, 0]
    _, _, info = encode_binary_target(y, positive_class="pos", documented_positive="neg")
    assert info["rule"] == "explicit_spec" and info["positive_label"] == "pos"
    with pytest.raises(ValueError):
        encode_binary_target(y, documented_positive="missing")


def test_mapping_hash_identifies_mapping():
    from farel.data.target import label_mapping_hash

    a = encode_binary_target(pd.Series(["x", "y", "y"]))[2]
    b = encode_binary_target(pd.Series(["y", "x", "y", "y"]))[2]
    c = encode_binary_target(pd.Series(["x", "y", "y"]), positive_class="y")[2]
    assert a["mapping_hash"] == b["mapping_hash"] == label_mapping_hash({"y": 0, "x": 1})
    assert c["mapping_hash"] != a["mapping_hash"]


def test_sparse_arff_fallback_densifies(tmp_path):
    from types import SimpleNamespace

    from farel.data.sources.openml_source import _load_sparse_arff

    path = tmp_path / "d.arff"
    path.write_text(
        "@RELATION t\n@ATTRIBUTE a NUMERIC\n@ATTRIBUTE b NUMERIC\n@ATTRIBUTE rid NUMERIC\n"
        "@ATTRIBUTE class {-1,1}\n@DATA\n{0 1.5,2 7,3 1}\n{1 2,2 8,3 -1}\n{2 9,3 1}\n"
    )
    ds = SimpleNamespace(data_file=str(path), row_id_attribute="rid", ignore_attribute=None)
    X, y = _load_sparse_arff(ds, "class")
    assert list(X.columns) == ["a", "b"]
    assert X.to_numpy().tolist() == [[1.5, 0.0], [0.0, 2.0], [0.0, 0.0]]
    assert y.tolist() == ["1", "-1", "1"]


def test_size_banded_minority_requirements():
    from farel.data.specs import EligibilityCriteria, MinorityRequirement

    c = EligibilityCriteria(minority_requirements=(
        MinorityRequirement(min_instances=500, min_minority=75, min_test_minority=15),
        MinorityRequirement(min_instances=1000, min_minority=150, min_test_minority=30),
    ))
    assert c.minority_requirement(700).min_minority == 75
    assert c.minority_requirement(1000).min_minority == 150
    assert c.minority_requirement(400) is None          # below every band: C5 decides
    assert c.minority_reasons(700, 80) == []
    assert c.minority_reasons(700, 70) == ["too_few_minority_instances:70<75",
                                           "too_few_test_minority:14<15"]
    assert c.minority_reasons(5000, 149) == ["too_few_minority_instances:149<150",
                                             "too_few_test_minority:30<30"][:1]
    assert c.minority_reasons(5000, 147) == ["too_few_minority_instances:147<150",
                                             "too_few_test_minority:29<30"]
    # legacy single threshold (benchmark-v1/v2) still works
    legacy = EligibilityCriteria(min_minority_instances=150)
    assert legacy.minority_reasons(5000, 140)[0] == "too_few_minority_instances:140<150"
