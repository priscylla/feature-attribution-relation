from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from farel.data.eval_subset import select_eval_subset
from farel.data.feature_types import type_features
from farel.data.preprocess import NumericPipeline
from farel.data.specs import EvalSubsetConfig, FeatureTypingConfig, SplitConfig
from farel.data.split import SplitError, make_split
from farel.data.types import FeatureInfo


def _make_split_unique(ids, y, config, key):
    """Split with every instance in its own feature-vector group (no duplicates)."""
    return make_split(ids, y, config, key, groups=np.asarray(ids))

def _labels(n: int, pos_rate: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=np.int8)
    y[rng.choice(n, size=round(n * pos_rate), replace=False)] = 1
    return y


# --------------------------------------------------------------------------- split


def test_split_partitions_disjoint_cover_and_stratified():
    ids = np.arange(1000) * 3  # non-contiguous ids
    y = _labels(1000, 0.2)
    split = _make_split_unique(ids, y, SplitConfig(), "ds-a")
    assert sorted(split.instance_id) == sorted(ids)
    sizes = split.partition.value_counts()
    assert sizes["train"] == 600 and sizes["val"] == 200 and sizes["test"] == 200
    for part in ("train", "val", "test"):
        assert split.loc[split.partition == part, "y"].mean() == pytest.approx(0.2, abs=0.01)


def test_split_deterministic_and_order_invariant():
    ids = np.arange(500)
    y = _labels(500, 0.3)
    a = _make_split_unique(ids, y, SplitConfig(seed=1), "ds-a")
    perm = np.random.default_rng(9).permutation(500)
    b = _make_split_unique(ids[perm], y[perm], SplitConfig(seed=1), "ds-a")
    pd.testing.assert_frame_equal(a, b)


def test_split_depends_on_seed_and_dataset():
    ids, y = np.arange(500), _labels(500, 0.3)
    base = _make_split_unique(ids, y, SplitConfig(seed=0), "ds-a").partition.tolist()
    assert _make_split_unique(ids, y, SplitConfig(seed=1), "ds-a").partition.tolist() != base
    assert _make_split_unique(ids, y, SplitConfig(seed=0), "ds-b").partition.tolist() != base


def test_split_rejects_tiny_class():
    y = np.array([0] * 50 + [1, 1])
    with pytest.raises(SplitError):
        _make_split_unique(np.arange(52), y, SplitConfig(), "ds")


# --------------------------------------------------------------------------- eval subset


def _split(n: int, pos_rate: float) -> pd.DataFrame:
    return _make_split_unique(np.arange(n), _labels(n, pos_rate), SplitConfig(), "ds")


def test_eval_subset_proportional_and_within_test():
    split = _split(10_000, 0.1)
    ids, diag = select_eval_subset(split, EvalSubsetConfig(max_size=500), "split-1")
    test_ids = set(split.loc[split.partition == "test", "instance_id"])
    assert len(ids) == 500 and set(ids) <= test_ids
    assert np.all(np.diff(ids) > 0)
    assert diag["subset_class_counts"] == {"0": 450, "1": 50}
    assert not diag["used_full_test"] and not diag["subset_minority_insufficient"]
    assert diag["test_minority_count"] == 200 and diag["subset_minority_count"] == 50


def test_eval_subset_uses_full_test_when_small():
    split = _split(1000, 0.3)
    ids, diag = select_eval_subset(split, EvalSubsetConfig(max_size=500), "split-1")
    assert diag["used_full_test"] and diag["n_selected"] == diag["n_test"] == 200
    assert set(ids) == set(split.loc[split.partition == "test", "instance_id"])


def test_eval_subset_minority_flag():
    split = _split(10_000, 0.02)
    _, diag = select_eval_subset(split, EvalSubsetConfig(max_size=500, min_minority=30), "s")
    assert diag["subset_minority_count"] == 10 and diag["subset_minority_insufficient"]
    assert diag["test_minority_count"] == 40 and not diag["test_minority_insufficient"]


def test_eval_subset_deterministic_and_seed_sensitive():
    split = _split(10_000, 0.3)
    cfg = EvalSubsetConfig(max_size=300, sampling_seed=0)
    a, _ = select_eval_subset(split, cfg, "split-1")
    b, _ = select_eval_subset(split, cfg, "split-1")
    c, _ = select_eval_subset(split, EvalSubsetConfig(max_size=300, sampling_seed=1), "split-1")
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


# --------------------------------------------------------------------------- preprocessing


def _features(X: pd.DataFrame) -> list[FeatureInfo]:
    return type_features(X, None, FeatureTypingConfig())


def test_numeric_pipeline_train_only_statistics():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(3, 2, 200), "b": rng.normal(-1, 5, 200)})
    X.loc[[1, 5, 9], "a"] = np.nan
    train, test = X.iloc[:150], X.iloc[150:]
    pipe = NumericPipeline().fit(train, _features(train))
    Z_train = pipe.transform(train)
    assert Z_train.dtype == np.float32
    np.testing.assert_allclose(Z_train.mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(Z_train.std(0), 1, atol=1e-5)
    assert pipe.median["a"] == pytest.approx(np.nanmedian(train["a"]))

    # Perturbing test rows must not change fitted statistics or train output.
    test_perturbed = test * 100 + 7
    pipe2 = NumericPipeline().fit(train, _features(train))
    assert pipe2.state() == pipe.state()
    np.testing.assert_array_equal(pipe2.transform(train), Z_train)
    assert pipe.transform(test_perturbed).shape == (50, 2)


def test_numeric_pipeline_imputes_with_train_median_no_indicators():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0, 100.0], "b": [0.0, 1.0, 0.0, 1.0]})
    pipe = NumericPipeline().fit(train, _features(train))
    Z = pipe.transform(pd.DataFrame({"a": [np.nan], "b": [1.0]}))
    assert pipe.output_features == ["a", "b"]  # no indicator columns
    expected_a = (2.5 - train["a"].mean()) / train["a"].std(ddof=0)
    assert Z[0, 0] == pytest.approx(expected_a, rel=1e-6)


def test_numeric_pipeline_drops_constant_and_all_missing_train_features():
    train = pd.DataFrame({
        "ok": [1.0, 2.0, 3.0],
        "const": [5.0, 5.0, 5.0],
        "const_after_impute": [np.nan, 4.0, 4.0],
        "empty": [np.nan, np.nan, np.nan],
    })
    feats = [FeatureInfo(name=c, source_type="numeric", pandas_dtype="float64",
                         kind="continuous", n_unique=2, missing_rate=0.0,
                         integer_valued=False) for c in train.columns]
    pipe = NumericPipeline().fit(train, feats)
    assert pipe.output_features == ["ok"]
    assert pipe.dropped == {"const": "constant_in_train",
                            "const_after_impute": "constant_in_train",
                            "empty": "all_missing_in_train"}


def test_numeric_pipeline_rejects_categorical_and_roundtrips_state():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "c": pd.Categorical(["x", "y", "x"])})
    with pytest.raises(ValueError, match="non-numeric"):
        NumericPipeline().fit(X, _features(X))
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 5.0]})
    pipe = NumericPipeline().fit(X, _features(X))
    clone = NumericPipeline.from_state(pipe.state())
    np.testing.assert_array_equal(clone.transform(X), pipe.transform(X))


def test_eval_subsets_are_nested_prefixes_and_proportional():
    from farel.data.eval_subset import order_test_partition

    split = _split(20_000, 0.17)
    order = order_test_partition(split, EvalSubsetConfig(), "split-1")
    assert order["rank"].tolist() == list(range(len(order)))
    test_ids = set(split.loc[split.partition == "test", "instance_id"])
    assert set(order.instance_id) == test_ids
    p = order.y.mean()
    pos = order.y.cumsum().to_numpy()
    m = np.arange(1, len(order) + 1)
    assert np.max(np.abs(pos - m * p)) <= 1.0  # every prefix proportional to within 1

    previous: set[int] = set()
    for n in (50, 100, 250, 500):
        ids, diag = select_eval_subset(split, EvalSubsetConfig(max_size=n), "split-1")
        assert previous <= set(ids) and len(ids) == n
        assert diag["selection"] == "stratified_order_prefix"
        previous = set(ids)


def test_numeric_pipeline_nonfinite_as_missing_and_error():
    from farel.data.specs import PreprocessConfig

    train = pd.DataFrame({"a": [1.0, np.inf, 3.0, 5.0], "b": [0.0, 1.0, -np.inf, 2.0]})
    feats = _features(train)
    pipe = NumericPipeline().fit(train, feats)
    assert pipe.train_nonfinite == {"a": 1, "b": 1}
    assert pipe.median["a"] == 3.0  # inf excluded from statistics
    Z = pipe.transform(pd.DataFrame({"a": [np.inf, 1.0], "b": [np.nan, -np.inf]}))
    assert np.isfinite(Z).all() and pipe.last_nonfinite == {"a": 1, "b": 1}
    state = pipe.state()
    assert state["n_input_features"] == 2 and state["n_effective_features"] == 2
    with pytest.raises(ValueError, match="infinite"):
        NumericPipeline(PreprocessConfig(nonfinite="error")).fit(train, feats)


def test_effective_feature_count_after_drops():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0], "c": [7.0, 7.0, 7.0]})
    feats = [FeatureInfo(name=c, source_type="numeric", pandas_dtype="float64",
                         kind="continuous", n_unique=3, missing_rate=0.0,
                         integer_valued=False) for c in train.columns]
    state = NumericPipeline().fit(train, feats).state()
    assert state["n_input_features"] == 2 and state["n_effective_features"] == 1


def test_split_training_cap_keeps_val_test_fixed():
    ids, y = np.arange(5000), _labels(5000, 0.3)
    full = _make_split_unique(ids, y, SplitConfig(seed=4), "ds")
    capped = _make_split_unique(ids, y, SplitConfig(seed=4, max_train_instances=1000), "ds")
    for part in ("val", "test"):
        assert set(full.loc[full.partition == part, "instance_id"]) == set(
            capped.loc[capped.partition == part, "instance_id"])
    train = capped.loc[capped.partition == "train"]
    assert len(train) == 1000 and train.y.mean() == pytest.approx(0.3, abs=0.005)
    unused = capped.loc[capped.partition == "unused", "instance_id"]
    assert set(unused) | set(train.instance_id) == set(
        full.loc[full.partition == "train", "instance_id"])
    # cap larger than the training partition: no change
    same = _make_split_unique(ids, y, SplitConfig(seed=4, max_train_instances=10_000), "ds")
    assert same.partition.tolist() == full.partition.tolist()


# --------------------------------------------------------------------------- grouped split


def _with_duplicates(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ids, labels and groups where ~30% of rows share feature vectors, some with
    conflicting labels."""
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, int(n * 0.75), size=n)
    y = (rng.random(n) < 0.3).astype(np.int8)
    return np.arange(n) * 2 + 1, y, groups


def test_grouped_split_never_divides_identical_feature_vectors():
    ids, y, groups = _with_duplicates(3000)
    split = make_split(ids, y, SplitConfig(seed=3), "ds", groups=groups)
    per_group = split.groupby("group")["partition"].nunique()
    assert (per_group == 1).all()
    # conflicting-label groups exist and are kept together as well
    conflicting = split.groupby("group")["y"].nunique()
    assert (conflicting > 1).sum() > 10
    assert (per_group[conflicting[conflicting > 1].index] == 1).all()


def test_grouped_split_is_approximately_stratified_and_sized():
    ids, y, groups = _with_duplicates(5000, seed=1)
    split = make_split(ids, y, SplitConfig(seed=0), "ds", groups=groups)
    sizes = split.partition.value_counts(normalize=True)
    assert sizes["train"] == pytest.approx(0.6, abs=0.03)
    assert sizes["val"] == pytest.approx(0.2, abs=0.03)
    assert sizes["test"] == pytest.approx(0.2, abs=0.03)
    for part in ("train", "val", "test"):
        assert split.loc[split.partition == part, "y"].mean() == pytest.approx(y.mean(), abs=0.03)


def test_grouped_split_reproducible_and_order_invariant():
    ids, y, groups = _with_duplicates(2000, seed=2)
    a = make_split(ids, y, SplitConfig(seed=5), "ds", groups=groups)
    perm = np.random.default_rng(1).permutation(len(ids))
    b = make_split(ids[perm], y[perm], SplitConfig(seed=5), "ds", groups=groups[perm])
    pd.testing.assert_frame_equal(a, b)
    c = make_split(ids, y, SplitConfig(seed=6), "ds", groups=groups)
    assert not a.partition.equals(c.partition)


def test_grouped_split_requires_groups_and_compatible_fractions():
    ids, y, groups = _with_duplicates(500)
    with pytest.raises(SplitError, match="requires"):
        make_split(ids, y, SplitConfig(), "ds")
    with pytest.raises(SplitError, match="multiples"):
        make_split(ids, y, SplitConfig(train_frac=0.65, val_frac=0.15, test_frac=0.2), "ds",
                   groups=groups)
    ungrouped = make_split(ids, y, SplitConfig(group_identical_features=False), "ds")
    assert "group" not in ungrouped.columns
