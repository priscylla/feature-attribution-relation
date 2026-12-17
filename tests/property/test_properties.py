"""Property-based tests (hypothesis) for invariants that must hold for any input."""

from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from farel.data.eval_subset import select_eval_subset
from farel.data.feature_types import type_features
from farel.data.preprocess import NumericPipeline
from farel.data.specs import EvalSubsetConfig, FeatureTypingConfig, SplitConfig
from farel.data.split import make_split
from farel.hashing import content_hash

SETTINGS = settings(max_examples=40, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow])

json_scalars = st.one_of(st.none(), st.booleans(), st.integers(-10**6, 10**6),
                         st.floats(allow_nan=False, allow_infinity=False), st.text(max_size=5))
json_values = st.recursive(
    json_scalars,
    lambda inner: st.one_of(st.lists(inner, max_size=4),
                            st.dictionaries(st.text(max_size=5), inner, max_size=4)),
    max_leaves=12,
)



def _make_split_unique(ids, y, config, key):
    """Split with every instance in its own feature-vector group (no duplicates)."""
    return make_split(ids, y, config, key, groups=np.asarray(ids))

@SETTINGS
@given(st.dictionaries(st.text(max_size=6), json_values, max_size=6))
def test_hash_invariant_to_key_insertion_order(d):
    reversed_d = dict(reversed(list(d.items())))
    assert content_hash(d) == content_hash(reversed_d)


@SETTINGS
@given(
    n=st.integers(60, 400),
    pos_rate=st.floats(0.1, 0.9),
    seed=st.integers(0, 2**16),
    max_size=st.integers(5, 200),
)
def test_split_and_subset_invariants(n, pos_rate, seed, max_size):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < pos_rate).astype(np.int8)
    if min(y.sum(), n - y.sum()) < 10:
        y[:10] = 1
        y[10:20] = 0
    ids = rng.choice(10 * n, size=n, replace=False)
    split = _make_split_unique(ids, y, SplitConfig(seed=seed % 7), "ds")
    # partitions are disjoint and cover all ids
    assert sorted(split.instance_id.tolist()) == sorted(ids.tolist())
    assert split.instance_id.is_unique
    # subset within test, sized min(n_test, N), sorted, deterministic
    cfg = EvalSubsetConfig(max_size=max_size)
    sel, _diag = select_eval_subset(split, cfg, "split")
    test_ids = set(split.loc[split.partition == "test", "instance_id"])
    assert set(sel) <= test_ids
    assert len(sel) == min(len(test_ids), max_size)
    sel2, _ = select_eval_subset(split, cfg, "split")
    assert np.array_equal(sel, sel2)


@SETTINGS
@given(
    n_train=st.integers(5, 80),
    loc=st.floats(-1e3, 1e3),
    scale=st.floats(0.01, 1e3),
    seed=st.integers(0, 2**16),
)
def test_numeric_pipeline_standardises_train(n_train, loc, scale, seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(loc, scale, n_train), "b": rng.normal(size=n_train)})
    X.loc[X.sample(frac=0.2, random_state=seed).index, "a"] = np.nan
    feats = type_features(X, None, FeatureTypingConfig())
    pipe = NumericPipeline().fit(X, feats)
    Z = pipe.transform(X).astype(np.float64)
    assert not np.isnan(Z).any()
    for j in range(Z.shape[1]):
        assert abs(Z[:, j].mean()) < 1e-3
        assert abs(Z[:, j].std() - 1) < 1e-3


@SETTINGS
@given(
    n0=st.integers(1, 300),
    n1=st.integers(1, 300),
    seed=st.integers(0, 2**16),
)
def test_stratified_order_prefixes_are_proportional(n0, n1, seed):
    from farel.data.eval_subset import stratified_order

    y = np.array([0] * n0 + [1] * n1)
    ids = np.arange(len(y)) * 7
    order = stratified_order(ids, y, np.random.default_rng(seed))
    assert sorted(order.tolist()) == sorted(ids.tolist())
    y_by_id = dict(zip(ids.tolist(), y.tolist(), strict=True))
    y_ordered = np.array([y_by_id[i] for i in order])
    m = np.arange(1, len(y) + 1)
    deviation = np.abs(np.cumsum(y_ordered) - m * n1 / len(y))
    assert deviation.max() <= 1.0 + 1e-9


@SETTINGS
@given(
    n=st.integers(200, 800),
    dup_share=st.floats(0.0, 0.6),
    pos_rate=st.floats(0.15, 0.85),
    seed=st.integers(0, 2**16),
)
def test_identical_feature_vectors_never_cross_partitions(n, dup_share, pos_rate, seed):
    rng = np.random.default_rng(seed)
    n_groups = max(int(n * (1 - dup_share)), 50)
    groups = rng.integers(0, n_groups, size=n)
    y = (rng.random(n) < pos_rate).astype(np.int8)
    y[:15], y[15:30] = 1, 0
    split = make_split(np.arange(n), y, SplitConfig(seed=seed % 5), "ds", groups=groups)
    assert (split.groupby("group")["partition"].nunique() == 1).all()
    assert set(split.partition) == {"train", "val", "test"}
