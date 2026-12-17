"""End-to-end data stages (offline: synthetic source + fake OpenML loader)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from farel.data.feature_types import FeatureOverride, FeatureOverrides
from farel.data.pipeline import (
    ID_COL,
    STAGE_DATASETS,
    STAGE_EVAL,
    STAGE_PREPARED,
    STAGE_SPLITS,
    DataBuildConfig,
    DatasetNotEligibleError,
    build_data,
    load_dataset,
    load_eval_set,
    load_prepared,
    load_split,
    materialize_dataset,
)
from farel.data.specs import (
    EvalSubsetConfig,
    OpenMLDatasetSpec,
    SplitConfig,
    SyntheticDatasetSpec,
)
from farel.storage import ArtifactStore, read_parquet

SYN = SyntheticDatasetSpec(n_samples=3000, n_features=8, n_informative=4, correlation=0.3,
                           n_interactions=2, seed=1)


def _config(**kw) -> DataBuildConfig:
    return DataBuildConfig(
        datasets=(SYN, OpenMLDatasetSpec(data_id=999)),
        splits=(SplitConfig(seed=0), SplitConfig(seed=1)),
        eval_subset=EvalSubsetConfig(max_size=250),
        **kw,
    )


def test_build_data_end_to_end(tmp_path: Path, fake_openml):
    store = ArtifactStore(tmp_path / "a")
    manifest = build_data(_config(), store, tmp_path / "cache")
    assert len(manifest) == 4  # 2 datasets x 2 splits
    assert manifest.split_id.nunique() == 4 and manifest.dataset_id.nunique() == 2

    for row in manifest.itertuples():
        ds = load_dataset(store, row.dataset_id)
        split = load_split(store, row.split_id)
        prepared = load_prepared(store, row.prepared_id)
        eval_ids = load_eval_set(store, row.eval_set_id)

        # instance identity is preserved through every stage
        assert set(split[ID_COL]) == set(ds.instance_id) == set(prepared.instance_id)
        test_ids = set(split.loc[split.partition == "test", ID_COL])
        assert set(eval_ids) <= test_ids
        assert len(eval_ids) == min(len(test_ids), 250)

        # preprocessing fitted on train only: train columns standardised
        _, X_train, _ = prepared.part("train")
        np.testing.assert_allclose(X_train.mean(0), 0, atol=1e-4)
        np.testing.assert_allclose(X_train.std(0), 1, atol=1e-3)
        assert not np.isnan(prepared.X).any()

    # fake OpenML: missing target at row 7 -> instance_id 7 absent, no renumbering
    fake = load_dataset(store, manifest.dataset_id[manifest.dataset_key == "openml-999"].iloc[0])
    assert 7 not in set(fake.instance_id) and fake.instance_id.max() == 399
    assert fake.target_info["rule"] == "minority"
    assert {f.name: f.kind for f in fake.features}["flag"] == "binary"

    # synthetic: generator probabilities stored per instance
    syn_id = manifest.dataset_id[manifest.dataset_key.str.startswith("synthetic")].iloc[0]
    aux = read_parquet(store.path(STAGE_DATASETS, syn_id) / "aux.parquet")
    assert list(aux.columns) == [ID_COL, "generator_p1"] and len(aux) == 3000

    # eval-set diagnostics recorded in the marker
    marker = store.marker(STAGE_EVAL, manifest.eval_set_id.iloc[0])
    assert {"minority_insufficient", "subset_class_counts"} <= set(marker["summary"])


def test_rerun_hits_cache_and_rebuild_is_byte_identical(tmp_path: Path, fake_openml):
    store_a = ArtifactStore(tmp_path / "a")
    m1 = build_data(_config(), store_a, tmp_path / "cache")
    n_calls = len(fake_openml)
    m2 = build_data(_config(), store_a, tmp_path / "cache")
    assert m1.equals(m2)
    assert len(fake_openml) == n_calls  # no reload: dataset stage was cached

    store_b = ArtifactStore(tmp_path / "b")
    m3 = build_data(_config(), store_b, tmp_path / "cache")
    assert m1.equals(m3)
    for stage in (STAGE_DATASETS, STAGE_SPLITS, STAGE_PREPARED, STAGE_EVAL):
        for art in store_a.list_ids(stage):
            for f in sorted(store_a.path(stage, art).iterdir()):
                if f.name == "_COMPLETE.json":
                    continue  # contains timestamps
                other = store_b.path(stage, art) / f.name
                assert f.read_bytes() == other.read_bytes(), f"{stage}/{art}/{f.name}"


def test_ids_change_with_upstream_config(tmp_path: Path, fake_openml):
    store = ArtifactStore(tmp_path / "a")
    base = build_data(_config(), store, tmp_path / "cache")
    other = build_data(
        DataBuildConfig(datasets=(SYN,), splits=(SplitConfig(seed=0),),
                        eval_subset=EvalSubsetConfig(max_size=100)),
        store, tmp_path / "cache",
    )
    same_split = base[(base.dataset_id == other.dataset_id[0])].split_id.iloc[0]
    assert other.split_id[0] == same_split          # unchanged upstream -> reused
    assert other.eval_set_id[0] not in set(base.eval_set_id)  # changed N -> new eval set


def test_ineligible_dataset_is_rejected_and_not_cached(tmp_path: Path, monkeypatch):
    import pandas as pd
    from tests.conftest import make_fake_openml_raw

    from farel.data.sources.base import SOURCES

    def loader(spec, cache_dir):
        raw = make_fake_openml_raw(spec.data_id)
        raw.X["level"] = np.random.default_rng(0).integers(1, 5, len(raw.X)).astype(float)
        raw.X["colour"] = pd.Categorical(np.where(raw.X["a"] > 0, "red", "blue"))
        return raw

    monkeypatch.setitem(SOURCES._items, "openml", loader)
    store = ArtifactStore(tmp_path / "a")
    with pytest.raises(DatasetNotEligibleError, match="has_categorical"):
        materialize_dataset(OpenMLDatasetSpec(data_id=5), store, tmp_path)
    assert store.list_ids(STAGE_DATASETS) == []

    # Without the categorical column, the low-cardinality integer feature needs review...
    def loader2(spec, cache_dir):
        raw = loader(spec, cache_dir)
        raw.X = raw.X.drop(columns=["colour"])
        return raw

    monkeypatch.setitem(SOURCES._items, "openml", loader2)
    with pytest.raises(DatasetNotEligibleError, match="pending_review"):
        materialize_dataset(OpenMLDatasetSpec(data_id=5), store, tmp_path)

    # ...and a human override resolves it (and is part of the dataset identity).
    ov = FeatureOverrides(overrides=(FeatureOverride(
        dataset_id="openml-5", feature="level", decision="numeric", reason="ordinal level"),))
    ds_id = materialize_dataset(OpenMLDatasetSpec(data_id=5), store, tmp_path, overrides=ov)
    feats = {f.name: f for f in load_dataset(store, ds_id).features}
    assert feats["level"].override_reason == "ordinal level"
