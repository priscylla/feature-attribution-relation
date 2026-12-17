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
    assert {"test_minority_insufficient", "subset_minority_insufficient", "test_minority_count",
            "subset_minority_count", "subset_class_counts"} <= set(marker["summary"])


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


# --------------------------------------------------------------------------- rules & labels


def _rules(*rules):
    from farel.data.rules import DatasetRules

    return DatasetRules(rules_version=1, rules=tuple(rules))


def test_unresolved_convention_excludes_before_loading(tmp_path: Path, fake_openml):
    from farel.data.rules import UNRESOLVED_REASON, DatasetRules

    repo_rules = DatasetRules.from_yaml(
        Path(__file__).resolve().parents[2] / "configs" / "datasets" / "dataset_rules.yaml")
    store = ArtifactStore(tmp_path / "a")
    with pytest.raises(DatasetNotEligibleError, match=UNRESOLVED_REASON):
        materialize_dataset(OpenMLDatasetSpec(data_id=37), store, tmp_path, rules=repo_rules)
    assert fake_openml == []  # nothing downloaded
    assert store.list_ids(STAGE_DATASETS) == []


def test_sentinels_documented_positive_and_identity(tmp_path: Path, fake_openml):
    from farel.data.rules import DatasetRule, PositiveClassRule, SentinelRule

    store = ArtifactStore(tmp_path / "a")
    spec = OpenMLDatasetSpec(data_id=999)
    plain = materialize_dataset(spec, store, tmp_path)
    rule = DatasetRule(
        dataset_key="openml-999",
        positive_class=PositiveClassRule(label="no", source="codebook §2"),
        missing_value_sentinels=(SentinelRule(features=("flag",), values=(0.0,),
                                              source="codebook §4"),),
    )
    ruled = materialize_dataset(spec, store, tmp_path, rules=_rules(rule))
    assert ruled != plain  # the rule is part of the dataset identity
    # an unrelated rule (and a version bump) leaves the identity unchanged
    other = DatasetRule(dataset_key="openml-1", positive_class=PositiveClassRule(
        label="a", source="doc"))
    assert materialize_dataset(spec, store, tmp_path, rules=_rules(other)) == plain

    ds_plain, ds_ruled = load_dataset(store, plain), load_dataset(store, ruled)
    assert ds_ruled.target_info["rule"] == "documented"
    assert ds_ruled.target_info["source"] == "codebook §2"
    np.testing.assert_array_equal(ds_ruled.y, 1 - ds_plain.y)
    assert ds_ruled.X["flag"].isna().sum() == (ds_plain.X["flag"] == 0).sum()
    meta = store.marker(STAGE_DATASETS, ruled)
    assert meta["summary"]["label_mapping_hash"] == ds_ruled.target_info["mapping_hash"]


def test_label_mapping_fixed_and_raw_labels_preserved(tmp_path: Path, fake_openml):
    store = ArtifactStore(tmp_path / "a")
    manifest = build_data(_config(), store, tmp_path / "cache")
    fake = manifest[manifest.dataset_key == "openml-999"]
    ds = load_dataset(store, fake.dataset_id.iloc[0])
    # raw labels preserved and consistent with the mapping
    mapping = ds.target_info["mapping"]
    np.testing.assert_array_equal(np.array([mapping[v] for v in ds.y_raw]), ds.y)
    assert set(ds.y_raw) == {"yes", "no"}
    # every split seed and downstream stage carries the same mapping and labels
    hashes = set()
    for row in fake.itertuples():
        hashes.add(store.marker(STAGE_SPLITS, row.split_id)["summary"]["label_mapping_hash"])
        hashes.add(store.marker(STAGE_PREPARED, row.prepared_id)["summary"]["label_mapping_hash"])
        hashes.add(store.marker(STAGE_EVAL, row.eval_set_id)["summary"]["label_mapping_hash"])
        prepared = load_prepared(store, row.prepared_id)
        y_by_id = dict(zip(ds.instance_id, ds.y, strict=True))
        np.testing.assert_array_equal(prepared.y, [y_by_id[i] for i in prepared.instance_id])
    assert hashes == {ds.target_info["mapping_hash"]}


def test_nested_eval_subsets_via_loader(tmp_path: Path, fake_openml):
    store = ArtifactStore(tmp_path / "a")
    big = DataBuildConfig(datasets=(SyntheticDatasetSpec(
        n_samples=6000, n_features=5, n_informative=3, seed=2),),
        eval_subset=EvalSubsetConfig(max_size=500))
    row = build_data(big, store, tmp_path).iloc[0]
    full = load_eval_set(store, row.eval_set_id)
    assert len(full) == 500
    small = load_eval_set(store, row.eval_set_id, size=100)
    mid = load_eval_set(store, row.eval_set_id, size=250)
    assert set(small) <= set(mid) <= set(full)
    with pytest.raises(ValueError):
        load_eval_set(store, row.eval_set_id, size=501)
    # a separately configured N=250 eval set equals the 250-prefix of the N=500 order
    other = DataBuildConfig(datasets=big.datasets, eval_subset=EvalSubsetConfig(max_size=250))
    row250 = build_data(other, store, tmp_path).iloc[0]
    np.testing.assert_array_equal(load_eval_set(store, row250.eval_set_id), mid)


def test_training_cap_unused_rows_not_prepared(tmp_path: Path, fake_openml):
    store = ArtifactStore(tmp_path / "a")
    cfg = DataBuildConfig(datasets=(SYN,), splits=(SplitConfig(seed=0, max_train_instances=500),))
    row = build_data(cfg, store, tmp_path).iloc[0]
    split = load_split(store, row.split_id)
    prepared = load_prepared(store, row.prepared_id)
    assert (split.partition == "unused").sum() == 1800 - 500
    assert set(prepared.partition) == {"train", "val", "test"}
    assert (prepared.partition == "train").sum() == 500
    summary = store.marker(STAGE_PREPARED, row.prepared_id)["summary"]
    assert summary["n_unused_rows"] == 1300
    assert summary["n_input_features"] == summary["n_effective_features"] == 8


def test_stage_version_bump_changes_only_downstream_ids(tmp_path: Path, monkeypatch, fake_openml):
    from farel.data import pipeline

    store = ArtifactStore(tmp_path / "a")
    cfg = DataBuildConfig(datasets=(SYN,))
    before = build_data(cfg, store, tmp_path).iloc[0]
    monkeypatch.setitem(pipeline.STAGE_VERSIONS, "splits", 99)
    after = build_data(cfg, store, tmp_path).iloc[0]
    assert after.dataset_id == before.dataset_id
    assert after.split_id != before.split_id
    assert after.prepared_id != before.prepared_id and after.eval_set_id != before.eval_set_id


def test_dataset_metadata_records_missingness_and_nonfinite(tmp_path: Path, monkeypatch):
    from tests.conftest import make_fake_openml_raw

    from farel.data.rules import DatasetRule, DatasetRules, SentinelRule
    from farel.data.sources.base import SOURCES
    from farel.storage import read_json

    def loader(spec, cache_dir):
        raw = make_fake_openml_raw(spec.data_id)
        raw.X.loc[[0, 1], "a"] = np.inf
        raw.X.loc[[2, 3, 4], "count"] = -1.0
        return raw

    monkeypatch.setitem(SOURCES._items, "openml", loader)
    rules = DatasetRules(rules_version=1, rules=(DatasetRule(
        dataset_key="openml-7", missing_value_sentinels=(SentinelRule(
            features=("count",), values=(-1.0,), source="codebook"),)),))
    store = ArtifactStore(tmp_path / "a")
    ds_id = materialize_dataset(OpenMLDatasetSpec(data_id=7), store, tmp_path, rules=rules)
    meta = read_json(store.path(STAGE_DATASETS, ds_id) / "metadata.json")
    assert meta["nonfinite_by_feature"] == {"a": 2}
    assert meta["missing_by_feature"]["count"] == 3
    assert meta["missing_rate"] > meta["missing_rate_raw"]


def test_pipeline_keeps_duplicate_rows_in_one_partition_and_removes_rule_rows(
    tmp_path: Path, monkeypatch
):
    from tests.conftest import make_fake_openml_raw

    from farel.data.pipeline import GROUP_COL
    from farel.data.rules import DatasetRule, DatasetRules, InstanceExclusion
    from farel.data.sources.base import SOURCES
    from farel.storage import read_json

    def loader(spec, cache_dir):
        raw = make_fake_openml_raw(spec.data_id, n=600)
        dup_src = np.arange(0, 300, 3)
        raw.X.iloc[dup_src + 300] = raw.X.iloc[dup_src].to_numpy()  # 100 exact copies
        raw.y.iloc[dup_src + 300] = np.where(np.arange(100) % 4 == 0, "conflict",
                                             raw.y.iloc[dup_src].to_numpy())
        raw.y = raw.y.replace({"conflict": "yes"})
        return raw

    monkeypatch.setitem(SOURCES._items, "openml", loader)
    rules = DatasetRules(rules_version=1, rules=(DatasetRule(
        dataset_key="openml-9", exclude_instances=(InstanceExclusion(
            instance_ids=(5, 6), reason="truncated record", evidence="verified"),)),))
    store = ArtifactStore(tmp_path / "a")
    cfg = DataBuildConfig(datasets=(OpenMLDatasetSpec(data_id=9),))
    row = build_data(cfg, store, tmp_path, rules=rules).iloc[0]
    split = load_split(store, row.split_id)
    assert {5, 6}.isdisjoint(set(split[ID_COL]))  # removed rows, ids not renumbered
    assert (split.groupby(GROUP_COL)["partition"].nunique() == 1).all()
    summary = store.marker(STAGE_SPLITS, row.split_id)["summary"]
    # 100 copies made; removing row 6 (a copied source row) breaks one pair: 99 pairs remain
    assert summary["grouped"] and summary["n_rows_in_shared_groups"] == 198
    meta = read_json(store.path(STAGE_DATASETS, row.dataset_id) / "metadata.json")
    assert meta["excluded_instances"] == [5, 6]


def test_uci_source_offline_through_pipeline_and_manifest(tmp_path: Path):
    import json as _json

    import pandas as pd

    from farel.data.manifest import BenchmarkManifest, ManifestEntry
    from farel.data.specs import EligibilityCriteria, UCIDatasetSpec

    rng = np.random.default_rng(5)
    n = 600
    base = tmp_path / "cache" / "external" / "uci" / "7"
    base.mkdir(parents=True)
    variables = [{"datasetID": 7, "name": f"f{i}", "role": "Feature", "type": "Continuous",
                  "missingValues": False} for i in range(6)]
    variables += [{"datasetID": 7, "name": "rid", "role": "ID", "type": "Integer",
                   "missingValues": False},
                  {"datasetID": 7, "name": "Class", "role": "Target", "type": "Binary",
                   "missingValues": False}]
    blob = _json.dumps({"variables": variables}, separators=(",", ":")).replace('"', '\\"')
    (base / "page.html").write_text(f"<html><script>x = \"{blob}\";</script></html>")
    frame = pd.DataFrame({f"f{i}": rng.normal(size=n) for i in range(6)})
    frame["rid"] = np.arange(n)
    frame["Class"] = np.where(rng.random(n) < 0.3, "yes", "no")
    frame.to_csv(base / "data.csv", index=False)

    store = ArtifactStore(tmp_path / "a")
    spec = UCIDatasetSpec(uci_id=7, target="Class")
    row = build_data(DataBuildConfig(datasets=(spec,)), store, tmp_path / "cache").iloc[0]
    ds = load_dataset(store, row.dataset_id)
    assert row.dataset_key == "uci-7" and ds.n_features == 6  # ID column removed
    assert ds.provenance["source"] == "uci" and len(ds.provenance["data_sha256"]) == 64

    entry = ManifestEntry(dataset_key="uci-7", source="uci", data_id=7, name="t", version=None,
                          md5_checksum=None, upload_date=None, target="Class",
                          positive_label="yes", positive_rule="minority", n_instances=n,
                          n_features=6, minority_count=180, minority_fraction=0.3,
                          missing_rate_effective=0.0, expected_test_size=120,
                          expected_test_minority=36, sources=("uci",))
    m = BenchmarkManifest(manifest_id="t", status="draft", created_at_utc="x", description="d",
                          criteria=EligibilityCriteria(), split=SplitConfig(),
                          eval_subset=EvalSubsetConfig(), entries=(entry,))
    assert m.dataset_specs() == (spec,)
