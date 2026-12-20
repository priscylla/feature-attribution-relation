"""Cached data stages: dataset -> split -> prepared matrices, split -> eval subset.

Stage artifacts (all under the artifact store):

* ``datasets/<dataset_id>``  data.parquet (_instance_id, _y, _y_raw, raw predictors),
  aux.parquet (optional per-instance generator data), features.json, metadata.json
* ``splits/<split_id>``      split.parquet (_instance_id, partition, _y)
* ``prepared/<prepared_id>`` X.parquet (_instance_id, partition, _y, processed
  features), transformer.json (fitted state, train-only statistics)
* ``eval_sets/<eval_set_id>`` eval_order.parquet (stratified order of the whole test
  partition: _instance_id, _y, rank), eval_set.parquet (the first min(N, n_test)),
  diagnostics in marker. Smaller nested subsets are prefixes of the order.

The binary label mapping is decided once at the dataset stage and persisted;
downstream stages only read the encoded labels and record the mapping hash.

IDs chain: dataset_id -> split_id -> {prepared_id, eval_set_id}.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import Field

from farel.config.base import FrozenConfig
from farel.data.dedup import data_fingerprint
from farel.data.eval_subset import order_test_partition, select_eval_subset
from farel.data.feature_types import FeatureOverrides, summarise_typing, type_features
from farel.data.preprocess import build_transformer
from farel.data.rules import UNRESOLVED_REASON, DatasetRules, apply_sentinels
from farel.data.sources import SOURCES
from farel.data.specs import (
    DatasetSpec,
    EvalSubsetConfig,
    FeatureTypingConfig,
    OpenMLDatasetSpec,
    PreprocessConfig,
    SplitConfig,
    SyntheticDatasetSpec,
    UCIDatasetSpec,
)
from farel.data.split import make_split
from farel.data.target import encode_binary_target, label_mapping_hash
from farel.data.types import FeatureInfo, TabularDataset
from farel.hashing import content_hash
from farel.ids import make_id
from farel.storage import ArtifactStore, read_json, read_parquet, write_json, write_parquet

# Stage implementation versions (ADR-009). Each stage's version is part of the
# IDs of its artifacts. Bump a stage's version whenever a code change alters
# what the stage writes (content or format); downstream IDs change with it
# because they include upstream IDs. Documentation-only or refactoring changes
# must not bump versions. tests/integration/test_stage_versions.py fails when
# a stage's output changes without a version bump.
STAGE_VERSIONS = {"datasets": 4, "splits": 3, "prepared": 2, "eval_sets": 2}
ID_COL, Y_COL, YRAW_COL, PART_COL = "_instance_id", "_y", "_y_raw", "partition"
GROUP_COL = "_group"  # hash of the feature vector (identical vectors share a group)
RESERVED = {ID_COL, Y_COL, YRAW_COL, PART_COL, GROUP_COL}

STAGE_DATASETS, STAGE_SPLITS, STAGE_PREPARED, STAGE_EVAL = (
    "datasets", "splits", "prepared", "eval_sets",
)


class DatasetNotEligibleError(ValueError):
    pass


class DataBuildConfig(FrozenConfig):
    """Data part of an experiment configuration (e.g. the pilot)."""

    datasets: tuple[DatasetSpec, ...] = Field(min_length=1)
    splits: tuple[SplitConfig, ...] = (SplitConfig(),)
    preprocess: PreprocessConfig = PreprocessConfig()
    eval_subset: EvalSubsetConfig = EvalSubsetConfig()
    typing: FeatureTypingConfig = FeatureTypingConfig()


def dataset_key(spec: DatasetSpec) -> str:
    if isinstance(spec, OpenMLDatasetSpec):
        return f"openml-{spec.data_id}"
    if isinstance(spec, SyntheticDatasetSpec):
        return f"synthetic-{content_hash(spec)}"
    if isinstance(spec, UCIDatasetSpec):
        return f"uci-{spec.uci_id}"
    raise TypeError(f"Unknown dataset spec {type(spec).__name__}")


# --------------------------------------------------------------------------- datasets


def _dataset_config(
    spec: DatasetSpec,
    typing_config: FeatureTypingConfig | None,
    overrides: FeatureOverrides | None,
    rules: DatasetRules | None,
) -> tuple[str, dict[str, Any], list]:
    typing_config = typing_config or FeatureTypingConfig()
    overrides = overrides or FeatureOverrides()
    rules = rules or DatasetRules(rules_version=0)
    key = dataset_key(spec)
    ds_overrides = overrides.for_dataset(key)
    rule = rules.for_dataset(key)
    if rule is not None and rule.excluded:
        raise DatasetNotEligibleError(
            f"{key}: {UNRESOLVED_REASON}: "
            + " | ".join(u.description for u in rule.unresolved_conventions)
        )
    config = {
        "stage_version": STAGE_VERSIONS[STAGE_DATASETS],
        "spec": spec,
        "typing": typing_config,
        "overrides": sorted((o.model_dump(mode="json") for o in ds_overrides.values()),
                            key=lambda o: o["feature"]),
        # Only this dataset's own rule entry: editing another dataset's rule
        # (or bumping rules_version) does not change this dataset's identity.
        "rule": rule,
    }
    return key, config, list(ds_overrides.values())


def dataset_id_for(
    spec: DatasetSpec,
    typing_config: FeatureTypingConfig | None = None,
    overrides: FeatureOverrides | None = None,
    rules: DatasetRules | None = None,
) -> str:
    """Identity of a dataset artifact, computable without building it."""
    key, config, _ = _dataset_config(spec, typing_config, overrides, rules)
    return make_id(key, config)


def materialize_dataset(
    spec: DatasetSpec,
    store: ArtifactStore,
    cache_dir: Path,
    typing_config: FeatureTypingConfig | None = None,
    overrides: FeatureOverrides | None = None,
    rules: DatasetRules | None = None,
) -> str:
    typing_config = typing_config or FeatureTypingConfig()
    overrides = overrides or FeatureOverrides()
    rules = rules or DatasetRules(rules_version=0)
    key, config, _ = _dataset_config(spec, typing_config, overrides, rules)
    ds_overrides = overrides.for_dataset(key)
    rule = rules.for_dataset(key)
    dataset_id = make_id(key, config)

    def writer(out: Path) -> dict[str, Any]:
        raw = SOURCES.get(spec.source)(spec, cache_dir)
        clash = RESERVED & set(map(str, raw.X.columns))
        if clash:
            raise ValueError(f"Feature names clash with reserved columns: {sorted(clash)}")
        raw_ids = np.arange(len(raw.X), dtype=np.int64)
        # Documented row removals (rule.exclude_instances) happen first.
        removed = rule.excluded_instance_ids if rule is not None else set()
        unknown = removed - set(range(len(raw_ids)))
        if unknown:
            raise ValueError(f"{key}: exclude_instances refers to unknown rows {sorted(unknown)}")
        if removed:
            kept_rows = ~np.isin(raw_ids, sorted(removed))
            raw.X = raw.X.loc[kept_rows].reset_index(drop=True)
            raw.y = raw.y.loc[kept_rows].reset_index(drop=True)
            raw.instance_aux = {k: np.asarray(v)[kept_rows] for k, v in raw.instance_aux.items()}
            raw_ids = raw_ids[kept_rows]
        # Label mapping: decided once, on the full dataset, before any split.
        if raw.y_is_encoded:
            y = raw.y.to_numpy().astype(np.int8)
            keep = np.ones(len(y), dtype=bool)
            counts = np.bincount(y, minlength=2)
            mapping = {"0": 0, "1": 1}
            target_info = {"positive_label": "1", "negative_label": "0", "mapping": mapping,
                           "mapping_hash": label_mapping_hash(mapping), "rule": "generator",
                           "source": None,
                           "class_counts": {"0": int(counts[0]), "1": int(counts[1])},
                           "n_missing_target_dropped": 0}
        else:
            documented = rule.positive_class if rule is not None else None
            y, keep, target_info = encode_binary_target(
                raw.y,
                positive_class=getattr(spec, "positive_class", None),
                documented_positive=documented.label if documented else None,
                documented_source=documented.source if documented else None,
            )
        y_raw = raw.y.loc[keep].astype(str).to_numpy()
        X = raw.X.loc[keep].reset_index(drop=True)
        X.columns = list(map(str, X.columns))
        ids = raw_ids[keep]
        missing_raw = float(X.isna().to_numpy().mean()) if X.size else 0.0
        X, sentinel_counts = apply_sentinels(X, rule)

        features = type_features(X, raw.source_types, typing_config, ds_overrides)
        summary = summarise_typing(features)
        if summary.status != "numeric":
            raise DatasetNotEligibleError(
                f"{key} is not eligible for the numeric pipeline: {summary.to_dict()}"
            )

        table = pd.concat(
            [pd.DataFrame({ID_COL: ids, Y_COL: y, YRAW_COL: y_raw}), X.reset_index(drop=True)],
            axis=1,
        )
        write_parquet(table, out / "data.parquet")
        if raw.instance_aux:
            aux = pd.DataFrame({ID_COL: ids, **{k: np.asarray(v)[keep]
                                                for k, v in raw.instance_aux.items()}})
            write_parquet(aux, out / "aux.parquet")
        write_json([f.to_dict() for f in features], out / "features.json")
        metadata = {
            "dataset_id": dataset_id,
            "dataset_key": key,
            "name": raw.name,
            "n_instances": len(X),
            "n_features": X.shape[1],
            "target": target_info,
            "rules_version": rules.rules_version,
            "rule": rule.model_dump(mode="json") if rule is not None else None,
            "sentinel_replacements": sentinel_counts,
            "excluded_instances": sorted(removed),
            "typing": summary.to_dict(),
            # Missingness before and after documented missing-value conventions.
            "missing_rate_raw": missing_raw,
            "missing_rate": float(X.isna().to_numpy().mean()) if X.size else 0.0,
            "missing_by_feature": {c: int(n) for c, n in X.isna().sum().items() if n},
            "nonfinite_by_feature": _nonfinite_counts(X),
            "fingerprint": data_fingerprint(X, y),
            "provenance": raw.provenance,
        }
        write_json(metadata, out / "metadata.json")
        return {"n_instances": len(X), "n_features": X.shape[1], "typing": summary.status,
                "label_mapping_hash": target_info["mapping_hash"]}

    store.get_or_create(STAGE_DATASETS, dataset_id, writer, config=config)
    return dataset_id


def _nonfinite_counts(X: pd.DataFrame) -> dict[str, int]:
    out = {}
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            n = int(np.isinf(X[c].to_numpy(dtype=np.float64)).sum())
            if n:
                out[c] = n
    return out


def load_dataset(store: ArtifactStore, dataset_id: str) -> TabularDataset:
    path = store.path(STAGE_DATASETS, dataset_id)
    table = read_parquet(path / "data.parquet")
    features = [FeatureInfo.from_dict(d) for d in read_json(path / "features.json")]
    meta = read_json(path / "metadata.json")
    X = table.drop(columns=[ID_COL, Y_COL, YRAW_COL])
    return TabularDataset(
        dataset_id=dataset_id,
        name=meta["name"],
        X=X,
        y=table[Y_COL].to_numpy().astype(np.int8),
        instance_id=table[ID_COL].to_numpy().astype(np.int64),
        features=features,
        target_info=meta["target"],
        provenance=meta["provenance"],
        y_raw=table[YRAW_COL].to_numpy().astype(str),
    )


def label_mapping_hash_of(store: ArtifactStore, dataset_id: str) -> str:
    return read_json(store.path(STAGE_DATASETS, dataset_id) / "metadata.json")["target"][
        "mapping_hash"]


# --------------------------------------------------------------------------- splits


def split_id_for(dataset_id: str, config: SplitConfig) -> str:
    return make_id("split", {"stage_version": STAGE_VERSIONS[STAGE_SPLITS],
                             "config": config}, [dataset_id])


def materialize_split(store: ArtifactStore, dataset_id: str, config: SplitConfig) -> str:
    split_id = split_id_for(dataset_id, config)

    def writer(out: Path) -> dict[str, Any]:
        table = read_parquet(store.path(STAGE_DATASETS, dataset_id) / "data.parquet")
        features = table.drop(columns=[ID_COL, Y_COL, YRAW_COL])
        groups = feature_vector_groups(features)
        split = make_split(table[ID_COL].to_numpy(), table[Y_COL].to_numpy(), config, dataset_id,
                           groups=groups)
        split = split.rename(columns={"instance_id": ID_COL, "y": Y_COL, "group": GROUP_COL})
        write_parquet(split, out / "split.parquet")
        counts = split.groupby([PART_COL, Y_COL]).size()
        n_groups = int(pd.Series(groups).nunique())
        return {
            "label_mapping_hash": label_mapping_hash_of(store, dataset_id),
            "grouped": bool(config.group_identical_features),
            "n_feature_vector_groups": n_groups,
            "n_rows_in_shared_groups": int(pd.Series(groups).duplicated(keep=False).sum()),
            "partition_sizes": split[PART_COL].value_counts().sort_index().to_dict(),
            "partition_class_counts": {f"{p}/{c}": int(n) for (p, c), n in counts.items()},
        }

    store.get_or_create(STAGE_SPLITS, split_id, writer, config=config, parents=[dataset_id])
    return split_id


def feature_vector_groups(features: pd.DataFrame) -> np.ndarray:
    """Group id per row: identical feature vectors (NaN equal to NaN) share an id."""
    hashes = pd.util.hash_pandas_object(features.reset_index(drop=True), index=False)
    return pd.factorize(hashes.to_numpy())[0].astype(np.int64)


def load_split(store: ArtifactStore, split_id: str) -> pd.DataFrame:
    return read_parquet(store.path(STAGE_SPLITS, split_id) / "split.parquet")


# --------------------------------------------------------------------------- prepared


def prepared_id_for(dataset_id: str, split_id: str, config: PreprocessConfig) -> str:
    return make_id("prep", {"stage_version": STAGE_VERSIONS[STAGE_PREPARED],
                            "config": config}, [dataset_id, split_id])


def materialize_prepared(
    store: ArtifactStore, dataset_id: str, split_id: str, config: PreprocessConfig
) -> str:
    prepared_id = prepared_id_for(dataset_id, split_id, config)

    def writer(out: Path) -> dict[str, Any]:
        ds = load_dataset(store, dataset_id)
        split = load_split(store, split_id)
        part = dict(zip(split[ID_COL], split[PART_COL], strict=True))
        split_y = dict(zip(split[ID_COL], split[Y_COL], strict=True))
        partitions = np.array([part[i] for i in ds.instance_id])
        # Labels are never re-encoded downstream: they must match the dataset artifact.
        if not np.array_equal(np.array([split_y[i] for i in ds.instance_id]), ds.y):
            raise RuntimeError(f"Labels in split {split_id} differ from dataset {dataset_id}")
        # Rows beyond the training cap ('unused') are not prepared.
        used = np.isin(partitions, ("train", "val", "test"))
        X_used = ds.X.loc[used].reset_index(drop=True)
        partitions = partitions[used]
        is_train = partitions == "train"
        transformer = build_transformer(config).fit(X_used.loc[is_train], ds.features)
        Z = transformer.transform(X_used)
        nonfinite = dict(transformer.last_nonfinite)
        table = pd.concat([
            pd.DataFrame({ID_COL: ds.instance_id[used], PART_COL: partitions, Y_COL: ds.y[used]}),
            pd.DataFrame(Z, columns=transformer.output_features),
        ], axis=1)
        write_parquet(table, out / "X.parquet")
        state = transformer.state()
        write_json(state, out / "transformer.json")
        return {"n_input_features": state["n_input_features"],
                "n_effective_features": state["n_effective_features"],
                "n_output_features": state["n_effective_features"],
                "dropped": state["dropped"],
                "nonfinite_as_missing": {"train": state["train_nonfinite"], "all_used": nonfinite},
                "n_unused_rows": int((~used).sum()),
                "label_mapping_hash": ds.target_info["mapping_hash"]}

    store.get_or_create(STAGE_PREPARED, prepared_id, writer, config=config,
                        parents=[dataset_id, split_id])
    return prepared_id


@dataclass
class PreparedData:
    prepared_id: str
    feature_names: list[str]
    instance_id: np.ndarray
    partition: np.ndarray
    X: np.ndarray
    y: np.ndarray

    def part(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mask = self.partition == name
        return self.instance_id[mask], self.X[mask], self.y[mask]


def load_prepared(store: ArtifactStore, prepared_id: str) -> PreparedData:
    path = store.path(STAGE_PREPARED, prepared_id)
    table = read_parquet(path / "X.parquet")
    features = read_json(path / "transformer.json")["output_features"]
    return PreparedData(
        prepared_id=prepared_id,
        feature_names=features,
        instance_id=table[ID_COL].to_numpy().astype(np.int64),
        partition=table[PART_COL].to_numpy().astype(str),
        X=table[features].to_numpy(),
        y=table[Y_COL].to_numpy().astype(np.int8),
    )


# --------------------------------------------------------------------------- eval subset


def eval_set_id_for(split_id: str, config: EvalSubsetConfig) -> str:
    return make_id("eval", {"stage_version": STAGE_VERSIONS[STAGE_EVAL],
                            "config": config}, [split_id])


def materialize_eval_set(store: ArtifactStore, split_id: str, config: EvalSubsetConfig) -> str:
    eval_set_id = eval_set_id_for(split_id, config)

    def writer(out: Path) -> dict[str, Any]:
        split = load_split(store, split_id).rename(columns={ID_COL: "instance_id", Y_COL: "y"})
        order = order_test_partition(split, config, split_id)
        ids, diagnostics = select_eval_subset(split, config, split_id)
        y = split.set_index("instance_id").loc[ids, "y"].to_numpy()
        write_parquet(order.rename(columns={"instance_id": ID_COL, "y": Y_COL}),
                      out / "eval_order.parquet")
        write_parquet(pd.DataFrame({ID_COL: ids, Y_COL: y}), out / "eval_set.parquet")
        split_marker = store.marker(STAGE_SPLITS, split_id)
        return {**diagnostics,
                "label_mapping_hash": split_marker["summary"]["label_mapping_hash"]}

    store.get_or_create(STAGE_EVAL, eval_set_id, writer, config=config, parents=[split_id])
    return eval_set_id


def load_eval_set(
    store: ArtifactStore, eval_set_id: str, size: int | None = None
) -> np.ndarray:
    """Sorted instance_ids of the explanation subset.

    ``size`` selects a nested smaller subset: the first ``size`` instances of the
    stratified order (must not exceed the subset's own size).
    """
    path = store.path(STAGE_EVAL, eval_set_id)
    if size is None:
        return read_parquet(path / "eval_set.parquet")[ID_COL].to_numpy().astype(np.int64)
    n_selected = store.marker(STAGE_EVAL, eval_set_id)["summary"]["n_selected"]
    if not 0 < size <= n_selected:
        raise ValueError(f"size must be in [1, {n_selected}], got {size}")
    order = read_parquet(path / "eval_order.parquet")
    return np.sort(order.loc[order["rank"] < size, ID_COL].to_numpy().astype(np.int64))


# --------------------------------------------------------------------------- driver


def planned_data_ids(
    config: DataBuildConfig,
    overrides: FeatureOverrides | None = None,
    rules: DatasetRules | None = None,
) -> pd.DataFrame:
    """The IDs ``build_data`` would produce, computed without building anything."""
    rows = []
    for spec in config.datasets:
        dataset_id = dataset_id_for(spec, config.typing, overrides, rules)
        for split_cfg in config.splits:
            split_id = split_id_for(dataset_id, split_cfg)
            rows.append({"dataset_key": dataset_key(spec), "dataset_id": dataset_id,
                         "split_id": split_id,
                         "prepared_id": prepared_id_for(dataset_id, split_id, config.preprocess),
                         "eval_set_id": eval_set_id_for(split_id, config.eval_subset)})
    return pd.DataFrame(rows)


def build_data(
    config: DataBuildConfig,
    store: ArtifactStore,
    cache_dir: Path,
    overrides: FeatureOverrides | None = None,
    rules: DatasetRules | None = None,
) -> pd.DataFrame:
    """Materialise every (dataset, split) combination; return a manifest of IDs."""
    rows = []
    for spec in config.datasets:
        dataset_id = materialize_dataset(spec, store, cache_dir, config.typing, overrides, rules)
        for split_cfg in config.splits:
            split_id = materialize_split(store, dataset_id, split_cfg)
            prepared_id = materialize_prepared(store, dataset_id, split_id, config.preprocess)
            eval_set_id = materialize_eval_set(store, split_id, config.eval_subset)
            rows.append({"dataset_key": dataset_key(spec), "dataset_id": dataset_id,
                         "split_id": split_id, "prepared_id": prepared_id,
                         "eval_set_id": eval_set_id})
    return pd.DataFrame(rows)
