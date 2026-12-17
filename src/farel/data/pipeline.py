"""Cached data stages: dataset -> split -> prepared matrices, split -> eval subset.

Stage artifacts (all under the artifact store):

* ``datasets/<dataset_id>``  data.parquet (_instance_id, _y, raw predictors),
  aux.parquet (optional per-instance generator data), features.json, metadata.json
* ``splits/<split_id>``      split.parquet (_instance_id, partition, _y)
* ``prepared/<prepared_id>`` X.parquet (_instance_id, partition, _y, processed
  features), transformer.json (fitted state, train-only statistics)
* ``eval_sets/<eval_set_id>`` eval_set.parquet (_instance_id, _y), diagnostics in marker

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
from farel.data.eval_subset import select_eval_subset
from farel.data.feature_types import FeatureOverrides, summarise_typing, type_features
from farel.data.preprocess import build_transformer
from farel.data.sources import SOURCES
from farel.data.specs import (
    DatasetSpec,
    EvalSubsetConfig,
    FeatureTypingConfig,
    OpenMLDatasetSpec,
    PreprocessConfig,
    SplitConfig,
    SyntheticDatasetSpec,
)
from farel.data.split import make_split
from farel.data.target import encode_binary_target
from farel.data.types import FeatureInfo, TabularDataset
from farel.hashing import content_hash
from farel.ids import make_id
from farel.storage import ArtifactStore, read_json, read_parquet, write_json, write_parquet

DATA_SCHEMA_VERSION = 1
ID_COL, Y_COL, PART_COL = "_instance_id", "_y", "partition"
RESERVED = {ID_COL, Y_COL, PART_COL}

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
    raise TypeError(f"Unknown dataset spec {type(spec).__name__}")


# --------------------------------------------------------------------------- datasets


def materialize_dataset(
    spec: DatasetSpec,
    store: ArtifactStore,
    cache_dir: Path,
    typing_config: FeatureTypingConfig | None = None,
    overrides: FeatureOverrides | None = None,
) -> str:
    typing_config = typing_config or FeatureTypingConfig()
    overrides = overrides or FeatureOverrides()
    key = dataset_key(spec)
    ds_overrides = overrides.for_dataset(key)
    config = {
        "schema_version": DATA_SCHEMA_VERSION,
        "spec": spec,
        "typing": typing_config,
        "overrides": sorted((o.model_dump(mode="json") for o in ds_overrides.values()),
                            key=lambda o: o["feature"]),
    }
    dataset_id = make_id(key, config)

    def writer(out: Path) -> dict[str, Any]:
        raw = SOURCES.get(spec.source)(spec, cache_dir)
        clash = RESERVED & set(map(str, raw.X.columns))
        if clash:
            raise ValueError(f"Feature names clash with reserved columns: {sorted(clash)}")
        raw_ids = np.arange(len(raw.X), dtype=np.int64)
        if raw.y_is_encoded:
            y = raw.y.to_numpy().astype(np.int8)
            keep = np.ones(len(y), dtype=bool)
            counts = np.bincount(y, minlength=2)
            target_info = {"positive_label": "1", "negative_label": "0", "rule": "generator",
                           "class_counts": {"0": int(counts[0]), "1": int(counts[1])},
                           "n_missing_target_dropped": 0}
        else:
            positive = getattr(spec, "positive_class", None)
            y, keep, target_info = encode_binary_target(raw.y, positive)
        X = raw.X.loc[keep].reset_index(drop=True)
        X.columns = list(map(str, X.columns))
        ids = raw_ids[keep]

        features = type_features(X, raw.source_types, typing_config, ds_overrides)
        summary = summarise_typing(features)
        if summary.status != "numeric":
            raise DatasetNotEligibleError(
                f"{key} is not eligible for the numeric pipeline: {summary.to_dict()}"
            )

        table = pd.concat(
            [pd.DataFrame({ID_COL: ids, Y_COL: y}), X.reset_index(drop=True)], axis=1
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
            "typing": summary.to_dict(),
            "missing_rate": float(X.isna().to_numpy().mean()) if X.size else 0.0,
            "fingerprint": data_fingerprint(X, y),
            "provenance": raw.provenance,
        }
        write_json(metadata, out / "metadata.json")
        return {"n_instances": len(X), "n_features": X.shape[1], "typing": summary.status}

    store.get_or_create(STAGE_DATASETS, dataset_id, writer, config=config)
    return dataset_id


def load_dataset(store: ArtifactStore, dataset_id: str) -> TabularDataset:
    path = store.path(STAGE_DATASETS, dataset_id)
    table = read_parquet(path / "data.parquet")
    features = [FeatureInfo.from_dict(d) for d in read_json(path / "features.json")]
    meta = read_json(path / "metadata.json")
    X = table.drop(columns=[ID_COL, Y_COL])
    return TabularDataset(
        dataset_id=dataset_id,
        name=meta["name"],
        X=X,
        y=table[Y_COL].to_numpy().astype(np.int8),
        instance_id=table[ID_COL].to_numpy().astype(np.int64),
        features=features,
        target_info=meta["target"],
        provenance=meta["provenance"],
    )


# --------------------------------------------------------------------------- splits


def materialize_split(store: ArtifactStore, dataset_id: str, config: SplitConfig) -> str:
    split_id = make_id("split", config, [dataset_id])

    def writer(out: Path) -> dict[str, Any]:
        table = read_parquet(store.path(STAGE_DATASETS, dataset_id) / "data.parquet",
                             columns=[ID_COL, Y_COL])
        split = make_split(table[ID_COL].to_numpy(), table[Y_COL].to_numpy(), config, dataset_id)
        split = split.rename(columns={"instance_id": ID_COL, "y": Y_COL})
        write_parquet(split, out / "split.parquet")
        counts = split.groupby([PART_COL, Y_COL]).size()
        return {
            "partition_sizes": split[PART_COL].value_counts().sort_index().to_dict(),
            "partition_class_counts": {f"{p}/{c}": int(n) for (p, c), n in counts.items()},
        }

    store.get_or_create(STAGE_SPLITS, split_id, writer, config=config, parents=[dataset_id])
    return split_id


def load_split(store: ArtifactStore, split_id: str) -> pd.DataFrame:
    return read_parquet(store.path(STAGE_SPLITS, split_id) / "split.parquet")


# --------------------------------------------------------------------------- prepared


def materialize_prepared(
    store: ArtifactStore, dataset_id: str, split_id: str, config: PreprocessConfig
) -> str:
    prepared_id = make_id("prep", config, [dataset_id, split_id])

    def writer(out: Path) -> dict[str, Any]:
        ds = load_dataset(store, dataset_id)
        split = load_split(store, split_id)
        part = dict(zip(split[ID_COL], split[PART_COL], strict=True))
        partitions = np.array([part[i] for i in ds.instance_id])
        is_train = partitions == "train"
        transformer = build_transformer(config).fit(ds.X.loc[is_train], ds.features)
        Z = transformer.transform(ds.X)
        table = pd.concat([
            pd.DataFrame({ID_COL: ds.instance_id, PART_COL: partitions, Y_COL: ds.y}),
            pd.DataFrame(Z, columns=transformer.output_features),
        ], axis=1)
        write_parquet(table, out / "X.parquet")
        state = transformer.state()
        write_json(state, out / "transformer.json")
        return {"n_output_features": len(transformer.output_features),
                "dropped": state["dropped"]}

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


def materialize_eval_set(store: ArtifactStore, split_id: str, config: EvalSubsetConfig) -> str:
    eval_set_id = make_id("eval", config, [split_id])

    def writer(out: Path) -> dict[str, Any]:
        split = load_split(store, split_id).rename(columns={ID_COL: "instance_id", Y_COL: "y"})
        ids, diagnostics = select_eval_subset(split, config, split_id)
        y = split.set_index("instance_id").loc[ids, "y"].to_numpy()
        write_parquet(pd.DataFrame({ID_COL: ids, Y_COL: y}), out / "eval_set.parquet")
        return diagnostics

    store.get_or_create(STAGE_EVAL, eval_set_id, writer, config=config, parents=[split_id])
    return eval_set_id


def load_eval_set(store: ArtifactStore, eval_set_id: str) -> np.ndarray:
    return read_parquet(store.path(STAGE_EVAL, eval_set_id) / "eval_set.parquet")[
        ID_COL].to_numpy().astype(np.int64)


# --------------------------------------------------------------------------- driver


def build_data(
    config: DataBuildConfig,
    store: ArtifactStore,
    cache_dir: Path,
    overrides: FeatureOverrides | None = None,
) -> pd.DataFrame:
    """Materialise every (dataset, split) combination; return a manifest of IDs."""
    rows = []
    for spec in config.datasets:
        dataset_id = materialize_dataset(spec, store, cache_dir, config.typing, overrides)
        for split_cfg in config.splits:
            split_id = materialize_split(store, dataset_id, split_cfg)
            prepared_id = materialize_prepared(store, dataset_id, split_id, config.preprocess)
            eval_set_id = materialize_eval_set(store, split_id, config.eval_subset)
            rows.append({"dataset_key": dataset_key(spec), "dataset_id": dataset_id,
                         "split_id": split_id, "prepared_id": prepared_id,
                         "eval_set_id": eval_set_id})
    return pd.DataFrame(rows)
