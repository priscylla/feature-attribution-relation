"""OpenML dataset loading (cached on disk)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from farel.data.sources.base import SOURCES, RawData
from farel.data.specs import OpenMLDatasetSpec


def configure_openml_cache(cache_dir: Path) -> None:
    import openml

    path = Path(cache_dir) / "openml"
    path.mkdir(parents=True, exist_ok=True)
    openml.config.set_root_cache_directory(str(path))


def _as_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return [str(v) for v in value]  # type: ignore[union-attr]


def _load_sparse_arff(ds, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Dense DataFrame from a sparse ARFF file (predictors without row-id/ignore columns)."""
    import arff
    import numpy as np

    path = Path(ds.data_file)
    with path.open("r", encoding="utf-8") as fh:
        decoded = arff.load(fh, return_type=arff.COO)
    values, (rows, cols) = decoded["data"][0], decoded["data"][1:]
    names = [a[0] for a in decoded["attributes"]]
    dense = np.zeros((int(max(rows) + 1) if len(rows) else 0, len(names)), dtype=object)
    dense[:, :] = 0
    dense[np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)] = values
    frame = pd.DataFrame(dense, columns=names)
    drop = {target, ds.row_id_attribute, *_as_list(ds.ignore_attribute)}
    y = frame[target].astype(str)
    X = frame[[c for c in names if c not in drop]].apply(pd.to_numeric)
    return X, y


@SOURCES.register("openml")
def load_openml(spec: OpenMLDatasetSpec, cache_dir: Path) -> RawData:
    import openml

    configure_openml_cache(cache_dir)
    ds = openml.datasets.get_dataset(
        spec.data_id,
        download_data=True,
        download_qualities=False,
        download_features_meta_data=True,
    )
    target = spec.target or ds.default_target_attribute
    targets = _as_list(target)
    if len(targets) != 1:
        raise ValueError(
            f"OpenML dataset {spec.data_id} must have exactly one target, got {targets}"
        )
    target = targets[0]

    try:
        X, y, _, names = ds.get_data(
            target=target, include_row_id=False, include_ignore_attribute=False
        )
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=names)
    except TypeError:
        if str(ds.format).lower() != "sparse_arff":
            raise
        # openml 0.15 cannot parse sparse ARFF into a DataFrame with pandas 3;
        # parse the cached file with the bundled liac-arff reader instead.
        X, y = _load_sparse_arff(ds, target)
    y = pd.Series(y, name=target)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    source_types = {f.name: f.data_type for f in ds.features.values()}
    provenance = {
        "source": "openml",
        "data_id": spec.data_id,
        "name": ds.name,
        "version": ds.version,
        "status": getattr(ds, "status", None),
        "target": target,
        "default_target": ds.default_target_attribute,
        "row_id_attribute": ds.row_id_attribute,
        "ignore_attribute": _as_list(ds.ignore_attribute),
        "md5_checksum": getattr(ds, "md5_checksum", None),
        "url": f"https://www.openml.org/d/{spec.data_id}",
        "citation": getattr(ds, "citation", None),
        "licence": getattr(ds, "licence", None),
    }
    return RawData(
        dataset_key=f"openml-{spec.data_id}",
        name=str(ds.name),
        X=X,
        y=y,
        source_types={str(k): str(v) for k, v in source_types.items() if k in X.columns},
        provenance=provenance,
    )
