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

    X, y, _, names = ds.get_data(
        target=target, include_row_id=False, include_ignore_attribute=False
    )
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X, columns=names)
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
