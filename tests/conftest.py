from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from farel.data.sources.base import SOURCES, RawData
from farel.data.specs import OpenMLDatasetSpec
from farel.storage import ArtifactStore


@pytest.fixture
def store(tmp_path: Path) -> ArtifactStore:
    return ArtifactStore(tmp_path / "artifacts")


def make_fake_openml_raw(data_id: int = 999, n: int = 400, seed: int = 0) -> RawData:
    """An OpenML-like dataset: string labels, missing values, a missing target row."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "a": rng.normal(size=n),
        "b": rng.normal(loc=5.0, scale=2.0, size=n),
        "count": rng.poisson(30, size=n).astype(float),
        "flag": rng.integers(0, 2, size=n).astype(float),
    })
    X.loc[rng.choice(n, size=20, replace=False), "b"] = np.nan
    logits = X["a"].to_numpy() - 0.5
    labels = np.where(rng.random(n) < 1 / (1 + np.exp(-logits)), "yes", "no")
    y = pd.Series(labels, name="target", dtype=object)
    y.iloc[7] = None  # missing target -> dropped, leaving an instance_id gap
    return RawData(
        dataset_key=f"openml-{data_id}",
        name="fake-openml",
        X=X,
        y=y,
        source_types={c: "numeric" for c in X.columns},
        provenance={"source": "openml", "data_id": data_id, "fake": True},
    )


@pytest.fixture
def fake_openml(monkeypatch: pytest.MonkeyPatch):
    """Replace the OpenML loader with an offline fake."""
    calls: list[int] = []

    def loader(spec: OpenMLDatasetSpec, cache_dir: Path) -> RawData:
        calls.append(spec.data_id)
        return make_fake_openml_raw(spec.data_id)

    monkeypatch.setitem(SOURCES._items, "openml", loader)
    return calls
