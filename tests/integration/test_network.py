"""Tests that download from OpenML. Run explicitly: ``uv run pytest -m network``."""

from __future__ import annotations

from pathlib import Path

import pytest

from farel.config import load_config
from farel.data.discovery import (
    DiscoveryConfig,
    OpenMLMetadataProvider,
    SourceEntry,
    build_inventory,
)
from farel.data.pipeline import (
    STAGE_DATASETS,
    DataBuildConfig,
    build_data,
    load_dataset,
)
from farel.data.rules import DatasetRules
from farel.storage import ArtifactStore

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "data" / "cache"

pytestmark = pytest.mark.network


def test_discovery_on_cc18_metadata():
    config = DiscoveryConfig(sources=(SourceEntry(label="cc18", kind="openml_suite", ids=(99,)),))
    result = build_inventory(config, OpenMLMetadataProvider(CACHE))
    inv = result["inventory"]
    assert len(inv) == 72  # CC18 has 72 tasks/datasets
    assert (inv.loc[inv.eligibility == "excluded", "reasons"].str.len() > 0).all()
    # credit-g (31) has categorical predictors; diabetes (37) is numeric & binary
    by_id = inv.set_index("data_id")
    assert "categorical_predictors" in by_id.loc[31, "reasons"]
    assert by_id.loc[37, "eligibility"] == "pending_data_checks"
    # with the repository's dataset rules, diabetes is excluded with the reason
    rules = DatasetRules.from_yaml(REPO / "configs" / "datasets" / "dataset_rules.yaml")
    ruled = build_inventory(config, OpenMLMetadataProvider(CACHE), rules=rules)["inventory"]
    row = ruled.set_index("data_id").loc[37]
    assert row.eligibility == "excluded" and "unresolved_missing_value_convention" in row.reasons


def test_smoke_data_build_end_to_end(tmp_path):
    config = load_config(REPO / "configs" / "smoke" / "data.yaml", DataBuildConfig)
    rules = DatasetRules.from_yaml(REPO / "configs" / "datasets" / "dataset_rules.yaml")
    store_a = ArtifactStore(tmp_path / "a")
    m1 = build_data(config, store_a, CACHE, rules=rules)
    m2 = build_data(config, store_a, CACHE, rules=rules)
    assert m1.equals(m2)
    for ds_id in m1.dataset_id.unique():
        ds = load_dataset(store_a, ds_id)
        assert ds.n_instances > 0
        assert store_a.marker(STAGE_DATASETS, ds_id)["summary"]["typing"] == "numeric"
    store_b = ArtifactStore(tmp_path / "b")
    assert build_data(config, store_b, CACHE, rules=rules).equals(m1)
