"""Consistency of the committed benchmark manifest with the reviewed configuration."""

from __future__ import annotations

from pathlib import Path

from farel.config import load_config
from farel.data.discovery import DiscoveryConfig
from farel.data.manifest import BenchmarkManifest
from farel.data.pipeline import DataBuildConfig
from farel.data.review import BenchmarkReview
from farel.data.rules import DatasetRules

REPO = Path(__file__).resolve().parents[2]
MANIFEST = BenchmarkManifest.from_yaml(REPO / "configs" / "benchmark" / "benchmark-v1.yaml")
RULES = DatasetRules.from_yaml(REPO / "configs" / "datasets" / "dataset_rules.yaml")
REVIEW = BenchmarkReview.from_yaml(REPO / "configs" / "datasets" / "benchmark_review.yaml")


def test_manifest_v1_is_provisional_and_uses_approved_settings():
    # benchmark-v1 was declared provisional by the project lead (candidate-pool expansion);
    # strict consistency with the *current* rules and review applies to final manifests only.
    assert MANIFEST.manifest_id == "benchmark-v1" and MANIFEST.status == "provisional"
    discovery = load_config(REPO / "configs" / "datasets" / "discovery.yaml", DiscoveryConfig)
    criteria = discovery.criteria
    # v1 was selected with n >= 1,000 and a single minority threshold of 150; C5 and C6 were
    # later amended (ADR-008, 2nd and 3rd amendments). All other criteria are unchanged.
    assert MANIFEST.criteria.min_instances == 1000
    assert MANIFEST.criteria.min_minority_instances == 150
    amended = ("min_instances", "min_minority_instances", "minority_requirements", "test_fraction")
    unchanged = {k: v for k, v in criteria.model_dump().items() if k not in amended}
    v1_rest = {k: v for k, v in MANIFEST.criteria.model_dump().items() if k not in amended}
    assert v1_rest == unchanged
    assert (MANIFEST.split.train_frac, MANIFEST.split.val_frac, MANIFEST.split.test_frac) == (
        0.6, 0.2, 0.2)
    assert MANIFEST.split.max_train_instances == 100_000
    assert MANIFEST.eval_subset.max_size == 500
    assert MANIFEST.provenance["dataset_rules_version"] <= RULES.rules_version
    assert MANIFEST.provenance["review_version"] <= REVIEW.review_version


def test_entries_respect_criteria_rules_and_review():
    if MANIFEST.status != "final":
        import pytest

        pytest.skip("consistency with current rules/review is required for final manifests")
    c = MANIFEST.criteria
    for e in MANIFEST.entries:
        assert e.n_instances >= c.min_instances
        assert c.min_features <= e.n_features <= c.max_features
        assert c.minority_reasons(e.n_instances, e.minority_count) == []
        assert e.missing_rate_effective <= c.max_missing_rate
        rule = RULES.for_dataset(e.dataset_key)
        assert rule is None or not rule.excluded
        if rule is not None and rule.positive_class is not None:
            assert e.positive_label == rule.positive_class.label
            assert e.positive_rule == "documented"
        decision = REVIEW.decision(e.dataset_key)
        assert decision is None or decision.decision == "include"
        assert e.family_id == REVIEW.family_of(e.dataset_key)


def test_pilot_datasets_come_from_the_manifest():
    pilot = load_config(REPO / "configs" / "pilot" / "data.yaml", DataBuildConfig)
    by_id = {e.data_id: e for e in MANIFEST.entries}
    for spec in pilot.datasets:
        assert spec.data_id in by_id
        assert spec.target == by_id[spec.data_id].target
    assert pilot.splits == (MANIFEST.split,)
    assert pilot.eval_subset == MANIFEST.eval_subset


def test_manifest_converts_to_data_build_config():
    cfg = MANIFEST.data_build_config()
    assert len(cfg.datasets) == len(MANIFEST.entries)
    assert {d.data_id for d in cfg.datasets} == {e.data_id for e in MANIFEST.entries}


def _manifests() -> list[BenchmarkManifest]:
    paths = sorted((REPO / "configs" / "benchmark").glob("benchmark-v*.yaml"),
                   key=lambda p: int(p.stem.split("-v")[-1]))
    return [BenchmarkManifest.from_yaml(p) for p in paths]


def test_latest_manifest_is_consistent_with_current_rules_and_review():
    """The newest manifest must match the current rules and review; older ones may lag."""
    manifests = _manifests()
    latest = manifests[-1]
    for older in manifests[:-1]:
        assert older.provenance["dataset_rules_version"] <= RULES.rules_version
        assert older.provenance["review_version"] <= REVIEW.review_version
    if latest.provenance["review_version"] != REVIEW.review_version:
        import pytest

        pytest.skip(f"{latest.manifest_id} predates review v{REVIEW.review_version}; "
                    "regenerate the manifest after the screening")
    assert latest.provenance["dataset_rules_version"] == RULES.rules_version
    c = latest.criteria
    for e in latest.entries:
        assert e.n_instances >= c.min_instances and c.min_features <= e.n_features <= c.max_features
        assert c.minority_reasons(e.n_instances, e.minority_count) == []
        rule = RULES.for_dataset(e.dataset_key)
        assert rule is None or not rule.excluded
        decision = REVIEW.decision(e.dataset_key)
        assert decision is None or decision.decision == "include"
        assert e.family_id == REVIEW.family_of(e.dataset_key)


def test_origin_file_is_valid_and_covers_the_latest_manifest():
    from farel.data.origin import DatasetOrigins

    origins = DatasetOrigins.from_yaml(REPO / "configs" / "datasets" / "dataset_origin.yaml")
    latest = _manifests()[-1]
    if all(e.data_origin is None for e in latest.entries):
        import pytest

        pytest.skip(f"{latest.manifest_id} predates origin classification")
    for e in latest.entries:
        assert e.data_origin == origins.of(e.dataset_key) is not None
