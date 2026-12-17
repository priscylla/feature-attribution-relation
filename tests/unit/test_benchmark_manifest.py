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
    # v1 was selected with n >= 1,000; C5 was later lowered to 500 (ADR-008, 2nd amendment).
    assert MANIFEST.criteria.min_instances == 1000
    assert MANIFEST.criteria.model_copy(update={"min_instances": criteria.min_instances}) == criteria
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
        assert e.minority_count >= c.min_minority_instances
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


def test_draft_v2_is_consistent_with_current_rules_and_review():
    v2 = BenchmarkManifest.from_yaml(REPO / "configs" / "benchmark" / "benchmark-v2.yaml")
    assert v2.manifest_id == "benchmark-v2" and v2.status in ("draft", "final")
    assert v2.provenance["dataset_rules_version"] == RULES.rules_version
    assert v2.provenance["review_version"] == REVIEW.review_version
    c = v2.criteria
    for e in v2.entries:
        assert e.n_instances >= c.min_instances and c.min_features <= e.n_features <= c.max_features
        assert e.minority_count >= c.min_minority_instances
        rule = RULES.for_dataset(e.dataset_key)
        assert rule is None or not rule.excluded
        decision = REVIEW.decision(e.dataset_key)
        assert decision is None or decision.decision == "include"
        assert e.family_id == REVIEW.family_of(e.dataset_key)
