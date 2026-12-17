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
BENCHMARK_DIR = REPO / "configs" / "benchmark"
MANIFEST = BenchmarkManifest.from_yaml(BENCHMARK_DIR / "benchmark-v1.yaml")
RULES = DatasetRules.from_yaml(REPO / "configs" / "datasets" / "dataset_rules.yaml")
REVIEW = BenchmarkReview.from_yaml(REPO / "configs" / "datasets" / "benchmark_review.yaml")


def _manifests() -> list[BenchmarkManifest]:
    paths = sorted(BENCHMARK_DIR.glob("benchmark-v*.yaml"),
                   key=lambda p: int(p.stem.split("-v")[-1]))
    return [BenchmarkManifest.from_yaml(p) for p in paths]


def _final() -> BenchmarkManifest:
    """The single final manifest: the benchmark used by the experiments."""
    finals = [m for m in _manifests() if m.status == "final"]
    assert len(finals) == 1, [m.manifest_id for m in finals]
    return finals[0]


def test_manifest_v1_history_and_approved_settings():
    # benchmark-v1 was declared provisional by the project lead (candidate-pool expansion) and
    # is now superseded; strict consistency with the *current* rules and review applies to the
    # final manifest only.
    assert MANIFEST.manifest_id == "benchmark-v1" and MANIFEST.status == "superseded"
    discovery = load_config(REPO / "configs" / "datasets" / "discovery.yaml", DiscoveryConfig)
    criteria = discovery.criteria
    # v1 was selected with n >= 1,000 and a single minority threshold of 150; C5 and C6 were
    # later amended (ADR-008, 2nd and 3rd amendments). All other criteria are unchanged.
    assert MANIFEST.criteria.min_instances == 1000
    assert MANIFEST.criteria.min_minority_instances == 150
    amended = ("min_instances", "min_minority_instances", "minority_requirements", "test_fraction",
               "max_abs_standardized_value")  # C11 added later (seventh amendment)
    unchanged = {k: v for k, v in criteria.model_dump().items() if k not in amended}
    v1_rest = {k: v for k, v in MANIFEST.criteria.model_dump().items() if k not in amended}
    assert v1_rest == unchanged
    assert (MANIFEST.split.train_frac, MANIFEST.split.val_frac, MANIFEST.split.test_frac) == (
        0.6, 0.2, 0.2)
    assert MANIFEST.split.max_train_instances == 100_000
    assert MANIFEST.eval_subset.max_size == 500
    assert MANIFEST.provenance["dataset_rules_version"] <= RULES.rules_version
    assert MANIFEST.provenance["review_version"] <= REVIEW.review_version


def test_manifest_statuses_and_history():
    """Exactly one final manifest, the newest; every earlier one is kept and superseded."""
    manifests = _manifests()
    assert [m.manifest_id for m in manifests] == [f"benchmark-v{i}"
                                                   for i in range(1, len(manifests) + 1)]
    assert manifests[-1].status == "final"
    assert all(m.status == "superseded" for m in manifests[:-1])


def test_final_manifest_entries_respect_criteria_rules_and_review():
    final = _final()
    c = final.criteria
    assert final.provenance["review_version"] == REVIEW.review_version
    assert final.provenance["dataset_rules_version"] == RULES.rules_version
    assert len({e.dataset_key for e in final.entries}) == len(final.entries)
    for e in final.entries:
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
    final = _final()
    by_id = {e.data_id: e for e in final.entries if e.source == "openml"}
    for spec in pilot.datasets:
        assert spec.data_id in by_id
        assert spec.target == by_id[spec.data_id].target
    assert pilot.splits == (final.split,)
    assert pilot.eval_subset == final.eval_subset


def test_manifests_convert_to_data_build_config():
    for m in _manifests():
        cfg = m.data_build_config()
        assert len(cfg.datasets) == len(m.entries)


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


# Benchmark freeze (project lead, 2026-12-17; ADR-008 sixth and seventh amendments). Any change
# to the final manifest or to the eligibility criteria fails here and requires a new approved
# decision.
FROZEN_MANIFEST = "benchmark-v6.yaml"
FROZEN_MANIFEST_SHA256 = "3c846400eeff4760b7f66bec3020ff9c6780dbe408f0e27b0ea71881b0c6b32e"


def test_final_benchmark_is_frozen():
    import hashlib

    final = _final()
    assert final.manifest_id == "benchmark-v6"
    data = (BENCHMARK_DIR / FROZEN_MANIFEST).read_bytes()
    assert hashlib.sha256(data).hexdigest() == FROZEN_MANIFEST_SHA256
    assert len(final.entries) == 19
    units = {e.family_id or e.dataset_key for e in final.entries}
    assert len(units) == 15


def test_numerical_criterion_c11_applied_consistently():
    """C11 evidence (all benchmark-v5 datasets) agrees with the final manifest and the review."""
    import pandas as pd

    final = _final()
    threshold = final.criteria.max_abs_standardized_value
    assert threshold == 100
    check = pd.read_csv(REPO / "docs" / "datasets" / "benchmark-v6-numerical-check.csv")
    v5 = BenchmarkManifest.from_yaml(BENCHMARK_DIR / "benchmark-v5.yaml")
    assert set(check.dataset_key) == {e.dataset_key for e in v5.entries}
    assert (check.c11_threshold == threshold).all()
    assert (check.c11_pass == (check.max_abs_z <= threshold)).all()
    assert (check.c11_pass == (check.cells_above == 0)).all()
    final_keys = {e.dataset_key for e in final.entries}
    assert set(check.loc[check.c11_pass, "dataset_key"]) == final_keys
    for key in check.loc[~check.c11_pass, "dataset_key"]:
        decision = REVIEW.decision(key)
        assert decision is not None and decision.decision == "exclude"
        assert decision.criteria == ("C11",)
    assert (check.in_benchmark_v6 == check.dataset_key.isin(final_keys)).all()


def test_eligibility_criteria_are_frozen_at_the_final_manifest():
    discovery = load_config(REPO / "configs" / "datasets" / "discovery.yaml", DiscoveryConfig)
    assert discovery.criteria == _final().criteria
