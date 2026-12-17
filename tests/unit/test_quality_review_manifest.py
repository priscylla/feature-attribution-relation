from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from farel.data.quality import (
    EXCLUDE_BINARIZED,
    QualityThresholds,
    data_quality,
    description_checks,
    quality_flags,
    runs_test_z,
)
from farel.data.review import BenchmarkReview, DatasetFamily, ReviewDecision, apply_review

# --------------------------------------------------------------------------- descriptions


@pytest.mark.parametrize("text, exclusions, flags", [
    ("Binarized version of the original data set (see version 1). It converts the numeric "
     "target", [EXCLUDE_BINARIZED], []),
    ("Dataset used in the tabular data benchmark https://github.com/LeoGrin/tabular-benchmark, "
     "transformed in the same way.", [], ["review_provenance:benchmark_transformed"]),
    ("All data is from one continuous EEG measurement ... All values are in chronological order",
     [], ["review_provenance:temporal"]),
    ("This dataset is ordered. It first contains all signal observations", [],
     ["review_provenance:ordered_rows"]),
    ("The first 60000 samples are the train set, and the last 16000 samples are the test set.",
     [], ["review_provenance:predefined_split"]),
    ("The identity of the datasets and the type of data is concealed", [],
     ["review_provenance:concealed_provenance"]),
    ("Measurements with repeated measures per patient", [],
     ["review_provenance:grouped_observations"]),
    ("A plain description of chemical descriptors.", [], []),
    (None, [], []),
])
def test_description_checks(text, exclusions, flags):
    # Short example texts also trigger the documentation-length check, tested separately.
    got_exclusions, got_flags = description_checks(text)
    assert [e for e in got_exclusions if e != "insufficient_provenance_documentation"] == exclusions
    assert got_flags == flags


# --------------------------------------------------------------------------- data quality


def test_runs_test_z():
    alternating = np.array([0, 1] * 200)
    blocks = np.array([0] * 200 + [1] * 200)
    rng = np.random.default_rng(0)
    assert runs_test_z(alternating) > 10
    assert runs_test_z(blocks) < -10
    assert abs(runs_test_z(rng.integers(0, 2, 400))) < 3
    assert runs_test_z(np.zeros(10)) == 0.0


def test_data_quality_duplicates_conflicts_and_order():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100)})
    y = pd.Series(rng.choice(["p", "n"], size=100))
    X.iloc[10] = X.iloc[0]
    y.iloc[10] = y.iloc[0]          # exact duplicates (features + label)
    X.iloc[12] = X.iloc[2]
    y.iloc[12] = y.iloc[2]
    X.iloc[11] = X.iloc[1]
    y.iloc[11] = "p" if y.iloc[1] == "n" else "n"   # conflicting label
    q = data_quality(X, y)
    assert q["duplicate_rows"] == 2 and q["conflicting_rows"] == 2
    assert q["nonfinite_values"] == 0 and abs(q["target_runs_z"]) < 4
    flags = quality_flags(q, QualityThresholds())
    assert any(f.startswith("review_quality:duplicate_rows") for f in flags)
    assert any(f.startswith("review_quality:conflicting_labels") for f in flags)
    assert not any("row_order" in f for f in flags)

    t = np.arange(500)
    series = pd.DataFrame({"s1": np.sin(t / 20), "s2": np.cos(t / 30)})
    q2 = data_quality(series, pd.Series((np.sin(t / 20) > 0).astype(int)))
    assert any("row_order_dependence" in f for f in quality_flags(q2, QualityThresholds()))
    X3 = X.copy()
    X3.iloc[5, 0] = np.inf
    assert data_quality(X3, y)["nonfinite_values"] == 1
    X4 = X.copy()
    X4.iloc[[3, 4], 1] = -999.0
    q4 = data_quality(X4, y)
    assert q4["sentinel_code_cells"] == 2 and q4["sentinel_code_rows"] == 2
    assert any("possible_sentinel_codes:2_cells_2_rows" in f
               for f in quality_flags(q4, QualityThresholds()))


# --------------------------------------------------------------------------- review


def test_review_validation():
    with pytest.raises(ValidationError, match="criteria"):
        ReviewDecision(dataset_key="d", decision="exclude", reason="why not", evidence="evidence")
    with pytest.raises(ValidationError, match="resolves"):
        ReviewDecision(dataset_key="d", decision="include", reason="why not", evidence="evidence")
    d = ReviewDecision(dataset_key="d", decision="exclude", criteria=("C1",), reason="reason",
                       evidence="evidence")
    with pytest.raises(ValidationError, match="Duplicate"):
        BenchmarkReview(review_version=1, decisions=(d, d))
    fam = DatasetFamily(family_id="f", description="family", members=("a", "b"))
    with pytest.raises(ValidationError, match="more than one family"):
        BenchmarkReview(review_version=1, families=(fam, fam))


def test_apply_review():
    inv = pd.DataFrame({
        "dataset_key": ["openml-1", "openml-2", "openml-3", None],
        "eligibility": ["eligible", "pending_review", "pending_review", "excluded"],
        "reasons": ["", "", "", "task_not_found"],
        "review_notes": ["", "review_quality:duplicate_rows:0.02",
                         "review_quality:duplicate_rows:0.02;review_provenance:temporal", ""],
        "excluded_at_tier": ["", "", "", "resolution"],
    })
    review = BenchmarkReview(
        review_version=1,
        decisions=(
            ReviewDecision(dataset_key="openml-1", decision="exclude", criteria=("C9",),
                           reason="older version", evidence="see v2"),
            ReviewDecision(dataset_key="openml-2", decision="include",
                           resolves=("review_quality:duplicate_rows",),
                           reason="duplicates are genuine repeated measurements",
                           evidence="codebook"),
            ReviewDecision(dataset_key="openml-3", decision="include",
                           resolves=("review_quality:duplicate_rows",), reason="reason",
                           evidence="evidence"),
        ),
        families=(DatasetFamily(family_id="fam", description="a family",
                                members=("openml-2", "openml-3")),),
    )
    once = apply_review(inv, review)
    twice = apply_review(once, review)
    pd.testing.assert_frame_equal(once, twice)  # idempotent
    out = once.set_index("dataset_key", drop=False)
    assert out.loc["openml-1", "eligibility"] == "excluded"
    assert out.loc["openml-1", "reasons"] == "review_excluded:C9"
    assert out.loc["openml-1", "excluded_at_tier"] == "review"
    assert out.loc["openml-2", "eligibility"] == "eligible"
    assert out.loc["openml-3", "eligibility"] == "pending_review"  # temporal flag unresolved
    assert out.loc["openml-3", "review_notes"] == "review_provenance:temporal"
    assert out.loc["openml-2", "family_id"] == "fam"


# --------------------------------------------------------------------------- manifest


def test_manifest_from_inventory_roundtrip(tmp_path):
    from farel.data.manifest import BenchmarkManifest, manifest_entries
    from farel.data.specs import EligibilityCriteria, EvalSubsetConfig, SplitConfig

    inv = pd.DataFrame([{
        "dataset_key": "openml-44", "data_id": 44, "name": "spambase", "version": 1,
        "md5_checksum": "abc", "upload_date": "2014-04-01", "target": "class",
        "positive_label": "1", "positive_rule": "minority", "n_instances": 4601,
        "n_predictors": 57, "minority_count": 1813, "missing_rate_effective": 0.0,
        "family_id": None, "source_labels": "tabzilla;openml-cc18", "task_ids": "43;9946",
        "review_decision": None, "eligibility": "eligible",
    }, {"dataset_key": "openml-1", "eligibility": "excluded"}])
    entries = manifest_entries(inv, test_frac=0.2)
    assert len(entries) == 1
    no_tasks = inv.copy()
    no_tasks.loc[0, "task_ids"] = float("nan")  # found via an OpenML dataset query only
    assert manifest_entries(no_tasks, test_frac=0.2)[0].task_ids == ()
    e = entries[0]
    assert e.expected_test_size == 920 and e.expected_test_minority == 363
    assert e.sources == ("openml-cc18", "tabzilla") and e.task_ids == (43, 9946)
    manifest = BenchmarkManifest(
        manifest_id="test-v1", status="final", created_at_utc="2026-12-17T00:00:00+00:00",
        description="t", criteria=EligibilityCriteria(min_instances=1000),
        split=SplitConfig(max_train_instances=100_000), eval_subset=EvalSubsetConfig(),
        entries=tuple(entries))
    manifest.to_yaml(tmp_path / "m.yaml", "# header\n")
    back = BenchmarkManifest.from_yaml(tmp_path / "m.yaml")
    assert back == manifest
    cfg = back.data_build_config()
    assert cfg.datasets[0].data_id == 44 and cfg.splits[0].max_train_instances == 100_000


@pytest.mark.parametrize("text, name, expected", [
    ("Subsampling of the dataset credit (44089) with seed=4 args.nrows=2000 " * 2, None,
     ["upstream_subsample"]),
    ("Banknote Authentication - benchmark version. Sampling: a fixed random subset of 1,000 out "
     "of 1,372 source rows, without replacement. " * 2, None, ["upstream_subsample"]),
    (None, "BNG(kr-vs-kp)", ["upstream_generated_data"]),
    ("randomly create description", "dummy", ["insufficient_provenance_documentation"]),
    ("**Author**:   **Source**: Unknown - Date unknown   **Please cite**:", "x",
     ["insufficient_provenance_documentation"]),
])
def test_description_provenance_exclusions(text, name, expected):
    exclusions, _ = description_checks(text, name)
    assert exclusions == expected


def test_documented_description_is_not_flagged_as_undocumented():
    text = ("**Author**: Mark Hopkins **Source**: UCI. SPAM E-mail Database. The spam concept "
            "is diverse: advertisements for products and websites, make money fast schemes, "
            "chain letters. Our collection of spam e-mails came from our postmaster.")
    assert description_checks(text, "spambase") == ([], [])


def test_flag_decisions_apply_unless_an_individual_decision_exists():
    from farel.data.review import FlagDecision

    inv = pd.DataFrame({
        "dataset_key": ["openml-1", "openml-2", "openml-3"],
        "eligibility": ["pending_data_checks"] * 3,
        "reasons": ["", "", ""],
        "review_notes": ["review_provenance:benchmark_transformed", "",
                         "review_provenance:benchmark_transformed"],
        "excluded_at_tier": ["", "", ""],
    })
    review = BenchmarkReview(
        review_version=1,
        flag_decisions=(FlagDecision(flag="review_provenance:benchmark_transformed",
                                     criteria=("C9",), reason="documented transformation",
                                     evidence="paper section"),),
        decisions=(ReviewDecision(dataset_key="openml-3", decision="include",
                                  resolves=("review_provenance:benchmark_transformed",),
                                  reason="verified untransformed", evidence="evidence"),),
    )
    out = apply_review(inv, review).set_index("dataset_key")
    assert out.loc["openml-1", "eligibility"] == "excluded"
    assert out.loc["openml-1", "reasons"] == "review_excluded:C9"
    assert out.loc["openml-1", "review_decision"].startswith("exclude: [flag rule")
    assert out.loc["openml-2", "eligibility"] == "pending_data_checks"
    assert out.loc["openml-3", "eligibility"] == "pending_data_checks"  # individual wins
