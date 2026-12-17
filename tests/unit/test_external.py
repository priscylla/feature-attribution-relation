"""External catalogues (UCI, PMLB): parsing, overlap fingerprints and screening."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from farel.data.external import (
    content_fingerprint,
    normalise_name,
    parse_uci_page,
    screen_external,
)
from farel.data.quality import QualityThresholds
from farel.data.specs import EligibilityCriteria, FeatureTypingConfig

PAGE = """
<p><span class="x">Data were extracted from images of genuine and forged banknotes.</span></p>
<div><h1 class="t">Dataset Characteristics</h1> <p class="text-md">Multivariate</p></div>
<div><h1 class="t">Associated Tasks</h1> <p class="text-md">Classification</p></div>
<div><h1 class="t">Feature Type</h1> <p class="text-md">Real</p></div>
<div><h1 class="t"># Instances</h1> <p class="text-md">1,372</p></div>
<div><h1 class="t"># Features</h1> <p class="text-md">4</p></div>
<p class="text-md font-semibold">Additional Information</p>  <div>   <p class="w">Wavelet
features extracted from images.</p></div>
<table class="tbl"><thead><tr><th>Variable Name</th><th>Role</th><th>Type</th></tr></thead>
<tbody><tr><td>variance</td><td>Feature</td><td>Continuous</td><td></td><td></td><td>no</td></tr>
<tr><td>class</td><td>Target</td><td>Integer</td><td></td><td></td><td>no</td></tr></tbody></table>
"""


def test_parse_uci_page():
    f = parse_uci_page(PAGE)
    assert f["Associated Tasks"] == "Classification" and f["# Instances"] == "1,372"
    assert f["variables"] == [
        {"name": "variance", "role": "Feature", "type": "Continuous", "missing": "no"},
        {"name": "class", "role": "Target", "type": "Integer", "missing": "no"},
    ]
    assert f["abstract"].startswith("Data were extracted")
    assert "Wavelet features" in f["info"]["Additional Information"]


def test_content_fingerprint_ignores_names_order_coding_and_precision():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=50), "b": rng.integers(0, 9, 50).astype(float)})
    y = np.where(rng.random(50) < 0.3, "pos", "neg")
    perm = rng.permutation(50)
    X2 = X.iloc[perm][["b", "a"]].reset_index(drop=True)
    X2.columns = ["V1", "V2"]
    X2["V2"] = X2["V2"].astype(np.float32)
    y2 = np.where(y[perm] == "pos", 1, 0)
    assert content_fingerprint(X, y) == content_fingerprint(X2, y2)
    X3 = X.copy()
    X3.loc[0, "a"] += 0.5
    assert content_fingerprint(X3, y) != content_fingerprint(X, y)


def test_coarse_fingerprint_absorbs_fixed_decimal_storage():
    from farel.data.external import content_fingerprints

    X = pd.DataFrame({"a": [0.0009737, 0.0007929, 12.345678], "b": [1.0, 2.0, 3.0]})
    stored = pd.DataFrame({"a": [0.000974, 0.000793, 12.345678], "b": [1.0, 2.0, 3.0]})
    fine_x, coarse_x = content_fingerprints(X, [0, 1, 0])
    fine_s, coarse_s = content_fingerprints(stored, [0, 1, 0])
    assert fine_x == fine_s and coarse_x == coarse_s   # 6 decimals already reconcile these
    other = stored.assign(a=[0.0009737, 0.0007929, 99.0])
    assert content_fingerprints(other, [0, 1, 0])[1] != coarse_x


def _catalogue_row(**kw):
    base = {"source": "uci", "source_id": "1", "name": "Some Data", "n_instances": 800,
            "n_features": 6, "n_targets": 1, "target": "class", "target_type": "Binary",
            "tasks": "Classification", "documented": True, "page_error": False,
            "description": "Measurements of a documented physical process collected by the "
                           "donors in a controlled study; see the introductory paper for details.",
            "feature_types": json.dumps({f"f{i}": "Continuous" for i in range(6)}),
            "id_columns": "[]", "provenance_url": "u", "data_url": "d"}
    return {**base, **kw}


def test_screen_external_catalogue_and_data_tiers_and_overlap():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({f"f{i}": rng.normal(size=800) for i in range(6)})
    y = pd.Series(np.where(np.arange(800) % 3 == 0, "a", "b"))
    copy_fp = content_fingerprint(X, y)
    catalogue = pd.DataFrame([
        _catalogue_row(source_id="1", name="Copy Of Something"),
        _catalogue_row(source_id="2", name="New Data"),
        _catalogue_row(source_id="3", feature_types=json.dumps({"c": "Categorical", **{
            f"f{i}": "Continuous" for i in range(5)}})),
        _catalogue_row(source_id="4", n_instances=300),
        _catalogue_row(source="pmlb", source_id="x", documented=False, tasks=None,
                       n_targets=None, target_type=None),
        _catalogue_row(source_id="6", name="Breaks"),
        _catalogue_row(source_id="7", n_targets=0, target=None, target_type=None),
        _catalogue_row(source_id="8", n_targets=0, target=None, target_type=None,
                       n_instances=200),
    ])

    def load(r):
        if r["source_id"] == "1":
            return X, y, {c: "numeric" for c in X.columns}
        if r["source_id"] == "6":
            raise OSError("network")
        Xn = X + 1.0
        return Xn, y, {c: "numeric" for c in Xn.columns}

    out = screen_external(
        catalogue, EligibilityCriteria(min_instances=500, min_features=5, max_features=500,
                                       min_minority_instances=150),
        load, openml_names={normalise_name("New Data"): ["openml-9"]},
        openml_fingerprints={"openml-7": copy_fp}, openml_status={"openml-7": "eligible"},
        typing_config=FeatureTypingConfig(), thresholds=QualityThresholds(),
    ).set_index("external_key")
    assert out.loc["uci-1", "eligibility"] == "excluded"
    assert "copy_of_eligible_openml_dataset:openml-7" in out.loc["uci-1", "reasons"]
    assert out.loc["uci-2", "eligibility"] == "pending_review"   # same name, other content
    assert "same_name_as_openml_different_content:openml-9" in out.loc["uci-2", "review_notes"]
    assert out.loc["uci-3", "reasons"] == "categorical_predictors:1"
    assert out.loc["uci-4", "reasons"].startswith("too_few_instances")
    assert "insufficient_provenance_documentation" in out.loc["pmlb-x", "reasons"]
    assert out.loc["uci-6", "eligibility"] == "pending_review"
    assert "load_failed:OSError" in out.loc["uci-6", "review_notes"]
    assert out.loc["uci-7", "eligibility"] == "pending_review"   # metadata gap, not exclusion
    assert out.loc["uci-7", "review_notes"] == "review_metadata:no_declared_target"
    # target-independent criteria still exclude without a declared target
    assert out.loc["uci-8", "eligibility"] == "excluded"
    assert out.loc["uci-8", "reasons"].startswith("too_few_instances")


def test_parse_uci_page_uses_embedded_full_variable_list():
    import json as _json

    variables = [{"ID": i, "datasetID": 7, "name": f"v{i}", "role": "Feature",
                  "type": "Continuous", "missingValues": False} for i in range(12)]
    variables.append({"ID": 99, "datasetID": 7, "name": "income", "role": "Target",
                      "type": "Binary", "missingValues": False})
    blob = _json.dumps({"variables": variables}, separators=(",", ":")).replace('"', '\\"')
    page = PAGE + f'<script>self.__data = "{blob}";</script>'
    f = parse_uci_page(page, uci_id=7)
    assert f["variables_source"] == "embedded_json"
    assert len(f["variables"]) == 13 and f["variables"][-1]["role"] == "Target"
    assert parse_uci_page(page, uci_id=8)["variables_source"] == "html_table"


def test_fingerprint_ignores_constant_columns():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 7.0]})
    assert content_fingerprint(X.assign(flag=1.0), [0, 1, 0]) == content_fingerprint(X, [0, 1, 0])


def test_catalogue_snapshots_are_reused(tmp_path):
    """A re-run screens the saved catalogue snapshot, without contacting the repositories."""
    from farel.data.external_screening import load_catalogues

    pd.DataFrame([{"source": "uci", "source_id": "1", "name": "a", "n_instances": 600,
                   "retrieved_utc": "2026-01-01T00:00:00+00:00"}]).to_csv(
        tmp_path / "uci_catalogue.csv", index=False)
    pd.DataFrame([{"source": "pmlb", "source_id": "b", "name": "b", "n_instances": None,
                   "retrieved_utc": "2026-01-01T00:00:00+00:00"}]).to_csv(
        tmp_path / "pmlb_catalogue.csv", index=False)
    cat = load_catalogues(tmp_path, tmp_path / "no-cache")
    assert list(cat.source) == ["uci", "pmlb"]
    assert cat.n_instances.iloc[1] is None  # missing values become None for screening
    assert not (tmp_path / "no-cache").exists()


def test_screening_snapshot_columns_and_order(tmp_path):
    from farel.data.external_screening import (
        SNAPSHOT_EXTERNAL_COLUMNS,
        SNAPSHOT_OPENML_COLUMNS,
        write_screening_snapshot,
    )

    inv = tmp_path / "inv"
    inv.mkdir()
    pd.DataFrame({"dataset_key": ["openml-2", "openml-1"], "eligibility": ["eligible", "excluded"],
                  "not_in_snapshot": [1, 2]}).to_csv(inv / "inventory.csv", index=False)
    pd.DataFrame({"key_a": ["b", "a"], "key_b": ["c", "d"], "reasons": ["x", "y"]}).to_csv(
        inv / "related_pairs.csv", index=False)
    ext = tmp_path / "ext.csv"
    pd.DataFrame({"external_key": ["uci-9", "pmlb-a"], "eligibility": ["excluded", "excluded"]}
                 ).to_csv(ext, index=False)
    files = write_screening_snapshot(inv, ext, tmp_path / "out" / "bm", {"k": 1})
    assert [f.name for f in files] == ["bm-screening-openml.csv", "bm-related-pairs.csv",
                                       "bm-screening-external.csv", "bm-screening.provenance.json"]
    openml = pd.read_csv(files[0])
    assert tuple(openml.columns) == SNAPSHOT_OPENML_COLUMNS
    assert list(openml.dataset_key) == ["openml-2", "openml-1"]  # inventory order kept
    assert list(pd.read_csv(files[1]).key_a) == ["a", "b"]
    external = pd.read_csv(files[2])
    assert tuple(external.columns) == SNAPSHOT_EXTERNAL_COLUMNS
    assert list(external.external_key) == ["pmlb-a", "uci-9"]
    assert json.loads(files[3].read_text()) == {"k": 1}


def test_standardized_extremes_c11():
    from farel.data.external_screening import standardized_extremes

    X = pd.DataFrame({"_instance_id": [0, 1, 2, 3],
                      "partition": ["train", "train", "val", "test"], "_y": [0, 1, 0, 1],
                      "a": [1.0, -1.0, 0.5, -150.0], "b": [0.0, 2.0, 120.0, 0.1]})
    out = standardized_extremes(X, 100)
    assert out["max_abs_z"] == 150.0 and out["max_abs_z_partition"] == "test"
    assert out["max_abs_z_feature"] == "a" and out["max_abs_z_train"] == 2.0
    assert (out["c11_cells_above"], out["c11_rows_above"], out["c11_features_above"]) == (2, 2, 2)
    assert out["c11_pass"] is False
    assert standardized_extremes(X, 200)["c11_pass"] is True
    assert "c11_pass" not in standardized_extremes(X)
    X.loc[0, "a"] = np.inf
    with pytest.raises(ValueError):
        standardized_extremes(X, 100)
