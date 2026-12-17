"""Reproducible external (UCI, PMLB) screening run and benchmark verification.

``run_external_screening`` screens the pinned UCI and PMLB catalogues with the
same criteria, dataset rules, feature overrides and review as the OpenML
inventory (ADR-008, 4th amendment) and writes:

* ``uci_catalogue.csv``, ``pmlb_catalogue.csv``: catalogue snapshots (reused
  when present, so a re-run screens the same snapshot);
* ``openml_content_fingerprints.csv``: content fingerprints of the OpenML
  datasets used for cross-repository overlap;
* ``external_screening.csv``: one row per external candidate with status,
  reasons and the reviewed decision;
* ``external_provenance.json``.

``verify_benchmark`` materialises every dataset of a manifest through the data
pipeline (dataset, split, prepared data, explanation subset), checks the
artifact integrity markers and returns the realised partition sizes.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

PMLB_COMMIT = "7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68"
# The 11M-row OpenML HIGGS (45570) is the same source as the included 23512; not fingerprinted.
FINGERPRINT_SKIP = ("openml-45570",)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _openml_cached(cache: Path, data_id: int) -> bool:
    d = cache / "openml" / "org" / "openml" / "www" / "datasets" / str(int(data_id))
    if not d.exists():
        return False
    return any(f.suffix in (".pq", ".arff", ".pkl") and f.stat().st_size > 0
               and not f.name.startswith("features") for f in d.glob("*"))


def load_catalogues(out_dir: Path, cache: Path, pmlb_commit: str = PMLB_COMMIT,
                    progress: Callable[[str], None] | None = None) -> pd.DataFrame:
    """UCI + PMLB catalogues; snapshots in ``out_dir`` are reused, otherwise built and saved."""
    from farel.data.external import pmlb_catalogue, uci_catalogue

    log = progress or (lambda _m: None)
    frames = []
    for name, build in (("uci_catalogue.csv", lambda: uci_catalogue(cache / "external", log)),
                        ("pmlb_catalogue.csv", lambda: pmlb_catalogue(pmlb_commit,
                                                                      cache / "external"))):
        path = out_dir / name
        if path.exists():
            log(f"reusing catalogue snapshot {path}")
            frames.append(pd.read_csv(path))
            continue
        df = build()
        df["retrieved_utc"] = _now()
        df.to_csv(path, index=False)
        frames.append(df)
    cat = pd.concat(frames, ignore_index=True)
    return cat.astype(object).where(pd.notna(cat), None)


def run_external_screening(inventory_dir: Path, out_dir: Path, cache: Path, criteria,
                           rules, review, overrides,
                           progress: Callable[[str], None] | None = None,
                           pmlb_commit: str = PMLB_COMMIT) -> pd.DataFrame:
    from farel.data.external import (
        content_fingerprints,
        load_external,
        normalise_name,
        screen_external,
    )
    from farel.data.quality import QualityThresholds
    from farel.data.review import apply_review
    from farel.data.rules import apply_sentinels
    from farel.data.sources.openml_source import load_openml
    from farel.data.specs import FeatureTypingConfig, OpenMLDatasetSpec
    from farel.storage.store import environment_info

    log = progress or (lambda _m: None)
    out_dir.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(inventory_dir / "inventory.csv")
    names: dict[str, list[str]] = {}
    for r in inv.dropna(subset=["dataset_key"]).itertuples():
        names.setdefault(normalise_name(r.name), []).append(r.dataset_key)
    status = dict(zip(inv.dataset_key, inv.eligibility, strict=True))

    # Fingerprints: every eligible OpenML dataset, plus every other candidate that passed
    # tiers 1-2 and whose data is already cached from earlier tier-3 checks. Candidates
    # excluded on documentation before tier 3 are not downloaded (name overlap still applies).
    fp_path = out_dir / "openml_content_fingerprints.csv"
    fps: dict[str, tuple[str, str]] = {}
    if fp_path.exists():
        cached = pd.read_csv(fp_path, index_col=0)
        fps.update({k: (r.fine, r.coarse) for k, r in cached.iterrows()})
    checked = inv[~inv.excluded_at_tier.fillna("").isin(["resolution", "tier1", "tier2"])
                  & inv.dataset_key.notna() & ~inv.dataset_key.isin(FINGERPRINT_SKIP)]
    checked = checked[(checked.eligibility == "eligible")
                      | checked.data_id.apply(lambda d: _openml_cached(cache, d))]
    log(f"OpenML datasets to fingerprint: {len(checked)}")
    for r in checked.itertuples():
        if r.dataset_key in fps:
            continue
        try:
            raw = load_openml(OpenMLDatasetSpec(data_id=int(r.data_id), target=r.target), cache)
            keep = ~raw.y.isna().to_numpy()
            X = raw.X.loc[keep].reset_index(drop=True)
            y = raw.y.loc[keep].reset_index(drop=True)
            X, _ = apply_sentinels(X, rules.for_dataset(r.dataset_key))
            fps[r.dataset_key] = content_fingerprints(X, y)
        except Exception as exc:  # reported; the dataset keeps name-based overlap only
            log(f"fingerprint failed {r.dataset_key}: {exc!r}")
    pd.DataFrame(fps, index=["fine", "coarse"]).T.to_csv(fp_path)

    cat = load_catalogues(out_dir, cache, pmlb_commit, log)
    res = screen_external(cat, criteria, lambda row: load_external(row, cache / "external"),
                          names, fps, status, FeatureTypingConfig(), QualityThresholds(),
                          progress=log, overrides=overrides, rules=rules)
    res = apply_review(res.rename(columns={"external_key": "dataset_key"}), review).rename(
        columns={"dataset_key": "external_key"})
    res.to_csv(out_dir / "external_screening.csv", index=False)
    uci = cat[cat.source == "uci"]
    prov = {
        "generated_at_utc": _now(),
        "command": "farel data external",
        "openml_inventory": str(inventory_dir),
        "review_version": review.review_version,
        "dataset_rules_version": rules.rules_version,
        "criteria": criteria.model_dump(mode="json"),
        "pmlb_commit": pmlb_commit,
        "uci_catalogue_retrieved_utc": (str(uci["retrieved_utc"].iloc[0])
                                        if len(uci) and "retrieved_utc" in uci else None),
        "environment": environment_info(),
    }
    (out_dir / "external_provenance.json").write_text(json.dumps(prov, indent=2, sort_keys=True))
    return res


def standardized_extremes(prepared: pd.DataFrame, threshold: float | None = None) -> dict:
    """C11 statistics of a prepared matrix (training-median imputation + standardisation).

    Returns the largest absolute standardised value over all partitions, where it occurs,
    the largest value in the training partition, and the number of cells, rows and
    explanation-relevant partitions above ``threshold``.
    """
    import numpy as np

    from farel.data.pipeline import ID_COL, PART_COL, Y_COL

    cols = [c for c in prepared.columns if c not in (ID_COL, PART_COL, Y_COL)]
    z = np.abs(prepared[cols].to_numpy(dtype=float))
    if not np.isfinite(z).all():
        raise ValueError("prepared matrix contains non-finite values")
    flat = int(np.argmax(z))
    row, col = divmod(flat, z.shape[1])
    train = (prepared[PART_COL] == "train").to_numpy()
    out = {
        "max_abs_z": float(z[row, col]),
        "max_abs_z_partition": str(prepared[PART_COL].iloc[row]),
        "max_abs_z_feature": cols[col],
        "max_abs_z_train": float(z[train].max()) if train.any() else float("nan"),
    }
    if threshold is not None:
        above = z > threshold
        out.update({
            "c11_threshold": float(threshold),
            "c11_cells_above": int(above.sum()),
            "c11_rows_above": int(above.any(axis=1).sum()),
            "c11_features_above": int(above.any(axis=0).sum()),
            "c11_pass": bool(not above.any()),
        })
    return out


def verify_benchmark(manifest, store, cache: Path, overrides, rules,
                     max_abs_z: float | None = None) -> pd.DataFrame:
    """Build every manifest dataset through the pipeline; one row of realised sizes per dataset.

    ``max_abs_z``: C11 threshold (default: the manifest's criterion, if any).
    """
    from farel.data.pipeline import (
        STAGE_DATASETS,
        STAGE_EVAL,
        STAGE_PREPARED,
        STAGE_SPLITS,
        build_data,
    )
    from farel.storage import read_json

    built = build_data(manifest.data_build_config(), store, cache, overrides, rules)
    entries = {e.dataset_key: e for e in manifest.entries}
    if max_abs_z is None:
        max_abs_z = manifest.criteria.max_abs_standardized_value
    rows = []
    for r in built.itertuples():
        problems = []
        for stage, art in ((STAGE_DATASETS, r.dataset_id), (STAGE_SPLITS, r.split_id),
                           (STAGE_PREPARED, r.prepared_id), (STAGE_EVAL, r.eval_set_id)):
            problems += [f"{stage}: {p}" for p in store.verify(stage, art)]
        meta = read_json(store.path(STAGE_DATASETS, r.dataset_id) / "metadata.json")
        sp = store.marker(STAGE_SPLITS, r.split_id)["summary"]["partition_sizes"]
        ev = store.marker(STAGE_EVAL, r.eval_set_id)["summary"]
        e = entries.get(r.dataset_key)
        rows.append({
            "dataset_key": r.dataset_key,
            "n_rows": meta["n_instances"], "n_features": meta["n_features"],
            "excluded_instances": len(meta.get("excluded_instances") or []),
            "missing_rate": meta.get("missing_rate"),
            "positive_label": meta["target"]["positive_label"],
            "positive_rule": meta["target"].get("rule"),
            "manifest_positive_label": e.positive_label if e else None,
            "train": sp.get("train"), "unused": sp.get("unused", 0), "val": sp.get("val"),
            "test": ev["n_test"], "subset": ev["n_selected"],
            "test_minority": ev["test_minority_count"],
            "subset_minority": ev["subset_minority_count"],
            "subset_minority_flag": ev["subset_minority_insufficient"],
            **standardized_extremes(
                pd.read_parquet(store.path(STAGE_PREPARED, r.prepared_id) / "X.parquet"),
                max_abs_z),
            "integrity_problems": "; ".join(problems),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- committed snapshots

SNAPSHOT_OPENML_COLUMNS = (
    'data_id', 'dataset_key', 'name', 'version', 'openml_status', 'md5_checksum',
    'upload_date', 'target', 'sources', 'source_labels', 'n_source_collections', 'task_ids',
    'task_statuses', 'n_instances', 'n_classes', 'target_n_classes', 'minority_size',
    'majority_size', 'minority_fraction', 'minority_count', 'n_predictors',
    'n_numeric_predictors', 'n_nominal_predictors', 'n_unsupported_predictors',
    'n_binary_features', 'predictor_missing_rate', 'missing_rate_effective',
    'positive_label', 'positive_rule', 'q_duplicate_rate', 'q_conflicting_rate',
    'q_target_runs_z', 'q_feature_acf1_median', 'q_nonfinite_values',
    'q_sentinel_code_cells', 'eligibility', 'excluded_at_tier', 'reasons', 'review_notes',
    'review_decision', 'dataset_rule', 'family_id', 'duplicate_group', 'checks_completed',
)

SNAPSHOT_EXTERNAL_COLUMNS = (
    'external_key', 'source', 'source_id', 'name', 'n_instances', 'n_features',
    'minority_count', 'missing_rate_effective', 'target', 'positive_label', 'positive_rule',
    'eligibility', 'excluded_at_tier', 'reasons', 'review_notes', 'review_decision',
    'family_id', 'openml_name_matches', 'openml_content_matches', 'content_fingerprint',
    'q_duplicate_rate', 'q_conflicting_rate', 'q_target_runs_z', 'q_feature_acf1_median',
    'provenance_url', 'data_url',
)


def write_screening_snapshot(inventory_dir: Path, external_csv: Path | None, prefix: Path,
                             provenance: dict | None = None) -> list[Path]:
    """Committed screening snapshot of a run (format of the benchmark-v4/v5 snapshots).

    Writes ``<prefix>-screening-openml.csv`` (one row per OpenML candidate),
    ``<prefix>-screening-external.csv`` (UCI/PMLB, sorted by key),
    ``<prefix>-related-pairs.csv`` (sorted) and, if given,
    ``<prefix>-screening.provenance.json``.
    """
    prefix.parent.mkdir(parents=True, exist_ok=True)
    out = [Path(f"{prefix}-screening-openml.csv"), Path(f"{prefix}-related-pairs.csv")]
    pd.read_csv(inventory_dir / "inventory.csv").reindex(
        columns=list(SNAPSHOT_OPENML_COLUMNS)).to_csv(out[0], index=False)
    pd.read_csv(inventory_dir / "related_pairs.csv").sort_values(["key_a", "key_b"]).to_csv(
        out[1], index=False)
    if external_csv is not None:
        out.append(Path(f"{prefix}-screening-external.csv"))
        pd.read_csv(external_csv).reindex(columns=list(SNAPSHOT_EXTERNAL_COLUMNS)).sort_values(
            "external_key", kind="stable").to_csv(out[-1], index=False)
    if provenance is not None:
        out.append(Path(f"{prefix}-screening.provenance.json"))
        out[-1].write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    return out
