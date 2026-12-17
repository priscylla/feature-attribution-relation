"""Candidate dataset discovery, screening and inventory reporting (ADR-004).

The inventory is built from benchmark collections (OpenML suites, task lists,
dataset ids), keeping the provenance of every candidate. Screening is done in
tiers (see ``farel.data.eligibility``); tiers 1-2 need only metadata, tier 3
downloads data. Every candidate ends up in the report with a status and all
applicable reasons.

Statuses:
* ``excluded``             at least one exclusion reason
* ``pending_data_checks``  passed metadata tiers; tier 3 not yet run
* ``pending_review``       passed all checks except unresolved review flags
* ``eligible``             passed all checks (duplicates are still only *reported*)
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd
from pydantic import Field

from farel.config.base import FrozenConfig
from farel.config.loading import load_yaml
from farel.data.dedup import DatasetRecord, find_related
from farel.data.eligibility import tier1_reasons, tier2_reasons, tier3_reasons
from farel.data.feature_types import FeatureOverrides, summarise_typing, type_features
from farel.data.quality import (
    QualityThresholds,
    data_quality,
    description_checks,
    quality_flags,
)
from farel.data.rules import UNRESOLVED_REASON, DatasetRules, apply_sentinels
from farel.data.specs import EligibilityCriteria, FeatureTypingConfig
from farel.data.target import encode_binary_target

# --------------------------------------------------------------------------- config


class SourceEntry(FrozenConfig):
    label: str
    kind: Literal["openml_suite", "openml_task", "openml_dataset", "task_list_file",
                  "openml_query"]
    ids: tuple[int, ...] = ()
    path: str | None = None
    filters: dict[str, str] = Field(
        default_factory=dict,
        description="openml_query: OpenML dataset-list filters, e.g. number_classes: '2', "
                    "status: active")


class DiscoveryConfig(FrozenConfig):
    sources: tuple[SourceEntry, ...]
    criteria: EligibilityCriteria = EligibilityCriteria()
    feature_overlap_threshold: float = Field(default=0.8, gt=0.0, le=1.0)


# --------------------------------------------------------------------------- providers


class MetadataProvider(Protocol):
    def suite_task_ids(self, suite_id: int) -> list[int]: ...

    def tasks(self, task_ids: list[int]) -> pd.DataFrame:
        """Columns: task_id, data_id, task_type, target."""
        ...

    def datasets(self, data_ids: list[int]) -> pd.DataFrame:
        """Columns: data_id, name, version, status, n_instances, n_features_total,
        n_classes, minority_size, majority_size, n_missing_values."""
        ...

    def dataset_features(self, data_id: int) -> dict[str, Any]:
        """Keys: default_target, row_id_attribute, ignore_attributes (list),
        features (list of dicts: name, data_type, n_missing, nominal_values)."""
        ...

    def query_datasets(self, filters: dict[str, str]) -> list[int]:
        """Dataset ids matching OpenML list filters."""
        ...


def _chunks(items: list[int], size: int) -> Iterable[list[int]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


class OpenMLMetadataProvider:
    """Metadata from the OpenML REST API (no data download)."""

    def __init__(self, cache_dir: Path, chunk_size: int = 100) -> None:
        from farel.data.sources.openml_source import configure_openml_cache

        configure_openml_cache(cache_dir)
        self.chunk_size = chunk_size

    def suite_task_ids(self, suite_id: int) -> list[int]:
        import openml

        return [int(t) for t in openml.study.get_suite(suite_id).tasks]

    def query_datasets(self, filters: dict[str, str]) -> list[int]:
        import openml

        df = openml.datasets.list_datasets(output_format="dataframe", **filters)
        return sorted(int(d) for d in df["did"]) if len(df) else []

    def suite_info(self, suite_id: int) -> dict[str, Any]:
        import openml

        suite = openml.study.get_suite(suite_id)
        return {
            "suite_id": suite_id,
            "name": suite.name,
            "alias": getattr(suite, "alias", None),
            "status": getattr(suite, "status", None),
            "creation_date": str(getattr(suite, "creation_date", None)),
            "n_tasks": len(suite.tasks or []),
            "url": f"https://www.openml.org/s/{suite_id}",
        }

    def tasks(self, task_ids: list[int]) -> pd.DataFrame:
        import openml

        frames = [
            # status="all": benchmark lists may reference deactivated tasks; the task
            # status is recorded, while eligibility is judged on the dataset.
            openml.tasks.list_tasks(task_id=chunk, output_format="dataframe", status="all")
            for chunk in _chunks(sorted(set(task_ids)), self.chunk_size)
        ]
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if df.empty:
            return pd.DataFrame(columns=["task_id", "data_id", "task_type", "target",
                                         "task_status"])
        return pd.DataFrame({
            "task_id": df["tid"].astype(int),
            "data_id": df["did"].astype(int),
            "task_type": df["task_type"].astype(str),
            "target": df["target_feature"].astype(str),
            "task_status": df["status"].astype(str) if "status" in df else None,
        })

    def datasets(self, data_ids: list[int]) -> pd.DataFrame:
        import openml

        frames = [
            openml.datasets.list_datasets(data_id=chunk, output_format="dataframe", status="all")
            for chunk in _chunks(sorted(set(data_ids)), self.chunk_size)
        ]
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        cols = {
            "did": "data_id", "name": "name", "version": "version", "status": "status",
            "NumberOfInstances": "n_instances", "NumberOfFeatures": "n_features_total",
            "NumberOfClasses": "n_classes", "MinorityClassSize": "minority_size",
            "MajorityClassSize": "majority_size", "NumberOfMissingValues": "n_missing_values",
        }
        if df.empty:
            return pd.DataFrame(columns=list(cols.values()))
        out = df.reindex(columns=list(cols)).rename(columns=cols)
        out["data_id"] = out["data_id"].astype(int)
        return out

    def dataset_features(self, data_id: int) -> dict[str, Any]:
        import openml

        ds = openml.datasets.get_dataset(
            data_id, download_data=False, download_qualities=False,
            download_features_meta_data=True,
        )

        def as_list(v: Any) -> list[str]:
            if v is None:
                return []
            if isinstance(v, str):
                return [s.strip() for s in v.split(",") if s.strip()]
            return [str(s) for s in v]

        return {
            "name": ds.name,
            "description": ds.description,
            "md5_checksum": getattr(ds, "md5_checksum", None),
            "upload_date": str(getattr(ds, "upload_date", None)),
            "original_data_url": getattr(ds, "original_data_url", None),
            "default_target": ds.default_target_attribute,
            "row_id_attribute": ds.row_id_attribute,
            "ignore_attributes": as_list(ds.ignore_attribute),
            "features": [
                {
                    "name": f.name,
                    "data_type": f.data_type,
                    "n_missing": int(f.number_missing_values or 0),
                    "nominal_values": list(f.nominal_values) if f.nominal_values else None,
                }
                for f in ds.features.values()
            ],
        }


# --------------------------------------------------------------------------- helpers


def summarise_feature_metadata(
    meta: dict[str, Any], target: str | None, n_instances: float | None
) -> dict[str, Any]:
    """Predictor-level summary from feature metadata (tier 2)."""
    target = target or meta.get("default_target")
    excluded = {target, meta.get("row_id_attribute"), *meta.get("ignore_attributes", [])}
    feats = meta["features"]
    by_name = {f["name"]: f for f in feats}
    if target not in by_name:
        return {"error": f"target_not_found:{target}"}
    predictors = [f for f in feats if f["name"] not in excluded]
    tgt = by_name[target]
    n_missing = sum(f["n_missing"] for f in predictors)
    cells = (n_instances or 0) * len(predictors)
    # Only providers that supply descriptions are checked (offline fakes may not).
    desc_exclusions, desc_flags = (
        description_checks(meta.get("description"), meta.get("name"))
        if "description" in meta else ([], [])
    )
    return {
        "description_exclusions": desc_exclusions,
        "description_flags": desc_flags,
        "md5_checksum": meta.get("md5_checksum"),
        "upload_date": meta.get("upload_date"),
        "original_data_url": meta.get("original_data_url"),
        "target": target,
        "target_is_default": target == meta.get("default_target"),
        "target_n_classes": len(tgt["nominal_values"]) if tgt["nominal_values"] else None,
        "n_predictors": len(predictors),
        "feature_names": [f["name"] for f in predictors],
        "nominal_predictors": [f["name"] for f in predictors if f["data_type"] == "nominal"],
        "unsupported_predictors": [
            f["name"] for f in predictors if f["data_type"] in ("string", "date")
        ],
        "predictor_missing_rate": (n_missing / cells) if cells else None,
    }


def collect_references(
    config: DiscoveryConfig, provider: MetadataProvider, base_dir: Path = Path(".")
) -> pd.DataFrame:
    rows = []
    for src in config.sources:
        if src.kind == "openml_suite":
            for sid in src.ids:
                for tid in provider.suite_task_ids(sid):
                    rows.append({"source_label": src.label, "source_ref": f"suite:{sid}",
                                 "task_id": tid, "data_id": None})
        elif src.kind == "openml_task":
            rows += [{"source_label": src.label, "source_ref": f"task:{t}", "task_id": t,
                      "data_id": None} for t in src.ids]
        elif src.kind == "openml_dataset":
            rows += [{"source_label": src.label, "source_ref": f"dataset:{d}", "task_id": None,
                      "data_id": d} for d in src.ids]
        elif src.kind == "openml_query":
            ref = "query:" + ",".join(f"{k}={v}" for k, v in sorted(src.filters.items()))
            rows += [{"source_label": src.label, "source_ref": ref, "task_id": None,
                      "data_id": d} for d in provider.query_datasets(dict(src.filters))]
        elif src.kind == "task_list_file":
            if not src.path:
                raise ValueError(f"Source {src.label!r} needs a path")
            data = load_yaml(base_dir / src.path)
            ref = f"{src.path}@{str(data.get('commit', 'unknown'))[:12]}"
            rows += [{"source_label": src.label, "source_ref": ref, "task_id": int(e["task_id"]),
                      "data_id": None} for e in data["entries"]]
    return pd.DataFrame(rows, columns=["source_label", "source_ref", "task_id", "data_id"])


def _join(values: Iterable[Any]) -> str:
    return ";".join(str(v) for v in values)


# --------------------------------------------------------------------------- inventory


def build_inventory(
    config: DiscoveryConfig,
    provider: MetadataProvider,
    base_dir: Path = Path("."),
    run_tier2: bool = True,
    progress: Callable[[str], None] | None = None,
    rules: DatasetRules | None = None,
) -> dict[str, pd.DataFrame]:
    """Return {"inventory", "references", "related_pairs", "related_groups"}."""
    log = progress or (lambda _msg: None)
    rules = rules or DatasetRules(rules_version=0)
    refs = collect_references(config, provider, base_dir)
    log(f"{len(refs)} references from {len(config.sources)} sources")

    task_ids = sorted({int(t) for t in refs["task_id"].dropna()})
    tasks = provider.tasks(task_ids) if task_ids else pd.DataFrame(
        columns=["task_id", "data_id", "task_type", "target"])
    task_map = tasks.set_index("task_id").to_dict("index") if len(tasks) else {}

    resolved = []
    unresolved_tasks = []
    for r in refs.to_dict("records"):
        if r["task_id"] is not None and not pd.isna(r["task_id"]):
            t = task_map.get(int(r["task_id"]))
            if t is None:
                unresolved_tasks.append(r)
                continue
            resolved.append({**r, "task_id": int(r["task_id"]), "data_id": int(t["data_id"]),
                             "task_type": t["task_type"], "target": t["target"],
                             "task_status": t.get("task_status")})
        else:
            resolved.append({**r, "task_id": None, "data_id": int(r["data_id"]),
                             "task_type": None, "target": None})
    refs_resolved = pd.DataFrame(resolved)
    log(f"{len(refs_resolved)} resolved references, {len(unresolved_tasks)} unresolved tasks")

    data_ids = sorted(refs_resolved["data_id"].unique().tolist()) if len(refs_resolved) else []
    meta = provider.datasets(data_ids).set_index("data_id") if data_ids else pd.DataFrame()

    rows = []
    for did in data_ids:
        sub = refs_resolved[refs_resolved.data_id == did]
        targets = sorted({t for t in sub["target"] if isinstance(t, str) and t})
        m = meta.loc[did].to_dict() if did in meta.index else {}
        reasons: list[str] = []
        if not m:
            reasons.append("dataset_metadata_not_found")
        if len(targets) > 1:
            reasons.append(f"multiple_targets:{'|'.join(targets)}")
        target = targets[0] if len(targets) == 1 else None
        task_types = sorted({t for t in sub["task_type"] if isinstance(t, str) and t})
        row = {
            "data_id": did,
            "dataset_key": f"openml-{did}",
            "name": m.get("name"),
            "version": m.get("version"),
            "openml_status": m.get("status"),
            "target": target,
            "sources": _join(sorted({f"{a}[{b}]" for a, b in zip(sub.source_label, sub.source_ref,
                                                                  strict=True)})),
            "source_labels": _join(sorted(set(sub.source_label))),
            "n_source_collections": sub.source_label.nunique(),
            "task_ids": _join(sorted({int(t) for t in sub.task_id if t is not None
                                      and not pd.isna(t)})),
            "task_types": _join(task_types),
            "task_statuses": _join(sorted({s for s in sub.get("task_status", [])
                                           if isinstance(s, str) and s})),
            "n_instances": m.get("n_instances"),
            "n_classes": m.get("n_classes"),
            "minority_size": m.get("minority_size"),
            "majority_size": m.get("majority_size"),
        }
        resolution_reasons = list(reasons)
        t1 = tier1_reasons(
            {"status": m.get("status"), "task_types": task_types, "n_classes": m.get("n_classes"),
             "target_is_default": True if not task_types else None,
             "n_instances": m.get("n_instances"), "minority_size": m.get("minority_size")},
            config.criteria,
        )
        reasons += t1
        t2: list[str] = []
        mn, mj = m.get("minority_size"), m.get("majority_size")
        if mn is not None and mj is not None and mn == mn and mj == mj and (mn + mj) > 0:
            row["minority_fraction"] = float(mn) / float(mn + mj)
        description_flags: list[str] = []
        if run_tier2 and m:
            try:
                fmeta = provider.dataset_features(did)
                fsum = summarise_feature_metadata(fmeta, target, m.get("n_instances"))
            except Exception as exc:  # network/metadata problems are reported, not fatal
                fsum = {"error": f"{type(exc).__name__}"}
            t2 = [r for r in tier2_reasons(fsum, config.criteria) if r not in reasons]
            reasons += t2
            n_nominal = len(fsum.get("nominal_predictors", []) or [])
            n_unsupported = len(fsum.get("unsupported_predictors", []) or [])
            n_pred = fsum.get("n_predictors")
            description_flags = list(fsum.get("description_flags", []))
            row.update({
                "md5_checksum": fsum.get("md5_checksum"),
                "upload_date": fsum.get("upload_date"),
                "original_data_url": fsum.get("original_data_url"),
                "target": fsum.get("target", target),
                "target_is_default": fsum.get("target_is_default"),
                "target_n_classes": fsum.get("target_n_classes"),
                "n_predictors": fsum.get("n_predictors"),
                "n_numeric_predictors": (n_pred - n_nominal - n_unsupported)
                if n_pred is not None else None,
                "n_nominal_predictors": n_nominal,
                "n_unsupported_predictors": n_unsupported,
                "predictor_missing_rate": fsum.get("predictor_missing_rate"),
            })
            if fsum.get("feature_names"):
                row["feature_names"] = json.dumps(fsum["feature_names"])
        rule = rules.for_dataset(f"openml-{did}")
        rule_reasons: list[str] = []
        if rule is not None:
            row["dataset_rule"] = _join(k for k, present in (
                ("positive_class", rule.positive_class is not None),
                ("sentinels", bool(rule.missing_value_sentinels)),
                ("unresolved", bool(rule.unresolved_conventions))) if present)
            if rule.excluded:
                rule_reasons.append(UNRESOLVED_REASON)
                reasons.append(UNRESOLVED_REASON)
        row["excluded_at_tier"] = next(
            (tier for tier, rs in (("resolution", resolution_reasons), ("tier1", t1),
                                   ("tier2", t2), ("rules", rule_reasons)) if rs), "")
        row["reasons"] = _join(reasons)
        row["review_notes"] = _join(description_flags)
        row["checks_completed"] = "tier1;tier2" if run_tier2 else "tier1"
        row["eligibility"] = "excluded" if reasons else "pending_data_checks"
        rows.append(row)

    for r in unresolved_tasks:
        rows.append({"data_id": None, "dataset_key": None, "name": None,
                     "sources": f"{r['source_label']}[{r['source_ref']}]",
                     "source_labels": r["source_label"], "task_ids": str(int(r["task_id"])),
                     "reasons": "task_not_found", "eligibility": "excluded",
                     "excluded_at_tier": "resolution",
                     "checks_completed": "tier1", "review_notes": ""})

    inventory = pd.DataFrame(rows)
    if "feature_names" not in inventory:
        inventory["feature_names"] = None
    inventory["data_hash"] = None
    pairs, groups = _related(inventory, config.feature_overlap_threshold)
    inventory = _attach_groups(inventory, groups)
    return {"inventory": inventory, "references": refs_resolved,
            "related_pairs": pairs, "related_groups": groups,
            "sources": _sources_table(config, provider, refs, base_dir)}


def _sources_table(
    config: DiscoveryConfig, provider: MetadataProvider, refs: pd.DataFrame, base_dir: Path
) -> pd.DataFrame:
    """One row per configured source with its version information."""
    import hashlib

    rows = []
    for src in config.sources:
        n_refs = int((refs.source_label == src.label).sum()) if len(refs) else 0
        row: dict[str, Any] = {"label": src.label, "kind": src.kind,
                               "ids": _join(src.ids), "path": src.path, "n_references": n_refs}
        if src.kind == "openml_suite" and hasattr(provider, "suite_info"):
            infos = [provider.suite_info(i) for i in src.ids]
            row["version_info"] = json.dumps(infos)
        elif src.kind == "task_list_file" and src.path:
            raw = (base_dir / src.path).read_bytes()
            data = load_yaml(base_dir / src.path)
            row["version_info"] = json.dumps({
                "url": data.get("url"), "commit": data.get("commit"),
                "file_sha256": hashlib.sha256(raw).hexdigest(),
                "n_entries": len(data.get("entries", [])),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def inventory_funnel(inventory: pd.DataFrame) -> pd.DataFrame:
    """Counts of candidates surviving each screening tier."""
    total = len(inventory)
    tiers = ["resolution", "tier1", "tier2", "rules", "tier3", "review"]
    rows = [{"stage": "candidates (unique datasets + unresolved tasks)", "remaining": total}]
    remaining = total
    excl = inventory.get("excluded_at_tier", pd.Series([""] * total)).fillna("")
    for tier in tiers:
        n = int((excl == tier).sum())
        remaining -= n
        rows.append({"stage": f"after {tier}", "excluded": n, "remaining": remaining})
    return pd.DataFrame(rows)


def _related(inventory: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Related-dataset detection among candidates that passed tier 1.

    Candidates excluded during resolution or tier 1 (status, size, minority,
    task type) are skipped: pairwise comparison over all OpenML uploads would be
    quadratic in the pool size, and these candidates cannot enter the benchmark.
    """
    records = []
    for r in inventory.to_dict("records"):
        if not isinstance(r.get("dataset_key"), str):
            continue
        if r.get("excluded_at_tier") in ("resolution", "tier1"):
            continue
        sizes = [r.get("minority_size"), r.get("majority_size")]
        counts = tuple(sorted(int(s) for s in sizes)) if all(
            s is not None and s == s for s in sizes) else None
        n_inst = r.get("n_instances")
        n_pred = r.get("n_predictors")
        fnames = r.get("feature_names")
        fnames = json.loads(fnames) if isinstance(fnames, str) and fnames else None
        records.append(DatasetRecord(
            key=r["dataset_key"],
            name=str(r.get("name") or r["dataset_key"]),
            n_instances=int(n_inst) if n_inst is not None and n_inst == n_inst else None,
            n_features=int(n_pred) if n_pred is not None and n_pred == n_pred else None,
            class_counts=counts,
            feature_names=frozenset(fnames) if fnames is not None else None,
            data_hash=r.get("data_hash") if isinstance(r.get("data_hash"), str) else None,
        ))
    return find_related(records, threshold)


def _attach_groups(inventory: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    inventory = inventory.drop(columns=["duplicate_group"], errors="ignore")
    if groups.empty:
        inventory["duplicate_group"] = ""
        return inventory
    gmap = dict(zip(groups.key, groups.group_id, strict=True))
    inventory["duplicate_group"] = inventory["dataset_key"].map(gmap).fillna("")
    return inventory


# --------------------------------------------------------------------------- tier 3


def run_data_checks(
    result: dict[str, pd.DataFrame],
    load: Callable[[int, str | None], tuple[pd.DataFrame, pd.Series, dict[str, str]]],
    criteria: EligibilityCriteria,
    typing_config: FeatureTypingConfig,
    overrides: FeatureOverrides,
    feature_overlap_threshold: float = 0.8,
    only_keys: Iterable[str] | None = None,
    progress: Callable[[str], None] | None = None,
    rules: DatasetRules | None = None,
    thresholds: QualityThresholds | None = None,
) -> dict[str, pd.DataFrame]:
    """Tier 3: load data for ``pending_data_checks`` candidates and check it.

    ``load(data_id, target)`` returns (X, y_raw, source_types). Documented
    missing-value sentinels are applied before missingness and typing are
    evaluated. Quality checks (duplicates, row-order dependence, non-finite
    values) add review flags; existing (description) flags are kept.
    """
    rules = rules or DatasetRules(rules_version=0)
    thresholds = thresholds or QualityThresholds()
    from farel.data.dedup import data_fingerprint

    log = progress or (lambda _msg: None)
    inv = result["inventory"].copy()
    # Text columns may have been read back from CSV as all-NaN float columns.
    for col in ("reasons", "review_notes", "data_hash", "feature_names", "checks_completed",
                "eligibility", "excluded_at_tier"):
        inv[col] = inv[col].astype(object) if col in inv else None
    keys = set(only_keys) if only_keys is not None else None
    for idx, r in inv.iterrows():
        if r["eligibility"] != "pending_data_checks":
            continue
        if keys is not None and r["dataset_key"] not in keys:
            continue
        log(f"tier3: {r['dataset_key']} ({r.get('name')})")
        try:
            X, y_raw, source_types = load(int(r["data_id"]), r.get("target"))
        except Exception as exc:  # tooling failure: not evidence about the dataset
            log(f"tier3 load failed for {r['dataset_key']}: {exc!r}")
            inv.loc[idx, "review_notes"] = _join(
                [*[n for n in str(r.get("review_notes") or "").split(";") if n],
                 f"review_quality:load_failed:{type(exc).__name__}"])
            inv.loc[idx, "eligibility"] = "pending_review"
            inv.loc[idx, "checks_completed"] = "tier1;tier2;tier3_failed"
            continue
        try:
            rule = rules.for_dataset(r["dataset_key"])
            keep = ~y_raw.isna().to_numpy()
            if rule is not None and rule.excluded_instance_ids:
                keep &= ~np.isin(np.arange(len(X)), sorted(rule.excluded_instance_ids))
            X, y_raw = X.loc[keep].reset_index(drop=True), y_raw.loc[keep].reset_index(drop=True)
            X, _ = apply_sentinels(X, rule)
            feats = type_features(X, source_types, typing_config,
                                  overrides.for_dataset(r["dataset_key"]))
            summary = summarise_typing(feats)
            exclusions, review = tier3_reasons(summary, len(X), criteria)
            k = y_raw.astype(str).nunique()
            if criteria.require_binary_target and k != 2:
                exclusions.append(f"not_binary_target:{k}_classes")
            counts = y_raw.astype(str).value_counts()
            minority = int(counts.min()) if len(counts) else 0
            if criteria.min_minority_instances is not None and minority < \
                    criteria.min_minority_instances:
                exclusions.append(f"too_few_minority_instances:{minority}")
            missing_eff = float(X.isna().to_numpy().mean()) if X.size else 0.0
            if criteria.max_missing_rate is not None and missing_eff > criteria.max_missing_rate:
                exclusions.append(f"missing_rate_above_max:{missing_eff:.3f}")
            quality = data_quality(X, y_raw)
            review = review + quality_flags(quality, thresholds)
            previous = [n for n in str(r.get("review_notes") or "").split(";")
                        if n and n.startswith("review_provenance:")]
            review = previous + review
            for qk, qv in quality.items():
                inv.loc[idx, f"q_{qk}"] = qv
            inv.loc[idx, "missing_rate_effective"] = missing_eff
            doc = rule.positive_class if rule is not None else None
            try:
                _, _, tinfo = encode_binary_target(
                    y_raw, documented_positive=doc.label if doc else None,
                    documented_source=doc.source if doc else None)
                inv.loc[idx, "positive_label"] = tinfo["positive_label"]
                inv.loc[idx, "positive_rule"] = tinfo["rule"]
            except ValueError:
                pass
            inv.loc[idx, "minority_count"] = minority
            inv.loc[idx, "n_binary_features"] = summary.n_binary
            inv.loc[idx, "data_hash"] = data_fingerprint(X, y_raw.astype(str))
            inv.loc[idx, "feature_names"] = json.dumps(list(map(str, X.columns)))
            inv.loc[idx, "reasons"] = _join(exclusions)
            inv.loc[idx, "review_notes"] = _join(review)
            inv.loc[idx, "binary_share"] = summary.binary_share
            inv.loc[idx, "checks_completed"] = "tier1;tier2;tier3"
            if exclusions:
                inv.loc[idx, "excluded_at_tier"] = "tier3"
            inv.loc[idx, "eligibility"] = (
                "excluded" if exclusions else ("pending_review" if review else "eligible")
            )

        except Exception as exc:  # a failing check must not abort the whole screening
            note = f"review_quality:check_failed:{type(exc).__name__}"
            log(f"tier3 check failed for {r['dataset_key']}: {exc!r}")
            inv.loc[idx, "review_notes"] = _join(
                [*[n for n in str(r.get("review_notes") or "").split(";") if n], note])
            inv.loc[idx, "eligibility"] = "pending_review"
            inv.loc[idx, "checks_completed"] = "tier1;tier2;tier3_failed"

    # Recompute relations with data fingerprints added.
    pairs, groups = _related(inv, feature_overlap_threshold)
    inv = _attach_groups(inv, groups)
    return {**result, "inventory": inv, "related_pairs": pairs, "related_groups": groups}


def inventory_provenance(
    config: DiscoveryConfig, result: dict[str, pd.DataFrame], rules_version: int,
    tiers_run: str,
) -> dict[str, Any]:
    from datetime import UTC, datetime

    from farel.storage.store import environment_info

    sources = result.get("sources", pd.DataFrame())
    return {
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "tiers_run": tiers_run,
        "discovery_config": config.model_dump(mode="json"),
        "dataset_rules_version": rules_version,
        "sources": [
            {**{k: (None if isinstance(v, float) and v != v else v)
                for k, v in r.items() if k != "version_info"},
             "version_info": json.loads(r["version_info"])
             if isinstance(r.get("version_info"), str) else None}
            for r in sources.to_dict("records")
        ],
        "n_candidates": len(result["inventory"]),
        "environment": environment_info(),
    }


def write_inventory_report(
    result: dict[str, pd.DataFrame], out_dir: Path, provenance: dict[str, Any] | None = None
) -> Path:
    from farel.storage.io import write_json

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in result.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    if provenance is not None:
        write_json(provenance, out_dir / "provenance.json")
    inv = result["inventory"]
    funnel = inventory_funnel(inv)
    funnel.to_csv(out_dir / "funnel.csv", index=False)
    counts = inv["eligibility"].value_counts().to_dict()
    reason_counts: dict[str, int] = {}
    for rs in inv["reasons"].fillna(""):
        for reason in filter(None, str(rs).split(";")):
            key = reason.split(":")[0]
            reason_counts[key] = reason_counts.get(key, 0) + 1
    lines = ["# Dataset inventory report", "", "## Funnel", "",
             "```", funnel.to_string(index=False), "```", "", "## Status counts", ""]
    lines += [f"- {k}: {v}" for k, v in sorted(counts.items())]
    lines += ["", "## Exclusion reasons (a dataset may have several)", ""]
    lines += [f"- {k}: {v}" for k, v in sorted(reason_counts.items(), key=lambda kv: -kv[1])]
    lines += ["", f"## Related-dataset groups: {result['related_groups'].group_id.nunique()}", ""]
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_dir
