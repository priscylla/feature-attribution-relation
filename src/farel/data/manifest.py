"""Benchmark manifest: the exact datasets and versions used in experiments (ADR-008).

The manifest is produced from the reviewed inventory and committed. Experiments
read it (``BenchmarkManifest.data_build_config``) instead of re-running dataset
discovery, so the benchmark cannot drift when OpenML collections change.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml
from pydantic import Field, model_validator

from farel.config.base import FrozenConfig
from farel.config.loading import load_yaml
from farel.data.pipeline import DataBuildConfig
from farel.data.specs import (
    EligibilityCriteria,
    EvalSubsetConfig,
    OpenMLDatasetSpec,
    SplitConfig,
    UCIDatasetSpec,
)


class ManifestEntry(FrozenConfig):
    dataset_key: str
    source: Literal["openml", "uci"] = "openml"
    data_id: int = Field(description="OpenML data id, or UCI dataset id for source 'uci'")
    name: str
    version: int | None
    md5_checksum: str | None
    data_sha256: str | None = None
    upload_date: str | None
    target: str
    positive_label: str
    positive_rule: str
    n_instances: int
    n_features: int
    minority_count: int
    minority_fraction: float
    missing_rate_effective: float
    expected_test_size: int
    expected_test_minority: int
    family_id: str | None = None
    data_origin: str | None = Field(default=None,
                                    description="empirical / artificial / simulated")
    sources: tuple[str, ...]
    task_ids: tuple[int, ...] = ()
    notes: str | None = None


class BenchmarkManifest(FrozenConfig):
    manifest_id: str
    status: Literal["final", "draft", "provisional", "superseded"]
    created_at_utc: str
    description: str
    criteria: EligibilityCriteria
    split: SplitConfig
    eval_subset: EvalSubsetConfig
    provenance: dict[str, Any] = Field(default_factory=dict)
    entries: tuple[ManifestEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> BenchmarkManifest:
        keys = [e.dataset_key for e in self.entries]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate datasets in manifest")
        return self

    def dataset_specs(self) -> tuple[OpenMLDatasetSpec | UCIDatasetSpec, ...]:
        return tuple(
            UCIDatasetSpec(uci_id=e.data_id, target=e.target) if e.source == "uci"
            else OpenMLDatasetSpec(data_id=e.data_id, target=e.target)
            for e in self.entries)

    def data_build_config(self) -> DataBuildConfig:
        return DataBuildConfig(datasets=self.dataset_specs(), splits=(self.split,),
                               eval_subset=self.eval_subset)

    @classmethod
    def from_yaml(cls, path: str | Path) -> BenchmarkManifest:
        return cls.model_validate(load_yaml(path))

    def to_yaml(self, path: str | Path, header: str = "") -> None:
        text = yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, width=100,
                              allow_unicode=True)
        Path(path).write_text(header + text, encoding="utf-8")


def external_manifest_entries(
    external: pd.DataFrame, test_frac: float, origins: Any = None, data_dir: Any = None
) -> list[ManifestEntry]:
    """Entries for ``eligible`` rows of a reviewed external screening (UCI)."""
    import hashlib
    from pathlib import Path

    rows = external[external.eligibility == "eligible"]
    entries = []
    for r in rows.to_dict("records"):
        if r["source"] != "uci":
            raise ValueError(f"No pipeline source for external repository {r['source']!r}")
        n, minority = int(r["n_instances"]), int(r["minority_count"])
        sha = None
        if data_dir is not None:
            f = Path(data_dir) / "uci" / str(r["source_id"]) / "data.csv"
            sha = hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None
        family = r.get("family_id")
        entries.append(ManifestEntry(
            dataset_key=r["external_key"], source="uci", data_id=int(r["source_id"]),
            name=str(r["name"]), version=None, md5_checksum=None, data_sha256=sha,
            upload_date=None, target=str(r["target"]),
            positive_label=str(r["positive_label"]), positive_rule=str(r["positive_rule"]),
            n_instances=n, n_features=int(r["n_features"]), minority_count=minority,
            minority_fraction=round(minority / n, 6),
            missing_rate_effective=round(_num(r.get("missing_rate_effective")), 6),
            expected_test_size=round(n * test_frac),
            expected_test_minority=round(minority * test_frac),
            family_id=family if isinstance(family, str) and family else None,
            data_origin=origins.of(r["external_key"]) if origins is not None else None,
            sources=("uci",), task_ids=(),
            notes=r.get("review_decision") if isinstance(r.get("review_decision"), str) else None,
        ))
    return entries


def _num(v: Any, default: float = 0.0) -> float:
    return float(v) if v is not None and v == v else default


def manifest_entries(
    inventory: pd.DataFrame, test_frac: float, origins: Any = None
) -> list[ManifestEntry]:
    """Entries for every ``eligible`` row of a reviewed inventory."""
    rows = inventory[inventory.eligibility == "eligible"].sort_values("data_id")
    entries = []
    for r in rows.to_dict("records"):
        n = int(r["n_instances"])
        minority = int(r["minority_count"])
        raw_tasks = r.get("task_ids")
        raw_tasks = raw_tasks if isinstance(raw_tasks, str) else ""  # NaN: dataset-only refs
        tasks = tuple(int(t) for t in raw_tasks.split(";") if t)
        family = r.get("family_id")
        entries.append(ManifestEntry(
            dataset_key=r["dataset_key"],
            data_id=int(r["data_id"]),
            name=str(r["name"]),
            version=int(r["version"]),
            md5_checksum=r.get("md5_checksum") if isinstance(r.get("md5_checksum"), str) else None,
            upload_date=r.get("upload_date") if isinstance(r.get("upload_date"), str) else None,
            target=str(r["target"]),
            positive_label=str(r["positive_label"]),
            positive_rule=str(r["positive_rule"]),
            n_instances=n,
            n_features=int(r["n_predictors"]),
            minority_count=minority,
            minority_fraction=round(minority / n, 6),
            missing_rate_effective=round(_num(r.get("missing_rate_effective")), 6),
            expected_test_size=round(n * test_frac),
            expected_test_minority=round(minority * test_frac),
            family_id=family if isinstance(family, str) and family else None,
            data_origin=origins.of(r["dataset_key"]) if origins is not None else None,
            sources=tuple(sorted(str(r["source_labels"]).split(";"))),
            task_ids=tasks,
            notes=r.get("review_decision") if isinstance(r.get("review_decision"), str) else None,
        ))
    return entries
