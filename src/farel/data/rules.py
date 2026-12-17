"""Versioned, dataset-specific data rules (ADR-007).

Rules live in ``configs/datasets/dataset_rules.yaml`` and are applied at the
dataset stage, before typing, splitting or any experimental intervention:

* ``positive_class``: a documented positive-class convention (with source).
* ``missing_value_sentinels``: numeric values that **reliable source
  documentation** identifies as missing; they are replaced by NaN. Imputation
  statistics are later fitted on the training partition only. Sentinels are
  never inferred automatically (e.g. zeros are not assumed to be missing).
* ``unresolved_conventions``: suspected but undocumented conventions; the
  dataset is excluded and the reason is reported.
* ``exclude_instances``: specific source rows removed with documented evidence
  (e.g. a verified truncated record). Instance IDs of the remaining rows are
  unchanged (gaps are kept).

A dataset's own rule entry is part of its artifact identity, so editing a rule
changes the dataset ID (and everything downstream) only for that dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from farel.config.base import FrozenConfig
from farel.config.loading import load_yaml

UNRESOLVED_REASON = "unresolved_missing_value_convention"


class PositiveClassRule(FrozenConfig):
    label: str = Field(min_length=1)
    source: str = Field(min_length=3, description="Documentation supporting the convention")


class SentinelRule(FrozenConfig):
    features: tuple[str, ...] = Field(min_length=1)
    values: tuple[float, ...] = Field(min_length=1)
    source: str = Field(min_length=3, description="Documentation identifying the sentinel")


class UnresolvedConvention(FrozenConfig):
    description: str = Field(min_length=3)
    evidence: str = Field(min_length=3)
    action: Literal["exclude"] = "exclude"


class InstanceExclusion(FrozenConfig):
    instance_ids: tuple[int, ...] = Field(min_length=1, description="Source row positions")
    reason: str = Field(min_length=3)
    evidence: str = Field(min_length=3)


class DatasetRule(FrozenConfig):
    dataset_key: str
    positive_class: PositiveClassRule | None = None
    missing_value_sentinels: tuple[SentinelRule, ...] = ()
    unresolved_conventions: tuple[UnresolvedConvention, ...] = ()
    exclude_instances: tuple[InstanceExclusion, ...] = ()

    @property
    def excluded_instance_ids(self) -> set[int]:
        return {i for e in self.exclude_instances for i in e.instance_ids}

    @property
    def excluded(self) -> bool:
        return any(u.action == "exclude" for u in self.unresolved_conventions)


class DatasetRules(FrozenConfig):
    rules_version: int = Field(ge=0)
    rules: tuple[DatasetRule, ...] = ()

    @model_validator(mode="after")
    def _unique(self) -> DatasetRules:
        keys = [r.dataset_key for r in self.rules]
        dup = {k for k in keys if keys.count(k) > 1}
        if dup:
            raise ValueError(f"Duplicate dataset rules for {sorted(dup)}")
        return self

    def for_dataset(self, dataset_key: str) -> DatasetRule | None:
        return next((r for r in self.rules if r.dataset_key == dataset_key), None)

    @classmethod
    def from_yaml(cls, path: str | Path) -> DatasetRules:
        path = Path(path)
        if not path.exists():
            return cls(rules_version=0)
        return cls.model_validate(load_yaml(path) or {"rules_version": 0})


def apply_sentinels(
    X: pd.DataFrame, rule: DatasetRule | None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replace documented sentinel values by NaN. Returns (X, {feature: n_replaced})."""
    if rule is None or not rule.missing_value_sentinels:
        return X, {}
    X = X.copy()
    replaced: dict[str, int] = {}
    for sentinel in rule.missing_value_sentinels:
        for feature in sentinel.features:
            if feature not in X.columns:
                raise ValueError(f"Sentinel rule for {rule.dataset_key} names unknown feature "
                                 f"{feature!r}")
            col = X[feature]
            if not pd.api.types.is_numeric_dtype(col):
                raise ValueError(f"Sentinel rule targets non-numeric feature {feature!r}")
            mask = col.isin(sentinel.values).to_numpy()
            replaced[feature] = replaced.get(feature, 0) + int(mask.sum())
            X[feature] = col.astype(float).where(~mask, np.nan)
    return X, replaced
