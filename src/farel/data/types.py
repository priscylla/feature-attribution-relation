"""Core data containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

FeatureKind = Literal["continuous", "discrete", "binary", "constant", "categorical", "unsupported"]
NUMERIC_KINDS: frozenset[str] = frozenset({"continuous", "discrete", "binary", "constant"})


@dataclass(frozen=True)
class FeatureInfo:
    """Type information for one predictor (ADR-002)."""

    name: str
    source_type: str  # OpenML data type (numeric/nominal/string/date) or "unknown"
    pandas_dtype: str
    kind: FeatureKind
    n_unique: int
    missing_rate: float
    integer_valued: bool
    flags: tuple[str, ...] = ()
    override_decision: str | None = None
    override_reason: str | None = None

    @property
    def unresolved_flags(self) -> tuple[str, ...]:
        return () if self.override_decision is not None else self.flags

    @property
    def is_numeric(self) -> bool:
        return self.kind in NUMERIC_KINDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_type": self.source_type,
            "pandas_dtype": self.pandas_dtype,
            "kind": self.kind,
            "n_unique": self.n_unique,
            "missing_rate": self.missing_rate,
            "integer_valued": self.integer_valued,
            "flags": list(self.flags),
            "override_decision": self.override_decision,
            "override_reason": self.override_reason,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FeatureInfo:
        return cls(**{**d, "flags": tuple(d.get("flags", ()))})


@dataclass
class TabularDataset:
    """A binary classification dataset with stable instance identifiers.

    ``instance_id`` is the row position in the source dataset version (ADR-005);
    rows removed during loading (e.g. missing target) keep their gaps, so IDs
    are never renumbered.
    """

    dataset_id: str
    name: str
    X: pd.DataFrame
    y: np.ndarray  # int8 in {0, 1}
    instance_id: np.ndarray  # int64, unique
    features: list[FeatureInfo]
    target_info: dict[str, Any]
    provenance: dict[str, Any] = field(default_factory=dict)
    y_raw: np.ndarray | None = None  # original class labels (strings), aligned with y

    def __post_init__(self) -> None:
        n = len(self.X)
        if len(self.y) != n or len(self.instance_id) != n:
            raise ValueError("X, y and instance_id must have the same length")
        if len(np.unique(self.instance_id)) != n:
            raise ValueError("instance_id values must be unique")
        if list(self.X.columns) != [f.name for f in self.features]:
            raise ValueError("Feature metadata must match X columns in order")
        if not set(np.unique(self.y)).issubset({0, 1}):
            raise ValueError("y must be binary-encoded as 0/1")

    @property
    def n_instances(self) -> int:
        return len(self.X)

    @property
    def n_features(self) -> int:
        return self.X.shape[1]
