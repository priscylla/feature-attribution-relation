"""Feature typing and categorical detection (ADR-002).

Order of precedence:
1. Human override (``configs/datasets/feature_overrides.yaml``).
2. Source type: OpenML ``nominal`` or non-numeric pandas dtypes -> categorical;
   OpenML ``string``/``date`` -> unsupported.
3. Numeric features are classified as constant / binary / discrete / continuous.
   Non-binary numeric features may receive *flags* (possible integer-coded
   categoricals) that require manual review; flags never decide on their own.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import Field

from farel.config.base import FrozenConfig
from farel.config.loading import load_yaml
from farel.data.specs import FeatureTypingConfig
from farel.data.types import FeatureInfo

FLAG_INTEGER_LOW_CARDINALITY = "integer_low_cardinality"
FLAG_CODE_LIKE_NAME = "code_like_name"
FLAG_UNIQUE_PER_ROW = "unique_per_row"

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+")


class FeatureOverride(FrozenConfig):
    dataset_id: str = Field(description="farel dataset id prefix, e.g. 'openml-37'")
    feature: str
    decision: Literal["numeric", "categorical"]
    reason: str = Field(min_length=3)


class FeatureOverrides(FrozenConfig):
    overrides: tuple[FeatureOverride, ...] = ()

    def for_dataset(self, dataset_key: str) -> dict[str, FeatureOverride]:
        out = {}
        for o in self.overrides:
            if o.dataset_id == dataset_key:
                if o.feature in out:
                    raise ValueError(f"Duplicate override for {dataset_key}:{o.feature}")
                out[o.feature] = o
        return out

    @classmethod
    def from_yaml(cls, path: str | Path) -> FeatureOverrides:
        path = Path(path)
        if not path.exists():
            return cls()
        data = load_yaml(path) or {}
        return cls.model_validate(data)


def name_tokens(name: str) -> list[str]:
    spaced = _CAMEL_RE.sub(" ", name)
    return [t.lower() for t in _SPLIT_RE.split(spaced) if t]


def _is_numeric_dtype(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not isinstance(s.dtype, pd.CategoricalDtype)


def _integer_valued(values: np.ndarray) -> bool:
    if values.size == 0:
        return False
    return bool(np.all(np.isfinite(values)) and np.all(np.equal(np.mod(values, 1), 0)))


def type_feature(
    series: pd.Series,
    source_type: str,
    config: FeatureTypingConfig,
    override: FeatureOverride | None = None,
) -> FeatureInfo:
    name = str(series.name)
    n = len(series)
    missing_rate = float(series.isna().mean()) if n else 0.0
    non_null = series.dropna()
    n_unique = int(non_null.nunique())

    numeric_dtype = _is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series)
    values = non_null.to_numpy(dtype=float) if numeric_dtype else np.array([])
    integer_valued = _integer_valued(values) if numeric_dtype else False

    common = {
        "name": name,
        "source_type": source_type,
        "pandas_dtype": str(series.dtype),
        "n_unique": n_unique,
        "missing_rate": missing_rate,
        "integer_valued": integer_valued,
    }

    def numeric_kind() -> str:
        if n_unique <= 1:
            return "constant"
        if n_unique == 2:
            return "binary"
        return "discrete" if integer_valued else "continuous"

    if override is not None:
        if override.decision == "numeric" and not numeric_dtype:
            raise ValueError(f"Override marks non-numeric feature {name!r} as numeric")
        kind = numeric_kind() if override.decision == "numeric" else "categorical"
        flags = (
            _flags(name, n_unique, len(non_null), integer_valued, config) if numeric_dtype else ()
        )
        return FeatureInfo(
            **common, kind=kind, flags=flags,
            override_decision=override.decision, override_reason=override.reason,
        )

    if source_type in ("string", "date"):
        return FeatureInfo(**common, kind="unsupported")
    if source_type == "nominal" or not numeric_dtype:
        return FeatureInfo(**common, kind="categorical")

    kind = numeric_kind()
    flags: tuple[str, ...] = ()
    if kind in ("discrete", "continuous"):
        flags = _flags(name, n_unique, len(non_null), integer_valued, config)
    return FeatureInfo(**common, kind=kind, flags=flags)


def _flags(
    name: str, n_unique: int, n_non_null: int, integer_valued: bool, config: FeatureTypingConfig
) -> tuple[str, ...]:
    if n_unique <= 2:
        return ()
    flags = []
    if integer_valued and n_unique <= config.max_unique_integer_flag:
        flags.append(FLAG_INTEGER_LOW_CARDINALITY)
    if set(name_tokens(name)) & set(config.code_like_tokens):
        flags.append(FLAG_CODE_LIKE_NAME)
    if (
        integer_valued
        and n_non_null >= config.unique_per_row_min_rows
        and n_unique == n_non_null
    ):
        flags.append(FLAG_UNIQUE_PER_ROW)
    return tuple(flags)


def type_features(
    X: pd.DataFrame,
    source_types: Mapping[str, str] | None,
    config: FeatureTypingConfig,
    overrides: Mapping[str, FeatureOverride] | None = None,
) -> list[FeatureInfo]:
    source_types = source_types or {}
    overrides = dict(overrides or {})
    unknown = set(overrides) - set(map(str, X.columns))
    if unknown:
        raise ValueError(f"Overrides refer to unknown features: {sorted(unknown)}")
    return [
        type_feature(X[col], source_types.get(str(col), "unknown"), config, overrides.get(str(col)))
        for col in X.columns
    ]


@dataclass(frozen=True)
class TypingSummary:
    status: Literal["numeric", "has_categorical", "has_unsupported", "pending_review"]
    categorical: tuple[str, ...]
    unsupported: tuple[str, ...]
    flagged: dict[str, tuple[str, ...]]
    n_features: int
    n_binary: int
    n_discrete: int
    n_continuous: int
    n_constant: int

    @property
    def binary_share(self) -> float:
        return self.n_binary / self.n_features if self.n_features else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "categorical": list(self.categorical),
            "unsupported": list(self.unsupported),
            "flagged": {k: list(v) for k, v in self.flagged.items()},
            "n_features": self.n_features,
            "n_binary": self.n_binary,
            "n_discrete": self.n_discrete,
            "n_continuous": self.n_continuous,
            "n_constant": self.n_constant,
            "binary_share": self.binary_share,
        }


def summarise_typing(features: list[FeatureInfo]) -> TypingSummary:
    categorical = tuple(f.name for f in features if f.kind == "categorical")
    unsupported = tuple(f.name for f in features if f.kind == "unsupported")
    flagged = {f.name: f.unresolved_flags for f in features if f.unresolved_flags}
    if unsupported:
        status = "has_unsupported"
    elif categorical:
        status = "has_categorical"
    elif flagged:
        status = "pending_review"
    else:
        status = "numeric"
    kinds = [f.kind for f in features]
    return TypingSummary(
        status=status,
        categorical=categorical,
        unsupported=unsupported,
        flagged=flagged,
        n_features=len(features),
        n_binary=kinds.count("binary"),
        n_discrete=kinds.count("discrete"),
        n_continuous=kinds.count("continuous"),
        n_constant=kinds.count("constant"),
    )
