"""Feature preprocessing (ADR-002).

``FeatureTransformer`` is the extension point for future pipelines (e.g. a
mixed-type pipeline for robustness analyses). Only the numeric pipeline is
implemented: median imputation then standardisation, both fitted on the
training partition only; no missing-value indicators; features that are
constant (or entirely missing) in the training partition are dropped and
recorded. Non-finite values (+/-inf) are handled explicitly: by default they
are treated as missing (and counted), or rejected with ``nonfinite="error"``.
The output is guaranteed to be finite, and the effective feature count is
recorded in the fitted state.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

from farel.data.specs import PreprocessConfig
from farel.data.types import FeatureInfo
from farel.registry import Registry


class FeatureTransformer(ABC):
    @abstractmethod
    def fit(self, X_train: pd.DataFrame, features: list[FeatureInfo]) -> FeatureTransformer: ...

    @abstractmethod
    def transform(self, X: pd.DataFrame) -> np.ndarray: ...

    @property
    @abstractmethod
    def output_features(self) -> list[str]: ...

    @abstractmethod
    def state(self) -> dict[str, Any]: ...


TRANSFORMERS: Registry[type[FeatureTransformer]] = Registry("feature transformer")


@TRANSFORMERS.register("numeric")
class NumericPipeline(FeatureTransformer):
    def __init__(self, config: PreprocessConfig | None = None) -> None:
        self.config = config or PreprocessConfig()
        self._fitted = False
        self.input_features: list[str] = []
        self.kept: list[str] = []
        self.dropped: dict[str, str] = {}
        self.median: dict[str, float] = {}
        self.mean: dict[str, float] = {}
        self.std: dict[str, float] = {}
        self.train_nonfinite: dict[str, int] = {}
        self.last_nonfinite: dict[str, int] = {}

    def _finite(self, values: np.ndarray, col: str, counts: dict[str, int]) -> np.ndarray:
        bad = np.isinf(values)
        if bad.any():
            if self.config.nonfinite == "error":
                raise ValueError(f"Feature {col!r} contains {int(bad.sum())} infinite values")
            counts[col] = int(bad.sum())
            values = np.where(bad, np.nan, values)
        return values

    def fit(self, X_train: pd.DataFrame, features: list[FeatureInfo]) -> NumericPipeline:
        non_numeric = [f.name for f in features if not f.is_numeric]
        if non_numeric:
            raise ValueError(
                f"NumericPipeline received non-numeric features {non_numeric}; "
                "categorical encoding is not part of the primary pipeline (ADR-002)"
            )
        if list(X_train.columns) != [f.name for f in features]:
            raise ValueError("Feature metadata must match X_train columns")
        if len(X_train) == 0:
            raise ValueError("Cannot fit preprocessing on an empty training partition")

        self.input_features = list(X_train.columns)
        self.train_nonfinite = {}
        for col in self.input_features:
            values = self._finite(X_train[col].to_numpy(dtype=np.float64), col,
                                  self.train_nonfinite)
            observed = values[~np.isnan(values)]
            if observed.size == 0:
                self.dropped[col] = "all_missing_in_train"
                continue
            median = float(np.median(observed))
            imputed = np.where(np.isnan(values), median, values)
            if np.ptp(imputed) == 0:
                self.dropped[col] = "constant_in_train"
                continue
            self.kept.append(col)
            self.median[col] = median
            self.mean[col] = float(imputed.mean())
            self.std[col] = float(imputed.std(ddof=0))
        if not self.kept:
            raise ValueError("All features were dropped during preprocessing")
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("NumericPipeline must be fitted before transform")
        missing = [c for c in self.kept if c not in X.columns]
        if missing:
            raise ValueError(f"Columns missing at transform time: {missing}")
        self.last_nonfinite = {}
        values = np.column_stack([
            self._finite(X[c].to_numpy(dtype=np.float64), c, self.last_nonfinite)
            for c in self.kept
        ]) if len(X) else np.zeros((0, len(self.kept)))
        median = np.array([self.median[c] for c in self.kept])
        mean = np.array([self.mean[c] for c in self.kept])
        std = np.array([self.std[c] for c in self.kept])
        values = np.where(np.isnan(values), median, values)
        out = ((values - mean) / std).astype(self.config.output_dtype)
        if not np.isfinite(out).all():
            raise FloatingPointError("Preprocessing produced non-finite values")
        return out

    @property
    def output_features(self) -> list[str]:
        return list(self.kept)

    def state(self) -> dict[str, Any]:
        return {
            "pipeline": "numeric",
            "config": self.config.model_dump(mode="json"),
            "input_features": self.input_features,
            "output_features": self.kept,
            "n_input_features": len(self.input_features),
            "n_effective_features": len(self.kept),
            "train_nonfinite": self.train_nonfinite,
            "dropped": self.dropped,
            "median": self.median,
            "mean": self.mean,
            "std": self.std,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> NumericPipeline:
        obj = cls(PreprocessConfig.model_validate(state["config"]))
        obj.input_features = list(state["input_features"])
        obj.kept = list(state["output_features"])
        obj.dropped = dict(state["dropped"])
        obj.median = {k: float(v) for k, v in state["median"].items()}
        obj.mean = {k: float(v) for k, v in state["mean"].items()}
        obj.std = {k: float(v) for k, v in state["std"].items()}
        obj.train_nonfinite = dict(state.get("train_nonfinite", {}))
        obj._fitted = True
        return obj


def build_transformer(config: PreprocessConfig) -> FeatureTransformer:
    return TRANSFORMERS.get(config.pipeline)(config)
