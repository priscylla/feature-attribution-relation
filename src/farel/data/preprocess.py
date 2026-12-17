"""Feature preprocessing (ADR-002).

``FeatureTransformer`` is the extension point for future pipelines (e.g. a
mixed-type pipeline for robustness analyses). Only the numeric pipeline is
implemented: median imputation then standardisation, both fitted on the
training partition only; no missing-value indicators; features that are
constant (or entirely missing) in the training partition are dropped and
recorded.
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
        for col in self.input_features:
            values = X_train[col].to_numpy(dtype=np.float64)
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
        values = X[self.kept].to_numpy(dtype=np.float64)
        median = np.array([self.median[c] for c in self.kept])
        mean = np.array([self.mean[c] for c in self.kept])
        std = np.array([self.std[c] for c in self.kept])
        values = np.where(np.isnan(values), median, values)
        return ((values - mean) / std).astype(self.config.output_dtype)

    @property
    def output_features(self) -> list[str]:
        return list(self.kept)

    def state(self) -> dict[str, Any]:
        return {
            "pipeline": "numeric",
            "config": self.config.model_dump(mode="json"),
            "input_features": self.input_features,
            "output_features": self.kept,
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
        obj._fitted = True
        return obj


def build_transformer(config: PreprocessConfig) -> FeatureTransformer:
    return TRANSFORMERS.get(config.pipeline)(config)
