"""Configuration schemas for the data layer.

Every field here is part of an artifact's identity (hash). Informational
fields that must not change identity do not belong in these schemas.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Field, model_validator

from farel.config.base import FrozenConfig

# --------------------------------------------------------------------------- datasets


class OpenMLDatasetSpec(FrozenConfig):
    source: Literal["openml"] = "openml"
    data_id: int = Field(gt=0, description="OpenML dataset id (each version has its own id)")
    target: str | None = Field(
        default=None, description="Target attribute; None uses the OpenML default target"
    )
    positive_class: str | None = Field(
        default=None, description="Raw label treated as class 1; None applies the minority rule"
    )


class SyntheticDatasetSpec(FrozenConfig):
    """Gaussian features with a known logit (ground truth stored as metadata)."""

    source: Literal["synthetic"] = "synthetic"
    generator: Literal["gaussian_logit"] = "gaussian_logit"
    n_samples: int = Field(gt=0)
    n_features: int = Field(gt=0)
    n_informative: int = Field(gt=0)
    correlation: float = Field(default=0.0, ge=0.0, lt=1.0, description="Toeplitz rho")
    n_interactions: int = Field(default=0, ge=0)
    interaction_scale: float = Field(default=1.0, ge=0.0)
    signal_scale: float = Field(default=1.0, gt=0.0, description="Multiplier on the logit")
    intercept: float = 0.0
    seed: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _check(self) -> SyntheticDatasetSpec:
        if self.n_informative > self.n_features:
            raise ValueError("n_informative cannot exceed n_features")
        max_pairs = self.n_informative * (self.n_informative - 1) // 2
        if self.n_interactions > max_pairs:
            raise ValueError(f"n_interactions cannot exceed {max_pairs} informative pairs")
        return self


DatasetSpec = Annotated[OpenMLDatasetSpec | SyntheticDatasetSpec, Field(discriminator="source")]

# --------------------------------------------------------------------------- typing


class FeatureTypingConfig(FrozenConfig):
    """Heuristics that *flag* (never exclude) possible integer-coded categoricals."""

    max_unique_integer_flag: int = Field(
        default=10, ge=3, description="Integer features with 3..N unique values are flagged"
    )
    code_like_tokens: tuple[str, ...] = (
        "code", "type", "id", "zip", "zipcode", "postcode", "region", "category",
        "cat", "class", "group", "state", "country", "city", "county", "district",
    )
    unique_per_row_min_rows: int = Field(
        default=20,
        ge=2,
        description="Integer feature unique on every row (>= this many rows) is flagged",
    )


# --------------------------------------------------------------------------- splitting


class SplitConfig(FrozenConfig):
    train_frac: float = Field(default=0.6, gt=0.0, lt=1.0)
    val_frac: float = Field(default=0.2, gt=0.0, lt=1.0)
    test_frac: float = Field(default=0.2, gt=0.0, lt=1.0)
    seed: int = Field(default=0, ge=0)
    stratify: bool = True
    group_identical_features: bool = Field(
        default=True,
        description="Keep identical feature vectors (including those with conflicting labels) "
                    "in the same partition (grouped, approximately stratified split)",
    )
    max_train_instances: int | None = Field(
        default=None, gt=0,
        description="Cap on training rows (stratified subsample of the training partition; "
                    "excess rows are marked 'unused'; validation/test unchanged)",
    )

    @model_validator(mode="after")
    def _sum_to_one(self) -> SplitConfig:
        total = self.train_frac + self.val_frac + self.test_frac
        if not math.isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError(f"Split fractions must sum to 1, got {total}")
        return self


class EvalSubsetConfig(FrozenConfig):
    """Explanation subset of the test partition (ADR-003)."""

    max_size: int = Field(default=500, gt=0, description="Provisional N (pilot sensitivity)")
    sampling_seed: int = Field(default=0, ge=0)
    min_minority: int = Field(default=30, ge=1, description="Provisional minority-count flag")


# --------------------------------------------------------------------------- preprocessing


class PreprocessConfig(FrozenConfig):
    """Numeric pipeline (ADR-002). Fitted on the training partition only."""

    pipeline: Literal["numeric"] = "numeric"
    nonfinite: Literal["as_missing", "error"] = Field(
        default="as_missing",
        description="+/-inf: treated as missing (imputed with the train median) or rejected",
    )
    imputation: Literal["median"] = "median"
    scaling: Literal["standard"] = "standard"
    output_dtype: Literal["float32", "float64"] = "float32"


# --------------------------------------------------------------------------- eligibility


class EligibilityCriteria(FrozenConfig):
    """Inclusion criteria (ADR-004). Numeric limits are provisional and default to off."""

    require_binary_target: bool = True
    numeric_only: bool = True
    allowed_status: tuple[str, ...] = ("active",)
    min_instances: int | None = None
    max_instances: int | None = None
    min_features: int | None = None
    max_features: int | None = None
    max_missing_rate: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="Evaluated after documented missing-value conventions are applied")
    min_minority_instances: int | None = Field(
        default=None, ge=1,
        description="Minority-class size; 150 gives an expected test minority of 30 (20% test)")
