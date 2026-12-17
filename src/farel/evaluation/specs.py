"""Evaluation configuration (M4, ADR-012)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from farel.config.base import FrozenConfig

Threshold = Literal["p0_5", "val_balacc", "train_prior"]


class EvaluationConfig(FrozenConfig):
    """How model states are evaluated.

    * thresholds: ``p0_5`` (primary: positive when p1 >= 0.5, i.e. z >= 0), the
      per-checkpoint validation balanced-accuracy threshold, and the training prior;
    * temperature scaling (fitted on validation per checkpoint) is a sensitivity
      analysis only; raw probabilities are primary;
    * the stratified, duplicate-group bootstrap runs at the labelled checkpoints
      (primary, minimum validation loss, exact maximum ROC-AUC, final), with the same
      resamples for every checkpoint and every run on the same split (paired).
    """

    thresholds: tuple[Threshold, ...] = ("p0_5", "val_balacc", "train_prior")
    ece_bins: int = Field(default=15, ge=2)
    large_logit: float = Field(default=10.0, gt=0, description="Reported: share with |z| > this")
    temperature_scaling: bool = True
    bootstrap_n: int = Field(default=2000, ge=0)
    bootstrap_level: float = Field(default=0.95, gt=0, lt=1)
    bootstrap_seed: int = Field(default=0, ge=0)
    min_subgroup: int = Field(default=30, ge=1)
