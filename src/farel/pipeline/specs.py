"""Pipeline settings of an experiment (M7, ADR-015). They select which approved analyses the
runner executes; they never enter an artifact identity."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from farel.config.base import FrozenConfig


class PipelineSettings(FrozenConfig):
    # logit: every attribution checkpoint (primary); probability: the labelled checkpoints
    # only (sensitivity, ADR-013 amendment 2)
    targets: tuple[Literal["logit", "probability"], ...] = Field(
        default=("logit", "probability"), min_length=1)
    analysis_chunk: int = Field(default=8, ge=1,
                                description="per-run parts concatenated per streaming step")
