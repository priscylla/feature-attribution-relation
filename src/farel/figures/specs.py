"""Figure configuration (M8, ADR-016); importable without matplotlib."""

from __future__ import annotations

from pydantic import Field

from farel.config.base import FrozenConfig


class FigureConfig(FrozenConfig):
    status_label: str = "pilot: implementation validation, not inferential"
    max_datasets: int = Field(default=6, ge=1, le=6)  # panels fit the text area
    n_bands: int = Field(default=5, ge=2)
