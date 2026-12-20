"""Agreement configuration (SAP v2.0 §3). Every field is part of an artifact's identity."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator

from farel.config.base import FrozenConfig


class AgreementConfig(FrozenConfig):
    ks: tuple[int, ...] = Field(default=(3, 5, 10), min_length=1)
    tie_protocol: Literal["expected_independent_uniform"] = "expected_independent_uniform"
    sign: Literal["three_valued"] = "three_valued"
    storage_dtype: Literal["float32"] = "float32"

    @field_validator("ks")
    @classmethod
    def _ks(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if any(k < 1 for k in v) or len(set(v)) != len(v):
            raise ValueError("ks must be distinct positive integers")
        return tuple(sorted(v))
