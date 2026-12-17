"""Canonical serialisation and content hashing.

Artifact identity is derived from configuration content (ADR-001), so the
serialisation must be independent of key order and must not depend on
transient Python object identity.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import PurePath
from typing import Any

from pydantic import BaseModel

HASH_LENGTH = 12


def to_jsonable(obj: Any) -> Any:
    """Convert ``obj`` into plain JSON-compatible data with deterministic structure."""
    if isinstance(obj, BaseModel):
        return to_jsonable(obj.model_dump(mode="json"))
    if isinstance(obj, Mapping):
        out = {}
        for key, value in obj.items():
            if not isinstance(key, str):
                raise TypeError(f"Config keys must be strings, got {type(key).__name__}: {key!r}")
            out[key] = to_jsonable(value)
        return out
    if isinstance(obj, (str, bool)) or obj is None:
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} cannot be part of a hashed config")
        # Integral floats are kept as floats: 1.0 and 1 hash differently on purpose,
        # because pydantic validation preserves the declared type.
        return float(obj)
    if isinstance(obj, PurePath):
        return obj.as_posix()
    if isinstance(obj, (set, frozenset)):
        return sorted(to_jsonable(v) for v in obj)
    if isinstance(obj, Sequence):
        return [to_jsonable(v) for v in obj]
    # numpy scalars
    if hasattr(obj, "item") and callable(obj.item):
        return to_jsonable(obj.item())
    raise TypeError(f"Cannot canonically serialise object of type {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    """Deterministic JSON text: sorted keys, no whitespace, finite floats only."""
    return json.dumps(
        to_jsonable(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def content_hash(obj: Any, length: int | None = HASH_LENGTH) -> str:
    """SHA-256 of the canonical JSON of ``obj``, truncated to ``length`` hex chars."""
    digest = hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()
    return digest if length is None else digest[:length]
