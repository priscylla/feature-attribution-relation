from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from farel.hashing import canonical_json, content_hash


class FrozenConfig(BaseModel):
    """Base class for all hashed configurations.

    Immutable, and unknown keys are rejected so that typos cannot silently
    produce a default (and an unintended artifact identity).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    def canonical_json(self) -> str:
        return canonical_json(self)

    def config_hash(self) -> str:
        return content_hash(self)
