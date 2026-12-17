"""Artifact identifiers.

An ID is ``<slug>-<hash>``: the slug is human-readable, and the hash covers
the artifact's own configuration plus the IDs of every upstream artifact it
depends on. Changing anything upstream therefore changes every downstream ID.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from farel.hashing import content_hash

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str, max_length: int = 40) -> str:
    slug = _SLUG_RE.sub("-", text.lower()).strip("-")
    return (slug[:max_length].rstrip("-")) or "x"


def make_id(slug: str, config: Any, parents: Sequence[str] = ()) -> str:
    """Build a deterministic ID from a slug, a config and upstream artifact IDs.

    Parent order matters (e.g. split depends on dataset, then nothing else), so
    callers pass parents in a fixed, documented order.
    """
    return f"{slugify(slug)}-{content_hash({'config': config, 'parents': list(parents)})}"
