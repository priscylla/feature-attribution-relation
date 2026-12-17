"""Sweep expansion: Cartesian product over dotted-key axes of a base config."""

from __future__ import annotations

import copy
import itertools
from collections.abc import Mapping, Sequence
from typing import Any


def _set_dotted(target: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    node = target
    for part in parts[:-1]:
        child = node.get(part)
        if child is None:
            child = node[part] = {}
        elif not isinstance(child, dict):
            raise KeyError(f"Cannot descend into non-mapping at {part!r} for key {dotted_key!r}")
        node = child
    node[parts[-1]] = value


def expand_sweep(
    base: Mapping[str, Any], axes: Mapping[str, Sequence[Any]]
) -> list[dict[str, Any]]:
    """Return one config dict per combination of axis values.

    Axes are expanded in sorted key order so the output order is deterministic.
    An empty ``axes`` mapping yields ``[base]``.
    """
    keys = sorted(axes)
    for key in keys:
        if isinstance(axes[key], (str, bytes)) or not isinstance(axes[key], Sequence):
            raise TypeError(f"Sweep axis {key!r} must be a list of values")
        if len(axes[key]) == 0:
            raise ValueError(f"Sweep axis {key!r} is empty")
    configs = []
    for combo in itertools.product(*(axes[k] for k in keys)):
        cfg = copy.deepcopy(dict(base))
        for key, value in zip(keys, combo, strict=True):
            _set_dotted(cfg, key, copy.deepcopy(value))
        configs.append(cfg)
    return configs
