from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from farel.registry import Registry


@dataclass
class RawData:
    """Predictors and raw target as delivered by a source, before encoding/typing.

    Row order defines ``instance_id`` (row position in the source version).
    """

    dataset_key: str  # e.g. "openml-37" or "synthetic-<hash>"
    name: str
    X: pd.DataFrame
    y: pd.Series
    source_types: dict[str, str]
    provenance: dict[str, Any] = field(default_factory=dict)
    # Already-encoded 0/1 target from generators; skips the positive-class rule.
    y_is_encoded: bool = False
    # Per-instance auxiliary columns aligned with rows (e.g. generator's true P(y=1|x)).
    instance_aux: dict[str, np.ndarray] = field(default_factory=dict)


# A loader takes a dataset spec and a cache directory.
Loader = Callable[[Any, Path], RawData]
SOURCES: Registry[Loader] = Registry("dataset source")
