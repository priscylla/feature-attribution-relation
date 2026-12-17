"""Training-data conditions (extension point for E2 label noise, E3 dataset size).

A condition transforms **only the training partition** (its instance_ids and
*encoded* 0/1 labels). Conditions never re-encode labels: the binary label
mapping is fixed at the dataset stage (see ``farel.data.target``) and is shared
by every split, run, architecture, checkpoint and condition. Validation/test
partitions and the explanation subset are never altered, so the same
evaluation instances are comparable across conditions.

Only the identity condition is implemented in Phase 1. Label noise and
subsampling will be added with E2/E3 after their design is approved (e.g.
whether validation labels are also corrupted, and whether preprocessing is
refitted on a subsampled training set).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np

from farel.config.base import FrozenConfig
from farel.registry import Registry


class IdentityCondition(FrozenConfig):
    kind: Literal["none"] = "none"


# (config, train_ids, train_y, condition_key) -> (train_ids, train_y, record)
ConditionFn = Callable[
    [Any, np.ndarray, np.ndarray, str], tuple[np.ndarray, np.ndarray, dict[str, Any]]
]
CONDITIONS: Registry[ConditionFn] = Registry("training condition")


@CONDITIONS.register("none")
def apply_identity(
    config: IdentityCondition, train_ids: np.ndarray, train_y: np.ndarray, key: str
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    return train_ids, train_y, {"kind": "none", "n_train": len(train_ids)}
