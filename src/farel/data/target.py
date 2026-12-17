"""Binary target encoding (ADR-005, ADR-007).

Which raw label becomes class 1 does not change ROC-AUC, confidence or
correctness, but it flips the sign of positive-class attributions and the
meaning of p1. The mapping is therefore decided **once per dataset, on the full
dataset, at the dataset stage**, before any split or experimental intervention
(label noise, subsampling, ...), persisted with the dataset artifact, and never
recomputed downstream.

Precedence:
1. ``positive_class`` in the dataset spec (``rule="explicit_spec"``);
2. a documented convention from the dataset rules (``rule="documented"``);
3. the minority class (``rule="minority"``); exact ties are broken
   deterministically by taking the lexicographically larger label string
   (``rule="tie_lexicographic_max"``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from farel.hashing import content_hash


class NotBinaryTargetError(ValueError):
    pass


def encode_binary_target(
    y_raw: pd.Series,
    positive_class: str | None = None,
    documented_positive: str | None = None,
    documented_source: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return (y01, keep_mask, info).

    ``keep_mask`` marks rows with a non-missing target; ``y01`` has length
    ``keep_mask.sum()``. ``info["mapping"]`` maps each raw label to 0/1.
    """
    keep = ~y_raw.isna().to_numpy()
    labels = y_raw[keep].astype(str)
    counts = labels.value_counts()
    if len(counts) != 2:
        raise NotBinaryTargetError(f"Target has {len(counts)} classes: {sorted(counts.index)}")

    source = None
    if positive_class is not None:
        positive, rule = positive_class, "explicit_spec"
    elif documented_positive is not None:
        positive, rule, source = documented_positive, "documented", documented_source
    else:
        min_count = counts.min()
        tied = sorted(lab for lab in counts.index if counts[lab] == min_count)
        positive, rule = tied[-1], ("minority" if len(tied) == 1 else "tie_lexicographic_max")
    if positive not in counts.index:
        raise ValueError(f"positive class {positive!r} not among labels {sorted(counts.index)}")
    negative = next(lab for lab in counts.index if lab != positive)

    y01 = (labels.to_numpy() == positive).astype(np.int8)
    mapping = {negative: 0, positive: 1}
    info = {
        "positive_label": positive,
        "negative_label": negative,
        "mapping": mapping,
        "mapping_hash": label_mapping_hash(mapping),
        "rule": rule,
        "source": source,
        "class_counts": {"0": int(counts[negative]), "1": int(counts[positive])},
        "n_missing_target_dropped": int((~keep).sum()),
    }
    return y01, keep, info


def label_mapping_hash(mapping: dict[str, int]) -> str:
    return content_hash({str(k): int(v) for k, v in mapping.items()})
