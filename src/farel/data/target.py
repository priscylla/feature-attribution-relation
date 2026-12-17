"""Binary target encoding.

Which raw label becomes class 1 does not change ROC-AUC, confidence or
correctness, but it does flip the sign of positive-class attributions and the
meaning of p1. The rule is therefore explicit and recorded:

* an explicit ``positive_class`` from the dataset spec, otherwise
* the minority class of the loaded dataset (ties: the lexicographically
  larger label string).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class NotBinaryTargetError(ValueError):
    pass


def encode_binary_target(
    y_raw: pd.Series, positive_class: str | None = None
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return (y01, keep_mask, info).

    ``keep_mask`` marks rows with a non-missing target. ``y01`` has length
    ``keep_mask.sum()``.
    """
    keep = ~y_raw.isna().to_numpy()
    labels = y_raw[keep].astype(str)
    counts = labels.value_counts()
    if len(counts) != 2:
        raise NotBinaryTargetError(f"Target has {len(counts)} classes: {sorted(counts.index)}")

    if positive_class is not None:
        if positive_class not in counts.index:
            raise ValueError(
                f"positive_class {positive_class!r} not among labels {sorted(counts.index)}"
            )
        positive, rule = positive_class, "explicit"
    else:
        min_count = counts.min()
        tied = sorted(lab for lab in counts.index if counts[lab] == min_count)
        positive, rule = tied[-1], ("minority" if len(tied) == 1 else "tie_lexicographic_max")
    negative = next(lab for lab in counts.index if lab != positive)

    y01 = (labels.to_numpy() == positive).astype(np.int8)
    info = {
        "positive_label": positive,
        "negative_label": negative,
        "rule": rule,
        "class_counts": {"0": int(counts[negative]), "1": int(counts[positive])},
        "n_missing_target_dropped": int((~keep).sum()),
    }
    return y01, keep, info
