"""Explanation subset selection (ADR-003).

Selected once per split from the test partition, class-proportional, with an
independent sampling seed. Never balanced and never selected on model output.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from farel.data.specs import EvalSubsetConfig
from farel.seeding import derive_seed


def select_eval_subset(
    split: pd.DataFrame, config: EvalSubsetConfig, split_id: str
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return (sorted instance_ids, diagnostics)."""
    test = split.loc[split.partition == "test"].sort_values("instance_id")
    test_ids = test.instance_id.to_numpy(dtype=np.int64)
    test_y = test.y.to_numpy()
    n_test = len(test_ids)

    if n_test <= config.max_size:
        selected = test_ids
        used_full_test = True
    else:
        seed = derive_seed(config.sampling_seed, "eval-subset", split_id)
        selected, _ = train_test_split(
            test_ids, train_size=config.max_size, random_state=seed, stratify=test_y
        )
        selected = np.sort(selected)
        used_full_test = False

    sel_y = test.set_index("instance_id").loc[selected, "y"].to_numpy()

    def counts(arr: np.ndarray) -> dict[str, int]:
        return {"0": int((arr == 0).sum()), "1": int((arr == 1).sum())}

    sel_counts = counts(sel_y)
    minority = min(sel_counts.values())
    diagnostics = {
        "n_test": n_test,
        "n_selected": len(selected),
        "used_full_test": used_full_test,
        "test_class_counts": counts(test_y),
        "subset_class_counts": sel_counts,
        "test_positive_rate": float(test_y.mean()),
        "subset_positive_rate": float(sel_y.mean()),
        "minority_count": int(minority),
        "min_minority": config.min_minority,
        "minority_insufficient": bool(minority < config.min_minority),
    }
    return selected, diagnostics
