"""Explanation subset selection (ADR-003).

The whole test partition is put in a seeded **stratified order** once per
split. The explanation subset of size N is the first ``min(N, n_test)``
instances of that order, so subsets of different sizes are **nested** (every
smaller subset is a prefix of every larger one) and every prefix is
class-proportional up to rounding.

Construction: within each class c (n_c instances), instances are shuffled and
the j-th receives the key (j + 0.5) / n_c; all test instances are then sorted
by key, with random tie-breaking. The order depends only on the test
partition, its labels and the sampling seed -- never on N, on model outputs,
confidence, correctness or agreement.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from farel.data.specs import EvalSubsetConfig
from farel.seeding import make_rng


def stratified_order(ids: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return ``ids`` in a random order whose every prefix is class-proportional."""
    ids, y = np.asarray(ids), np.asarray(y)
    keys = np.empty(len(ids), dtype=np.float64)
    for c in np.unique(y):
        members = rng.permutation(np.flatnonzero(y == c))
        keys[members] = (np.arange(len(members)) + 0.5) / len(members)
    tie_break = rng.random(len(ids))
    return ids[np.lexsort((tie_break, keys))]


def order_test_partition(
    split: pd.DataFrame, config: EvalSubsetConfig, split_id: str
) -> pd.DataFrame:
    """DataFrame [instance_id, y, rank] for every test instance, rank 0 first."""
    test = split.loc[split.partition == "test"].sort_values("instance_id")
    rng = make_rng(config.sampling_seed, "eval-order", split_id)
    ordered = stratified_order(test.instance_id.to_numpy(dtype=np.int64),
                               test.y.to_numpy(), rng)
    y_by_id = test.set_index("instance_id")["y"]
    return pd.DataFrame({
        "instance_id": ordered,
        "y": y_by_id.loc[ordered].to_numpy(),
        "rank": np.arange(len(ordered), dtype=np.int64),
    })


def _counts(arr: np.ndarray) -> dict[str, int]:
    return {"0": int((arr == 0).sum()), "1": int((arr == 1).sum())}


def select_eval_subset(
    split: pd.DataFrame, config: EvalSubsetConfig, split_id: str
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return (sorted instance_ids of the subset, diagnostics)."""
    order = order_test_partition(split, config, split_id)
    n_test = len(order)
    n_sel = min(n_test, config.max_size)
    chosen = order.iloc[:n_sel]
    selected = np.sort(chosen.instance_id.to_numpy())
    sel_counts = _counts(chosen.y.to_numpy())
    test_counts = _counts(order.y.to_numpy())
    test_minority = min(test_counts.values())
    sel_minority = min(sel_counts.values())
    diagnostics = {
        "n_test": n_test,
        "n_selected": n_sel,
        "used_full_test": n_sel == n_test,
        "test_class_counts": test_counts,
        "subset_class_counts": sel_counts,
        "test_positive_rate": float(order.y.mean()),
        "subset_positive_rate": float(chosen.y.mean()),
        # Actual minority-class counts and flags for subgroup analyses (per-class
        # strata of local analyses) in both the full test set and the subset.
        "test_minority_count": int(test_minority),
        "subset_minority_count": int(sel_minority),
        "min_minority": config.min_minority,
        "test_minority_insufficient": bool(test_minority < config.min_minority),
        "subset_minority_insufficient": bool(sel_minority < config.min_minority),
        "selection": "stratified_order_prefix",
    }
    return selected, diagnostics
