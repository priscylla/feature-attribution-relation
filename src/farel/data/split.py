"""Reproducible stratified train/val/test splitting.

The split depends only on (instance_id, y, group) and the config, not on the
order in which rows were loaded: inputs are sorted by instance_id first.

Grouped mode (default, ADR-008 amendment): instances with identical feature
vectors form one group, and a group is never divided across partitions. This
holds even when its labels conflict, so duplicates cannot leak between
training and evaluation. Partitions are built from 10 approximately
stratified group folds (scikit-learn ``StratifiedGroupKFold``) allocated in
proportion to the configured fractions (e.g. 6/2/2 folds for 60/20/20).
Without groups, the original instance-level stratified split is used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from farel.data.specs import SplitConfig
from farel.seeding import derive_seed

PARTITIONS = ("train", "val", "test")
UNUSED = "unused"  # training rows beyond max_train_instances
N_GROUP_FOLDS = 10


class SplitError(ValueError):
    pass


def _fold_counts(config: SplitConfig) -> tuple[int, int, int]:
    counts = tuple(round(f * N_GROUP_FOLDS) for f in
                   (config.train_frac, config.val_frac, config.test_frac))
    if any(abs(c - f * N_GROUP_FOLDS) > 1e-9 for c, f in
           zip(counts, (config.train_frac, config.val_frac, config.test_frac), strict=True)):
        raise SplitError(f"Grouped splitting needs fractions that are multiples of "
                         f"1/{N_GROUP_FOLDS}; got {config}")
    return counts  # type: ignore[return-value]


def _grouped_partitions(
    labels: np.ndarray, groups: np.ndarray, config: SplitConfig, dataset_id: str
) -> np.ndarray:
    n_train, n_val, _ = _fold_counts(config)
    sgkf = StratifiedGroupKFold(n_splits=N_GROUP_FOLDS, shuffle=True,
                                random_state=derive_seed(config.seed, "split-groups", dataset_id))
    fold_of = np.empty(len(labels), dtype=np.int64)
    y_strat = labels if config.stratify else np.zeros(len(labels), dtype=np.int8)
    for k, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(labels)), y_strat, groups)):
        fold_of[test_idx] = k
    rng = np.random.default_rng(derive_seed(config.seed, "split-fold-order", dataset_id))
    fold_rank = np.empty(N_GROUP_FOLDS, dtype=np.int64)
    fold_rank[rng.permutation(N_GROUP_FOLDS)] = np.arange(N_GROUP_FOLDS)
    rank = fold_rank[fold_of]
    return np.where(rank < n_train, "train",
                    np.where(rank < n_train + n_val, "val", "test")).astype(object)


def make_split(
    instance_id: np.ndarray,
    y: np.ndarray,
    config: SplitConfig,
    dataset_id: str,
    groups: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return a DataFrame [instance_id, partition, y(, group)] sorted by instance_id.

    ``groups`` (aligned with ``instance_id``) identifies identical feature
    vectors; with ``config.group_identical_features`` a group never spans
    partitions.
    """
    instance_id = np.asarray(instance_id, dtype=np.int64)
    y = np.asarray(y)
    order = np.argsort(instance_id, kind="stable")
    ids, labels = instance_id[order], y[order]
    grouped = config.group_identical_features and groups is not None
    if config.group_identical_features and groups is None:
        raise SplitError("group_identical_features=True requires feature-vector groups")
    groups_sorted = np.asarray(groups)[order] if groups is not None else None

    classes, counts = np.unique(labels, return_counts=True)
    if config.stratify and (len(classes) < 2 or counts.min() < 3):
        raise SplitError(
            f"Stratified 3-way split needs >= 3 instances per class; class counts "
            f"{dict(zip(classes.tolist(), counts.tolist(), strict=True))}"
        )

    partition = pd.Series("", index=ids, dtype=object)
    if grouped:
        partition[:] = _grouped_partitions(labels, groups_sorted, config, dataset_id)
        train_ids = ids[partition.to_numpy() == "train"]
    else:
        seed = derive_seed(config.seed, "split", dataset_id)
        rest_frac = config.val_frac + config.test_frac
        try:
            train_ids, rest_ids, _, rest_y = train_test_split(
                ids, labels, test_size=rest_frac, random_state=seed,
                stratify=labels if config.stratify else None,
            )
            val_ids, test_ids = train_test_split(
                rest_ids, test_size=config.test_frac / rest_frac,
                random_state=derive_seed(config.seed, "split-rest", dataset_id),
                stratify=rest_y if config.stratify else None,
            )
        except ValueError as exc:
            raise SplitError(f"Could not split dataset {dataset_id}: {exc}") from exc
        partition.loc[train_ids] = "train"
        partition.loc[val_ids] = "val"
        partition.loc[test_ids] = "test"
    if config.max_train_instances is not None and len(train_ids) > config.max_train_instances:
        train_y = labels[np.isin(ids, train_ids)]
        train_sorted = ids[np.isin(ids, train_ids)]
        kept, _ = train_test_split(
            train_sorted, train_size=config.max_train_instances,
            random_state=derive_seed(config.seed, "split-train-cap", dataset_id),
            stratify=train_y if config.stratify else None,
        )
        partition.loc[np.setdiff1d(train_sorted, kept)] = UNUSED
    out = pd.DataFrame({"instance_id": ids, "partition": partition.to_numpy(), "y": labels})
    if groups_sorted is not None:
        out["group"] = groups_sorted
    for part in PARTITIONS:
        part_y = out.loc[out.partition == part, "y"]
        if part_y.nunique() < 2:
            raise SplitError(f"Partition {part!r} of {dataset_id} contains a single class")
    return out
