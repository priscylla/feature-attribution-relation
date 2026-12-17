"""Reproducible stratified train/val/test splitting.

The split depends only on (instance_id, y) pairs and the config, not on the
order in which rows were loaded: inputs are sorted by instance_id first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from farel.data.specs import SplitConfig
from farel.seeding import derive_seed

PARTITIONS = ("train", "val", "test")
UNUSED = "unused"  # training rows beyond max_train_instances


class SplitError(ValueError):
    pass


def make_split(
    instance_id: np.ndarray, y: np.ndarray, config: SplitConfig, dataset_id: str
) -> pd.DataFrame:
    """Return a DataFrame [instance_id, partition, y] sorted by instance_id."""
    instance_id = np.asarray(instance_id, dtype=np.int64)
    y = np.asarray(y)
    order = np.argsort(instance_id, kind="stable")
    ids, labels = instance_id[order], y[order]

    classes, counts = np.unique(labels, return_counts=True)
    if config.stratify and (len(classes) < 2 or counts.min() < 3):
        raise SplitError(
            f"Stratified 3-way split needs >= 3 instances per class; class counts "
            f"{dict(zip(classes.tolist(), counts.tolist(), strict=True))}"
        )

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

    partition = pd.Series("", index=ids, dtype=object)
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
    for part in PARTITIONS:
        part_y = out.loc[out.partition == part, "y"]
        if part_y.nunique() < 2:
            raise SplitError(f"Partition {part!r} of {dataset_id} contains a single class")
    return out
