"""Duplicate / related-dataset detection (ADR-004).

Detected relations are *reported for review*, never resolved automatically.
Rules (each applied only when both records carry the needed fields):

* ``same_normalized_name``  names equal after lowercasing and removing
  non-alphanumerics and version-like suffixes (versions, renamed copies)
* ``identical_data``        order-invariant hash of (features, target) equal
* ``same_feature_names``    identical feature-name sets (>= 2 features); like the
  next rule, skipped when feature names are mostly placeholders (V1, x2, ...)
* ``high_feature_overlap``  Jaccard of feature-name sets >= threshold (subsets,
  feature-removed copies)
* ``same_shape_and_target`` same n_instances, n_features and class counts.
  Supporting evidence only: it is reported alongside another rule but never
  links two datasets by itself (at the scale of all OpenML uploads, many
  unrelated fixed-size subsamples share shape and class counts).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

STRONG_RULES = ("same_normalized_name", "identical_data", "same_feature_names",
                "high_feature_overlap")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
# Placeholder feature names (V1, x003, att12, ...) carry no information about
# dataset identity; name-based rules are skipped for such feature sets.
_GENERIC_NAME = re.compile(
    r"^(v|x|f|a|c|att|attr|attribute|var|variable|feature|feat|col|column)\d+$")
_VERSION_SUFFIX = re.compile(r"(v(ersion)?\d+|\d+)$")


def normalize_name(name: str) -> str:
    base = _NON_ALNUM.sub("", str(name).lower())
    stripped = _VERSION_SUFFIX.sub("", base)
    return stripped or base


def _norm_feature(name: str) -> str:
    return _NON_ALNUM.sub("", str(name).lower())


def _unique_normalised(columns: list[Any]) -> list[str]:
    """Normalised names; names that collide after normalisation get a deterministic
    suffix by the order of their original names (unchanged when there is no collision)."""
    norm = [_norm_feature(c) for c in columns]
    out = list(norm)
    for name in set(norm):
        idx = [i for i, n in enumerate(norm) if n == name]
        if len(idx) > 1:
            for k, i in enumerate(sorted(idx, key=lambda i: str(columns[i]))):
                out[i] = f"{name}~{k}"
    return out


def data_fingerprint(X: pd.DataFrame, y: Sequence[Any] | np.ndarray) -> str:
    """Order-invariant hash over rows and columns of (X, y).

    Columns are sorted by normalised name; values are cast to float64 where
    numeric (so int/float storage differences do not matter) else to str; row
    hashes are sorted so row order does not matter.
    """
    df = X.copy()
    df.columns = _unique_normalised(list(df.columns))
    df = df.reindex(sorted(df.columns), axis=1)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            df[col] = df[col].astype("float64")
        else:
            df[col] = df[col].astype(str)
    df = pd.concat(
        [df.reset_index(drop=True),
         pd.DataFrame({"__target__": pd.Series(np.asarray(y)).astype(str).to_numpy()})],
        axis=1,
    )
    row_hashes = np.sort(pd.util.hash_pandas_object(df, index=False).to_numpy())
    h = hashlib.sha256()
    h.update(",".join(df.columns).encode())
    h.update(row_hashes.tobytes())
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class DatasetRecord:
    key: str
    name: str
    n_instances: int | None = None
    n_features: int | None = None
    class_counts: tuple[int, ...] | None = None  # sorted
    feature_names: frozenset[str] | None = None
    data_hash: str | None = None


def has_generic_names(names: frozenset[str], threshold: float = 0.5) -> bool:
    if not names:
        return False
    generic = sum(bool(_GENERIC_NAME.match(_norm_feature(n))) for n in names)
    return generic / len(names) >= threshold


def _pair_reasons(a: DatasetRecord, b: DatasetRecord, jaccard_threshold: float) -> list[str]:
    reasons = []
    if normalize_name(a.name) == normalize_name(b.name):
        reasons.append("same_normalized_name")
    if a.data_hash and b.data_hash and a.data_hash == b.data_hash:
        reasons.append("identical_data")
    if (
        a.feature_names is not None and b.feature_names is not None
        and not has_generic_names(a.feature_names) and not has_generic_names(b.feature_names)
    ):
        fa = {_norm_feature(f) for f in a.feature_names}
        fb = {_norm_feature(f) for f in b.feature_names}
        if len(fa) >= 2 and fa == fb:
            reasons.append("same_feature_names")
        elif fa and fb:
            jac = len(fa & fb) / len(fa | fb)
            if jac >= jaccard_threshold and min(len(fa), len(fb)) >= 2:
                reasons.append(f"high_feature_overlap:{jac:.2f}")
    if (
        a.n_instances is not None and a.n_instances == b.n_instances
        and a.n_features is not None and a.n_features == b.n_features
        and a.class_counts is not None and a.class_counts == b.class_counts
    ):
        reasons.append("same_shape_and_target")
    return reasons


def find_related(
    records: Iterable[DatasetRecord], jaccard_threshold: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (pairs, groups).

    ``pairs``: one row per related pair with reasons.
    ``groups``: one row per dataset that belongs to a group of size > 1, with a
    ``group_id`` (connected components of the relation graph).
    """
    recs = list(records)
    keys = [r.key for r in recs]
    if len(set(keys)) != len(keys):
        raise ValueError("Dataset record keys must be unique")

    parent = list(range(len(recs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pair_rows = []
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            reasons = _pair_reasons(recs[i], recs[j], jaccard_threshold)
            if any(r.startswith(STRONG_RULES) for r in reasons):
                pair_rows.append({"key_a": recs[i].key, "key_b": recs[j].key,
                                  "reasons": ";".join(reasons)})
                parent[find(i)] = find(j)

    components: dict[int, list[int]] = {}
    for i in range(len(recs)):
        components.setdefault(find(i), []).append(i)
    group_rows = []
    gid = 0
    for members in sorted(components.values(), key=lambda m: min(keys[i] for i in m)):
        if len(members) < 2:
            continue
        gid += 1
        for i in sorted(members, key=lambda i: keys[i]):
            group_rows.append({"key": keys[i], "group_id": f"dup-{gid:03d}", "name": recs[i].name})
    pairs = pd.DataFrame(pair_rows, columns=["key_a", "key_b", "reasons"])
    groups = pd.DataFrame(group_rows, columns=["key", "group_id", "name"])
    return pairs, groups
