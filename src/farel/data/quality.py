"""Dataset quality and provenance checks (benchmark finalisation, ADR-008).

Two kinds of checks:

* **Description checks** (metadata, tier 2). An explicit upstream binarisation
  note (OpenML's "Binarized version of the original data set") is an
  exclusion (criterion C1). Other patterns only raise *review flags*:
  benchmark transformations (Grinsztajn), temporal wording, grouped or
  repeated observations, concealed provenance, predefined splits, ordered rows.
* **Data checks** (tier 3): exact duplicate rows and duplicates with
  conflicting labels; row-order dependence (a runs test on the target, lag-1
  autocorrelation of the features in file order); non-finite values; cells
  equal to common numeric sentinel codes (e.g. -999), which may be
  undocumented missing-value conventions (never converted automatically). Each
  check above its threshold raises a review flag.

Flags are never resolved automatically. A reviewed decision
(``configs/datasets/benchmark_review.yaml``) excludes the dataset or resolves
the flag with a documented reason.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from pydantic import Field

from farel.config.base import FrozenConfig

EXCLUDE_BINARIZED = "upstream_binarized_target"
SENTINEL_CODES = (-99999.0, -9999.0, -999.0, 999.0, 9999.0, 99999.0)

_BINARIZED = re.compile(r"binari[sz]ed version of the original data ?set", re.I)
_DESCRIPTION_FLAGS: dict[str, re.Pattern[str]] = {
    "benchmark_transformed": re.compile(
        r"tabular data benchmark.{0,80}transformed in the same way", re.I | re.S),
    "temporal": re.compile(
        r"chronolog|time[- ]series|consecutive (days|measurements|samples)|"
        r"continuous (eeg )?measurement|every (five|5|ten|10|\d+) minutes|daily|hourly|"
        r"stock market|ordered by (time|date)", re.I),
    "grouped_observations": re.compile(
        r"repeated measure|multiple (records|rows|samples|observations) (per|for each)|"
        r"per (patient|subject|participant|user|session)|same (patient|subject|participant)",
        re.I),
    "concealed_provenance": re.compile(
        r"identity of the datasets? .{0,40}concealed|automatic machine learning challenge|"
        r"chalearn", re.I | re.S),
    "predefined_split": re.compile(
        r"first \d[\d,]* (samples|examples|instances|rows) are the train|"
        r"(last|first) [\d,]+ (samples|examples)? ?are (used as )?(a |the )?test", re.I),
    "ordered_rows": re.compile(r"this dataset is ordered|sorted by", re.I),
}


def description_checks(description: str | None) -> tuple[list[str], list[str]]:
    """Return (exclusion reasons, review flags) from a dataset description."""
    text = description or ""
    exclusions = [EXCLUDE_BINARIZED] if _BINARIZED.search(text) else []
    flags = [f"review_provenance:{name}" for name, pat in _DESCRIPTION_FLAGS.items()
             if pat.search(text)]
    return exclusions, flags


class QualityThresholds(FrozenConfig):
    duplicate_rate: float = Field(default=0.01, ge=0, le=1,
                                  description="Flag if > this share of rows duplicate an "
                                              "earlier row (features and label)")
    conflicting_rate: float = Field(default=0.0, ge=0, le=1,
                                    description="Flag if > this share of rows share features "
                                                "with a differently labelled row")
    runs_z: float = Field(default=4.0, gt=0,
                          description="Flag if |runs-test z| of the target in file order exceeds")
    feature_acf: float = Field(default=0.3, gt=0, le=1,
                               description="Flag if the median |lag-1 autocorrelation| of the "
                                           "features in file order exceeds")


def runs_test_z(y: np.ndarray) -> float:
    """Wald-Wolfowitz runs test z-score for a binary sequence (0 if degenerate)."""
    y = np.asarray(y)
    n1 = int((y == y[0]).sum()) if len(y) else 0
    n2 = len(y) - n1
    if n1 == 0 or n2 == 0:
        return 0.0
    runs = 1 + int(np.count_nonzero(y[1:] != y[:-1]))
    n = n1 + n2
    mean = 2 * n1 * n2 / n + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n * n * (n - 1))
    return float((runs - mean) / np.sqrt(var)) if var > 0 else 0.0


def lag1_abs_autocorr(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 3 or np.std(x) == 0:
        return 0.0
    a, b = x[:-1] - x[:-1].mean(), x[1:] - x[1:].mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float(abs((a * b).sum() / denom)) if denom > 0 else 0.0


def data_quality(X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Quality measures computed on the data in source (file) order."""
    n = len(X)
    y_str = pd.Series(np.asarray(y.astype(str)))
    row_hash = pd.Series(pd.util.hash_pandas_object(X.reset_index(drop=True), index=False)
                         .to_numpy())
    pair = pd.DataFrame({"h": row_hash, "y": y_str})
    dup_rows = int(pair.duplicated().sum())
    labels_per_x = pair.groupby("h")["y"].nunique()
    conflicting_rows = int(pair["h"].isin(labels_per_x[labels_per_x > 1].index).sum())
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    acfs = [lag1_abs_autocorr(X[c].to_numpy()) for c in numeric]
    values = X[numeric].to_numpy(dtype=np.float64) if numeric else np.zeros((n, 0))
    return {
        "n_rows": n,
        "duplicate_rows": dup_rows,
        "duplicate_rate": dup_rows / n if n else 0.0,
        "conflicting_rows": conflicting_rows,
        "conflicting_rate": conflicting_rows / n if n else 0.0,
        "target_runs_z": runs_test_z(y_str.to_numpy()),
        "feature_acf1_median": float(np.median(acfs)) if acfs else 0.0,
        "nonfinite_values": int(np.isinf(values).sum()),
        "sentinel_code_cells": int(np.isin(values, SENTINEL_CODES).sum()),
        "sentinel_code_rows": int(np.isin(values, SENTINEL_CODES).any(axis=1).sum()),
    }


def quality_flags(q: dict[str, Any], t: QualityThresholds) -> list[str]:
    flags = []
    if q["duplicate_rate"] > t.duplicate_rate:
        flags.append(f"review_quality:duplicate_rows:{q['duplicate_rate']:.3f}")
    if q["conflicting_rate"] > t.conflicting_rate:
        flags.append(f"review_quality:conflicting_labels:{q['conflicting_rate']:.3f}")
    if abs(q["target_runs_z"]) > t.runs_z or q["feature_acf1_median"] > t.feature_acf:
        flags.append(f"review_quality:row_order_dependence:z={q['target_runs_z']:.1f},"
                     f"acf={q['feature_acf1_median']:.2f}")
    if q["nonfinite_values"]:
        flags.append(f"review_quality:nonfinite_values:{q['nonfinite_values']}")
    if q.get("sentinel_code_cells"):
        flags.append(f"review_quality:possible_sentinel_codes:{q['sentinel_code_cells']}"
                     f"_cells_{q['sentinel_code_rows']}_rows")
    return flags
