"""Eligibility rules (ADR-002, ADR-004), applied in three tiers.

* tier 1: listing metadata (status, task type, class count, size)
* tier 2: feature metadata, no data download (predictor types, missingness)
* tier 3: downloaded data (integer-coded categorical flags, exact typing)

Each function returns a list of reason strings; an empty list means the
candidate passed that tier. Reasons accumulate: a candidate's report row lists
every reason that applies, not only the first one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from farel.data.feature_types import TypingSummary
from farel.data.specs import EligibilityCriteria

CLASSIFICATION_TASK = "Supervised Classification"


def _isnum(x: Any) -> bool:
    try:
        return x is not None and x == x  # excludes NaN
    except TypeError:
        return False


def size_reasons(
    n_instances: float | None, n_features: float | None, criteria: EligibilityCriteria
) -> list[str]:
    reasons = []
    if _isnum(n_instances):
        if criteria.min_instances is not None and n_instances < criteria.min_instances:
            reasons.append(f"too_few_instances:{int(n_instances)}")
        if criteria.max_instances is not None and n_instances > criteria.max_instances:
            reasons.append(f"too_many_instances:{int(n_instances)}")
    if _isnum(n_features):
        if criteria.min_features is not None and n_features < criteria.min_features:
            reasons.append(f"too_few_features:{int(n_features)}")
        if criteria.max_features is not None and n_features > criteria.max_features:
            reasons.append(f"too_many_features:{int(n_features)}")
    return reasons


def tier1_reasons(row: Mapping[str, Any], criteria: EligibilityCriteria) -> list[str]:
    """``row`` keys: status, task_types, n_classes, target_is_default, n_instances."""
    reasons = []
    status = row.get("status")
    if status is not None and status not in criteria.allowed_status:
        reasons.append(f"status_not_allowed:{status}")
    task_types = [t for t in (row.get("task_types") or []) if isinstance(t, str) and t]
    if task_types and CLASSIFICATION_TASK not in task_types:
        reasons.append(f"not_classification_task:{'|'.join(sorted(set(task_types)))}")
    # NumberOfClasses refers to the default target; only trust it then.
    n_classes = row.get("n_classes")
    if (
        criteria.require_binary_target
        and row.get("target_is_default", True)
        and _isnum(n_classes)
        and int(n_classes) != 2
    ):
        reasons.append(f"not_binary_target:{int(n_classes)}_classes")
    reasons += size_reasons(row.get("n_instances"), None, criteria)
    mn = row.get("minority_size")
    if criteria.min_minority_instances is not None and _isnum(mn) and \
            row.get("target_is_default", True) and mn < criteria.min_minority_instances:
        reasons.append(f"too_few_minority_instances:{int(mn)}")
    return reasons


def tier2_reasons(features_meta: Mapping[str, Any], criteria: EligibilityCriteria) -> list[str]:
    """``features_meta`` is the output of ``summarise_feature_metadata``."""
    reasons = []
    if features_meta.get("error"):
        return [f"metadata_error:{features_meta['error']}"]
    if criteria.require_binary_target:
        k = features_meta.get("target_n_classes")
        if k is not None and k != 2:
            reasons.append(f"not_binary_target:{k}_classes")
    if criteria.numeric_only:
        if features_meta.get("nominal_predictors"):
            names = features_meta["nominal_predictors"]
            reasons.append(f"categorical_predictors:{len(names)}")
        if features_meta.get("unsupported_predictors"):
            reasons.append(f"unsupported_predictors:{len(features_meta['unsupported_predictors'])}")
    reasons += size_reasons(None, features_meta.get("n_predictors"), criteria)
    mr = features_meta.get("predictor_missing_rate")
    if criteria.max_missing_rate is not None and _isnum(mr) and mr > criteria.max_missing_rate:
        reasons.append(f"missing_rate_above_max:{mr:.3f}")
    reasons += list(features_meta.get("description_exclusions", []))
    return reasons


def tier3_reasons(
    typing: TypingSummary, n_instances: int, criteria: EligibilityCriteria
) -> tuple[list[str], list[str]]:
    """Return (exclusion reasons, review reasons) from typed downloaded data."""
    exclusions: list[str] = []
    review: list[str] = []
    if criteria.numeric_only:
        if typing.categorical:
            exclusions.append(f"categorical_predictors:{len(typing.categorical)}")
        if typing.unsupported:
            exclusions.append(f"unsupported_predictors:{len(typing.unsupported)}")
        for name, flags in sorted(typing.flagged.items()):
            review.append(f"review_feature:{name}:{'+'.join(flags)}")
    exclusions += size_reasons(n_instances, typing.n_features, criteria)
    return exclusions, review
