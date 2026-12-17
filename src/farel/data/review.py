"""Reviewed benchmark decisions and dataset families (ADR-008).

``configs/datasets/benchmark_review.yaml`` records human decisions taken
during benchmark finalisation:

* ``decisions``: per dataset, ``exclude`` (with the criteria it fails) or
  ``include`` (resolving named review flags), always with a reason and
  evidence.
* ``flag_decisions``: one documented decision applied to every dataset that
  carries a given review flag (e.g. all versions documented as transformed by
  a benchmark's preprocessing). Individual decisions take precedence.
* ``families``: groups of related but distinct datasets (e.g. projects sharing
  one metric schema), kept for clustered statistical analyses.

Decisions are applied to the inventory; they never alter data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import Field, model_validator

from farel.config.base import FrozenConfig
from farel.config.loading import load_yaml


class ReviewDecision(FrozenConfig):
    dataset_key: str
    decision: Literal["exclude", "include"]
    criteria: tuple[str, ...] = Field(default=(), description="Criteria failed, e.g. C1, C9")
    resolves: tuple[str, ...] = Field(
        default=(), description="Review-flag prefixes resolved by an include decision")
    reason: str = Field(min_length=3)
    evidence: str = Field(min_length=3)

    @model_validator(mode="after")
    def _consistent(self) -> ReviewDecision:
        if self.decision == "exclude" and not self.criteria:
            raise ValueError(f"{self.dataset_key}: an exclusion must name the criteria")
        if self.decision == "include" and not self.resolves:
            raise ValueError(f"{self.dataset_key}: an inclusion must name the flags it resolves")
        return self


class FlagDecision(FrozenConfig):
    flag: str = Field(description="Review-flag prefix (e.g. review_provenance:...)")
    decision: Literal["exclude"] = "exclude"
    criteria: tuple[str, ...] = Field(min_length=1)
    reason: str = Field(min_length=3)
    evidence: str = Field(min_length=3)


class DatasetFamily(FrozenConfig):
    family_id: str
    description: str = Field(min_length=3)
    members: tuple[str, ...] = Field(min_length=2)


class BenchmarkReview(FrozenConfig):
    review_version: int = Field(ge=0)
    decisions: tuple[ReviewDecision, ...] = ()
    flag_decisions: tuple[FlagDecision, ...] = ()
    families: tuple[DatasetFamily, ...] = ()

    @model_validator(mode="after")
    def _unique(self) -> BenchmarkReview:
        keys = [d.dataset_key for d in self.decisions]
        dup = sorted({k for k in keys if keys.count(k) > 1})
        if dup:
            raise ValueError(f"Duplicate review decisions for {dup}")
        members = [m for f in self.families for m in f.members]
        dup = sorted({m for m in members if members.count(m) > 1})
        if dup:
            raise ValueError(f"Datasets in more than one family: {dup}")
        return self

    def decision(self, key: str) -> ReviewDecision | None:
        return next((d for d in self.decisions if d.dataset_key == key), None)

    def family_of(self, key: str) -> str | None:
        return next((f.family_id for f in self.families if key in f.members), None)

    def excluded_keys(self) -> set[str]:
        return {d.dataset_key for d in self.decisions if d.decision == "exclude"}

    @classmethod
    def from_yaml(cls, path: str | Path) -> BenchmarkReview:
        path = Path(path)
        if not path.exists():
            return cls(review_version=0)
        return cls.model_validate(load_yaml(path) or {"review_version": 0})


def _split(s: object) -> list[str]:
    return [x for x in str(s).split(";") if x] if isinstance(s, str) else []


def apply_review(inventory: pd.DataFrame, review: BenchmarkReview) -> pd.DataFrame:
    """Apply reviewed decisions and family identifiers to an inventory."""
    inv = inventory.copy()
    for col in ("reasons", "review_notes", "eligibility", "excluded_at_tier", "family_id",
                "review_decision"):
        inv[col] = inv[col].astype(object) if col in inv else None
    for idx, r in inv.iterrows():
        key = r.get("dataset_key")
        if not isinstance(key, str):
            continue
        inv.loc[idx, "family_id"] = review.family_of(key)
        d = review.decision(key)
        if d is None:
            notes = _split(r.get("review_notes"))
            rule = next((f for f in review.flag_decisions
                         if any(n.startswith(f.flag) for n in notes)), None)
            if rule is None or r.get("eligibility") == "excluded":
                continue
            d = ReviewDecision(dataset_key=key, decision="exclude", criteria=rule.criteria,
                               reason=f"[flag rule {rule.flag}] {rule.reason}",
                               evidence=rule.evidence)
        inv.loc[idx, "review_decision"] = f"{d.decision}: {d.reason}"
        if d.decision == "exclude":
            tag = f"review_excluded:{'+'.join(d.criteria)}"
            reasons = _split(r.get("reasons"))
            if tag not in reasons:  # idempotent: the review may be applied repeatedly
                reasons.append(tag)
            inv.loc[idx, "reasons"] = ";".join(reasons)
            inv.loc[idx, "eligibility"] = "excluded"
            if not isinstance(r.get("excluded_at_tier"), str) or not r.get("excluded_at_tier"):
                inv.loc[idx, "excluded_at_tier"] = "review"
        else:
            notes = [n for n in _split(r.get("review_notes"))
                     if not any(n.startswith(p) for p in d.resolves)]
            inv.loc[idx, "review_notes"] = ";".join(notes)
            if r.get("eligibility") == "pending_review" and not notes:
                inv.loc[idx, "eligibility"] = "eligible"
    return inv
