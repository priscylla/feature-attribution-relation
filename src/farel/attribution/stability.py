"""Pre-registered within-method stability criterion and budget escalation (ADR-013).

**Statistic.** For a stochastic method, a model state and an explanation-subset
instance, the signed attribution vector is computed twice, with the primary and an
independent "repeat" random stream. The per-instance statistic is Spearman's rho
between the two vectors (average ranks for ties).

* Exactly identical vectors (including two all-zero vectors): rho := 1, status
  ``identical`` (the method reproduced itself exactly).
* Either vector constant but the two not identical: rho undefined, status
  ``undefined_constant``, scored as -1 (a conservative failure; never 0).

**Aggregation.** The median of the per-instance scores over the explanation subset of
one run at its primary checkpoint. A run passes when the median is >= the threshold
(0.95). The 10th percentile and the share of undefined instances are reported.

**Escalation (deterministic).** Level 0 uses the approved budget. If any pilot run
fails, the method's budget is multiplied by the escalation factor (4) and all pilot
runs are re-checked, at most ``max_escalations`` (2) times. The first level at which
every pilot run passes is frozen for the benchmark. If the last level still fails, its
budget is kept, the failure is recorded and reported, and no result is excluded or
corrected.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from farel.attribution.specs import STOCHASTIC, StabilityCriterion


def instance_stability(a: np.ndarray, b: np.ndarray) -> tuple[float, str]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.array_equal(a, b):
        return 1.0, "identical"
    if np.all(a == a[0]) or np.all(b == b[0]):
        return -1.0, "undefined_constant"
    return float(spearmanr(a, b).statistic), "ok"


def stability_summary(A: np.ndarray, B: np.ndarray, threshold: float) -> dict[str, Any]:
    scores, statuses = zip(*(instance_stability(a, b) for a, b in zip(A, B, strict=True)),
                           strict=True)
    s = np.asarray(scores)
    med = float(np.median(s))
    return {"median_rho": med, "p10_rho": float(np.quantile(s, 0.10)),
            "min_rho": float(s.min()), "n": len(s),
            "n_identical": statuses.count("identical"),
            "n_undefined": statuses.count("undefined_constant"),
            "pass": bool(med >= threshold)}


def escalate(spec: Any, factor: int) -> Any:
    """The next budget level of a stochastic method (deterministic)."""
    if spec.method == "kernel_shap":
        if spec.n_samples is not None:
            return spec.model_copy(update={"n_samples": spec.n_samples * factor})
        return spec.model_copy(update={"sample_multiplier": spec.sample_multiplier * factor})
    if spec.method in STOCHASTIC:
        return spec.model_copy(update={"n_samples": spec.n_samples * factor})
    raise ValueError(f"{spec.method} is deterministic; no budget to escalate")


def calibrate(
    spec: Any,
    criterion: StabilityCriterion,
    check: Callable[[Any], Sequence[dict[str, Any]]],
) -> dict[str, Any]:
    """Apply the escalation protocol; ``check(spec)`` returns one summary per pilot run."""
    levels = []
    current = spec
    for level in range(criterion.max_escalations + 1):
        results = list(check(current))
        ok = all(r["pass"] for r in results)
        levels.append({"level": level, "spec": current, "all_pass": ok, "runs": results})
        if ok:
            return {"method": spec.method, "frozen_spec": current, "converged": True,
                    "levels": levels}
        if level < criterion.max_escalations:
            current = escalate(current, criterion.escalation_factor)
    return {"method": spec.method, "frozen_spec": current, "converged": False, "levels": levels}
