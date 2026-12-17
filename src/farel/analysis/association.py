"""Association estimates and hierarchical aggregation (docs/analysis-protocol.md).

* ``rank_association`` returns a Spearman correlation **with a status**. An undefined
  correlation (too few observations, or a constant input) is NaN with its reason,
  never 0.
* ``aggregate_levels`` averages correlations (Fisher z) up a hierarchy, e.g.
  run -> dataset -> family, ignoring undefined values but counting them.
* ``family_summary`` estimates the mean over families (the independent units) with a
  family-cluster bootstrap interval, leave-one-family-out estimates, and estimates
  by dataset origin.

These utilities fix no primary hypothesis, agreement metric or method set: those
are finalised in M5/M6 before agreement results are examined.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OK = "ok"


def rank_association(x: np.ndarray, y: np.ndarray, min_n: int = 10) -> dict[str, object]:
    """Spearman's rho with its sample size and status (NaN when undefined)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    n = len(x)
    if n < min_n:
        return {"rho": float("nan"), "n": n, "status": f"undefined: n < {min_n}"}
    if np.all(x == x[0]) or np.all(y == y[0]):
        return {"rho": float("nan"), "n": n, "status": "undefined: constant input"}
    return {"rho": float(spearmanr(x, y).statistic), "n": n, "status": OK}


def fisher_mean(rhos: Sequence[float]) -> float:
    """Mean correlation via Fisher z (|rho| clipped below 1 to keep z finite)."""
    r = np.asarray([v for v in rhos if np.isfinite(v)], dtype=np.float64)
    if not len(r):
        return float("nan")
    return float(np.tanh(np.mean(np.arctanh(np.clip(r, -0.999999, 0.999999)))))


def aggregate_levels(df: pd.DataFrame, value: str, levels: Sequence[str],
                     correlation: bool = True) -> pd.DataFrame:
    """Average ``value`` within the finest level, then up to ``levels[0]``.

    ``levels`` goes from coarse to fine (e.g. ["family", "dataset", "run"]); returns one
    row per coarsest unit with the estimate, the number of defined and undefined
    values at the finest level, and the number of sub-units.
    """
    avg = fisher_mean if correlation else (lambda v: float(np.nanmean(v)) if
                                           np.isfinite(v).any() else float("nan"))
    cur = df.assign(_n_defined=np.isfinite(df[value]).astype(int),
                    _n_undefined=(~np.isfinite(df[value])).astype(int))
    for i in range(len(levels) - 1, 0, -1):
        keys = list(levels[:i])
        cur = (cur.groupby(keys, sort=True)
               .agg(**{value: (value, lambda v: avg(v.to_numpy())),
                       "_n_defined": ("_n_defined", "sum"),
                       "_n_undefined": ("_n_undefined", "sum")})
               .reset_index())
    return cur.rename(columns={"_n_defined": "n_defined", "_n_undefined": "n_undefined"})


def family_summary(units: pd.DataFrame, value: str, unit: str = "family",
                   origin: str | None = "origin", correlation: bool = True,
                   n_boot: int = 10_000, seed: int = 0,
                   level: float = 0.95) -> dict[str, object]:
    """Mean over independent units with a cluster-bootstrap interval, LOFO and by origin.

    ``units`` has one row per unit (e.g. the output of ``aggregate_levels``).
    """
    avg = fisher_mean if correlation else (lambda v: float(np.nanmean(v)))
    defined = units[np.isfinite(units[value])]
    vals = defined[value].to_numpy()
    out: dict[str, object] = {"n_units": len(units), "n_units_defined": len(defined),
                              "estimate": avg(vals) if len(vals) else float("nan")}
    if len(vals) >= 2:
        rng = np.random.default_rng(seed)
        boots = np.array([avg(vals[rng.integers(0, len(vals), len(vals))])
                          for _ in range(n_boot)])
        a = (1 - level) / 2
        out["ci_low"], out["ci_high"] = (float(np.quantile(boots, a)),
                                         float(np.quantile(boots, 1 - a)))
        out["n_positive"] = int((vals > 0).sum())
        out["n_negative"] = int((vals < 0).sum())
    else:
        out["ci_low"] = out["ci_high"] = float("nan")
    out["leave_one_out"] = {
        str(u): (avg(defined.loc[defined[unit] != u, value].to_numpy())
                 if len(defined) > 1 else float("nan"))
        for u in defined[unit]}
    if origin is not None and origin in units:
        out["by_origin"] = {
            str(o): {"n_units": len(g),
                     "estimate": avg(g[value].to_numpy()) if np.isfinite(g[value]).any()
                     else float("nan")}
            for o, g in units.groupby(origin)}
    return out
