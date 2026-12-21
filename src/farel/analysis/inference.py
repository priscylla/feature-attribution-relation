"""Hierarchical aggregation and family-level inference (SAP v2.0 §7-§9).

* ``hierarchy``: run -> dataset -> family estimates with arithmetic means (primary),
  medians (complementary) and Fisher-z means (sensitivity), keeping planned, eligible and
  excluded counts, coverage, perfect and undefined correlation counts and reasons.
* ``family_inference``: mean/median/SD/IQR, sign counts, the exact two-sided sign test
  (>= 6 non-zero effects), the exact sign-flip test (complementary), family-bootstrap
  intervals (>= 6 defined effects), leave-one-family-out, by origin, empirical-only.
* ``adjust``: Holm, Benjamini-Yekutieli and Benjamini-Hochberg with p = 1 used only as a
  computational placeholder for untestable or pending hypotheses.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import binomtest, false_discovery_control

# --------------------------------------------------------------------------- averaging


def fisher_mean(values: np.ndarray, clip: float = 1e-6) -> float:
    """Fisher-z mean of correlations, |r| clipped at 1 - clip (sensitivity, SAP §7)."""
    r = np.asarray(values, dtype=np.float64)
    r = r[np.isfinite(r)]
    if not len(r):
        return float("nan")
    return float(np.tanh(np.mean(np.arctanh(np.clip(r, -1 + clip, 1 - clip)))))


def _mean(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


def _median(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else float("nan")


def hierarchy(runs: pd.DataFrame, keys: Sequence[str], value: str = "value",
              correlation: bool = True, clip: float = 1e-6) -> dict[str, pd.DataFrame]:
    """Aggregate run-level estimates to datasets and families.

    ``runs`` has one row per planned run with ``family``, ``origin``, ``dataset_key``,
    ``run_id``, ``value``, ``status`` (and ``perfect`` for correlations); ``keys`` are the
    columns identifying the estimand. Each chain (arithmetic, median, Fisher) aggregates
    its own lower-level values. Undefined values are excluded, counted and explained.
    """
    keys = list(keys)
    if "run_id" in runs and runs.duplicated([*keys, "dataset_key", "run_id"]).any():
        raise ValueError("duplicated run-level estimates: a run would gain extra weight")
    rows = []
    for gkey, g in runs.groupby([*keys, "family", "origin", "dataset_key"], sort=True,
                                dropna=False):
        v = g[value].to_numpy(dtype=np.float64)
        ok = np.isfinite(v)
        reasons = g.loc[~ok, "status"].value_counts().to_dict() if "status" in g else {}
        rows.append({**dict(zip([*keys, "family", "origin", "dataset_key"], gkey, strict=True)),
                     "n_planned": len(v), "n_eligible": int(ok.sum()),
                     "n_excluded": int((~ok).sum()),
                     "coverage_pct": 100.0 * ok.sum() / len(v) if len(v) else np.nan,
                     "n_perfect": int(g["perfect"].fillna(False).astype(bool).sum())
                     if "perfect" in g else 0,
                     "exclusion_reasons": "; ".join(f"{k}: {n}" for k, n in reasons.items()),
                     "mean": _mean(v), "median": _median(v),
                     "fisher": fisher_mean(v, clip) if correlation else np.nan,
                     "complete_runs": bool(ok.all())})
    datasets = pd.DataFrame(rows)
    frows = []
    for gkey, g in datasets.groupby([*keys, "family", "origin"], sort=True, dropna=False):
        ok = np.isfinite(g["mean"].to_numpy())
        frows.append({**dict(zip([*keys, "family", "origin"], gkey, strict=True)),
                      "n_planned": len(g), "n_eligible": int(ok.sum()),
                      "n_excluded": int((~ok).sum()),
                      "coverage_pct": 100.0 * ok.sum() / len(g),
                      "n_runs_planned": int(g["n_planned"].sum()),
                      "n_runs_eligible": int(g["n_eligible"].sum()),
                      "n_perfect": int(g["n_perfect"].sum()),
                      "mean": _mean(g["mean"].to_numpy()),
                      "median": _median(g["median"].to_numpy()),
                      "fisher": fisher_mean(g["fisher"].to_numpy(), clip) if correlation
                      else np.nan,
                      "mean_complete_runs": _mean(g.loc[g["complete_runs"], "mean"].to_numpy()),
                      "n_datasets_complete_runs": int(g["complete_runs"].sum()),
                      # family-level eligibility and the reasons of its undefined datasets
                      # (ADR-017 F7); dataset-level reasons and counts are unchanged
                      "eligibility": "eligible" if ok.any() else
                      "ineligible: no defined dataset",
                      "exclusion_reasons": "; ".join(
                          f"{x.dataset_key} ({x.exclusion_reasons or 'undefined'})"
                          for x in g[~ok].sort_values("dataset_key").itertuples())})
    return {"datasets": datasets, "families": pd.DataFrame(frows)}


# --------------------------------------------------------------------------- tests


def sign_test(effects: np.ndarray, min_n: int = 6) -> dict[str, object]:
    """Exact two-sided sign test on defined non-zero effects (zeros counted, excluded)."""
    e = np.asarray(effects, dtype=np.float64)
    e = e[np.isfinite(e)]
    nz = e[e != 0]
    n = len(nz)
    n_pos = int((nz > 0).sum())
    out: dict[str, object] = {"n_nonzero": n, "n_positive": n_pos, "n_negative": n - n_pos,
                              "n_zero": int((e == 0).sum()),
                              "min_attainable_p": min(1.0, 2 * 0.5 ** n) if n else 1.0}
    if n < min_n:
        out.update(p=float("nan"), status=f"untestable: n_families < {min_n}")
    else:
        out.update(p=float(binomtest(n_pos, n, 0.5).pvalue), status="ok")
    return out


def sign_flip_test(effects: np.ndarray, min_n: int = 6, max_exact: int = 20) -> dict[str, object]:
    """Exact sign-flip test of the mean of the non-zero effects (complementary, SAP §8).

    Assumes independent effects, each symmetric about 0 under H0. All 2^n sign patterns are
    enumerated; p = share of patterns with |mean| >= the observed |mean| (two-sided).
    """
    e = np.asarray(effects, dtype=np.float64)
    e = e[np.isfinite(e) & (e != 0)]
    n = len(e)
    out: dict[str, object] = {"n_nonzero": n, "min_attainable_p": min(1.0, 2 / 2 ** n)
                              if n else 1.0, "mean": float(e.mean()) if n else float("nan")}
    if n < min_n:
        out.update(p=float("nan"), status=f"untestable: n_families < {min_n}")
        return out
    if n > max_exact:
        raise ValueError("exact sign-flip enumeration limited to 20 effects")
    signs = np.array(list(product((1.0, -1.0), repeat=n)))
    means = np.abs(signs @ np.abs(e)) / n
    obs = abs(e.mean())
    out.update(p=float(np.mean(means >= obs - 1e-12 * max(1.0, obs))), status="ok")
    return out


def bootstrap_interval(values: np.ndarray, n_boot: int, seed: int, level: float = 0.95,
                       min_n: int = 6) -> dict[str, float]:
    """Percentile intervals for the mean and median over resampled families."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    nan = float("nan")
    if len(v) < min_n or n_boot <= 0:
        return {"mean_ci_low": nan, "mean_ci_high": nan, "median_ci_low": nan,
                "median_ci_high": nan, "bootstrap_status": f"not reported: n < {min_n}"}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means, medians = v[idx].mean(axis=1), np.median(v[idx], axis=1)
    a = (1 - level) / 2
    return {"mean_ci_low": float(np.quantile(means, a)),
            "mean_ci_high": float(np.quantile(means, 1 - a)),
            "median_ci_low": float(np.quantile(medians, a)),
            "median_ci_high": float(np.quantile(medians, 1 - a)), "bootstrap_status": "ok"}


def family_inference(families: pd.DataFrame, column: str = "mean", n_boot: int = 10_000,
                     seed: int = 0, level: float = 0.95, min_n: int = 6) -> dict[str, object]:
    """Family-level summary and inference for one estimand (rows = planned families)."""
    v = families[column].to_numpy(dtype=np.float64)
    ok = np.isfinite(v)
    d = v[ok]
    fam = families.loc[ok, "family"].astype(str).to_numpy()
    out: dict[str, object] = {
        "n_families_planned": len(v), "n_families_defined": int(ok.sum()),
        "ineligible_families": ";".join(sorted(families.loc[~ok, "family"].astype(str))),
        "ineligible_family_reasons": "; ".join(
            f"{f}: {r or 'no defined dataset'}" for f, r in sorted(zip(
                families.loc[~ok, "family"].astype(str),
                families.loc[~ok, "exclusion_reasons"] if "exclusion_reasons" in families
                else [""] * int((~ok).sum()), strict=True))),
        "mean": float(d.mean()) if len(d) else np.nan,
        "median": float(np.median(d)) if len(d) else np.nan,
        "sd": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
        "iqr": float(np.subtract(*np.quantile(d, [0.75, 0.25]))) if len(d) else np.nan,
        "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum()),
        "n_zero": int((d == 0).sum()),
        "pct_positive": 100.0 * (d > 0).mean() if len(d) else np.nan,
        "pct_negative": 100.0 * (d < 0).mean() if len(d) else np.nan,
    }
    st = sign_test(d, min_n)
    out.update({"sign_test_p": st["p"], "sign_test_status": st["status"],
                "sign_test_n": st["n_nonzero"], "sign_test_min_p": st["min_attainable_p"]})
    sf = sign_flip_test(d, min_n)
    out.update({"sign_flip_p": sf["p"], "sign_flip_status": sf["status"],
                "sign_flip_min_p": sf["min_attainable_p"]})
    out.update(bootstrap_interval(d, n_boot, seed, level, min_n))
    out["leave_one_family_out"] = {f: float(np.delete(d, i).mean()) if len(d) > 1 else np.nan
                                   for i, f in enumerate(fam)}
    lofo = np.array(list(out["leave_one_family_out"].values()), dtype=np.float64)
    out["lofo_min"] = float(np.nanmin(lofo)) if np.isfinite(lofo).any() else np.nan
    out["lofo_max"] = float(np.nanmax(lofo)) if np.isfinite(lofo).any() else np.nan
    origin = families.loc[ok, "origin"].astype(str).to_numpy()
    out["by_origin"] = {o: {"n": int((origin == o).sum()), "mean": float(d[origin == o].mean()),
                            "median": float(np.median(d[origin == o]))}
                        for o in sorted(set(origin))}
    emp = d[origin == "empirical"]
    st_e = sign_test(emp, min_n)
    out.update({"empirical_n": len(emp),
                "empirical_mean": float(emp.mean()) if len(emp) else np.nan,
                "empirical_median": float(np.median(emp)) if len(emp) else np.nan,
                "empirical_sign_test_p": st_e["p"], "empirical_sign_test_status": st_e["status"]})
    return out


# --------------------------------------------------------------------------- multiplicity


def adjust(p_values: Sequence[float | None], method: str) -> dict[str, np.ndarray]:
    """Adjusted p-values with p = 1 as a computational placeholder for undefined p.

    Returns ``raw`` (NaN where undefined), ``used`` (with placeholders), ``placeholder``
    (bool) and ``adjusted``. ``method``: ``holm``, ``by`` or ``bh``.
    """
    raw = np.array([np.nan if p is None else float(p) for p in p_values], dtype=np.float64)
    placeholder = ~np.isfinite(raw)
    used = np.where(placeholder, 1.0, raw)
    m = len(used)
    if m == 0:
        adj = used
    elif method == "holm":
        order = np.argsort(used, kind="stable")
        steps = np.maximum.accumulate((m - np.arange(m)) * used[order])
        adj = np.empty(m)
        adj[order] = np.minimum(steps, 1.0)
    elif method in ("by", "bh"):
        adj = false_discovery_control(used, method=method)
    else:
        raise ValueError(f"unknown method {method!r}")
    return {"raw": raw, "used": used, "placeholder": placeholder, "adjusted": adj}
