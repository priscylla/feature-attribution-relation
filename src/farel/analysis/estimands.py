"""Estimands of the frozen SAP v2.0 (§6): within-training (H1), local (H3a, H3b and the
secondary and supplementary analyses) and between-model interfaces (E2-E5).

Every estimate carries its sample size and a status; undefined values are NaN with a
reason. Correlations between attribution vectors (agreement metrics) are distinct from
the association estimates computed here.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, rankdata, spearmanr

OK = "ok"

# --------------------------------------------------------------------------- correlations


def correlation(x: np.ndarray, y: np.ndarray, method: str = "spearman",
                min_n: int = 10) -> dict[str, object]:
    """Association estimate with n, status and a perfect-correlation flag."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    n = len(x)
    if n < min_n:
        return {"r": np.nan, "n": n, "status": f"undefined: n < {min_n}", "perfect": False}
    if np.all(x == x[0]) or np.all(y == y[0]):
        return {"r": np.nan, "n": n, "status": "undefined: constant input", "perfect": False}
    if method == "spearman":
        r = spearmanr(x, y).statistic
    elif method == "pearson":
        r = pearsonr(x, y).statistic
    elif method == "kendall":
        r = kendalltau(x, y, variant="b").statistic
    else:
        raise ValueError(method)
    r = float(np.clip(r, -1.0, 1.0))
    return {"r": r, "n": n, "status": OK, "perfect": bool(abs(r) >= 1 - 1e-12)}


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                     min_n: int = 10) -> dict[str, object]:
    """Spearman partial correlation of x and y controlling for z (rank-based).

    Also returns the control correlations ``r_xz`` and ``r_yz`` and, when undefined because
    of collinearity, ``collinear`` = ``x``, ``y`` or ``both`` (which variable is perfectly
    monotonically associated with the control); otherwise ``collinear`` is empty.
    """
    x, y, z = (np.asarray(v, dtype=np.float64) for v in (x, y, z))
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[keep], y[keep], z[keep]
    n = len(x)
    extra = {"r_xz": np.nan, "r_yz": np.nan, "collinear": ""}
    if n < min_n:
        return {"r": np.nan, "n": n, "status": f"undefined: n < {min_n}", "perfect": False,
                **extra}
    if any(np.all(v == v[0]) for v in (x, y, z)):
        return {"r": np.nan, "n": n, "status": "undefined: constant input", "perfect": False,
                **extra}
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    rxy, rxz, ryz = (np.corrcoef(a, b)[0, 1] for a, b in ((rx, ry), (rx, rz), (ry, rz)))
    extra = {"r_xz": float(rxz), "r_yz": float(ryz), "collinear": ""}
    cx, cy = abs(rxz) >= 1 - 1e-12, abs(ryz) >= 1 - 1e-12
    if cx or cy:
        extra["collinear"] = "both" if cx and cy else ("x" if cx else "y")
        return {"r": np.nan, "n": n, "status": "undefined: control collinear", "perfect": False,
                **extra}
    r = float(np.clip((rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2)), -1, 1))
    return {"r": r, "n": n, "status": OK, "perfect": bool(abs(r) >= 1 - 1e-12), **extra}


# --------------------------------------------------------------------------- H1 (E1)


def trajectory_estimates(state: pd.DataFrame, perf: pd.DataFrame, primary_step: int,
                         min_n: int = 10, min_regime: int = 5) -> list[dict[str, object]]:
    """Within-run associations between performance and state agreement across checkpoints.

    ``state``: columns step, mean (agreement); ``perf``: step, roc_auc_test, roc_auc_subset.
    Variants: overall (29 post-initialisation checkpoints; Spearman, Pearson, Kendall),
    partial Spearman controlling for step, first differences, subset ROC-AUC, initialisation
    included, early and late regimes.
    """
    df = perf.merge(state[["step", "mean"]], on="step", how="left").sort_values("step")
    post = df[df["step"] >= 1]
    out = []

    def add(variant: str, estimator: str, res: dict[str, object], perf_col: str) -> None:
        out.append({"variant": variant, "estimator": estimator, "performance": perf_col, **res})

    for est in ("spearman", "pearson", "kendall"):
        add("overall", est, correlation(post["roc_auc_test"], post["mean"], est, min_n),
            "roc_auc_test")
    add("overall", "partial_step", partial_spearman(post["roc_auc_test"], post["mean"],
                                                     post["step"], min_n), "roc_auc_test")
    add("overall", "spearman", correlation(post["roc_auc_subset"], post["mean"], "spearman",
                                           min_n), "roc_auc_subset")
    add("init_included", "spearman", correlation(df["roc_auc_test"], df["mean"], "spearman",
                                                 min_n), "roc_auc_test")
    ok = post[np.isfinite(post["mean"]) & np.isfinite(post["roc_auc_test"])]
    add("first_differences", "spearman",
        correlation(np.diff(ok["roc_auc_test"].to_numpy()), np.diff(ok["mean"].to_numpy()),
                    "spearman", min_n), "roc_auc_test")
    early = post[post["step"] <= primary_step]
    late = post[post["step"] > primary_step]
    add("early", "spearman", correlation(early["roc_auc_test"], early["mean"], "spearman",
                                         min_regime), "roc_auc_test")
    add("late", "spearman", correlation(late["roc_auc_test"], late["mean"], "spearman",
                                        min_regime), "roc_auc_test")
    return out


# --------------------------------------------------------------------------- RQ3 (E9)


def class_adjusted(agreement: np.ndarray, predictor: np.ndarray, y: np.ndarray,
                   min_class: int = 10) -> list[dict[str, object]]:
    """H3-type estimates in one model state: per class, class-size-weighted (primary),
    equal-weighted (both classes required) and unadjusted pooled Spearman."""
    a, x, y = (np.asarray(v) for v in (agreement, predictor, y))
    keep = np.isfinite(a.astype(float)) & np.isfinite(x.astype(float))
    a, x, y = a[keep], x[keep], y[keep]
    per = {c: correlation(x[y == c], a[y == c], "spearman", min_class) for c in (0, 1)}
    out = [{"estimator": f"class{c}", **per[c]} for c in (0, 1)]
    n0, n1 = per[0]["n"], per[1]["n"]
    both = per[0]["status"] == OK and per[1]["status"] == OK
    reason = "; ".join(f"class {c}: {per[c]['status']}" for c in (0, 1) if per[c]["status"] != OK)
    for name, w in (("class_weighted", (n0, n1)), ("equal_weighted", (1, 1))):
        if both:
            r = (w[0] * per[0]["r"] + w[1] * per[1]["r"]) / (w[0] + w[1])
            out.append({"estimator": name, "r": float(r), "n": n0 + n1, "status": OK,
                        "perfect": bool(abs(r) >= 1 - 1e-12)})
        else:
            out.append({"estimator": name, "r": np.nan, "n": n0 + n1,
                        "status": f"undefined: {reason}", "perfect": False})
    out.append({"estimator": "pooled", **correlation(x, a, "spearman", min_class)})
    return out


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(A > B) - P(A < B) for independent draws from a and b."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not len(a) or not len(b):
        return float("nan")
    sb = np.sort(b)
    gt = np.searchsorted(sb, a, side="left").sum()
    lt = (len(b) - np.searchsorted(sb, a, side="right")).sum()
    return float((gt - lt) / (len(a) * len(b)))


def correctness_contrasts(agreement: np.ndarray, correct: np.ndarray, y: np.ndarray,
                          min_subgroup: int = 30) -> list[dict[str, object]]:
    """Correct - incorrect agreement within each eligible class, then class-size weighted.

    A class is eligible with >= ``min_subgroup`` correct and incorrect instances. The
    combined estimate records its class coverage (both / positive_only / negative_only /
    neither); ``both_required`` is the sensitivity version.
    """
    a = np.asarray(agreement, dtype=float)
    c = np.asarray(correct, dtype=bool)
    y = np.asarray(y)
    keep = np.isfinite(a)
    a, c, y = a[keep], c[keep], y[keep]
    rows, eligible = [], {}
    for k in (0, 1):
        ac, ai = a[(y == k) & c], a[(y == k) & ~c]
        ok = len(ac) >= min_subgroup and len(ai) >= min_subgroup
        rec = {"class": k, "n_correct": len(ac), "n_incorrect": len(ai), "eligible": ok,
               "status": OK if ok else f"insufficient: subgroup < {min_subgroup}"}
        if ok:
            rec.update(mean_diff=float(ac.mean() - ai.mean()),
                       median_diff=float(np.median(ac) - np.median(ai)),
                       cliffs_delta=cliffs_delta(ac, ai))
            eligible[k] = (rec, len(ac) + len(ai))
        else:
            rec.update(mean_diff=np.nan, median_diff=np.nan, cliffs_delta=np.nan)
        rows.append({"estimator": f"class{k}", **rec})
    coverage = {(True, True): "both", (False, True): "positive_only",
                (True, False): "negative_only", (False, False): "neither"}[(0 in eligible,
                                                                            1 in eligible)]
    for name, need_both in (("eligible_classes", False), ("both_required", True)):
        use = eligible if (not need_both or len(eligible) == 2) else {}
        rec = {"estimator": name, "class": -1, "class_coverage": coverage,
               "n_correct": sum(r["n_correct"] for r, _ in use.values()),
               "n_incorrect": sum(r["n_incorrect"] for r, _ in use.values()),
               "eligible": bool(use)}
        if use:
            w = np.array([n for _, n in use.values()], dtype=float)
            for col in ("mean_diff", "median_diff", "cliffs_delta"):
                rec[col] = float((w * [r[col] for r, _ in use.values()]).sum() / w.sum())
            rec["status"] = OK
        else:
            rec.update(mean_diff=np.nan, median_diff=np.nan, cliffs_delta=np.nan,
                       status="insufficient: no eligible class" if not need_both
                       else "insufficient: both classes required")
        rows.append(rec)
    return rows


def confidence_bands(agreement: np.ndarray, abs_logit: np.ndarray, correct: np.ndarray,
                     y: np.ndarray, n_bands: int = 5,
                     min_subgroup: int = 30) -> list[dict[str, object]]:
    """Supplementary descriptive comparison of correct and incorrect predictions within
    |z| quantile bands of each eligible class (no test)."""
    a = np.asarray(agreement, dtype=float)
    z = np.asarray(abs_logit, dtype=float)
    c = np.asarray(correct, dtype=bool)
    y = np.asarray(y)
    keep = np.isfinite(a) & np.isfinite(z)
    a, z, c, y = a[keep], z[keep], c[keep], y[keep]
    rows = []
    for k in (0, 1):
        m = y == k
        if (c & m).sum() < min_subgroup or (~c & m).sum() < min_subgroup:
            continue
        ak, zk, ck = a[m], z[m], c[m]
        edges = np.quantile(zk, np.linspace(0, 1, n_bands + 1))
        band = np.clip(np.searchsorted(edges, zk, side="right") - 1, 0, n_bands - 1)
        lo_c, hi_c = zk[ck].min(), zk[ck].max()
        lo_i, hi_i = zk[~ck].min(), zk[~ck].max()
        both_bands = [b for b in range(n_bands)
                      if ((band == b) & ck).any() and ((band == b) & ~ck).any()]
        in_both = np.isin(band, both_bands)
        diffs, weights = [], []
        for b in range(n_bands):
            sb = band == b
            ac, ai = ak[sb & ck], ak[sb & ~ck]
            d = float(ac.mean() - ai.mean()) if len(ac) and len(ai) else np.nan
            rows.append({"class": k, "band": b, "abs_logit_low": float(edges[b]),
                         "abs_logit_high": float(edges[b + 1]), "n_correct": len(ac),
                         "n_incorrect": len(ai),
                         "mean_correct": float(ac.mean()) if len(ac) else np.nan,
                         "mean_incorrect": float(ai.mean()) if len(ai) else np.nan,
                         "median_correct": float(np.median(ac)) if len(ac) else np.nan,
                         "median_incorrect": float(np.median(ai)) if len(ai) else np.nan,
                         "difference": d})
            if np.isfinite(d):
                diffs.append(d)
                weights.append(len(ai))
        rows.append({"class": k, "band": -1,
                     "overlap_low": float(max(lo_c, lo_i)), "overlap_high": float(min(hi_c, hi_i)),
                     "share_incorrect_in_shared_bands": float(in_both[~ck].mean()),
                     "share_correct_in_shared_bands": float(in_both[ck].mean()),
                     "n_correct": int(ck.sum()), "n_incorrect": int((~ck).sum()),
                     "difference": float(np.average(diffs, weights=weights)) if diffs else np.nan})
    return rows


# --------------------------------------------------------------------------- E2-E5 (interfaces)


def between_configuration_association(df: pd.DataFrame, config_col: str, perf_col: str,
                                      agreement_col: str, min_n: int = 10) -> dict[str, object]:
    """E4 (H2) within one dataset: configuration means across seeds, then Spearman."""
    m = df.groupby(config_col)[[perf_col, agreement_col]].mean()
    return correlation(m[perf_col], m[agreement_col], "spearman", min_n)


def paired_condition_contrasts(df: pd.DataFrame, condition_col: str, seed_col: str,
                               value_col: str, reference) -> pd.DataFrame:
    """E2/E3: per condition, seed-paired differences from the reference condition."""
    wide = df.pivot_table(index=seed_col, columns=condition_col, values=value_col)
    rows = []
    for cond in wide.columns:
        if cond == reference:
            continue
        d = (wide[cond] - wide[reference]).dropna()
        rows.append({condition_col: cond, "n_pairs": len(d),
                     "mean_difference": float(d.mean()) if len(d) else np.nan,
                     "median_difference": float(d.median()) if len(d) else np.nan})
    return pd.DataFrame(rows)


def matched_pair_differences(df: pd.DataFrame, pair_col: str, member_col: str,
                             value_col: str, members: Sequence) -> pd.DataFrame:
    """E5: differences (members[1] - members[0]) within validation-matched model pairs."""
    wide = df.pivot_table(index=pair_col, columns=member_col, values=value_col)
    d = (wide[members[1]] - wide[members[0]]).dropna()
    return pd.DataFrame({pair_col: d.index, "difference": d.to_numpy()})
