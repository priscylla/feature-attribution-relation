"""Labelled-checkpoint sensitivity estimands and probability-bin summaries (ADR-017).

* **F1, uniform coverage.** At every distinct labelled step (primary, minimum validation
  loss, exact maximum validation ROC-AUC, final), the local estimands under every policy
  and the correct-vs-incorrect contrasts are computed for every applicable metric and k,
  independently of whether labelled steps coincide. Each distinct step is computed once;
  each label is reported separately (coinciding labels share identical values). The
  complete-case local estimands stay at every checkpoint, as does FA@3 correctness at 0.5;
  the other sensitivities are not extended to all checkpoints.
* **F2, correctness thresholds.** 0.5 (primary, ``variant`` ""), the validation
  balanced-accuracy threshold and the training positive-class prevalence (sensitivities),
  using the correctness indicators recorded by the evaluation stage; correctness and
  subgroup eligibility are recomputed per threshold with the unchanged SAP rules.
* **Coverage.** Every expected labelled-checkpoint estimand of a run is classified as
  defined, undefined, ineligible (k >= d), not applicable (an input the experiment's
  configuration does not record) or uncomputed (expected but absent; must not occur).
* **F3, probability bins.** Fixed intervals (ADR-017): confidence [0.5, 1.0], true-class and
  positive-class probability [0, 1.0], width 0.1, left-closed and right-open with 1.0 in the
  final interval; raw probabilities (primary) and validation-fitted temperature-scaled
  probabilities (descriptive sensitivity); outcome FA@3, complete case; per model state.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from farel.analysis.estimands import class_adjusted, correctness_contrasts
from farel.analysis.k_matched import split_topk

LABELS = ("primary", "min_val_loss", "max_val_roc_auc", "final")
POLICIES = ("complete_case", "available_pairs", "flag_excluded")
PREDICTORS = ("abs_logit", "true_class_logit", "logit")
# evaluation threshold name -> run-estimate variant ("" is the primary threshold, 0.5)
THRESHOLDS = {"p0_5": "", "val_balacc": "threshold:val_balacc",
              "train_prior": "threshold:train_prior"}
PRIMARY_ESTIMATOR = {"abs_logit": "class_weighted", "true_class_logit": "class_weighted",
                     "logit": "pooled"}
CATEGORIES = ("defined", "undefined", "ineligible", "not_applicable", "uncomputed")


def label_steps(labelled: Mapping[str, int]) -> dict[int, list[str]]:
    """Distinct labelled step -> its labels (canonical order)."""
    out: dict[int, list[str]] = {}
    for lab in LABELS:
        out.setdefault(int(labelled[lab]), []).append(lab)
    return out


def local_and_correctness(insts: pd.DataFrame, metrics: Iterable[str], steps: Iterable[int],
                          labelled: Mapping[str, int], min_class: int, min_subgroup: int,
                          keys: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-step local estimands and correctness contrasts (one computation per step)."""
    at_label = set(label_steps(labelled))
    local_rows, corr_rows = [], []
    for step in steps:
        g = insts[insts.step == step]
        y = g["y"].to_numpy()
        lab = int(step) in at_label
        for metric in metrics:
            for policy in POLICIES:
                if policy != "complete_case" and not lab:
                    continue
                col = f"{metric}__cc" if policy != "available_pairs" else f"{metric}__ap"
                a = g[col].to_numpy(dtype=float)
                if policy == "flag_excluded":
                    a = np.where(g["flagged"].fillna(False).to_numpy(bool), np.nan, a)
                for pred in PREDICTORS:
                    for e in class_adjusted(a, g[pred].to_numpy(dtype=float), y, min_class):
                        local_rows.append({**keys, "step": int(step), "metric": metric,
                                           "policy": policy, "predictor": pred, **e})
                if policy != "complete_case" or not (lab or metric == "fa_k3"):
                    continue
                for thr in THRESHOLDS:
                    if thr != "p0_5" and not lab:
                        continue
                    cc = f"correct_{thr}"
                    if cc not in g:
                        continue  # not recorded by this evaluation (coverage: not applicable)
                    for e in correctness_contrasts(a, g[cc].to_numpy(bool), y, min_subgroup):
                        corr_rows.append({**keys, "step": int(step), "metric": metric,
                                          "threshold": thr, **e})
    return pd.DataFrame(local_rows), pd.DataFrame(corr_rows)


def label_rows(local: pd.DataFrame, corr: pd.DataFrame, step: int,
               lab: str) -> list[dict[str, Any]]:
    """Run-level local and correctness rows of one label at its step."""
    rows: list[dict[str, Any]] = []
    lr = local[local.step == step] if len(local) else local
    cr = corr[corr.step == step] if len(corr) else corr
    for e in lr.itertuples():
        rows.append({"analysis": "local", "checkpoint": lab, "metric": e.metric,
                     "policy": e.policy, "estimator": e.estimator, "predictor": e.predictor,
                     "value": e.r, "n": e.n, "status": e.status, "perfect": e.perfect})
    for e in cr.itertuples():
        if e.estimator not in ("eligible_classes", "both_required"):
            continue
        for measure in ("mean_diff", "median_diff", "cliffs_delta"):
            rows.append({"analysis": "correctness", "checkpoint": lab, "metric": e.metric,
                         "policy": "complete_case", "variant": THRESHOLDS[e.threshold],
                         "estimator": e.estimator, "measure": measure,
                         "value": getattr(e, measure), "n": e.n_correct + e.n_incorrect,
                         "status": e.status, "perfect": False,
                         "class_coverage": e.class_coverage})
    return rows


def labelled_run_rows(local: pd.DataFrame, corr: pd.DataFrame,
                      labelled: Mapping[str, int]) -> list[dict[str, Any]]:
    """Run-level rows of every label (coinciding labels share the computed values)."""
    return [r for step, labs in label_steps(labelled).items() for lab in labs
            for r in label_rows(local, corr, step, lab)]


def configured_metrics(eligible: Iterable[str], ks: Iterable[int]) -> list[str]:
    """Every configured metric: the eligible ones and the top-k metrics at every k."""
    eligible = list(eligible)
    bases = {p[0] for p in map(split_topk, eligible) if p is not None}
    return sorted(set(eligible) | {f"{b}_k{k}" for b in bases for k in ks})


def labelled_coverage(run_rows: pd.DataFrame, eligible: Iterable[str], ks: Iterable[int],
                      d: int, thresholds_recorded: Iterable[str],
                      keys: Mapping[str, Any]) -> pd.DataFrame:
    """Coverage of every expected labelled-checkpoint sensitivity estimand of one run."""
    eligible = set(eligible)
    recorded = set(thresholds_recorded)
    r = run_rows[run_rows["analysis"].isin(["local", "correctness"])]
    idx = {}
    for x in r.itertuples():
        idx[(x.analysis, x.checkpoint, x.metric, x.policy, x.variant, x.estimator,
             x.predictor, x.measure)] = (x.value, x.status)
    out = []

    def add(key: tuple, ineligible: bool, applicable: bool, why: str) -> None:
        if ineligible:
            cat, st = "ineligible", f"k_ineligible: k >= d = {d}"
        elif not applicable:
            cat, st = "not_applicable", why
        elif key not in idx:
            cat, st = "uncomputed", "expected but not computed"
        else:
            v, st = idx[key]
            cat = "defined" if np.isfinite(v) else "undefined"
        out.append({**keys, "analysis": key[0], "checkpoint": key[1], "metric": key[2],
                    "policy": key[3], "variant": key[4], "estimator": key[5],
                    "predictor": key[6], "measure": key[7], "category": cat, "status": st})

    for lab in LABELS:
        for metric in configured_metrics(eligible, ks):
            inel = metric not in eligible
            for policy in POLICIES:
                for pred in PREDICTORS:
                    add(("local", lab, metric, policy, "", PRIMARY_ESTIMATOR[pred], pred, ""),
                        inel, True, "")
            for thr, variant in THRESHOLDS.items():
                add(("correctness", lab, metric, "complete_case", variant, "eligible_classes",
                     "", "mean_diff"), inel, thr in recorded,
                    f"not applicable: threshold {thr} not recorded by the evaluation")
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- F3 bins

BIN_WIDTH_TENTHS = 1  # 0.1
PROBABILITY_BINS = {"confidence": (5, 10), "p_true": (0, 10), "p1": (0, 10)}  # tenths
SCALES = {"raw": "", "temperature_scaled": "_ts"}


def bin_edges(quantity: str) -> np.ndarray:
    """Deterministic edges j/10 (exact decimal ratios, not accumulated sums)."""
    lo, hi = PROBABILITY_BINS[quantity]
    return np.array([j / 10 for j in range(lo, hi + 1, BIN_WIDTH_TENTHS)], dtype=np.float64)


def assign_bins(p: np.ndarray, quantity: str) -> np.ndarray:
    """Bin index of each probability: [e_j, e_{j+1}), the final bin including 1.0.

    Raises on values outside the range or not finite."""
    e = bin_edges(quantity)
    p = np.asarray(p, dtype=np.float64)
    if not np.isfinite(p).all() or (p < e[0]).any() or (p > e[-1]).any():
        bad = p[~np.isfinite(p) | (p < e[0]) | (p > e[-1])]
        raise ValueError(f"{quantity}: {len(bad)} values outside [{e[0]}, {e[-1]}]")
    return np.minimum(np.searchsorted(e, p, side="right") - 1, len(e) - 2)


def bin_label(quantity: str, j: int) -> str:
    e = bin_edges(quantity)
    close = "]" if j == len(e) - 2 else ")"
    return f"[{e[j]:.1f}, {e[j + 1]:.1f}{close}"


def probability_bins(insts: pd.DataFrame, labelled: Mapping[str, int],
                     keys: Mapping[str, Any], outcome: str = "fa_k3__cc") -> pd.DataFrame:
    """Per model state (distinct labelled step), scale, quantity and bin: counts,
    percentages, class composition and agreement summaries (no minimum bin size)."""
    rows = []
    for step, labs in label_steps(labelled).items():
        g = insts[insts.step == step]
        a = g[outcome].to_numpy(dtype=float)
        ok = np.isfinite(a)
        y = g["y"].to_numpy()
        n_state, n_def_state = len(g), int(ok.sum())
        for scale, sfx in SCALES.items():
            for q in PROBABILITY_BINS:
                col = f"{q}{sfx}"
                base = {**keys, "step": int(step), "checkpoints": "+".join(labs),
                        "scale": scale, "quantity": q, "n_state": n_state,
                        "n_defined_state": n_def_state}
                avail = col in g and np.isfinite(g[col].to_numpy(dtype=float)).all()
                b = assign_bins(g[col].to_numpy(dtype=float), q) if avail else None
                for j in range(len(bin_edges(q)) - 1):
                    rec = {**base, "bin": j, "bin_label": bin_label(q, j),
                           "bin_low": bin_edges(q)[j], "bin_high": bin_edges(q)[j + 1]}
                    if b is None:
                        rows.append({**rec, "status": f"not available: {col} not recorded"})
                        continue
                    m = b == j
                    v = a[m & ok]
                    rec.update({
                        "n": int(m.sum()), "n_defined": len(v),
                        "n_missing": int((m & ~ok).sum()),
                        "pct_instances": 100.0 * m.sum() / n_state if n_state else np.nan,
                        "pct_defined": 100.0 * len(v) / n_def_state if n_def_state else np.nan,
                        "n_class0": int((m & (y == 0)).sum()),
                        "n_class1": int((m & (y == 1)).sum()),
                        "n_defined_class0": int((m & ok & (y == 0)).sum()),
                        "n_defined_class1": int((m & ok & (y == 1)).sum()),
                        "mean": float(v.mean()) if len(v) else np.nan,
                        "median": float(np.median(v)) if len(v) else np.nan,
                        "q25": float(np.quantile(v, 0.25)) if len(v) else np.nan,
                        "q75": float(np.quantile(v, 0.75)) if len(v) else np.nan,
                        "status": ("empty" if not m.any() else
                                   "no defined agreement" if not len(v) else "ok")})
                    rec["iqr"] = rec["q75"] - rec["q25"]
                    rows.append(rec)
    return pd.DataFrame(rows)


def probability_bin_estimates(bins: pd.DataFrame) -> pd.DataFrame:
    """Run-level rows for the hierarchy: one per label, scale, quantity and bin (value: the
    state's bin mean; undefined for empty bins and bins without defined agreement)."""
    rows = []
    for x in bins.itertuples():
        for lab in str(x.checkpoints).split("+"):
            rows.append({"analysis": "probability_bin", "checkpoint": lab, "metric": "fa_k3",
                         "policy": "complete_case", "variant": x.scale,
                         "estimator": "bin_mean", "performance": "", "predictor": x.quantity,
                         "measure": x.bin_label, "value": getattr(x, "mean", np.nan),
                         "n": getattr(x, "n_defined", 0), "status": x.status,
                         "perfect": False, "run_id": x.run_id, "target": x.target,
                         "bin": x.bin, "n_state": x.n_state,
                         **{c: getattr(x, c, np.nan) for c in BIN_COUNTS}})
    return pd.DataFrame(rows)


BIN_COUNTS = ("n", "n_defined", "n_missing", "n_class0", "n_class1", "n_defined_class0",
              "n_defined_class1")


def probability_bin_summary(est: pd.DataFrame, h: dict[str, pd.DataFrame],
                            spec_keys: list[str]) -> pd.DataFrame:
    """Family-level summary of the binned agreement means (descriptive; no tests): defined,
    missing and empty counts, class composition and dataset and family coverage."""
    ds, fs = h["datasets"], h["families"]
    fam_by = {k: g for k, g in fs.groupby(spec_keys, sort=False)}
    ds_by = {k: g for k, g in ds.groupby(spec_keys, sort=False)}
    out = []
    for key, g in est.groupby(spec_keys, sort=True):
        f = fam_by.get(key, fs.iloc[0:0])
        d = ds_by.get(key, ds.iloc[0:0])
        v = f["mean"].to_numpy(float)
        v = v[np.isfinite(v)]
        tot = {f"total_{c}": float(np.nansum(g[c].to_numpy(float))) for c in BIN_COUNTS}
        n_state = float(np.nansum(g["n_state"].to_numpy(float)))
        out.append({**dict(zip(spec_keys, key, strict=True)),
                    "bin": int(g["bin"].iloc[0]),
                    "n_runs": len(g), "n_runs_defined": int(np.isfinite(g["value"]).sum()),
                    "n_runs_empty": int((g["status"] == "empty").sum()),
                    "n_runs_not_available": int(g["status"].astype(str)
                                                .str.startswith("not available").sum()),
                    "n_datasets": len(d), "n_datasets_defined":
                        int(np.isfinite(d["mean"].to_numpy(float)).sum()),
                    "n_families": len(f), "n_families_defined": len(v),
                    "mean": float(v.mean()) if len(v) else np.nan,
                    "median": float(np.median(v)) if len(v) else np.nan,
                    "sd": float(v.std(ddof=1)) if len(v) > 1 else np.nan,
                    **tot,
                    "pct_of_state_instances": 100.0 * tot["total_n"] / n_state
                    if n_state else np.nan,
                    "status": "ok" if len(v) else "undefined: no defined family"})
    return pd.DataFrame(out)
