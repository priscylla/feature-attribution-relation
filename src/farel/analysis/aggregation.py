"""Aggregation of pairwise agreement to instances and model states (SAP v2.0 §4).

* Instance agreement: the arithmetic mean over the 45 pairs. Complete case (all 45 pairs
  defined; primary) and available pairs (>= 1 defined pair; sensitivity), with the number
  of valid pairs.
* Model-state agreement: the mean over eligible instances, defined with >= 30 eligible
  instances; the subset size, eligible and excluded counts and coverage are kept.
  Policies: ``complete_case`` (primary), ``available_pairs``, ``flag_excluded`` (complete
  case without instance-checkpoints carrying any M5 numerical flag; a float64-check
  failure excludes the whole state), and matched-instance sets (``state_means_on``).
* Heterogeneity: per-pair means over the complete-case instances of a state, from which
  within/between-family, family-cell, family-balanced and leave-one-method-out means
  follow exactly (the instance set is fixed).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from farel.agreement.pairs import METHODS, N_PAIRS, PAIRS, pair_table
from farel.agreement.stage import FLAG_FLOAT64
from farel.agreement.vectors import ALL_ZERO, NON_FINITE, STATUS_NAMES, VALID

POLICIES = ("complete_case", "available_pairs", "flag_excluded")


def pair_blocks(pairs: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Instance keys (step, _instance_id) and the (n, 45) matrix of one metric."""
    if len(pairs) % N_PAIRS or not (pairs["pair"].to_numpy().reshape(-1, N_PAIRS)
                                    == np.arange(N_PAIRS)).all():
        raise ValueError("pairs are not stored in contiguous blocks of 45")
    keys = pairs[["step", "_instance_id"]].iloc[::N_PAIRS].reset_index(drop=True)
    return keys, pairs[metric].to_numpy(dtype=np.float64).reshape(-1, N_PAIRS)


def instance_agreement(pairs: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Complete-case and available-pair instance means of every metric."""
    keys, _ = pair_blocks(pairs, metrics[0])
    out = keys.copy()
    for m in metrics:
        _, X = pair_blocks(pairs, m)
        ok = np.isfinite(X)
        n_valid = ok.sum(axis=1)
        with np.errstate(invalid="ignore"):
            ap = np.where(n_valid > 0, np.nansum(X, axis=1) / np.maximum(n_valid, 1), np.nan)
        out[f"{m}__cc"] = np.where(n_valid == N_PAIRS, X.mean(axis=1), np.nan)
        out[f"{m}__ap"] = ap
        out[f"{m}__nvalid"] = n_valid.astype(np.int16)
    return out


def instance_flags(flag_frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Per (step, instance): any numerical flag among the ten vectors; float64 failures."""
    df = pd.concat(flag_frames, ignore_index=True)
    g = df.groupby(["step", "_instance_id"])["numerical_flags"]
    any_flag = g.apply(lambda s: bool((s.to_numpy() != 0).any()))
    f64 = g.apply(lambda s: bool((s.to_numpy() & FLAG_FLOAT64).any()))
    return pd.DataFrame({"flagged": any_flag, "float64_failure": f64}).reset_index()


def status_matrix(keys: pd.DataFrame, vd_frames: list[pd.DataFrame]) -> np.ndarray:
    """(n, 10) vector-status codes aligned with ``keys`` (step, _instance_id), METHODS order."""
    if len(vd_frames) != len(METHODS):
        raise ValueError("one vector-diagnostics frame per method is required")
    out = np.empty((len(keys), len(METHODS)), dtype=np.uint8)
    for i, f in enumerate(vd_frames):
        m = keys.merge(f[["step", "_instance_id", "vector_status"]],
                       on=["step", "_instance_id"], how="left", validate="1:1")
        if m["vector_status"].isna().any():
            raise ValueError(f"vector diagnostics missing rows for {METHODS[i]}")
        out[:, i] = m["vector_status"].to_numpy()
    return out


def exclusion_reasons(pairs: pd.DataFrame, statuses: np.ndarray,
                      metrics: list[str]) -> pd.DataFrame:
    """Why each complete-case exclusion happened, per (step, metric).

    An instance is excluded from the complete-case mean of a metric when any of its 45 pairs
    is undefined. The reason lists the non-valid vectors that make pairs undefined (for the
    cosine: only all-zero and non-finite vectors), with the number of undefined pairs; with
    q such methods, 9q - q(q-1)/2 pairs are undefined (q = 2: 17; q = 3: 24). Any undefined
    pair not explained by a vector status is reported as ``unexplained`` (never expected).
    Returns step, metric, reason, n_degenerate_methods, n_undefined_pairs, n_instances.
    """
    keys, _ = pair_blocks(pairs, metrics[0])
    if statuses.shape != (len(keys), len(METHODS)):
        raise ValueError("statuses are not aligned with the pair blocks")
    pi = np.array([a for a, _ in PAIRS])
    pj = np.array([b for _, b in PAIRS])
    steps = keys["step"].to_numpy()
    rows: dict[tuple, int] = {}
    for m in metrics:
        _, X = pair_blocks(pairs, m)
        undefined = ~np.isfinite(X)
        bad = statuses != VALID if m != "cosine" else np.isin(statuses, (ALL_ZERO, NON_FINITE))
        explained = bad[:, pi] | bad[:, pj]
        for r in np.flatnonzero(undefined.any(axis=1)):
            deg = np.flatnonzero(bad[r])
            parts = {}
            for i in deg:
                parts.setdefault(STATUS_NAMES[int(statuses[r, i])], []).append(METHODS[i])
            reason = "; ".join(f"{k}: {'+'.join(v)}" for k, v in sorted(parts.items()))
            if (undefined[r] & ~explained[r]).any() or (explained[r] & ~undefined[r]).any():
                reason = f"unexplained ({reason or 'no degenerate vector'})"
            key = (int(steps[r]), m, reason, len(deg), int(undefined[r].sum()))
            rows[key] = rows.get(key, 0) + 1
    return pd.DataFrame([{"step": k[0], "metric": k[1], "reason": k[2],
                          "n_degenerate_methods": k[3], "n_undefined_pairs": k[4],
                          "n_instances": v} for k, v in sorted(rows.items())],
                        columns=["step", "metric", "reason", "n_degenerate_methods",
                                 "n_undefined_pairs", "n_instances"])


def _state_row(values: np.ndarray, n_subset: int, min_n: int) -> dict[str, object]:
    ok = np.isfinite(values)
    n = int(ok.sum())
    return {"n_subset": n_subset, "n_eligible": n, "n_excluded": n_subset - n,
            "coverage_pct": 100.0 * n / n_subset if n_subset else np.nan,
            "mean": float(values[ok].mean()) if n >= min_n else np.nan,
            "mean_unrestricted": float(values[ok].mean()) if n else np.nan,
            "status": "ok" if n >= min_n else f"undefined: n_instances < {min_n}"}


def state_agreement(inst: pd.DataFrame, flags: pd.DataFrame | None, metrics: list[str],
                    min_n: int = 30) -> pd.DataFrame:
    """Model-state agreement per (step, metric, policy).

    Flags come either from ``flags`` or from ``flagged``/``float64_failure`` columns already
    in ``inst`` (never both: a second merge would silently suffix the columns).
    """
    if flags is not None and {"flagged", "float64_failure"} & set(inst.columns):
        raise ValueError("flags given twice: inst already contains flag columns")
    df = inst if flags is None else inst.merge(flags, on=["step", "_instance_id"], how="left",
                                               validate="1:1")
    rows = []
    for step, g in df.groupby("step", sort=True):
        n_subset = len(g)
        state_f64 = bool(g["float64_failure"].any()) if "float64_failure" in g else False
        flagged = g["flagged"].fillna(False).to_numpy(bool) if "flagged" in g else np.zeros(
            n_subset, bool)
        for m in metrics:
            cc = g[f"{m}__cc"].to_numpy()
            pol = {"complete_case": cc, "available_pairs": g[f"{m}__ap"].to_numpy(),
                   "flag_excluded": np.where(flagged | state_f64, np.nan, cc)}
            for name, vals in pol.items():
                row = _state_row(vals, n_subset, min_n)
                if name == "flag_excluded":
                    row["n_flag_excluded"] = int((flagged & np.isfinite(cc)).sum())
                    if state_f64:
                        row["status"] = "excluded: float64 check"
                rows.append({"step": int(step), "metric": m, "policy": name, **row})
    return pd.DataFrame(rows)


def state_means_on(inst: pd.DataFrame, metric: str, instance_ids: set,
                   min_n: int = 30) -> pd.DataFrame:
    """Complete-case state means over a fixed instance set (matched-instance sensitivity)."""
    g = inst[inst["_instance_id"].isin(instance_ids)]
    rows = []
    for step, s in g.groupby("step", sort=True):
        vals = s[f"{metric}__cc"].to_numpy()
        rows.append({"step": int(step), **_state_row(vals, len(s), min_n)})
    return pd.DataFrame(rows)


def pair_means(pairs: pd.DataFrame, inst: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Per (step, metric, pair): mean over the state's complete-case instances."""
    rows = []
    for m in metrics:
        keys, X = pair_blocks(pairs, m)
        cc = np.isfinite(inst[f"{m}__cc"].to_numpy())
        steps = keys["step"].to_numpy()
        for step in np.unique(steps):
            sel = (steps == step) & cc
            means = X[sel].mean(axis=0) if sel.any() else np.full(N_PAIRS, np.nan)
            for p in range(N_PAIRS):
                rows.append({"step": int(step), "metric": m, "pair": p,
                             "n_instances": int(sel.sum()), "mean": float(means[p])})
    return pd.DataFrame(rows)


def heterogeneity(pm: pd.DataFrame) -> pd.DataFrame:
    """Within/between-family, cell, family-balanced and leave-one-method-out means."""
    pt = pair_table().set_index("pair")
    rows = []
    for (step, metric), g in pm.groupby(["step", "metric"], sort=True):
        v = g.set_index("pair")["mean"].reindex(range(N_PAIRS)).to_numpy()
        rec = {"step": step, "metric": metric}
        rec["all_pairs"] = float(v.mean())
        rec["within_family"] = float(v[pt["within_family"].to_numpy()].mean())
        rec["between_family"] = float(v[~pt["within_family"].to_numpy()].mean())
        rec["family_balanced"] = float((v * pt["family_balanced_weight"].to_numpy()).sum())
        for cell, idx in pt.groupby("cell").groups.items():
            rec[f"cell:{cell}"] = float(v[np.asarray(idx)].mean())
        for i, method in enumerate(METHODS):
            keep = [p for p, (a, b) in enumerate(PAIRS) if i not in (a, b)]
            rec[f"lomo:{method}"] = float(v[keep].mean())
        rows.append(rec)
    return pd.DataFrame(rows)
