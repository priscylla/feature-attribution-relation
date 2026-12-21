"""Matched-dataset comparison of explanation lengths k (SAP v2.0 §3.1 and §9.4).

SAP §3.1: "Comparisons between k values add a matched-dataset analysis on the datasets
eligible for all three values" (benchmark-v6: 14 datasets in 12 families; pilot: 2 in 2).
This is a sensitivity analysis: effect sizes, direction, consistency and coverage only, with
no hypothesis tests and no significance claims (SAP §9.4).

* **Population.** The datasets for which every configured k is non-trivial (k < d), derived
  from the experiment configuration (the agreement ``ks``) and each dataset's *effective*
  feature count (the attribution dimension recorded by the agreement stage). It is
  structural: it depends on d only, never on outcomes. Planned datasets without any
  available run (partial experiments) cannot be confirmed and are excluded with a reason.
* **Estimands.** Every run-level specification of a top-k metric (``<base>_k<k>``) for which
  the experiment has estimates at more than one k (the specifications that compare k
  values). The other specification keys are unchanged.
* **Aggregation.** The dataset restriction is applied to the run-level estimates *before*
  the hierarchy; the hierarchy is the analysis' own (run -> dataset -> family, arithmetic,
  equal family weights), with the same rules for undefined estimates and partially defined
  units. The all-eligible analyses are unchanged and reported alongside.
* **Coverage.** Planned, eligible (matched), defined and excluded datasets and families are
  reported with reasons, and differences between k values in the datasets that actually
  contribute (caused by undefined estimates) are flagged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from farel.analysis.inference import hierarchy

TOPK = re.compile(r"^(?P<base>.+)_k(?P<k>\d+)$")
CLASS = "sensitivity: k matched-dataset comparison (descriptive; no tests)"
SUMMARY_FIELDS = ("base", "k", "n_datasets_planned", "n_datasets_matched",
                  "n_datasets_with_estimates", "n_datasets_defined", "n_families_planned",
                  "n_families_matched", "n_families_defined", "n_runs_planned",
                  "n_runs_defined", "mean", "median", "sd", "fisher_mean", "n_positive",
                  "n_negative", "n_zero", "contributing_datasets", "undefined_datasets",
                  "datasets_without_estimates", "status", "all_eligible_mean",
                  "all_eligible_n_families_defined", "class", "contributors_differ_across_k",
                  "datasets_missing_vs_other_k")


def split_topk(metric: str) -> tuple[str, int] | None:
    """``"fa_k10"`` -> ``("fa", 10)``; ``None`` for metrics without a length k."""
    m = TOPK.match(metric)
    return (m["base"], int(m["k"])) if m else None


def matched_population(planned_datasets: Iterable[str], units: pd.DataFrame,
                       agreements: Iterable[Mapping[str, Any]]) -> tuple[pd.DataFrame,
                                                                         tuple[int, ...]]:
    """Datasets eligible for every configured k (k < d), with reasons.

    ``agreements``: one record per available run and target with ``dataset_key``,
    ``n_features`` (effective d), ``ks`` (configured lengths) and ``k_eligible``
    ({k: bool}). The configured lengths must agree across agreements, d must agree within a
    dataset, and the recorded eligibility must equal k < d; anything else is an error.
    """
    recs = list(agreements)
    ks_all = {tuple(sorted(int(k) for k in r["ks"])) for r in recs}
    if len(ks_all) != 1:
        raise ValueError(f"agreements disagree on the configured k values: {sorted(ks_all)}")
    (ks,) = ks_all
    d_of: dict[str, int] = {}
    for r in recs:
        d = int(r["n_features"])
        if d_of.setdefault(r["dataset_key"], d) != d:
            raise ValueError(f"{r['dataset_key']}: effective feature counts disagree")
        recorded = {int(k): bool(v) for k, v in r["k_eligible"].items()}
        if recorded != {k: k < d for k in ks}:
            raise ValueError(f"{r['dataset_key']}: recorded k eligibility {recorded} differs "
                             f"from k < d (d = {d})")
    fam = units.set_index("dataset_key")["family"]
    rows = []
    for key in sorted(set(planned_datasets)):
        d = d_of.get(key)
        row: dict[str, Any] = {"dataset_key": key, "family": fam[key],
                               "d": d if d is not None else np.nan}
        for k in ks:
            row[f"eligible_k{k}"] = bool(d is not None and k < d)
        if d is None:
            row["matched"], row["reason"] = False, "unknown d: no available run (partial)"
        else:
            bad = [k for k in ks if not k < d]
            row["matched"] = not bad
            row["reason"] = ("eligible for every k" if not bad else
                             f"k_ineligible: k = {', '.join(map(str, bad))} >= d = {d}")
        rows.append(row)
    return pd.DataFrame(rows), ks


def compared_specs(run_est: pd.DataFrame, spec_keys: list[str]) -> pd.DataFrame:
    """Run-level rows of top-k specifications estimated at more than one k, with ``base``
    and ``k`` columns."""
    parts = run_est["metric"].astype(str).map(split_topk)
    r = run_est[parts.notna()].copy()
    r["base"] = [p[0] for p in parts[parts.notna()]]
    r["k"] = [p[1] for p in parts[parts.notna()]]
    group = [c for c in spec_keys if c != "metric"] + ["base"]
    n_k = r.groupby(group, dropna=False)["k"].transform("nunique")
    return r[n_k > 1]


def k_matched_analysis(run_est: pd.DataFrame, population: pd.DataFrame, ks: tuple[int, ...],
                       all_eligible: pd.DataFrame, spec_keys: list[str],
                       non_correlation: Iterable[str] = (), clip: float = 1e-6
                       ) -> dict[str, pd.DataFrame]:
    """Matched-dataset hierarchy and family-level summaries (no tests).

    ``all_eligible``: the analysis' family-level summaries (``family_inference``), whose
    mean and defined-family count are reported next to the matched ones.
    """
    group = [c for c in spec_keys if c != "metric"] + ["base"]
    rows = compared_specs(run_est, spec_keys)
    matched = set(population.loc[population["matched"], "dataset_key"])
    restricted = rows[rows["dataset_key"].isin(matched)]  # before any aggregation
    if len(restricted):
        h = hierarchy(restricted.drop(columns=["base", "k"]), spec_keys, "value",
                      correlation=True, clip=clip)
    elif len(rows):  # no matched dataset: empty tables with the hierarchy's columns
        h = {k: v.iloc[0:0] for k, v in hierarchy(rows.drop(columns=["base", "k"]).head(1),
                                                    spec_keys, "value", correlation=True,
                                                    clip=clip).items()}
    else:
        h = {"datasets": pd.DataFrame(columns=[*spec_keys, "dataset_key", "family", "mean",
                                               "fisher", "n_planned", "n_eligible",
                                               "exclusion_reasons"]),
             "families": pd.DataFrame(columns=[*spec_keys, "family", "mean", "fisher"])}
    for t in h.values():
        if len(t):
            t.loc[t["analysis"].isin(list(non_correlation)), "fisher"] = np.nan
    ds, fs = h["datasets"], h["families"]
    planned_ds = len(population)
    planned_fam = population["family"].nunique()
    m_fam = population.loc[population["matched"], "family"].nunique()
    ae = all_eligible.set_index(spec_keys)
    by_d, by_f = _index(ds, spec_keys), _index(fs, spec_keys)
    empty_d, empty_f = ds.iloc[0:0], fs.iloc[0:0]
    out = []
    for gkey, _g in rows.groupby(group, sort=True, dropna=False):
        spec = dict(zip(group, gkey, strict=True))
        contributors: dict[int, set[str]] = {}
        recs = []
        for k in ks:
            key = {**{c: spec[c] for c in spec_keys if c != "metric"},
                   "metric": f"{spec['base']}_k{k}"}
            tup = tuple(key[c] for c in spec_keys)
            sel_d = by_d.get(tup, empty_d)
            sel_f = by_f.get(tup, empty_f)
            defined_d = sel_d[np.isfinite(sel_d["mean"].to_numpy(float))]
            defined_f = sel_f[np.isfinite(sel_f["mean"].to_numpy(float))]
            v = defined_f["mean"].to_numpy(float)
            fz = sel_f["fisher"].to_numpy(float)
            fz = fz[np.isfinite(fz)]
            contributors[k] = set(defined_d["dataset_key"])
            und = sel_d[~np.isfinite(sel_d["mean"].to_numpy(float))]
            no_rows = sorted(matched - set(sel_d["dataset_key"]))
            in_ae = tup in ae.index
            status = ("ok" if len(v) else
                      "not computed: no run-level estimates at this k" if not len(sel_d)
                      else "undefined: no defined family")
            recs.append({
                **key, "base": spec["base"], "k": k,
                "n_datasets_planned": planned_ds, "n_datasets_matched": len(matched),
                "n_datasets_with_estimates": len(sel_d),
                "n_datasets_defined": len(defined_d),
                "n_families_planned": planned_fam, "n_families_matched": m_fam,
                "n_families_defined": len(defined_f),
                "n_runs_planned": int(sel_d["n_planned"].sum()) if len(sel_d) else 0,
                "n_runs_defined": int(sel_d["n_eligible"].sum()) if len(sel_d) else 0,
                "mean": float(v.mean()) if len(v) else np.nan,
                "median": float(np.median(v)) if len(v) else np.nan,
                "sd": float(v.std(ddof=1)) if len(v) > 1 else np.nan,
                "fisher_mean": float(np.tanh(fz.mean())) if len(fz) else np.nan,
                "n_positive": int((v > 0).sum()), "n_negative": int((v < 0).sum()),
                "n_zero": int((v == 0).sum()),
                "contributing_datasets": ";".join(sorted(contributors[k])),
                "undefined_datasets": "; ".join(
                    f"{x.dataset_key} ({x.exclusion_reasons or 'undefined'})"
                    for x in und.sort_values("dataset_key").itertuples()),
                "datasets_without_estimates": ";".join(no_rows),
                "status": status,
                "all_eligible_mean": float(ae.loc[tup, "mean"]) if in_ae else np.nan,
                "all_eligible_n_families_defined":
                    int(ae.loc[tup, "n_families_defined"]) if in_ae else 0,
                "class": CLASS})
        sets = [contributors[k] for k in ks]
        differ = any(s != sets[0] for s in sets[1:])
        for rec in recs:
            others = set().union(*sets) - contributors[rec["k"]]
            rec["contributors_differ_across_k"] = differ
            rec["datasets_missing_vs_other_k"] = ";".join(sorted(others))
            out.append(rec)
    summary = pd.DataFrame(out) if out else pd.DataFrame(
        columns=[*spec_keys, *SUMMARY_FIELDS])  # no specification compared across k
    return {"population": population, "datasets": ds.assign(class_=CLASS)
            .rename(columns={"class_": "class"}),
            "families": fs.assign(class_=CLASS).rename(columns={"class_": "class"}),
            "summary": summary}


def _index(df: pd.DataFrame, keys: list[str]) -> dict[tuple, pd.DataFrame]:
    if not len(df):
        return {}
    return {k: g for k, g in df.groupby(keys, sort=False, dropna=False)}
