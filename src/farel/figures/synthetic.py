"""Synthetic benchmark-scale analysis tables for figure layout tests and previews (M8 review).

``synthetic_inputs()`` builds, in memory, every table the figures read for 19 datasets in
15 families, 5 seeds, both model architectures and both attribution targets, with missing
and undefined estimates, coinciding labelled checkpoints and a missing subset-size artifact.
Values are random: these are **synthetic examples, not data or results**. Family-level
tables are produced by the real analysis code (``farel.analysis.stage.family_level``), so
the figures' verifiers check genuinely consistent inputs.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from farel.agreement.pairs import N_PAIRS
from farel.analysis.classes import classify
from farel.analysis.k_matched import k_matched_analysis, matched_population
from farel.analysis.specs import AnalysisConfig
from farel.analysis.stage import NON_CORRELATION, SPEC_KEYS, family_level, hypothesis_index
from farel.figures.build import H1, LOCAL, RQ2_VARIANTS, S3_SPECS, Inputs
from farel.models.schedule import training_steps
from farel.models.specs import TrainingCheckpointSchedule

D = [5, 7, 7, 8, 10, 12, 12, 20, 20, 20, 28, 30, 37, 37, 41, 57, 100, 200, 500]
# family structure of benchmark-v6 by position in D (three datasets share a family, two
# families have two datasets, 12 are singletons): top-k eligibility (k < d) is then exactly
# the benchmark's (k = 3: 19 datasets / 15 families; k = 5: 18 / 14; k = 10: 14 / 12)
FAMILY_INDEX = [1, 2, 2, 3, 4, 5, 2, 6, 7, 7, 8, 9, 10, 10, 11, 12, 13, 14, 15]
N_EVAL = [114, 180, 200, 211, 242, 292, 313, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500,
          500, 500]
STEPS = list(training_steps(TrainingCheckpointSchedule(), 10000))  # the real schedule
NS = len(STEPS)
STATUS = "synthetic example: generated tables, not data or results"


class SyntheticInputs(Inputs):
    """Inputs served from in-memory tables (``fresh`` returns copies, as a re-read would)."""

    def __init__(self, tables: dict[str, pd.DataFrame], meta: dict[str, Any],
                 runs: pd.DataFrame, evals: dict[str, dict[str, Any]],
                 eval_tables: dict[tuple[str, str], pd.DataFrame],
                 subset: dict[str, dict[str, Any]], subset_ids: dict[str, str],
                 max_datasets: int = 6, n_bands: int = 5) -> None:
        super().__init__(None, "analysis-synthetic", subset_ids, max_datasets, n_bands)
        self._t, self._evals, self._et, self._subset = tables, evals, eval_tables, subset
        self._cache["meta"], self._cache["runs"] = meta, runs

    def fresh(self, name: str) -> pd.DataFrame:
        return self._t[name].copy()

    def ev(self, evaluation_id: str) -> dict[str, Any]:
        return self._evals[evaluation_id]

    def eval_table(self, evaluation_id: str, name: str) -> pd.DataFrame:
        return self._et[(evaluation_id, name)].copy()

    def subset_table(self, sid: str, name: str) -> pd.DataFrame:
        return self._subset[sid][name].copy()

    def subset_meta(self, sid: str) -> dict[str, Any]:
        return dict(self._subset[sid]["meta"])


def synthetic_inputs(seed: int = 0, n_datasets: int = 19, n_families: int = 15,
                     seeds: tuple[int, ...] = (0, 1, 2, 3, 4), n_boot: int = 300,
                     max_datasets: int = 6) -> SyntheticInputs:
    rng = np.random.default_rng(seed)
    keys = [f"ds{i + 1:02d}" for i in range(n_datasets)]
    fam_of = {k: f"family-{FAMILY_INDEX[i]:02d}" for i, k in enumerate(keys)}
    assert len(set(fam_of.values())) == n_families
    fams = sorted(set(fam_of.values()))
    fam_origin = {f: ("empirical", "artificial", "simulated")[i % 3] for i, f in enumerate(fams)}
    origin = {k: fam_origin[fam_of[k]] for k in keys}  # one origin per family
    d_of = dict(zip(keys, D[:n_datasets], strict=True))
    n_of = dict(zip(keys, N_EVAL[:n_datasets], strict=True))
    runs, evals, et = [], {}, {}
    re_rows, sa_rows, ia_rows, pm_rows, tc_rows, tcl_rows = [], [], [], [], [], []
    effect = {k: rng.normal(0.2, 0.35) for k in keys}
    for k in keys:
        for model in ("mlp", "logistic"):
            for s in seeds:
                rid = f"run-{k}-{model}-s{s}"
                evid = f"evaluation-{rid}"
                p_idx = NS // 2 + int(rng.integers(-3, 3))
                primary = STEPS[p_idx]
                labelled = {"primary": primary,
                            "max_val_roc_auc": primary if s % 2 == 0 else STEPS[p_idx + 1],
                            "min_val_loss": STEPS[min(p_idx + 2, NS - 1)], "final": STEPS[-1]}
                auc = np.clip(0.5 + 0.45 * (1 - np.exp(-np.arange(NS) / 6))
                              + rng.normal(0, 0.01, NS), 0, 1)
                perf = pd.DataFrame({"step": STEPS, "roc_auc_test": auc,
                                     "roc_auc_subset": np.clip(auc + rng.normal(0, 0.02, NS),
                                                               0, 1)})
                n = 60
                y = (np.arange(n) % 3 == 0).astype(int)
                z = 3 * rng.standard_t(2, n)  # heavy tails: extreme logits
                inst = pd.DataFrame({"_instance_id": np.arange(n), "step": primary, "y": y,
                                     "logit": z, "abs_logit": np.abs(z),
                                     "true_class_logit": np.where(y == 1, z, -z),
                                     "correct_p0_5": (z > 0) == (y == 1)})
                evals[evid] = {"perf": perf, "labelled": labelled, "instances": inst}
                et[(evid, "global_metrics")] = pd.DataFrame(
                    {"step": STEPS, "metric": "roc_auc", "threshold": "none",
                     "eval_set": "test", "value": auc})
                et[(evid, "checkpoints")] = pd.DataFrame(
                    {"step": STEPS, **{f"is_{lab}": [st == v for st in STEPS]
                                       for lab, v in labelled.items()}})
                et[(evid, "instances")] = inst
                for target in ("logit", "probability"):
                    runs.append({"dataset_key": k, "model": model, "seed": s, "run_id": rid,
                                 "target": target, "agreement_id": f"agree-{rid}-{target}",
                                 "evaluation_id": evid, "d": d_of[k]})
                base = {"dataset_key": k, "run_id": rid, "seed": s, "condition_id": model,
                        "family": fam_of[k], "origin": origin[k], "perfect": False}
                # run-level estimates: H1 variants, S3 specifications, local H3a/H3b
                specs = [{**H1, "variant": v, "estimator": e} for v, e, _ in RQ2_VARIANTS]
                specs += [{**H1, **u} for _, u in S3_SPECS]
                # k sensitivity of H1 (SA, RA, SRA) and of H3a/H3b (FA)
                specs += [{**H1, "metric": f"{b}_k{kk}"} for b in ("sa", "ra", "sra")
                          for kk in (5, 10)]
                specs += [{**LOCAL, "predictor": p, "metric": f"fa_k{kk}"}
                          for p in ("abs_logit", "true_class_logit") for kk in (5, 10)]
                specs += [{**LOCAL, "target": t, "predictor": p}
                          for t in ("logit", "probability")
                          for p in ("abs_logit", "true_class_logit")]
                seen = set()
                for spec in specs:
                    spec = {**spec, "model": model}
                    key = tuple(spec[c] for c in SPEC_KEYS)
                    k_of = re.search(r"_k(\d+)$", spec["metric"])
                    if key in seen or (k_of and int(k_of.group(1)) >= d_of[k]):
                        continue  # top-k metrics only when k < d (k_ineligible: no estimate)
                    seen.add(key)
                    v = float(np.clip(effect[k] + rng.normal(0, 0.25), -1, 1))
                    status = "ok"
                    if spec["estimator"] == "partial_step" and s == 1:
                        v, status = np.nan, "undefined: control collinear"
                    elif rng.random() < 0.03:
                        v, status = np.nan, "undefined: n < 10"
                    re_rows.append({**spec, **base, "value": v, "n": 29, "status": status})
                if model == "mlp":
                    for step in STEPS:
                        undefined = k == keys[2] and s == 3 and step < 3
                        sa_rows.append({"run_id": rid, "target": "logit", "step": step,
                                        "metric": "fa_k3", "policy": "complete_case",
                                        "mean": np.nan if undefined else
                                        float(np.clip(0.5 + rng.normal(0, 0.05), 0, 1)),
                                        "status": "undefined: n_instances < 30" if undefined
                                        else "ok"})
                    fa = np.clip(0.6 + 0.02 * np.abs(z) + rng.normal(0, 0.1, n), 0, 1)
                    fa[rng.random(n) < 0.05] = np.nan  # degenerate vectors
                    ia_rows.append(pd.DataFrame({"run_id": rid, "target": "logit",
                                                 "step": primary, "_instance_id": inst._instance_id,
                                                 "fa_k3__cc": fa}))
                    for pair in range(N_PAIRS):
                        pm_rows.append({"run_id": rid, "target": "logit", "metric": "fa_k3",
                                        "step": primary, "pair": pair,
                                        "mean": float(np.clip(rng.normal(0.6, 0.15), 0, 1))})
                for lab, st in labelled.items():
                    nm = int(rng.integers(20, 60))
                    ok = nm >= 30
                    ml = float(np.clip(rng.normal(0.6, 0.1), 0, 1))
                    tc_rows.append({"run_id": rid, "checkpoint": lab, "step": st,
                                    "metric": "fa_k3", "n_matched": nm,
                                    "mean_logit": ml if ok else np.nan,
                                    "mean_probability": ml + rng.normal(-0.02, 0.03)
                                    if ok else np.nan,
                                    "status": "ok" if ok else "undefined: n_matched < 30"})
                for est in ("h3a", "h3b"):
                    nm = int(rng.integers(25, 60))
                    ok = nm >= 30
                    lv = float(np.clip(rng.normal(0.15, 0.15), -1, 1))
                    tcl_rows.append({"run_id": rid, "checkpoint": "primary", "step": primary,
                                     "metric": "fa_k3", "estimand": est, "n_matched": nm,
                                     "logit_matched": lv if ok else np.nan,
                                     "probability_matched": lv + rng.normal(0, 0.05)
                                     if ok else np.nan,
                                     "logit_matched_status": "ok" if ok else
                                     "undefined: n_matched < 30",
                                     "probability_matched_status": "ok" if ok else
                                     "undefined: n_matched < 30"})
    run_est = pd.DataFrame(re_rows)
    index = hypothesis_index()
    cls = pd.DataFrame([classify(dict(zip(SPEC_KEYS, kk, strict=True)), index, SPEC_KEYS)
                        for kk in run_est[SPEC_KEYS].itertuples(index=False, name=None)])
    run_est = pd.concat([run_est, cls], axis=1)
    h, inference = family_level(run_est, AnalysisConfig(n_boot=n_boot))
    units_df = pd.DataFrame({"dataset_key": keys, "family": [fam_of[k] for k in keys],
                             "origin": [origin[k] for k in keys]})
    population, ks = matched_population(
        keys, units_df, [{"dataset_key": k, "n_features": d_of[k], "ks": [3, 5, 10],
                          "k_eligible": {str(kk): kk < d_of[k] for kk in (3, 5, 10)}}
                         for k in keys])
    km = k_matched_analysis(run_est, population, ks, inference, SPEC_KEYS, NON_CORRELATION)
    tables = {"k_matched_population": population, "k_matched_summary": km["summary"],
              "run_estimates": run_est, "dataset_estimates": h["datasets"],
              "family_estimates": h["families"], "family_inference": inference,
              "state_agreement": pd.DataFrame(sa_rows),
              "instance_agreement": pd.concat(ia_rows, ignore_index=True),
              "state_pair_means": pd.DataFrame(pm_rows),
              "target_comparison": pd.DataFrame(tc_rows),
              "target_comparison_local": pd.DataFrame(tcl_rows)}
    runs_df = pd.DataFrame(runs)
    meta = {"runs": runs_df.drop(columns="d").to_dict(orient="records"),
            "units": {"manifest": "synthetic",
                      "mapping": [{"dataset_key": k, "family": fam_of[k], "origin": origin[k]}
                                  for k in keys]},
            "completeness": {"complete": True, "unit": ["dataset_key", "condition_id", "seed",
                                                        "target"],
                             "planned": [[r.dataset_key, r.model, int(r.seed), r.target]
                                         for r in runs_df.itertuples()]}}
    subset, subset_ids = {}, {}
    grid = (50, 100, 200, 300, 400, 500)
    for r in runs_df[(runs_df.model == "mlp") & (runs_df.target == "logit")].itertuples():
        if r.dataset_key == keys[-1] and r.seed == seeds[-1]:
            continue  # a missing subset-size artifact
        n_eval = n_of[r.dataset_key]
        sizes = sorted({min(g, n_eval) for g in grid} | {n_eval})
        primary = evals[r.evaluation_id]["labelled"]["primary"]
        rows = []
        for est in ("state_mean", "h1_full_auc", "h3a", "h3b"):
            ref = float(rng.normal(0.6, 0.02)) if est == "state_mean" else \
                float(rng.normal(0.1, 0.2))
            for nn in sizes:
                w = (1 - nn / n_eval) * (0.03 if est == "state_mean" else 0.25)
                share = 1.0 if nn >= 100 or est == "state_mean" else float(rng.uniform(0.8, 1))
                rows.append({"metric": "fa_k3", "estimand": est,
                             "step": primary if est == "state_mean" else -1, "n": nn,
                             "n_eval": n_eval, "reference": ref,
                             "near_zero_reference": abs(ref) < 0.05,
                             "dev_median": float(rng.normal(0, w / 4)), "dev_p05": -w,
                             "dev_p95": w, "canonical_deviation": float(rng.normal(0, w / 2)),
                             "defined_share": share})
        sid = f"subset-{r.run_id}"
        subset[sid] = {"summary": pd.DataFrame(rows), "meta": {"primary_step": primary}}
        subset_ids[r.run_id] = sid
    return SyntheticInputs(tables, meta, runs_df, evals, et, subset, subset_ids,
                           max_datasets=max_datasets)
