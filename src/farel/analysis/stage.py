"""Stages ``analysis_runs`` and ``analyses`` (M6, ADR-014; streaming since M7, ADR-015):
the frozen SAP v2.0 applied to an experiment.

``analysis_runs/<id>``: one per (run, target), parents the agreement, the evaluation and the
ten vector-diagnostics artifacts; the per-run tables below (instance, state, pair means,
heterogeneity, local, correctness, bands, coverage, exclusions, run estimates) and
``analysis_run.json`` (labelled checkpoints, internal input check).

``analyses/<id>``: one per (per-run artifacts, analysis config, protocol version, dataset-
family mapping, completeness record). The large tables are streamed from the per-run
artifacts in canonical (target, run) order, so memory does not grow with the number of
runs; only run-level estimates and family summaries are held in memory. Files::

    instance_agreement.parquet   per (target, run, step, instance): complete-case and
                                 available-pair means and valid-pair counts, flags
    state_agreement.parquet      per (target, run, step, metric, policy): model-state
                                 agreement, subset size, eligible/excluded counts, coverage,
                                 status; FA_adj and k/d for FA (descriptive)
    state_pair_means.parquet     per (target, run, step, metric, pair) over complete cases
    state_heterogeneity.parquet  within/between, family cells, family-balanced, LOMO
    run_estimates.parquet        every run-level estimate (H1 variants, local estimands at the
                                 labelled checkpoints, correctness, levels, heterogeneity)
    state_local.parquet          local estimands at every checkpoint (sensitivity/dynamics)
    correctness.parquet          per-class correct-vs-incorrect details (all states, FA@3)
    confidence_bands.parquet     supplementary descriptive bands (primary checkpoint)
    target_comparison.parquet    logit vs probability on matched checkpoints and instances
                                 (defined with >= 30 matched instances; status and reason)
    target_comparison_local.parquet  H3a/H3b-type estimates of both targets recomputed on
                                 the same matched instances (primary checkpoint), with the
                                 original single-target estimates, counts and statuses
    coverage.parquet             eligibility by |z| bin; missingness by pair and method
    exclusions.parquet           per (target, run, step, metric): why instances were excluded
                                 from the complete case (non-valid vectors, undefined pairs)
    dataset_estimates.parquet    hierarchy: dataset level (counts, mean/median/Fisher)
    family_estimates.parquet     hierarchy: family level
    family_inference.parquet     family-level summaries and tests for every estimand, with its
                                 SAP §9.4 class, tags and inferential use
    hypotheses.parquet           H1, H2, H3a, H3b (Holm) and S1a-S4 (BY; BH sensitivity)
    labelled_coverage.parquet    per (target, run, label, metric, policy/threshold): every
                                 expected labelled-checkpoint sensitivity estimand classified
                                 as defined, undefined, ineligible, not applicable or
                                 uncomputed (ADR-017 F1)
    probability_bins.parquet     per (target, run, distinct labelled step, scale, quantity,
                                 fixed probability bin): counts, percentages, class
                                 composition and FA@3 agreement summaries (ADR-017 F3)
    probability_bin_summary.parquet, probability_bin_hierarchy.parquet
                                 bin means aggregated run -> dataset -> family with coverage
                                 (descriptive; no tests)
    k_matched_population.parquet per planned dataset: effective d, eligibility for every
                                 configured k, membership of the matched-dataset population and
                                 the reason (SAP §3.1)
    k_matched_dataset_estimates.parquet, k_matched_family_estimates.parquet
                                 hierarchy of every top-k specification compared across k,
                                 restricted to the matched datasets before aggregation
    k_matched_summary.parquet    family-level summaries per specification and k (planned,
                                 matched, defined and excluded datasets and families; reasons;
                                 contributing datasets; all-eligible mean alongside); no tests
    analysis.json                configuration, protocol record, notes
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from farel.agreement.pairs import METHODS, N_PAIRS, PAIRS, pair_table
from farel.agreement.stage import (
    AGR_STAGE,
    VD_STAGE,
    load_agreement_meta,
    load_agreements,
    load_vector_diagnostics,
)
from farel.analysis.aggregation import (
    exclusion_reasons,
    heterogeneity,
    instance_agreement,
    instance_flags,
    pair_blocks,
    pair_means,
    state_agreement,
    state_means_on,
    status_matrix,
)
from farel.analysis.classes import classify
from farel.analysis.estimands import (
    class_adjusted,
    confidence_bands,
    correlation,
    trajectory_estimates,
)
from farel.analysis.inference import adjust, family_inference, hierarchy
from farel.analysis.inputs import (
    InputError,
    check_units,
    completeness_record,
    verify_run_inputs,
)
from farel.analysis.k_matched import k_matched_analysis, matched_population, split_topk
from farel.analysis.labelled import (
    THRESHOLDS,
    label_rows,
    label_steps,
    labelled_coverage,
    local_and_correctness,
    probability_bin_estimates,
    probability_bin_summary,
    probability_bins,
)
from farel.analysis.protocol import protocol_file_sha256, protocol_record
from farel.analysis.specs import AnalysisConfig
from farel.data.manifest import BenchmarkManifest
from farel.evaluation.stage import EVAL_STAGE, load_evaluation_table
from farel.ids import make_id
from farel.seeding import derive_seed
from farel.storage import ArtifactStore, read_json, read_parquet, write_json, write_parquet

ANALYSIS_STAGE = "analyses"
# 2: numerical-flag exclusion applied at the state level (fix)
# 3: SAP §9.4 analysis classes; >= 30 matched instances in the target comparison; exclusion
#    reasons; partial-correlation collinearity detail (M6 corrections)
# 4: streaming combine of per-run ``analysis_runs`` artifacts (M7); the identity includes the
#    vector-diagnostics dependencies, the dataset-family mapping and the completeness record
# 5: exact input keys and uniqueness (units with condition_id); provenance columns in every
#    table; partial analyses never reject and are not reportable as confirmatory (M7 review)
# 6: matched local (H3a/H3b) comparison of the attribution targets on the intersection of
#    eligible instances (table target_comparison_local; M8 review); other tables unchanged
# 7: matched-dataset comparison of k values (SAP §3.1, §9.4; tables k_matched_*); existing
#    tables unchanged
# 8: ADR-017: uniform labelled-checkpoint sensitivities and correctness thresholds (from
#    analysis_runs 3), probability-bin summaries, labelled-checkpoint coverage, family-level
#    eligibility and reasons; every pre-existing estimate unchanged
ANALYSIS_STAGE_VERSION = 8
# analysis_runs 2: exact input-key verification (refuses mismatches); condition_id recorded
# analysis_runs 3: ADR-017 F1 (every policy, metric and k at every distinct labelled step), F2
#    (correctness thresholds), F3 (probability bins per state), labelled-checkpoint coverage
ANALYSIS_RUN_STAGE, ANALYSIS_RUN_STAGE_VERSION = "analysis_runs", 3
PROVENANCE_COLUMNS = ("analysis_id", "experiment_complete", "sap_version")
NEW_COLUMNS = {"*": PROVENANCE_COLUMNS, "hypotheses": ("reportable_as_confirmatory",),
               "run_estimates": ("condition_id",)}  # added in v5 (excluded from comparisons)
LABELS = ("primary", "min_val_loss", "max_val_roc_auc", "final")
PREDICTORS = {"abs_logit": "confidence (H3a)", "true_class_logit": "true-class logit (H3b)",
              "logit": "positive-class logit (secondary)"}
NON_CORRELATION = ("level", "level_fa_adj", "correctness")
SPEC_KEYS = ["model", "target", "analysis", "checkpoint", "metric", "policy", "variant",
             "estimator", "performance", "predictor", "measure"]


def dataset_units(manifest_path: str | Path) -> pd.DataFrame:
    """Dataset family (independent unit) and origin of every benchmark dataset.

    ``manifest_path`` is a benchmark manifest, or a units file with a top-level ``units``
    list of {dataset_key, family, origin} (synthetic and test experiments).
    """
    import yaml

    raw = yaml.safe_load(Path(manifest_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "units" in raw and "entries" not in raw:
        df = pd.DataFrame(raw["units"], columns=["dataset_key", "family", "origin"])
        if df["dataset_key"].duplicated().any() or df["family"].isna().any():
            raise ValueError("units file: duplicate datasets or missing families")
        return df
    m = BenchmarkManifest.from_yaml(manifest_path)
    df = pd.DataFrame([{"dataset_key": e.dataset_key, "family": e.family_id or e.dataset_key,
                        "origin": e.data_origin} for e in m.entries])
    if df["dataset_key"].duplicated().any():
        raise ValueError("manifest: duplicate datasets")
    return df


# --------------------------------------------------------------------------- per run


# recorded by the evaluation stage when configured: alternative correctness thresholds
# (ADR-017 F2) and raw and temperature-scaled probabilities (F3)
EVAL_OPTIONAL = ("correct_val_balacc", "correct_train_prior", "p1", "confidence", "p_true",
                 "p1_ts", "confidence_ts", "p_true_ts")


def _eval_inputs(store: ArtifactStore, evaluation_id: str) -> dict[str, Any]:
    ck = load_evaluation_table(store, evaluation_id, "checkpoints")
    g = load_evaluation_table(store, evaluation_id, "global_metrics")
    auc = g[(g.metric == "roc_auc") & (g.threshold == "none")].pivot(
        index="step", columns="eval_set", values="value")
    perf = pd.DataFrame({"step": auc.index.astype(int), "roc_auc_test": auc["test"].to_numpy(),
                         "roc_auc_subset": auc["subset"].to_numpy()})
    labelled = {lab: int(ck.loc[ck[f"is_{lab}"], "step"].iloc[0]) for lab in LABELS}
    inst = load_evaluation_table(store, evaluation_id, "instances")
    inst = inst[["_instance_id", "step", "y", "logit", "abs_logit", "true_class_logit",
                 "correct_p0_5", *[c for c in EVAL_OPTIONAL if c in inst.columns]]]
    for name, df, key in (("instances", inst, ["step", "_instance_id"]),
                          ("performance", perf, ["step"]), ("checkpoints", ck, ["step"])):
        if df.duplicated(key).any():
            raise InputError(f"evaluation {evaluation_id}: duplicated {name} keys")
    return {"perf": perf, "labelled": labelled, "instances": inst,
            "regime": ck[["step", "regime"]]}


def _instance_aggregates(pairs: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Instance-level heterogeneity aggregates of one metric over complete-case instances."""
    keys, X = pair_blocks(pairs, metric)
    cc = np.isfinite(X).all(axis=1)
    pt = pair_table()
    cols: dict[str, np.ndarray] = {f"pair:{p}": X[:, p] for p in range(N_PAIRS)}
    cols["within_family"] = X[:, pt["within_family"].to_numpy()].mean(axis=1)
    cols["between_family"] = X[:, ~pt["within_family"].to_numpy()].mean(axis=1)
    cols["family_balanced"] = X @ pt["family_balanced_weight"].to_numpy()
    for cell, idx in pt.groupby("cell").groups.items():
        cols[f"cell:{cell}"] = X[:, np.asarray(idx)].mean(axis=1)
    for i, method in enumerate(METHODS):
        keep = [p for p, (a, b) in enumerate(PAIRS) if i not in (a, b)]
        cols[f"lomo:{method}"] = X[:, keep].mean(axis=1)
    out = pd.DataFrame({k: np.where(cc, v, np.nan) for k, v in cols.items()})
    return pd.concat([keys, out], axis=1)


def _run_analysis(store: ArtifactStore, r: Any, cfg: AnalysisConfig,
                  target: str) -> dict[str, pd.DataFrame]:
    meta = load_agreement_meta(store, r.agreement_id)
    metrics = list(meta["metric_columns"])
    d = int(meta["n_features"])
    pairs = load_agreements(store, r.agreement_id)
    ev = _eval_inputs(store, r.evaluation_id)
    vds = [load_vector_diagnostics(store, v) for v in r.vector_diagnostics_ids]
    flags = instance_flags([v[["step", "_instance_id", "numerical_flags"]] for v in vds])
    inst = instance_agreement(pairs, metrics).merge(flags, on=["step", "_instance_id"],
                                                    how="left", validate="1:1")
    keys_, _ = pair_blocks(pairs, metrics[0])
    excl = exclusion_reasons(pairs, status_matrix(keys_, vds), metrics)
    state = state_agreement(inst, None, metrics, cfg.min_instances_state)  # flags in inst
    is_fa = state["metric"].str.startswith("fa_k")
    kk = state["metric"].str.extract(r"_k(\d+)$")[0].astype(float)
    state["chance_k_over_d"] = np.where(is_fa, kk / d, np.nan)
    state["mean_fa_adj"] = np.where(is_fa, (state["mean"] - kk / d) / (1 - kk / d), np.nan)
    pm = pair_means(pairs, inst, metrics)
    het = heterogeneity(pm)
    labelled = ev["labelled"]
    primary = labelled["primary"]
    steps = sorted(state["step"].unique())
    keys = {"run_id": r.run_id, "target": target}
    run_rows: list[dict[str, Any]] = []
    base = {"model": r.model, "target": target, "checkpoint": "", "metric": "", "policy": "",
            "variant": "", "estimator": "", "performance": "", "predictor": "", "measure": ""}

    def add(**kw: Any) -> None:
        run_rows.append({**base, **kw})

    # H1 (trajectory; logit target only: all checkpoints are needed)
    if target == "logit":
        for metric in metrics:
            for policy in ("complete_case", "available_pairs", "flag_excluded"):
                st = state[(state.metric == metric) & (state.policy == policy)]
                for e in trajectory_estimates(st, ev["perf"], primary, cfg.min_checkpoints,
                                              cfg.min_regime_checkpoints):
                    extra = {}
                    if e["estimator"] == "partial_step":
                        extra = {"control_r_performance": e["r_xz"],
                                 "control_r_agreement": e["r_yz"],
                                 "collinear_with_step": {"x": "performance", "y": "agreement",
                                                         "both": "both", "": ""}[e["collinear"]]}
                    add(analysis="trajectory", metric=metric, policy=policy,
                        variant=e["variant"], estimator=e["estimator"],
                        performance=e["performance"], value=e["r"], n=e["n"],
                        status=e["status"], perfect=e["perfect"], **extra)
            # matched instances: intersection of eligible instances over the compared steps
            post = [s for s in steps if s >= 1]
            sets = {"overall": post, "early": [s for s in post if s <= primary],
                    "late": [s for s in post if s > primary], "init_included": steps}
            for variant, cset in sets.items():
                elig = [set(inst.loc[(inst.step == s) & np.isfinite(inst[f"{metric}__cc"]),
                                     "_instance_id"]) for s in cset]
                matched = set.intersection(*elig) if elig else set()
                min_pts = cfg.min_regime_checkpoints if variant in ("early", "late") \
                    else cfg.min_checkpoints
                if len(matched) < cfg.min_instances_state:
                    res = {"r": np.nan, "n": len(cset), "perfect": False,
                           "status": "undefined: matched set too small"}
                else:
                    ms = state_means_on(inst[inst.step.isin(cset)], metric, matched,
                                        cfg.min_instances_state)
                    df = ev["perf"].merge(ms, on="step")
                    res = correlation(df["roc_auc_test"], df["mean"], "spearman", min_pts)
                add(analysis="trajectory", metric=metric, policy="matched_instances",
                    variant=variant, estimator="spearman", performance="roc_auc_test",
                    value=res["r"], n=res["n"], status=res["status"], perfect=res["perfect"],
                    n_matched=len(matched))
        # heterogeneity of the trajectory association (descriptive)
        for metric in ("fa_k3",) if "fa_k3" in metrics else ():
            h = het[het.metric == metric]
            ok = h.merge(state[(state.metric == metric) & (state.policy == "complete_case")]
                         [["step", "status"]], on="step")
            ok = ok[(ok.step >= 1) & (ok.status == "ok")]
            for col in [c for c in h.columns if c not in ("step", "metric")]:
                df = ev["perf"].merge(ok[["step", col]], on="step")
                res = correlation(df["roc_auc_test"], df[col], "spearman", cfg.min_checkpoints)
                add(analysis="trajectory_heterogeneity", metric=metric, policy="complete_case",
                    variant=col, estimator="spearman", performance="roc_auc_test",
                    value=res["r"], n=res["n"], status=res["status"], perfect=res["perfect"])

    # Local estimands and correct-vs-incorrect contrasts: every policy, metric and k at every
    # distinct labelled step, each computed once (ADR-017 F1); correctness thresholds (F2)
    insts = inst.merge(ev["instances"], on=["step", "_instance_id"], how="left",
                       validate="1:1")
    local, corr = local_and_correctness(insts, metrics, steps, labelled, cfg.min_class,
                                        cfg.min_subgroup, keys)
    band_rows = []
    if "fa_k3" in metrics:
        g = insts[insts.step == primary]
        for e in confidence_bands(g["fa_k3__cc"].to_numpy(float), g["abs_logit"].to_numpy(),
                                  g["correct_p0_5"].to_numpy(bool), g["y"].to_numpy(),
                                  cfg.n_bands, cfg.min_subgroup):
            band_rows.append({**keys, "step": int(primary), "metric": "fa_k3", **e})
    for step, labs in label_steps(labelled).items():
        for lab in labs:
            for rec in label_rows(local, corr, step, lab):
                add(**rec)
            st = state[state.step == step]
            for e in st.itertuples():
                add(analysis="level", checkpoint=lab, metric=e.metric, policy=e.policy,
                    value=e.mean, n=e.n_eligible, status=e.status, perfect=False)
                if e.metric.startswith("fa_k"):
                    add(analysis="level_fa_adj", checkpoint=lab, metric=e.metric,
                        policy=e.policy, value=e.mean_fa_adj, n=e.n_eligible, status=e.status,
                        perfect=False)
    # local heterogeneity at the primary checkpoint (FA@3, descriptive)
    if "fa_k3" in metrics:
        agg = _instance_aggregates(pairs, "fa_k3").merge(
            ev["instances"], on=["step", "_instance_id"], how="left", validate="1:1")
        g = agg[agg.step == primary]
        for col in [c for c in agg.columns if c.startswith(("pair:", "within", "between",
                                                            "family_", "cell:", "lomo:"))]:
            for pred in ("abs_logit", "true_class_logit"):
                e = next(x for x in class_adjusted(g[col].to_numpy(float), g[pred].to_numpy(float),
                                               g["y"].to_numpy(), cfg.min_class)
                     if x["estimator"] == "class_weighted")
                add(analysis="local_heterogeneity", checkpoint="primary", metric="fa_k3",
                    policy="complete_case", variant=col, estimator="class_weighted",
                    predictor=pred, value=e["r"], n=e["n"], status=e["status"],
                    perfect=e["perfect"])
    # coverage by confidence bin (FA@3 complete case) and missingness by pair / method
    cov_rows = []
    if "fa_k3" in metrics:
        from farel.agreement.experiment import confidence_bin
        b = insts.assign(bin=confidence_bin(insts["abs_logit"].to_numpy()),
                         eligible=np.isfinite(insts["fa_k3__cc"]))
        for (step, bin_), gg in b.groupby(["step", "bin"], observed=True):
            cov_rows.append({**keys, "kind": "confidence_bin", "step": int(step),
                             "key": str(bin_), "n": len(gg), "n_eligible": int(gg.eligible.sum())})
    st_codes = pairs.groupby("pair")["rank_status"].apply(lambda s: int((s != 0).sum()))
    for p, n_bad in st_codes.items():
        cov_rows.append({**keys, "kind": "pair_rank_undefined", "step": -1,
                         "key": f"{METHODS[PAIRS[p][0]]}|{METHODS[PAIRS[p][1]]}",
                         "n": int((pairs.pair == p).sum()), "n_eligible": int(
                             (pairs.pair == p).sum() - n_bad)})
    for method, v in zip(METHODS, vds, strict=True):
        cov_rows.append({**keys, "kind": "method_valid_vectors", "step": -1, "key": method,
                         "n": len(v), "n_eligible": int((v.vector_status == 0).sum())})
        cov_rows.append({**keys, "kind": "method_flagged_vectors", "step": -1, "key": method,
                         "n": len(v), "n_eligible": int((v.numerical_flags == 0).sum())})
    for df in (inst, state, pm, het, local, corr, excl):
        for k, v in keys.items():
            df[k] = v
    bands = pd.DataFrame(band_rows)
    lcov = labelled_coverage(pd.DataFrame(run_rows), metrics, meta["config"]["ks"], d,
                             [t for t in THRESHOLDS if f"correct_{t}" in insts], keys)
    pbins = (probability_bins(insts, labelled, keys) if "fa_k3" in metrics
             else pd.DataFrame())
    runs_df = pd.DataFrame(run_rows).assign(run_id=r.run_id, dataset_key=r.dataset_key,
                                            seed=r.seed)
    return {"instance": inst, "state": state, "pairs": pm, "het": het, "local": local,
            "correctness": corr, "bands": bands, "runs": runs_df,
            "coverage": pd.DataFrame(cov_rows), "exclusions": excl, "labelled": labelled,
            "lcoverage": lcov, "probbins": pbins}


def _target_comparison(res_logit: dict, res_prob: dict, run_id: str,
                       min_instances: int = 30) -> pd.DataFrame:
    """Logit versus probability target on matched labelled checkpoints and instances.

    Means and their difference are defined only with ``min_instances`` (SAP: 30) matched
    instances; otherwise they are NaN with an explicit reason. Counts are always kept.
    """
    il, ip = res_logit["instance"], res_prob["instance"]
    rows = []
    metrics = [c[:-4] for c in ip.columns if c.endswith("__cc")]
    for lab, step in res_prob["labelled"].items():
        a = il[il.step == step].set_index("_instance_id")
        b = ip[ip.step == step].set_index("_instance_id")
        for m in metrics:
            if f"{m}__cc" not in a:
                continue
            ea = set(a.index[np.isfinite(a[f"{m}__cc"])])
            eb = set(b.index[np.isfinite(b[f"{m}__cc"])])
            matched = sorted(ea & eb)
            ok = len(matched) >= min_instances
            rows.append({"run_id": run_id, "checkpoint": lab, "step": step, "metric": m,
                         "n_logit_eligible": len(ea), "n_probability_eligible": len(eb),
                         "n_matched": len(matched),
                         "mean_logit": float(a.loc[matched, f"{m}__cc"].mean()) if ok
                         else np.nan,
                         "mean_probability": float(b.loc[matched, f"{m}__cc"].mean())
                         if ok else np.nan,
                         "status": "ok" if ok else
                         f"undefined: n_matched < {min_instances}"})
    df = pd.DataFrame(rows, columns=["run_id", "checkpoint", "step", "metric",
                                     "n_logit_eligible", "n_probability_eligible",
                                     "n_matched", "mean_logit", "mean_probability", "status"])
    df["difference"] = df["mean_probability"] - df["mean_logit"]
    return df


LOCAL_PREDICTORS = {"h3a": "abs_logit", "h3b": "true_class_logit"}


def _target_comparison_local(inst_logit: pd.DataFrame, inst_prob: pd.DataFrame,
                             ev_instances: pd.DataFrame, run_id: str, step: int,
                             cfg: AnalysisConfig) -> pd.DataFrame:
    """Matched H3a/H3b-type comparison of the two attribution targets (SAP §9.4
    sensitivity) at the primary checkpoint.

    Both targets' class-size-weighted within-class r_S are recomputed on the *same*
    instances: the intersection of the complete-case-eligible instance IDs of the two targets
    for the metric. The matched estimates are defined with >= ``min_instances_state`` matched
    instances (otherwise undefined with a reason) and the usual per-class minimum
    (``min_class``); the original single-target estimates (each target's own eligible set)
    are kept alongside. Predictors (|z|, (2y - 1)z) are model quantities, identical for both
    targets.
    """
    a = inst_logit[inst_logit.step == step].set_index("_instance_id")
    b = inst_prob[inst_prob.step == step].set_index("_instance_id")
    e = ev_instances[ev_instances.step == step].set_index("_instance_id")
    for name, df in (("logit", a), ("probability", b), ("evaluation", e)):
        if df.index.duplicated().any():
            raise InputError(f"{run_id}: duplicated instance keys ({name}) at step {step}")
    rows = []
    metrics = [c[:-4] for c in b.columns if c.endswith("__cc") and c in a.columns]
    for m in metrics:
        ea = set(a.index[np.isfinite(a[f"{m}__cc"])])
        eb = set(b.index[np.isfinite(b[f"{m}__cc"])])
        matched = sorted(ea & eb)
        if not set(matched) <= set(e.index):
            raise InputError(f"{run_id}: matched instances missing from the evaluation")
        y_m = e.loc[matched, "y"].to_numpy()
        base = {"run_id": run_id, "checkpoint": "primary", "step": int(step), "metric": m,
                "n_logit_eligible": len(ea), "n_probability_eligible": len(eb),
                "n_matched": len(matched), "n_logit_only": len(ea - eb),
                "n_probability_only": len(eb - ea),
                "n_matched_class0": int((y_m == 0).sum()),
                "n_matched_class1": int((y_m == 1).sum())}
        ok = len(matched) >= cfg.min_instances_state
        for est, pred in LOCAL_PREDICTORS.items():
            rec = dict(base, estimand=est, predictor=pred)
            for tgt, df, elig in (("logit", a, ea), ("probability", b, eb)):
                own = sorted(elig)
                orig = next(x for x in class_adjusted(
                    df.loc[own, f"{m}__cc"].to_numpy(float), e.loc[own, pred].to_numpy(float),
                    e.loc[own, "y"].to_numpy(), cfg.min_class)
                    if x["estimator"] == "class_weighted")
                rec[f"{tgt}_original"] = orig["r"]
                rec[f"{tgt}_original_status"] = orig["status"]
                if ok:
                    mt = next(x for x in class_adjusted(
                        df.loc[matched, f"{m}__cc"].to_numpy(float),
                        e.loc[matched, pred].to_numpy(float), y_m, cfg.min_class)
                        if x["estimator"] == "class_weighted")
                    rec[f"{tgt}_matched"] = mt["r"]
                    rec[f"{tgt}_matched_status"] = mt["status"]
                else:
                    rec[f"{tgt}_matched"] = np.nan
                    rec[f"{tgt}_matched_status"] = (f"undefined: n_matched < "
                                                    f"{cfg.min_instances_state}")
            rec["difference"] = rec["probability_matched"] - rec["logit_matched"]
            rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- hypotheses

PRIMARY = {"model": "mlp", "target": "logit", "metric": "fa_k3", "policy": "complete_case"}


def hypothesis_specs() -> list[dict[str, Any]]:
    """The four confirmatory hypotheses and the six secondary families (SAP v2.0 §9)."""
    def h1(**kw: Any) -> dict[str, Any]:
        return {**PRIMARY, "analysis": "trajectory", "checkpoint": "", "variant": "overall",
                "estimator": "spearman", "performance": "roc_auc_test", "predictor": "",
                "measure": "", **kw}

    def h3(pred: str, **kw: Any) -> dict[str, Any]:
        return {**PRIMARY, "analysis": "local", "checkpoint": "primary", "variant": "",
                "estimator": "class_weighted", "performance": "", "predictor": pred,
                "measure": "", **kw}

    specs = [
        {"family": "primary", "hypothesis": "H1", "spec": h1()},
        {"family": "primary", "hypothesis": "H2", "spec": None,
         "pending": "pending: E4 not implemented"},
        {"family": "primary", "hypothesis": "H3a", "spec": h3("abs_logit")},
        {"family": "primary", "hypothesis": "H3b", "spec": h3("true_class_logit")},
    ]
    for m in ("sa_k3", "ra_k3", "sra_k3"):
        specs.append({"family": "S1a", "hypothesis": f"H1[{m}]", "spec": h1(metric=m)})
    specs += [{"family": "S1b", "hypothesis": "H1[early]", "spec": h1(variant="early")},
              {"family": "S1b", "hypothesis": "H1[late]", "spec": h1(variant="late")},
              {"family": "S1b", "hypothesis": "H1[partial_step]",
               "spec": h1(estimator="partial_step")}]
    for m in ("sa_k3", "ra_k3", "sra_k3"):
        specs.append({"family": "S2", "hypothesis": f"H2[{m}]", "spec": None,
                      "pending": "pending: E4 not implemented"})
    for m in ("sa_k3", "ra_k3", "sra_k3"):
        specs.append({"family": "S3a", "hypothesis": f"H3a[{m}]",
                      "spec": h3("abs_logit", metric=m)})
    for m in ("sa_k3", "ra_k3", "sra_k3"):
        specs.append({"family": "S3b", "hypothesis": f"H3b[{m}]",
                      "spec": h3("true_class_logit", metric=m)})
    specs += [{"family": "S4", "hypothesis": "positive_class",
               "spec": h3("logit", estimator="pooled")},
              {"family": "S4", "hypothesis": "correct_minus_incorrect",
               "spec": {**PRIMARY, "analysis": "correctness", "checkpoint": "primary",
                        "variant": "", "estimator": "eligible_classes", "performance": "",
                        "predictor": "", "measure": "mean_diff"}}]
    return specs


def family_level(run_est: pd.DataFrame, config: AnalysisConfig
                 ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Dataset and family hierarchy and the family-level inference of every estimand."""
    index = hypothesis_index()
    h = hierarchy(run_est, SPEC_KEYS, "value", correlation=True, clip=config.fisher_clip)
    for t in h.values():  # Fisher z applies to correlations only
        t.loc[t["analysis"].isin(NON_CORRELATION), "fisher"] = np.nan
    inf_rows = []
    for gkey, g in h["families"].groupby(SPEC_KEYS, sort=True):
        spec = dict(zip(SPEC_KEYS, gkey, strict=True))
        seed = derive_seed(config.boot_seed, "family-bootstrap", json.dumps(spec,
                                                                           sort_keys=True))
        res = family_inference(g, "mean", config.n_boot, seed, config.boot_level,
                               config.min_families)
        res["leave_one_family_out"] = json.dumps(res["leave_one_family_out"])
        res["by_origin"] = json.dumps(res["by_origin"])
        fis = family_inference(g, "fisher", 0, seed, config.boot_level, config.min_families)
        res["fisher_mean"] = fis["mean"]
        res["mean_complete_runs"] = float(g["mean_complete_runs"].mean()) if \
            np.isfinite(g["mean_complete_runs"]).any() else np.nan
        cr = family_inference(g.assign(mean=g["mean_complete_runs"]), "mean", 0, seed,
                              config.boot_level, config.min_families)
        res["complete_runs_sign_test_p"] = cr["sign_test_p"]
        res["complete_runs_n_families"] = cr["n_families_defined"]
        inf_rows.append({**spec, **res, **classify(spec, index, SPEC_KEYS)})
    return h, pd.DataFrame(inf_rows)


def families_without_estimates(inference: pd.DataFrame, families: pd.DataFrame,
                               planned: pd.DataFrame) -> pd.DataFrame:
    """Add the experiment's planned families that have no estimate of a specification, with
    the reason (ADR-017 F7). ``planned``: per planned dataset, its family and effective d
    (NaN without an available run)."""
    present = (families.groupby(SPEC_KEYS, sort=False)["family"].agg(set).to_dict()
               if len(families) else {})
    fam_ds = planned.groupby("family")["d"].apply(list).to_dict()
    planned_fams = sorted(fam_ds)
    cache: dict[tuple, str] = {}
    out = []
    for row in inference[SPEC_KEYS].itertuples(index=False, name=None):
        if row not in cache:
            spec = dict(zip(SPEC_KEYS, row, strict=True))
            tk = split_topk(str(spec["metric"]))
            missing = []
            for f in planned_fams:
                if f in present.get(row, set()):
                    continue
                ds = fam_ds[f]
                if any(not np.isfinite(x) for x in ds):
                    why = "no available run (partial experiment)"
                elif tk is not None and all(tk[1] >= x for x in ds):
                    why = "k_ineligible: k >= d for every dataset"
                else:
                    why = "no run-level estimate"
                missing.append(f"{f} ({why})")
            cache[row] = "; ".join(missing)
        out.append(cache[row])
    return inference.assign(n_families_experiment=len(planned_fams),
                            families_without_estimates=out)


def hypothesis_index() -> dict[tuple, tuple[str, str]]:
    """Specification tuple (SPEC_KEYS order) -> (hypothesis family, hypothesis label)."""
    return {tuple(h["spec"][k] for k in SPEC_KEYS): (h["family"], h["hypothesis"])
            for h in hypothesis_specs() if h["spec"] is not None}


def hypotheses_table(inference: pd.DataFrame, cfg: AnalysisConfig,
                     complete: bool = True) -> pd.DataFrame:
    """Hypotheses with Holm (confirmatory) and BY/BH (secondary) adjustment.

    For a partial experiment nothing is rejected, statuses say so and no row is reportable as
    confirmatory (raw p-values are kept for diagnostics).
    """
    rows = []
    for h in hypothesis_specs():
        rec = {"family": h["family"], "hypothesis": h["hypothesis"]}
        if h["spec"] is None:
            rec.update(status=h["pending"], p_raw=np.nan, n_families_defined=0,
                       mean=np.nan, median=np.nan)
        else:
            q = inference
            for k, v in h["spec"].items():
                q = q[q[k] == v]
            if len(q) != 1:
                rec.update(status="untestable: estimand not available", p_raw=np.nan,
                           n_families_defined=0, mean=np.nan, median=np.nan)
            else:
                row = q.iloc[0]
                rec.update(status=row["sign_test_status"], p_raw=row["sign_test_p"],
                           n_families_defined=row["n_families_defined"], mean=row["mean"],
                           median=row["median"], n_positive=row["n_positive"],
                           n_negative=row["n_negative"], min_attainable_p=row["sign_test_min_p"])
        rows.append(rec)
    df = pd.DataFrame(rows)
    out = []
    for fam, g in df.groupby("family", sort=False):
        p = [None if not np.isfinite(v) else v for v in g["p_raw"]]
        methods = ("holm",) if fam == "primary" else ("by", "bh")
        g = g.copy()
        for meth in methods:
            a = adjust(p, meth)
            g[f"p_adjusted_{meth}"] = a["adjusted"]
            g["p_placeholder_used"] = a["placeholder"]
        level = cfg.alpha if fam == "primary" else cfg.q
        main = "p_adjusted_holm" if fam == "primary" else "p_adjusted_by"
        g["correction"] = "Holm" if fam == "primary" else "Benjamini-Yekutieli (BH sensitivity)"
        g["reject"] = np.where(g["p_placeholder_used"], None, g[main] <= level)
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    if complete:
        df["reportable_as_confirmatory"] = ((df["family"] == "primary")
                                            & ~df["status"].str.startswith("pending"))
    else:
        df["reject"] = None
        df["status"] = "partial experiment: not confirmatory: " + df["status"]
        df["reportable_as_confirmatory"] = False
    return df


# --------------------------------------------------------------------------- stage

# Per-run tables (name in the per-run artifact -> file name in the combined artifact).
STREAMED = {"instance": "instance_agreement", "state": "state_agreement",
            "pairs": "state_pair_means", "het": "state_heterogeneity", "local": "state_local",
            "correctness": "correctness", "bands": "confidence_bands", "coverage": "coverage",
            "exclusions": "exclusions", "lcoverage": "labelled_coverage",
            "probbins": "probability_bins"}
RUN_TABLES = (*STREAMED, "runs")
ROW_GROUP_ROWS = 65_536


def units_record(units: pd.DataFrame, manifest: str | None = None) -> dict[str, Any]:
    """Provenance of the dataset -> family (and origin) mapping; part of the analysis ID."""
    recs = (units[["dataset_key", "family", "origin"]].sort_values("dataset_key")
            .astype(object).where(units.notna(), None).to_dict(orient="records"))
    return {"manifest": manifest, "mapping": recs}


def analysis_run_id_for(r: Any, config: AnalysisConfig) -> str:
    """Per (run, target) analysis artifact; depends on the agreement, the evaluation and the
    ten vector-diagnostics artifacts (numerical flags and vector statuses)."""
    return make_id("anrun", {"stage_version": ANALYSIS_RUN_STAGE_VERSION, "config": config,
                             "protocol": protocol_record(), "target": r.target,
                             "run_id": r.run_id},
                   [r.agreement_id, r.evaluation_id, *r.vector_diagnostics_ids])


def _check_protocol() -> str | None:
    sha = protocol_file_sha256()
    if sha is not None and sha != protocol_record()["sap_sha256"]:
        raise RuntimeError("docs/analysis-protocol.md differs from the frozen SAP v2.0")
    return sha


def materialize_analysis_run(store: ArtifactStore, r: Any, config: AnalysisConfig) -> str:
    """Per-run analysis tables of one (run, target); see ``_run_analysis``."""
    for stage_ids, stage in (([r.agreement_id], AGR_STAGE), ([r.evaluation_id], EVAL_STAGE),
                             (list(r.vector_diagnostics_ids), VD_STAGE)):
        missing = [i for i in stage_ids if not store.is_complete(stage, i)]
        if missing:
            raise ValueError(f"{stage} artifact missing for {r.run_id}: {missing[:2]}")
    rid = analysis_run_id_for(r, config)

    def writer(out: Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        _check_protocol()
        check = verify_run_inputs(store, r)  # exact keys; raises before any computation
        res = _run_analysis(store, r, config, r.target)
        res["runs"] = res["runs"].assign(condition_id=check["condition_id"])
        for name in RUN_TABLES:
            write_parquet(res[name].reset_index(drop=True), out / f"{name}.parquet")
        write_json({"run_id": r.run_id, "target": r.target, "dataset_key": r.dataset_key,
                    "model": r.model, "seed": int(r.seed),
                    "condition_id": check["condition_id"], "agreement_id": r.agreement_id,
                    "evaluation_id": r.evaluation_id,
                    "vector_diagnostics_ids": list(r.vector_diagnostics_ids),
                    "labelled": res["labelled"], "inputs_check": check,
                    "protocol": protocol_record()}, out / "analysis_run.json")
        return {"runtime_s": round(time.perf_counter() - t0, 3),
                "complete": check["complete"]}

    store.get_or_create(ANALYSIS_RUN_STAGE, rid, writer,
                        config={"stage_version": ANALYSIS_RUN_STAGE_VERSION, "config": config,
                                "protocol": protocol_record(), "target": r.target,
                                "run_id": r.run_id},
                        parents=[r.agreement_id, r.evaluation_id, *r.vector_diagnostics_ids])
    return rid


def _empty_frame(schema: Any) -> pd.DataFrame:
    return schema.empty_table().to_pandas()


def stream_concat(paths: list[Path], out: Path, chunk: int = 8,
                  extra: dict[str, Any] | None = None,
                  metadata: dict[str, str] | None = None) -> int:
    """Concatenate parquet tables into ``out`` without holding them all in memory.

    Equivalent to writing ``pd.concat`` of all tables (as the monolithic analysis did):
    column order and pandas dtypes come from the concatenation of the per-part (empty)
    schemas; the parquet types are the unification of the types inferred for each aligned
    part (first pass), matching inference over the whole column. The second pass appends
    chunks of ``chunk`` parts as row groups. Reads one part (or chunk) at a time.
    ``extra`` appends constant columns (provenance); ``metadata`` is the file's schema
    metadata. Returns the number of rows written.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from farel.storage.io import PARQUET_COMPRESSION

    schemas = [pq.read_schema(str(p)) for p in paths]
    nonempty = [i for i, sc in enumerate(schemas) if len(sc.names)]
    extra = extra or {}
    if not nonempty:
        write_parquet(pd.DataFrame({k: pd.Series([], dtype=type(v) if not isinstance(v, str)
                                                 else "str") for k, v in extra.items()}),
                      out, metadata=metadata)
        return 0
    template = pd.concat([_empty_frame(schemas[i]) for i in nonempty], ignore_index=True)
    cols, dtypes = list(template.columns), template.dtypes.to_dict()

    def aligned(frames: list[pd.DataFrame]) -> pd.DataFrame:
        df = pd.concat([template, *frames], ignore_index=True)[cols].astype(dtypes)
        return df.assign(**extra) if extra else df

    inferred = [pa.Schema.from_pandas(aligned([read_parquet(paths[i])]),
                                      preserve_index=False).remove_metadata()
                for i in nonempty]
    schema = pa.unify_schemas(inferred, promote_options="permissive")
    if metadata:
        schema = schema.with_metadata(metadata)
    n = 0
    buffer: list[Any] = []
    buffered = 0
    with pq.ParquetWriter(str(out), schema, compression=PARQUET_COMPRESSION,
                          write_statistics=True) as w:
        for s in range(0, len(nonempty), max(1, chunk)):
            df = aligned([read_parquet(paths[i]) for i in nonempty[s:s + chunk]])
            n += len(df)
            buffer.append(pa.Table.from_pandas(df, preserve_index=False)
                          .replace_schema_metadata(None).cast(schema.remove_metadata())
                          .replace_schema_metadata(schema.metadata))
            buffered += len(df)
            # Fixed-size row groups: the file layout depends only on the rows, never on
            # ``chunk``, so the bytes (and SHA-256) are independent of the chunk size.
            while buffered >= ROW_GROUP_ROWS:
                t = pa.concat_tables(buffer)
                w.write_table(t.slice(0, ROW_GROUP_ROWS))
                buffer, buffered = [t.slice(ROW_GROUP_ROWS)], len(t) - ROW_GROUP_ROWS
        if buffered or n == 0:
            w.write_table(pa.concat_tables(buffer) if buffer else schema.empty_table())
    return n


def analysis_id_for(run_ids: list[str], config: AnalysisConfig, units: dict[str, Any],
                    completeness: dict[str, Any]) -> str:
    return make_id("analysis", {"stage_version": ANALYSIS_STAGE_VERSION, "config": config,
                                "protocol": protocol_record(), "units": units,
                                "completeness": completeness}, sorted(run_ids))


def run_analysis(store: ArtifactStore, rows: pd.DataFrame, config: AnalysisConfig,
                 units: pd.DataFrame, planned: pd.DataFrame, allow_partial: bool = False,
                 chunk: int = 8, units_manifest: str | None = None) -> str:
    """Apply SAP v2.0 to the runs in ``rows`` (one row per run and target).

    Per-run tables are computed (or reused) as ``analysis_runs`` artifacts and streamed into
    the combined artifact; only run-level estimates and family summaries are held in memory.
    ``planned`` lists every unit (dataset_key, model, condition_id, seed, target) the
    experiment requires (``farel.analysis.inputs``). Duplicated, unplanned or mismatched
    inputs are errors; if planned units are missing the analysis refuses to run unless
    ``allow_partial``, in which case it is recorded and identified as partial, never rejects
    and is not reportable as confirmatory.
    """
    rows = rows.sort_values(["target", "run_id"]).reset_index(drop=True)
    if rows.duplicated(["run_id", "target"]).any():
        raise InputError("duplicated (run, target) rows")
    for a in rows.agreement_id:
        if not store.is_complete(AGR_STAGE, a):
            raise ValueError(f"agreement artifact missing: {a}")
    check_units(units, set(rows["dataset_key"]))
    sha = _check_protocol()
    run_ids = [materialize_analysis_run(store, r, config) for r in rows.itertuples()]
    run_meta = [read_json(store.path(ANALYSIS_RUN_STAGE, i) / "analysis_run.json")
                for i in run_ids]
    available = pd.DataFrame([{k: m[k] for k in ("dataset_key", "model", "condition_id",
                                                  "seed", "target", "run_id")}
                              for m in run_meta])
    completeness = completeness_record(planned, available)
    if not completeness["complete"] and not allow_partial:
        raise ValueError(f"incomplete experiment: {completeness['n_missing']} of "
                         f"{completeness['n_planned']} planned units missing; pass "
                         f"allow_partial to analyse it as a partial experiment")
    urec = units_record(units, units_manifest)
    aid = analysis_id_for(run_ids, config, urec, completeness)
    complete = bool(completeness["complete"])
    prov = {"analysis_id": aid, "experiment_complete": complete,
            "sap_version": protocol_record()["sap_version"]}
    meta = {"farel.analysis_id": aid, "farel.experiment_complete": str(complete).lower(),
            "farel.sap_version": str(prov["sap_version"]),
            "farel.status": "complete" if complete else "PARTIAL: not confirmatory"}

    def writer(out: Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        dirs = [store.path(ANALYSIS_RUN_STAGE, i) for i in run_ids]
        for name, fname in STREAMED.items():
            stream_concat([d / f"{name}.parquet" for d in dirs], out / f"{fname}.parquet",
                          chunk, extra=prov, metadata=meta)
        comparisons, local_comparisons = [], []
        index_of = {(m["run_id"], m["target"]): k for k, m in enumerate(run_meta)}
        for (run_id, target), k in index_of.items():
            if target == "probability" and (run_id, "logit") in index_of:
                lg = {"instance": read_parquet(dirs[index_of[(run_id, "logit")]]
                                               / "instance.parquet")}
                pr = {"instance": read_parquet(dirs[k] / "instance.parquet"),
                      "labelled": {lab: run_meta[k]["labelled"][lab] for lab in LABELS}}
                comparisons.append(_target_comparison(lg, pr, run_id,
                                                      config.min_instances_state))
                ev = _eval_inputs(store, run_meta[k]["evaluation_id"])
                local_comparisons.append(_target_comparison_local(
                    lg["instance"], pr["instance"], ev["instances"], run_id,
                    pr["labelled"]["primary"], config))
        run_est = pd.concat([read_parquet(d / "runs.parquet") for d in dirs],
                            ignore_index=True).merge(units, on="dataset_key", how="left",
                                                     validate="many_to_one")
        if run_est["family"].isna().any():
            raise ValueError("datasets missing from the units manifest")
        # one estimate per run and estimand; one condition per model kind (no silent pooling)
        for key in ([*SPEC_KEYS, "dataset_key", "condition_id", "seed", "run_id"],
                    [*SPEC_KEYS, "dataset_key", "seed"]):
            if run_est.duplicated(key).any():
                raise InputError(f"duplicated run-level estimates on {key}")
        run_est["perfect"] = run_est["perfect"].astype(bool)
        index = hypothesis_index()
        cls = pd.DataFrame([classify(dict(zip(SPEC_KEYS, k, strict=True)), index, SPEC_KEYS)
                            for k in run_est[SPEC_KEYS].itertuples(index=False, name=None)])
        run_est = pd.concat([run_est.reset_index(drop=True), cls], axis=1)
        h, inference = family_level(run_est, config)
        hyp = hypotheses_table(inference, config, complete)
        # matched-dataset comparison of k (SAP §3.1): population from the configured k and
        # the effective feature counts recorded by the agreement stage
        agreements = []
        for r in rows.itertuples():
            am = load_agreement_meta(store, r.agreement_id)
            agreements.append({"dataset_key": r.dataset_key, "n_features": am["n_features"],
                               "ks": am["config"]["ks"], "k_eligible": am["k_eligible"]})
        population, ks = matched_population(planned["dataset_key"], units, agreements)
        # families of the experiment without any estimate of a specification (ADR-017 F7)
        inference = families_without_estimates(
            inference, h["families"], population.set_index("dataset_key")[["family", "d"]])
        # probability-bin summaries (ADR-017 F3): per state, then run -> dataset -> family
        info = pd.DataFrame([{k: m[k] for k in ("run_id", "target", "dataset_key", "model",
                                                "seed")} for m in run_meta])
        pbins = pd.concat([read_parquet(d / "probbins.parquet") for d in dirs],
                          ignore_index=True)
        pb_est = (probability_bin_estimates(pbins).merge(info, on=["run_id", "target"],
                                                         validate="many_to_one")
                  .merge(units, on="dataset_key", how="left", validate="many_to_one")
                  if len(pbins) else pd.DataFrame())
        if len(pb_est):
            pb_h = hierarchy(pb_est, SPEC_KEYS, "value", correlation=False)
            pb_sum = probability_bin_summary(pb_est, pb_h, SPEC_KEYS)
            pb_sum = pd.concat([pb_sum, pd.DataFrame(
                [classify(dict(zip(SPEC_KEYS, k, strict=True)), hypothesis_index(), SPEC_KEYS)
                 for k in pb_sum[SPEC_KEYS].itertuples(index=False, name=None)])], axis=1)
            pb_hier = pd.concat([pb_h["datasets"].assign(level="dataset"),
                                 pb_h["families"].assign(level="family")], ignore_index=True)
        else:
            pb_sum, pb_hier = pd.DataFrame(), pd.DataFrame()
        km = k_matched_analysis(run_est, population, ks, inference, SPEC_KEYS,
                                NON_CORRELATION, config.fisher_clip)
        comparison = pd.concat(comparisons, ignore_index=True) if comparisons else pd.DataFrame()
        local_cmp = (pd.concat(local_comparisons, ignore_index=True) if local_comparisons
                     else pd.DataFrame())
        files = {"run_estimates": run_est, "target_comparison": comparison,
                 "target_comparison_local": local_cmp,
                 "dataset_estimates": h["datasets"], "family_estimates": h["families"],
                 "family_inference": inference, "hypotheses": hyp,
                 "k_matched_population": km["population"],
                 "k_matched_dataset_estimates": km["datasets"],
                 "k_matched_family_estimates": km["families"],
                 "k_matched_summary": km["summary"],
                 "probability_bin_summary": pb_sum,
                 "probability_bin_hierarchy": pb_hier}
        for name, df in files.items():
            write_parquet(df.reset_index(drop=True).assign(**prov), out / f"{name}.parquet",
                          metadata=meta)
        write_json({"config": config, "protocol": protocol_record(),
                    "protocol_file_sha256_at_run": sha, "units": urec,
                    "completeness": completeness, "analysis_run_ids": run_ids,
                    "runs": rows[["dataset_key", "model", "seed", "run_id", "target",
                                  "agreement_id", "evaluation_id"]].to_dict(orient="records"),
                    "notes": [
                        "SAP v2.0 (frozen). Confirmatory: H1, H2, H3a, H3b (MLP, FA@3, logit, "
                        "45-pair mean, complete case, exact sign test across families, Holm).",
                        "p = 1 is a computational placeholder only (untestable or pending); "
                        "the raw p stays undefined (p_raw NaN) and reject is None.",
                        "Logistic regression results are exploratory (separate reference).",
                        "Analysis classes follow SAP v2.0 §9.4 (classes.py); only the "
                        "hypotheses table carries confirmatory (Holm) and secondary (BY) "
                        "inference; other family-level p-values are descriptive.",
                        "Probability-target results: matched labelled checkpoints only; not "
                        "extrapolated to the trajectory.",
                        "PARTIAL EXPERIMENT: planned runs or inputs are missing (see "
                        "completeness); not a complete analysis." if not completeness["complete"]
                        else "Complete: every planned (dataset, model, seed, target) present.",
                        "Pilot analyses are implementation validation, not confirmatory.",
                        "k matched-dataset comparison (SAP §3.1): datasets eligible for every "
                        f"configured k ({', '.join(map(str, ks))}); sensitivity, descriptive, "
                        "no tests; the all-eligible analyses are unchanged."]},
                   out / "analysis.json")
        return {"n_runs": len(rows), "n_estimands": len(inference),
                "complete": completeness["complete"],
                "runtime_s": round(time.perf_counter() - t0, 3)}

    store.get_or_create(ANALYSIS_STAGE, aid, writer,
                        config={"stage_version": ANALYSIS_STAGE_VERSION, "config": config,
                                "protocol": protocol_record(), "units": urec,
                                "completeness": completeness},
                        parents=sorted(run_ids))
    return aid


def load_analysis_table(store: ArtifactStore, analysis_id: str, name: str) -> pd.DataFrame:
    return read_parquet(store.path(ANALYSIS_STAGE, analysis_id) / f"{name}.parquet")


def load_analysis_meta(store: ArtifactStore, analysis_id: str) -> dict[str, Any]:
    return read_json(store.path(ANALYSIS_STAGE, analysis_id) / "analysis.json")
