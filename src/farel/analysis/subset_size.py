"""Stage ``subset_size`` (M8, ADR-016): conditional subsampling stability of the existing
estimates relative to the evaluation subset.

For one (run, logit target), every estimate is recomputed on nested subsamples of the run's
evaluation subset (n_eval = min(n_test, 500) instances, all already attributed):

* replicate b = 0: the canonical ``eval_order.parquet`` prefix sequence (kept separate);
* replicates b = 1..B: one class-stratified random ordering per replicate
  (``stratified_order``), seeded by ``derive_seed(seed, "subset-size", eval_set_id, b)``,
  so identical (eval_set_id, b) give identical IDs for every comparable run, method, metric
  and checkpoint; size n uses the first n IDs (nested across sizes).

Estimands (SAP definitions, unchanged): complete-case model-state agreement at every
checkpoint; the H1-type r_S with full-test ROC-AUC over the 29 post-initialisation
checkpoints and, as a sensitivity, with the explanation-subset ROC-AUC recomputed on the
subsample; the H3a/H3b-type class-size-weighted within-class r_S at the primary checkpoint;
correct-versus-incorrect eligibility counts. Computations mask the per-run instance table in
its stored order, so the n_eval endpoint reproduces the existing analysis exactly; this is
verified and a mismatch is an error.

This describes stability *conditional on the existing subset*: not population precision,
and it cannot show that N = 500 is sufficient. No inference.

Files::

    orderings.parquet    b, rank, _instance_id  (b = 0 canonical; 1..B random)
    replicates.parquet   metric, estimand, n, b, value, status, n_used
    states.parquet       metric, n, b, step, mean, n_eligible, status (model states)
    correctness.parquet  metric, n, b, class, n_correct, n_incorrect, eligible, coverage
    summary.parquet      per (metric, estimand, n[, step]): reference, canonical deviation,
                         random-replicate deviations (signed and absolute), defined counts,
                         eligibility, overlap fraction, near-zero flag
    subset_size.json     configuration, sizes, endpoint verification, provenance
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from farel.analysis.estimands import class_adjusted, correctness_contrasts, correlation
from farel.analysis.protocol import protocol_record
from farel.analysis.specs import AnalysisConfig, SubsetSizeConfig
from farel.data.eval_subset import stratified_order
from farel.data.pipeline import ID_COL, STAGE_EVAL, Y_COL
from farel.evaluation.metrics import roc_auc_delong
from farel.evaluation.stage import load_evaluation_table
from farel.ids import make_id
from farel.seeding import derive_seed
from farel.storage import ArtifactStore, read_json, read_parquet, write_json, write_parquet

SUBSET_STAGE, SUBSET_STAGE_VERSION = "subset_size", 1
ESTIMANDS = ("h1_full_auc", "h1_subset_auc", "h3a", "h3b")
PREDICTOR = {"h3a": "abs_logit", "h3b": "true_class_logit"}


def subset_size_id_for(analysis_run_id: str, evaluation_id: str, eval_set_id: str,
                       config: SubsetSizeConfig, analysis: AnalysisConfig) -> str:
    return make_id("subset", {"stage_version": SUBSET_STAGE_VERSION, "config": config,
                              "analysis": analysis, "protocol": protocol_record()},
                   [analysis_run_id, evaluation_id, eval_set_id])


def effective_sizes(grid: tuple[int, ...], n_eval: int) -> list[int]:
    """Grid capped at n_eval and deduplicated; n_eval is always the endpoint."""
    return sorted({min(int(n), n_eval) for n in grid} | {n_eval})


def orderings(store: ArtifactStore, eval_set_id: str, config: SubsetSizeConfig) -> pd.DataFrame:
    """b = 0: canonical prefix order of the subset; b = 1..B: stratified random orders."""
    path = store.path(STAGE_EVAL, eval_set_id)
    subset = read_parquet(path / "eval_set.parquet")
    ids = subset[ID_COL].to_numpy(np.int64)
    y = subset[Y_COL].to_numpy()
    order = read_parquet(path / "eval_order.parquet").sort_values("rank")
    canonical = order.loc[order[ID_COL].isin(ids), ID_COL].to_numpy(np.int64)
    if len(canonical) != len(ids) or set(canonical) != set(ids):
        raise ValueError(f"{eval_set_id}: the canonical order does not cover the subset")
    frames = [pd.DataFrame({"b": 0, "rank": np.arange(len(ids)), "_instance_id": canonical})]
    for b in range(1, config.replicates + 1):
        rng = np.random.default_rng(derive_seed(config.seed, "subset-size", eval_set_id,
                                                str(b)))
        o = stratified_order(ids, y, rng)
        frames.append(pd.DataFrame({"b": b, "rank": np.arange(len(o)), "_instance_id": o}))
    return pd.concat(frames, ignore_index=True)


def _state(values: np.ndarray, min_n: int) -> tuple[float, int, str]:
    """Same computation as ``aggregation._state_row`` (complete case, >= min_n)."""
    ok = np.isfinite(values)
    n = int(ok.sum())
    if n >= min_n:
        return float(values[ok].mean()), n, "ok"
    return np.nan, n, f"undefined: n_instances < {min_n}"


def _per_run(store: ArtifactStore, row: Any, eval_set_id: str, cfg: SubsetSizeConfig,
             an: AnalysisConfig) -> dict[str, pd.DataFrame]:
    from farel.analysis.stage import ANALYSIS_RUN_STAGE, _eval_inputs

    run_dir = store.path(ANALYSIS_RUN_STAGE, row.analysis_run_id)
    inst = read_parquet(run_dir / "instance.parquet")
    ev = _eval_inputs(store, row.evaluation_id)
    primary = ev["labelled"]["primary"]
    steps = sorted(int(s) for s in inst["step"].unique())
    post = [s for s in steps if s >= 1]
    by_step = {s: inst[inst["step"] == s] for s in steps}
    ids0 = by_step[steps[0]]["_instance_id"].to_numpy()
    for s in steps:  # one instance order shared by every checkpoint
        if not np.array_equal(by_step[s]["_instance_id"].to_numpy(), ids0):
            raise ValueError(f"{row.run_id}: instance order differs across checkpoints")
    pos = {int(i): k for k, i in enumerate(ids0)}
    perf = ev["perf"].set_index("step")
    full_auc = perf.loc[post, "roc_auc_test"].to_numpy()
    evi = load_evaluation_table(store, row.evaluation_id, "instances")
    z_by_step = {}
    for s in post:  # logits and labels aligned with ids0 (same as the evaluation's subset)
        e = evi[evi["step"] == s].set_index("_instance_id").loc[ids0]
        z_by_step[s] = (e["logit"].to_numpy(np.float64), e["y"].to_numpy().astype(np.int8))
    g = inst[inst["step"] == primary].merge(ev["instances"], on=["step", "_instance_id"],
                                            how="left", validate="1:1")
    if not np.array_equal(g["_instance_id"].to_numpy(), ids0):
        raise ValueError(f"{row.run_id}: primary-checkpoint order mismatch")
    y_p = g["y"].to_numpy()
    pred = {k: g[v].to_numpy(dtype=float) for k, v in PREDICTOR.items()}
    correct = g["correct_p0_5"].to_numpy(bool)
    vals = {m: {s: by_step[s][f"{m}__cc"].to_numpy(dtype=float) for s in steps}
            for m in cfg.metrics}
    ords = orderings(store, eval_set_id, cfg)
    n_eval = len(ids0)
    sizes = effective_sizes(cfg.sizes, n_eval)
    rep_rows, state_rows, corr_rows = [], [], []
    for b, o in ords.groupby("b", sort=True):
        seq = np.array([pos[int(i)] for i in o.sort_values("rank")["_instance_id"]])
        for n in sizes:
            mask = np.zeros(n_eval, dtype=bool)
            mask[seq[:n]] = True  # masking keeps the stored order (exact endpoint)
            sub_auc = np.array([roc_auc_delong(z_by_step[s][0][mask],
                                               z_by_step[s][1][mask])[0] for s in post])
            for m in cfg.metrics:
                means = {}
                for s in steps:
                    mean, n_ok, status = _state(vals[m][s][mask], an.min_instances_state)
                    means[s] = mean
                    state_rows.append((m, n, int(b), s, mean, n_ok, status))
                agr = np.array([means[s] for s in post])
                for est, perf_vals in (("h1_full_auc", full_auc), ("h1_subset_auc", sub_auc)):
                    r = correlation(perf_vals, agr, "spearman", an.min_checkpoints)
                    rep_rows.append((m, est, n, int(b), r["r"], r["status"], r["n"]))
                a = vals[m][primary][mask]
                for est in ("h3a", "h3b"):
                    e = next(x for x in class_adjusted(a, pred[est][mask], y_p[mask],
                                                       an.min_class)
                             if x["estimator"] == "class_weighted")
                    rep_rows.append((m, est, n, int(b), e["r"], e["status"], e["n"]))
                cc = correctness_contrasts(a, correct[mask], y_p[mask], an.min_subgroup)
                cov = next(x["class_coverage"] for x in cc if x["estimator"] ==
                           "eligible_classes")
                for x in cc:
                    if x["estimator"] in ("class0", "class1"):
                        corr_rows.append((m, n, int(b), int(x["class"]), x["n_correct"],
                                          x["n_incorrect"], bool(x["eligible"]), cov))
    reps = pd.DataFrame(rep_rows, columns=["metric", "estimand", "n", "b", "value", "status",
                                           "n_used"])
    states = pd.DataFrame(state_rows, columns=["metric", "n", "b", "step", "mean",
                                               "n_eligible", "status"])
    corr = pd.DataFrame(corr_rows, columns=["metric", "n", "b", "class", "n_correct",
                                            "n_incorrect", "eligible", "class_coverage"])
    return {"orderings": ords, "replicates": reps, "states": states, "correctness": corr,
            "n_eval": n_eval, "sizes": sizes, "primary": primary}


def verify_endpoint(store: ArtifactStore, row: Any, res: dict[str, Any],
                    an: AnalysisConfig) -> dict[str, Any]:
    """The n_eval endpoint must equal the existing per-run analysis exactly (estimates,
    eligibility and undefined statuses); raises otherwise."""
    from farel.analysis.stage import ANALYSIS_RUN_STAGE

    d = store.path(ANALYSIS_RUN_STAGE, row.analysis_run_id)
    runs, state = read_parquet(d / "runs.parquet"), read_parquet(d / "state.parquet")
    corr = read_parquet(d / "correctness.parquet")
    n_eval = res["n_eval"]
    problems, n_checked = [], 0

    def same(a: float, b: float) -> bool:
        return (np.isnan(a) and np.isnan(b)) or a == b

    reps = res["replicates"]
    ends = reps[(reps.n == n_eval)]
    for m in sorted(set(reps.metric)):
        spec = {"h1_full_auc": ("trajectory", "overall", "spearman", "roc_auc_test", ""),
                "h1_subset_auc": ("trajectory", "overall", "spearman", "roc_auc_subset", ""),
                "h3a": ("local", "", "class_weighted", "", "abs_logit"),
                "h3b": ("local", "", "class_weighted", "", "true_class_logit")}
        for est, (an_, var, estm, perf, pred) in spec.items():
            q = runs[(runs.analysis == an_) & (runs.metric == m)
                     & (runs.policy == "complete_case") & (runs.estimator == estm)]
            q = (q[(q.variant == var) & (q.performance == perf)] if an_ == "trajectory"
                 else q[(q.checkpoint == "primary") & (q.predictor == pred)])
            if len(q) != 1:
                problems.append(f"{m}/{est}: reference row not unique ({len(q)})")
                continue
            ref = q.iloc[0]
            for b, e in ends[(ends.metric == m) & (ends.estimand == est)].groupby("b"):
                e = e.iloc[0]
                n_checked += 1
                if not (same(e.value, ref.value) and e.status == ref.status
                        and int(e.n_used) == int(ref.n)):
                    problems.append(f"{m}/{est}/b={b}: {e.value} {e.status} {e.n_used} != "
                                    f"{ref.value} {ref.status} {ref.n}")
        st = state[(state.metric == m) & (state.policy == "complete_case")].set_index("step")
        es = res["states"][(res["states"].metric == m) & (res["states"].n == n_eval)]
        for e in es.itertuples():
            n_checked += 1
            r = st.loc[e.step]
            if not (same(e.mean, r["mean"]) and e.status == r["status"]
                    and e.n_eligible == r["n_eligible"]):
                problems.append(f"{m}/state step {e.step}/b={e.b} differs")
        ci = corr[(corr.metric == m) & (corr.step == res["primary"])]
        ec = res["correctness"][(res["correctness"].metric == m)
                                & (res["correctness"].n == n_eval)]
        for e in ec.itertuples():
            n_checked += 1
            r = ci[ci.estimator == f"class{e._4}"].iloc[0]
            cov = ci[ci.estimator == "eligible_classes"].iloc[0]["class_coverage"]
            if not (e.n_correct == r.n_correct and e.n_incorrect == r.n_incorrect
                    and e.eligible == bool(r.eligible) and e.class_coverage == cov):
                problems.append(f"{m}/correctness class {e._4}/b={e.b} differs")
    if problems:
        raise ValueError(f"{row.run_id}: the n_eval endpoint does not reproduce the "
                         f"analysis: {problems[:4]}")
    return {"n_checked": n_checked, "exact": True}


def summarise(res: dict[str, Any], cfg: SubsetSizeConfig) -> pd.DataFrame:
    """Per (metric, estimand, n[, step]): deviations of the random replicates (b >= 1) from
    the n_eval reference, the canonical replicate separately, defined counts, eligibility,
    overlap fraction and the descriptive near-zero flag (never used to exclude)."""
    n_eval = res["n_eval"]
    reps = res["replicates"].rename(columns={"n_used": "n_used"})
    st = res["states"].assign(estimand="state_mean", value=lambda d: d["mean"],
                              n_used=lambda d: d["n_eligible"])
    rows = []
    for (m, est, step), g in pd.concat(
            [reps.assign(step=-1), st[["metric", "estimand", "n", "b", "value", "status",
                                       "n_used", "step"]]]).groupby(
            ["metric", "estimand", "step"], sort=True):
        ref = g[(g.n == n_eval) & (g.b == 0)].iloc[0]
        for n, gn in g.groupby("n", sort=True):
            canon = gn[gn.b == 0].iloc[0]
            rnd = gn[gn.b >= 1]
            ok = rnd[np.isfinite(rnd.value)]
            dev = ok.value.to_numpy() - ref.value
            defined_ref = bool(np.isfinite(ref.value))
            rec = {"metric": m, "estimand": est, "step": int(step), "n": int(n),
                   "n_eval": n_eval, "overlap_fraction": n / n_eval,
                   "reference": ref.value, "reference_status": ref.status,
                   "near_zero_reference": bool(defined_ref and abs(ref.value)
                                               < cfg.near_zero_bound),
                   "canonical_value": canon.value, "canonical_status": canon.status,
                   "canonical_deviation": canon.value - ref.value,
                   "n_replicates": len(rnd), "n_defined": len(ok),
                   "defined_share": len(ok) / len(rnd) if len(rnd) else np.nan,
                   "undefined_reasons": "; ".join(
                       f"{k}: {v}" for k, v in rnd.loc[~np.isfinite(rnd.value), "status"]
                       .value_counts().items()),
                   "n_used_mean": float(rnd.n_used.mean()), "n_used_min": int(rnd.n_used.min())}
            if defined_ref and len(ok):
                ad = np.abs(dev)
                rec.update(dev_median=float(np.median(dev)),
                           dev_p05=float(np.quantile(dev, 0.05)),
                           dev_p95=float(np.quantile(dev, 0.95)),
                           dev_mean=float(dev.mean()), dev_sd=float(dev.std(ddof=1))
                           if len(dev) > 1 else np.nan,
                           absdev_mean=float(ad.mean()), absdev_median=float(np.median(ad)),
                           absdev_p95=float(np.quantile(ad, 0.95)),
                           sign_agreement=float((np.sign(ok.value) == np.sign(ref.value))
                                                .mean()))
            else:
                rec.update(dev_median=np.nan, dev_p05=np.nan, dev_p95=np.nan, dev_mean=np.nan,
                           dev_sd=np.nan, absdev_mean=np.nan, absdev_median=np.nan,
                           absdev_p95=np.nan, sign_agreement=np.nan)
            rows.append(rec)
    return pd.DataFrame(rows)


def materialize_subset_size(store: ArtifactStore, row: Any, eval_set_id: str,
                            cfg: SubsetSizeConfig, an: AnalysisConfig) -> str:
    """``row``: run_id, target (logit), dataset_key, model, seed, analysis_run_id,
    evaluation_id."""
    if row.target != "logit":
        raise ValueError("the subset-size evaluation uses the logit target only (ADR-016)")
    sid = subset_size_id_for(row.analysis_run_id, row.evaluation_id, eval_set_id, cfg, an)

    def writer(out: Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        res = _per_run(store, row, eval_set_id, cfg, an)
        endpoint = verify_endpoint(store, row, res, an)
        summary = summarise(res, cfg)
        for name in ("orderings", "replicates", "states", "correctness"):
            write_parquet(res[name], out / f"{name}.parquet")
        write_parquet(summary, out / "summary.parquet")
        write_json({"run_id": row.run_id, "dataset_key": row.dataset_key, "model": row.model,
                    "seed": int(row.seed), "target": row.target, "eval_set_id": eval_set_id,
                    "analysis_run_id": row.analysis_run_id, "evaluation_id": row.evaluation_id,
                    "n_eval": res["n_eval"], "sizes": res["sizes"],
                    "primary_step": res["primary"], "config": cfg, "analysis": an,
                    "endpoint_verification": endpoint, "protocol": protocol_record(),
                    "notes": ["Conditional subsampling stability relative to the existing "
                              "evaluation subset: not population precision; cannot show that "
                              "N = 500 is sufficient. Pilot description, not inference.",
                              "b = 0 is the canonical prefix and is excluded from the "
                              "replicate summaries; |reference| < near_zero_bound is a "
                              "descriptive flag only."]}, out / "subset_size.json")
        return {"runtime_s": round(time.perf_counter() - t0, 3), "n_eval": res["n_eval"]}

    store.get_or_create(SUBSET_STAGE, sid, writer,
                        config={"stage_version": SUBSET_STAGE_VERSION, "config": cfg,
                                "analysis": an, "protocol": protocol_record()},
                        parents=[row.analysis_run_id, row.evaluation_id, eval_set_id])
    return sid


def load_subset_table(store: ArtifactStore, sid: str, name: str) -> pd.DataFrame:
    return read_parquet(store.path(SUBSET_STAGE, sid) / f"{name}.parquet")


def load_subset_meta(store: ArtifactStore, sid: str) -> dict[str, Any]:
    return read_json(store.path(SUBSET_STAGE, sid) / "subset_size.json")
