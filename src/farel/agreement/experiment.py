"""Experiment-level agreement driver and diagnostic reports (M6).

Never trains and never computes attributions: the attribution artifacts of M5 must exist.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from farel.agreement.pairs import METHODS
from farel.agreement.stage import (
    AGR_STAGE,
    agreement_id_for,
    load_vector_diagnostics,
    materialize_agreements,
    materialize_vector_diagnostics,
)
from farel.agreement.vectors import STATUS_NAMES
from farel.attribution.experiment import labelled_steps
from farel.attribution.stage import ATTR_STAGE, attribution_id_for, background_id_for
from farel.data.feature_types import FeatureOverrides
from farel.data.rules import DatasetRules
from farel.evaluation.stage import EVAL_STAGE, evaluation_id_for, load_evaluation_table
from farel.models.experiment import ExperimentConfig, select_experiment
from farel.models.schedule import attribution_steps
from farel.models.selection import load_selection
from farel.models.training import load_run_info
from farel.storage import ArtifactStore

CONFIDENCE_BINS = (0.0, 1.0, 2.0, 5.0, 10.0, 36.74, 745.0, np.inf)


def experiment_runs(cfg: ExperimentConfig, store: ArtifactStore, cache: Path,
                    overrides: FeatureOverrides, rules: DatasetRules) -> pd.DataFrame:
    """The experiment's runs with their evaluation IDs (evaluations must already exist)."""
    runs = select_experiment(cfg, store, cache, overrides, rules)
    ev = [evaluation_id_for(r.run_id, r.eval_set_id, r.selection_id, cfg.evaluation)
          for r in runs.itertuples()]
    missing = [e for e in ev if not store.is_complete(EVAL_STAGE, e)]
    if missing:
        raise ValueError(f"{len(missing)} evaluations missing (run `farel evaluate run`)")
    return runs.assign(evaluation_id=ev)


def run_attribution_ids(cfg: ExperimentConfig, store: ArtifactStore, run, target: str,
                        labelled_only: bool) -> list[str]:
    """IDs of the ten existing attribution artifacts of a run (``pairs.METHODS`` order)."""
    settings = cfg.attribution.model_copy(update={"target": target})
    info = load_run_info(store, run.run_id)
    sel = load_selection(store, run.selection_id)
    steps = (labelled_steps(store, run.run_id, run.selection_id) if labelled_only else
             list(attribution_steps(cfg.attribution_checkpoints, info["checkpoint_steps"],
                                    sel["primary"]["step"])))
    bg = background_id_for(run.prepared_id, cfg.attribution.background)
    by_method = {s.method: s for s in settings.methods}
    if set(by_method) != set(METHODS):
        raise ValueError("the experiment must configure exactly the ten approved methods")
    ids = [attribution_id_for(run.run_id, run.eval_set_id, bg, by_method[m], settings, steps)
           for m in METHODS]
    missing = [a for a in ids if not store.is_complete(ATTR_STAGE, a)]
    if missing:
        raise ValueError(f"{run.run_id}: {len(missing)} attribution artifacts missing "
                         f"(target {target}); M6 never computes attributions")
    return ids


def agreement_experiment(cfg: ExperimentConfig, store: ArtifactStore, cache: Path,
                         overrides: FeatureOverrides, rules: DatasetRules,
                         target: str = "logit", labelled_only: bool = False,
                         progress: Callable[[str], None] | None = None) -> pd.DataFrame:
    """Vector diagnostics and pairwise agreement for every run of the experiment."""
    log = progress or (lambda _m: None)
    runs = experiment_runs(cfg, store, cache, overrides, rules)
    rows = []
    for r in runs.itertuples():
        attr_ids = run_attribution_ids(cfg, store, r, target, labelled_only)
        vd_ids = [materialize_vector_diagnostics(store, a, cfg.agreement) for a in attr_ids]
        aid = agreement_id_for(attr_ids, cfg.agreement)
        existed = store.is_complete(AGR_STAGE, aid)
        materialize_agreements(store, attr_ids, cfg.agreement)
        log(f"{'reused ' if existed else 'created'} {aid} ({r.run_id}, {target})")
        rows.append({"dataset_key": r.dataset_key, "model": r.model, "seed": r.seed,
                     "run_id": r.run_id, "split_id": r.split_id, "eval_set_id": r.eval_set_id,
                     "selection_id": r.selection_id, "evaluation_id": r.evaluation_id,
                     "target": target, "agreement_id": aid, "created": not existed,
                     "vector_diagnostics_ids": vd_ids})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- reports


def confidence_bin(abs_logit: np.ndarray) -> pd.Categorical:
    edges = CONFIDENCE_BINS
    labels = [f"[{a:g},{b:g})" for a, b in itertools.pairwise(edges)]
    return pd.cut(abs_logit, bins=list(edges), right=False, labels=labels)


def vector_table(store: ArtifactStore, rows: pd.DataFrame) -> pd.DataFrame:
    """All vector diagnostics of the experiment joined with instance and regime information."""
    parts = []
    for r in rows.itertuples():
        inst = load_evaluation_table(store, r.evaluation_id, "instances")[
            ["_instance_id", "step", "y", "logit", "abs_logit", "correct_p0_5"]]
        reg = load_evaluation_table(store, r.evaluation_id, "checkpoints")[["step", "regime"]]
        for method, vd in zip(METHODS, r.vector_diagnostics_ids, strict=True):
            dg = load_vector_diagnostics(store, vd)
            dg = dg.merge(inst, on=["step", "_instance_id"], how="left", validate="1:1")
            dg = dg.merge(reg, on="step", how="left", validate="m:1")
            dg = dg.assign(dataset_key=r.dataset_key, model=r.model, seed=r.seed,
                           run_id=r.run_id, method=method, target=r.target)
            parts.append(dg)
    df = pd.concat(parts, ignore_index=True)
    df["status_name"] = df["vector_status"].map(STATUS_NAMES)
    df["confidence_bin"] = confidence_bin(df["abs_logit"].to_numpy())
    df["predicted_class"] = (df["logit"] >= 0).astype(np.int8)
    return df


GROUPINGS = ("method", "dataset_key", "model", "seed", "step", "regime", "target",
             "confidence_bin", "correct_p0_5", "y", "predicted_class")


def degenerate_report(vectors: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Counts and percentages of every vector status (SAP v2.0 §3.3), with denominators.

    ``observations``: instance-checkpoint vectors by each grouping; ``unique_instances``:
    instances with at least one non-valid vector during training, per run and method;
    ``by_method``: the frequency with which each method produces each status.
    """
    statuses = list(STATUS_NAMES.values())
    obs = []
    for g in GROUPINGS:
        ct = (vectors.groupby([g, "status_name"], observed=False).size()
              .unstack(fill_value=0).reindex(columns=statuses, fill_value=0))
        den = ct.sum(axis=1)
        for value, row in ct.iterrows():
            for s in statuses:
                obs.append({"grouping": g, "value": str(value), "status": s,
                            "count": int(row[s]), "denominator": int(den[value]),
                            "percent": 100.0 * row[s] / den[value] if den[value] else np.nan})
    keys = ["dataset_key", "model", "seed", "run_id", "method", "target"]
    v = vectors.assign(degenerate=vectors["vector_status"] != 0)
    uniq = (v.groupby([*keys, "_instance_id"])["degenerate"].any().groupby(keys)
            .agg(n_instances="size", n_affected="sum").reset_index())
    uniq["percent"] = 100.0 * uniq["n_affected"] / uniq["n_instances"]
    any_method = (v.groupby(["dataset_key", "model", "seed", "run_id", "target",
                             "_instance_id"])["degenerate"].any()
                  .groupby(["dataset_key", "model", "seed", "run_id", "target"])
                  .agg(n_instances="size", n_affected="sum").reset_index()
                  .assign(method="any"))
    any_method["percent"] = 100.0 * any_method["n_affected"] / any_method["n_instances"]
    by_method = pd.DataFrame([r for r in obs if r["grouping"] == "method"])
    return {"observations": pd.DataFrame(obs),
            "unique_instances": pd.concat([uniq, any_method], ignore_index=True),
            "by_method": by_method}


QUANTILES = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)


def agreement_summary(store: ArtifactStore, rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Descriptive distributions of the stored pairwise metrics (implementation validation)."""
    from farel.agreement.pairs import pair_table
    from farel.agreement.stage import load_agreement_meta, load_agreements

    dist, per_pair = [], []
    pt = pair_table()
    for r in rows.itertuples():
        meta = load_agreement_meta(store, r.agreement_id)
        pairs = load_agreements(store, r.agreement_id)
        key = {"dataset_key": r.dataset_key, "model": r.model, "seed": r.seed,
               "target": r.target, "n_features": meta["n_features"]}
        for m in meta["metric_columns"]:
            v = pairs[m].to_numpy(dtype=np.float64)
            ok = v[np.isfinite(v)]
            rec = {**key, "metric": m, "n": len(v), "n_undefined": int((~np.isfinite(v)).sum()),
                   "mean": float(ok.mean()) if len(ok) else np.nan,
                   "sd": float(ok.std()) if len(ok) else np.nan}
            rec.update({f"q{int(q * 100):02d}": float(np.quantile(ok, q)) if len(ok) else np.nan
                        for q in QUANTILES})
            dist.append(rec)
        g = pairs.groupby("pair")[[c for c in ("fa_k3", "spearman") if c in pairs]].mean()
        for p, row in g.iterrows():
            per_pair.append({**key, "pair": int(p), "method_a": pt.loc[p, "method_a"],
                             "method_b": pt.loc[p, "method_b"], "cell": pt.loc[p, "cell"],
                             **{f"mean_{c}": float(v) for c, v in row.items()}})
    return {"metric_distributions": pd.DataFrame(dist), "pair_means": pd.DataFrame(per_pair)}


def tie_summary(vectors: pd.DataFrame) -> pd.DataFrame:
    """Vectors with any tie and with a tie group crossing the top-k boundary."""
    cols = [c for c in vectors.columns if c.startswith("tie_crosses_k")]
    g = vectors.assign(any_tie=vectors["n_unique_magnitudes"] < vectors["n_features"])
    agg = {"n_vectors": ("any_tie", "size"), "n_any_tie": ("any_tie", "sum"),
           **{f"n_{c}": (c, "sum") for c in cols}}
    return (g.groupby(["target", "model", "dataset_key", "method"], observed=True)
            .agg(**agg).reset_index())
