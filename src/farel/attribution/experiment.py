"""Experiment-level attribution driver: backgrounds, attributions, stability calibration,
float64 checks and reports. Never trains; never computes between-method agreement."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from farel.attribution.methods import AttributionContext, run_adapter
from farel.attribution.specs import STOCHASTIC
from farel.attribution.stability import calibrate, stability_summary
from farel.attribution.stage import (
    ATTR_STAGE,
    attribute_run,
    float64_check,
    instance_seeds,
    load_background,
    materialize_background,
    subset_inputs,
    target_model,
)
from farel.data.feature_types import FeatureOverrides
from farel.data.pipeline import load_prepared
from farel.data.rules import DatasetRules
from farel.models.experiment import ExperimentConfig, select_experiment
from farel.models.schedule import attribution_steps
from farel.models.selection import load_selection
from farel.models.training import load_run_info
from farel.storage import ArtifactStore


def _runs(cfg: ExperimentConfig, store: ArtifactStore, cache: Path,
          overrides: FeatureOverrides, rules: DatasetRules) -> pd.DataFrame:
    runs = select_experiment(cfg, store, cache, overrides, rules)
    bg = [materialize_background(store, p, cfg.attribution.background) for p in runs.prepared_id]
    return runs.assign(background_id=bg)


def labelled_steps(store: ArtifactStore, run_id: str, selection_id: str) -> list[int]:
    sel = load_selection(store, selection_id)
    final = load_run_info(store, run_id)["checkpoint_steps"][-1]
    return sorted({sel["primary"]["step"], sel["min_val_loss"]["step"],
                   sel["max_val_roc_auc"]["step"], final})


def attribute_experiment(
    cfg: ExperimentConfig,
    store: ArtifactStore,
    cache: Path,
    overrides: FeatureOverrides,
    rules: DatasetRules,
    target: str | None = None,
    labelled_only: bool = False,
    methods: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
    datasets: list[str] | None = None,
) -> pd.DataFrame:
    """Attributions for every run x method; ``labelled_only`` = the four labelled checkpoints.

    ``methods`` / ``datasets`` restrict the work (e.g. to run processes in parallel).
    """
    log = progress or (lambda _m: None)
    settings = cfg.attribution if target is None else cfg.attribution.model_copy(
        update={"target": target})
    runs = _runs(cfg, store, cache, overrides, rules)
    rows = []
    for r in runs.itertuples():
        if datasets and r.dataset_key not in datasets:
            continue
        info = load_run_info(store, r.run_id)
        sel = load_selection(store, r.selection_id)
        steps = (labelled_steps(store, r.run_id, r.selection_id) if labelled_only else
                 list(attribution_steps(cfg.attribution_checkpoints, info["checkpoint_steps"],
                                        sel["primary"]["step"])))
        for spec in settings.methods:
            if methods and spec.method not in methods:
                continue
            # Membership, not a count: other processes may add artifacts concurrently.
            existed = set(store.list_ids(ATTR_STAGE))
            aid = attribute_run(store, r.run_id, r.prepared_id, r.eval_set_id, r.background_id,
                                spec, settings, steps)
            created = aid not in existed
            log(f"{'attributed' if created else 'reused    '} {aid}")
            rows.append({"dataset_key": r.dataset_key, "model": r.model, "seed": r.seed,
                         "run_id": r.run_id, "method": spec.method, "target": settings.target,
                         "n_steps": len(steps), "attribution_id": aid, "created": created})
    return pd.DataFrame(rows)


def stability_check_fn(cfg: ExperimentConfig, store: ArtifactStore, runs: pd.DataFrame):
    """``check(spec)``: per pilot run, primary vs repeat stream at the primary checkpoint."""
    settings = cfg.attribution

    def check(spec: Any) -> list[dict[str, Any]]:
        out = []
        for r in runs.itertuples():
            split_id = store.marker("prepared", r.prepared_id)["parents"][1]
            _, subset, X, train_X = subset_inputs(store, r.prepared_id, r.eval_set_id)
            step = load_selection(store, r.selection_id)["primary"]["step"]
            ctx = AttributionContext(model=target_model(store, r.run_id, step, settings.target),
                                     background=load_background(store, r.background_id),
                                     reference=np.zeros(X.shape[1]), train_X=train_X)
            a = run_adapter(spec, ctx, X, instance_seeds(settings, split_id, spec.method,
                                                         subset, "primary")).attributions
            b = run_adapter(spec, ctx, X, instance_seeds(settings, split_id, spec.method,
                                                         subset, "repeat")).attributions
            s = stability_summary(a, b, settings.stability.threshold)
            out.append({"dataset_key": r.dataset_key, "model": r.model, "seed": r.seed,
                        "step": step, **s})
        return out

    return check


def calibrate_budgets(cfg: ExperimentConfig, store: ArtifactStore, cache: Path,
                      overrides: FeatureOverrides, rules: DatasetRules,
                      progress: Callable[[str], None] | None = None) -> list[dict[str, Any]]:
    """Pre-registered escalation protocol for the four stochastic methods (ADR-013)."""
    log = progress or (lambda _m: None)
    runs = _runs(cfg, store, cache, overrides, rules)
    check = stability_check_fn(cfg, store, runs)
    results = []
    for spec in cfg.attribution.methods:
        if spec.method not in STOCHASTIC:
            continue
        res = calibrate(spec, cfg.attribution.stability, check)
        log(f"{spec.method}: converged={res['converged']} at level {len(res['levels']) - 1}")
        results.append(res)
    return results


def float64_checks(cfg: ExperimentConfig, store: ArtifactStore, cache: Path,
                   overrides: FeatureOverrides, rules: DatasetRules) -> pd.DataFrame:
    """Float64 conversion vs stored float32 logits for every run and stored checkpoint."""
    runs = select_experiment(cfg, store, cache, overrides, rules)
    rows = []
    for r in runs.itertuples():
        data = load_prepared(store, r.prepared_id)
        for step in load_run_info(store, r.run_id)["checkpoint_steps"]:
            rows.append({"dataset_key": r.dataset_key, "model": r.model, "seed": r.seed,
                         **float64_check(store, r.run_id, step, data.X, data.instance_id,
                                         cfg.attribution.float64_tolerance)})
    return pd.DataFrame(rows)


def attribution_report(store: ArtifactStore, rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    from farel.attribution.stage import load_attribution_meta
    from farel.storage import read_parquet

    summ, diag_rows = [], []
    for r in rows.itertuples():
        marker = store.marker(ATTR_STAGE, r.attribution_id)
        meta = load_attribution_meta(store, r.attribution_id)
        files = marker["files"]
        summ.append({"dataset_key": r.dataset_key, "model": r.model, "seed": r.seed,
                     "method": r.method, "target": r.target, "n_steps": r.n_steps,
                     "runtime_s": marker["summary"]["runtime_s"],
                     "mb": sum(f["size"] for f in files.values()) / 1e6,
                     "n_completeness_flags": meta["n_completeness_flags"],
                     "float64_check_all_pass": meta["float64_check_all_pass"],
                     "n_warnings": len(meta["warnings"])})
        dg = read_parquet(store.path(ATTR_STAGE, r.attribution_id) / "diagnostics.parquet")
        rec = {"dataset_key": r.dataset_key, "model": r.model, "seed": r.seed,
               "method": r.method, "target": r.target}
        for col in dg.columns:
            if col in ("step", "_instance_id"):
                continue
            v = dg[col].to_numpy()
            if v.dtype == bool:
                rec[f"{col}_count"] = int(v.sum())
            else:
                rec[f"{col}_median"] = float(np.median(v))
                rec[f"{col}_max"] = float(np.max(v))
        diag_rows.append(rec)
    return {"summary": pd.DataFrame(summ), "diagnostics": pd.DataFrame(diag_rows)}
