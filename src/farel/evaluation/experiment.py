"""Experiment-level evaluation driver and summary report (never trains)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from farel.data.feature_types import FeatureOverrides
from farel.data.rules import DatasetRules
from farel.evaluation.stage import EVAL_STAGE, evaluate_run, load_evaluation_table
from farel.models.experiment import ExperimentConfig, select_experiment
from farel.storage import ArtifactStore


def evaluate_experiment(
    cfg: ExperimentConfig,
    store: ArtifactStore,
    cache_dir: Path,
    overrides: FeatureOverrides,
    rules: DatasetRules,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Evaluate every trained run of the experiment (selections are applied first)."""
    log = progress or (lambda _m: None)
    runs = select_experiment(cfg, store, cache_dir, overrides, rules)
    ids, created = [], []
    for r in runs.itertuples():
        before = set(store.list_ids(EVAL_STAGE))
        eid = evaluate_run(store, r.run_id, r.split_id, r.eval_set_id, r.selection_id,
                           cfg.evaluation)
        created.append(eid not in before)
        ids.append(eid)
        log(f"{'evaluated' if created[-1] else 'reused   '} {eid} ({r.run_id})")
    return runs.assign(evaluation_id=ids, evaluation_created=created)


def evaluation_summary(store: ArtifactStore, runs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Tables for the report: labelled-checkpoint metrics, bootstrap, subgroups, regimes."""
    rows, boots, subs, regs = [], [], [], []
    for r in runs.itertuples():
        ck = load_evaluation_table(store, r.evaluation_id, "checkpoints")
        g = load_evaluation_table(store, r.evaluation_id, "global_metrics")
        key = {"dataset_key": r.dataset_key, "model": r.model, "seed": r.seed}
        for label in ("primary", "min_val_loss", "max_val_roc_auc", "final"):
            step = int(ck.loc[ck[f"is_{label}"], "step"].iloc[0])
            sub = g[(g.step == step) & (g.threshold.isin(["none", "p0_5"]))]
            for eset, d in sub.groupby("eval_set"):
                rec = {**key, "checkpoint": label, "step": step, "eval_set": eset,
                       "temperature": float(ck.loc[ck.step == step, "temperature"].iloc[0])}
                for m in d.itertuples():
                    name = m.metric if m.threshold == "none" else f"{m.metric}_p0_5"
                    rec[name] = m.value
                rows.append(rec)
        b = load_evaluation_table(store, r.evaluation_id, "bootstrap")
        boots.append(b.assign(**key))
        s = load_evaluation_table(store, r.evaluation_id, "subgroups")
        subs.append(s.assign(**key))
        regs.append(ck.assign(**key))
    return {"labelled": pd.DataFrame(rows), "bootstrap": pd.concat(boots, ignore_index=True),
            "subgroups": pd.concat(subs, ignore_index=True),
            "checkpoints": pd.concat(regs, ignore_index=True)}
