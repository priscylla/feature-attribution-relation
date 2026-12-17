"""Evaluation stage (``evaluations``, ADR-012).

One artifact per (run, explanation subset, selection, evaluation configuration)::

    evaluations/<evaluation_id>/
        checkpoints.parquet        per step: regime (validation-defined), selection labels,
                                   validation metrics, fitted temperature
        global_metrics.parquet     long format: step, eval_set (test | subset), threshold
                                   ("none" for threshold-free), metric, value, status
        instances.parquet          explanation subset x step: logit-scale and probability
                                   quantities, saturation flag, correctness per threshold,
                                   temperature-scaled probabilities (sensitivity)
        subgroups.parquet          explanation subset x step x threshold: correct/incorrect x
                                   class counts and insufficiency flags
        bootstrap.parquet          labelled checkpoints: estimates and intervals, and paired
                                   differences between labelled checkpoints
        evaluation.json            configuration, labelled checkpoints, notes

This is the only stage that computes test-partition quantities; nothing downstream
of training (selection, thresholds, configuration) reads it.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from farel.data.pipeline import (
    GROUP_COL,
    ID_COL,
    PART_COL,
    STAGE_SPLITS,
    Y_COL,
    load_eval_set,
)
from farel.evaluation.bootstrap import (
    bootstrap_indices,
    bootstrap_metrics,
    paired_bootstrap_difference,
)
from farel.evaluation.metrics import (
    average_precision,
    brier,
    calibration_intercept_slope,
    ece_equal_mass,
    fit_temperature,
    log_loss,
    roc_auc,
    roc_auc_delong,
    threshold_metrics,
)
from farel.evaluation.specs import EvaluationConfig
from farel.ids import make_id
from farel.models.probability import (
    abs_logit,
    confidence,
    confidence_saturated,
    log_p_true,
    p1,
    p_true,
    true_class_logit,
)
from farel.models.selection import load_selection
from farel.models.training import load_metrics, load_predictions, load_run_info
from farel.seeding import make_rng
from farel.storage import ArtifactStore, read_parquet, write_json, write_parquet

EVAL_STAGE = "evaluations"
EVAL_STAGE_VERSION = 1
EVAL_SETS = ("test", "subset")
LABELS = ("primary", "min_val_loss", "max_val_roc_auc", "final")


def evaluation_id_for(run_id: str, eval_set_id: str, selection_id: str,
                      config: EvaluationConfig) -> str:
    return make_id("evaluation", {"stage_version": EVAL_STAGE_VERSION, "config": config},
                   [run_id, eval_set_id, selection_id])


def _bootstrap_metric_fns() -> dict[str, Any]:
    return {
        "roc_auc": roc_auc, "log_loss": log_loss, "brier": brier,
        "average_precision": average_precision,
        "accuracy_p0_5": lambda z, y: threshold_metrics(z, y, 0.0)["accuracy"],
        "balanced_accuracy_p0_5": lambda z, y: threshold_metrics(z, y, 0.0)["balanced_accuracy"],
    }


def checkpoint_regimes(metrics: pd.DataFrame, primary_step: int) -> pd.DataFrame:
    """Training regimes defined from validation information only.

    ``initial`` = step 0; ``early`` = steps 1..primary selection; ``late`` = after the
    primary selection. "Late" does not imply overfitting: the validation gap to the
    maximum ROC-AUC and the excess over the minimum validation loss are recorded so
    that deterioration is measured, not assumed.
    """
    m = metrics.sort_values("step").reset_index(drop=True)
    post = m[m["step"] >= 1]
    max_auc = post["val_roc_auc"].max()
    min_loss = post["val_loss"].min()
    regime = np.where(m["step"] == 0, "initial",
                      np.where(m["step"] <= primary_step, "early", "late"))
    return pd.DataFrame({
        "step": m["step"].astype(np.int32), "regime": regime,
        "epochs": m["epochs"], "examples_seen": m["examples_seen"],
        "val_roc_auc": m["val_roc_auc"], "val_loss": m["val_loss"],
        "val_roc_auc_gap_to_max": max_auc - m["val_roc_auc"],
        "val_loss_excess_over_min": m["val_loss"] - min_loss,
    })


def evaluate_run(
    store: ArtifactStore,
    run_id: str,
    split_id: str,
    eval_set_id: str,
    selection_id: str,
    config: EvaluationConfig,
) -> str:
    eval_id = evaluation_id_for(run_id, eval_set_id, selection_id, config)

    def writer(out: Path) -> dict[str, Any]:
        info = load_run_info(store, run_id)
        split = read_parquet(store.path(STAGE_SPLITS, split_id) / "split.parquet")
        part = split.set_index(ID_COL)
        preds = load_predictions(store, run_id)
        preds = preds.join(part[[Y_COL, GROUP_COL]], on=ID_COL)
        if preds[Y_COL].isna().any() or not (preds[PART_COL].to_numpy()
                                             == part.loc[preds[ID_COL], PART_COL].to_numpy()).all():
            raise ValueError("predictions do not match the split")
        subset_ids = set(load_eval_set(store, eval_set_id).tolist())
        metrics = load_metrics(store, run_id).set_index("step")
        sel = load_selection(store, selection_id)
        if sel["run_id"] != run_id:
            raise ValueError("selection belongs to another run")
        steps = [int(s) for s in info["checkpoint_steps"]]
        labelled = {"primary": sel["primary"]["step"], "min_val_loss": sel["min_val_loss"]["step"],
                    "max_val_roc_auc": sel["max_val_roc_auc"]["step"], "final": steps[-1]}
        prior_logit = float(info["train_prior_threshold"]["threshold_logit"])

        ckpt = checkpoint_regimes(metrics.reset_index(), labelled["primary"])
        for name, step in labelled.items():
            ckpt[f"is_{name}"] = ckpt["step"] == step
        temps, temp_status = [], []
        glob, inst, subg = [], [], []

        def add(step: int, eset: str, thr: str, metric: str, value: float,
                status: str = "ok") -> None:
            ok = value is not None and not (isinstance(value, float) and math.isnan(value))
            glob.append({"step": step, "eval_set": eset, "threshold": thr, "metric": metric,
                         "value": float(value) if ok else float("nan"),
                         "status": status if ok or status != "ok" else "undefined"})

        for step in steps:
            ps = preds[preds["step"] == step]
            val = ps[ps[PART_COL] == "val"]
            if config.temperature_scaling:
                t, ts = fit_temperature(val["logit"].to_numpy(), val[Y_COL].to_numpy())
            else:
                t, ts = float("nan"), "disabled"
            temps.append(t)
            temp_status.append(ts)
            thr_logits = {"p0_5": 0.0,
                          "val_balacc": float(metrics.loc[step, "val_balacc_threshold_logit"]),
                          "train_prior": prior_logit}
            test = ps[ps[PART_COL] == "test"]
            sets = {"test": test, "subset": test[test[ID_COL].isin(subset_ids)]}
            for eset, d in sets.items():
                z = d["logit"].to_numpy(dtype=np.float64)
                y = d[Y_COL].to_numpy().astype(np.int8)
                auc, se = roc_auc_delong(z, y)
                a, b, cstat = calibration_intercept_slope(z, y)
                for k, v in {"n": len(y), "n_positive": int(y.sum()), "roc_auc": auc,
                             "roc_auc_se_delong": se, "log_loss": log_loss(z, y),
                             "brier": brier(z, y), "average_precision": average_precision(z, y),
                             "ece": ece_equal_mass(z, y, config.ece_bins),
                             "median_abs_logit": float(np.median(np.abs(z))) if len(z) else
                             float("nan"),
                             "frac_confidence_saturated": float(confidence_saturated(z).mean()),
                             "frac_abs_logit_gt_large": float((np.abs(z) > config.large_logit)
                                                              .mean())}.items():
                    add(step, eset, "none", k, v)
                add(step, eset, "none", "calibration_intercept", a, cstat)
                add(step, eset, "none", "calibration_slope", b, cstat)
                if config.temperature_scaling and math.isfinite(t):
                    zt = z / t
                    add(step, eset, "none", "log_loss_temperature_scaled", log_loss(zt, y))
                    add(step, eset, "none", "brier_temperature_scaled", brier(zt, y))
                    add(step, eset, "none", "ece_temperature_scaled",
                        ece_equal_mass(zt, y, config.ece_bins))
                for thr in config.thresholds:
                    for k, v in threshold_metrics(z, y, thr_logits[thr]).items():
                        add(step, eset, thr, k, v)
                    add(step, eset, thr, "threshold_logit", thr_logits[thr])
            # Instance-level quantities (explanation subset)
            d = sets["subset"]
            z = d["logit"].to_numpy(dtype=np.float64)
            y = d[Y_COL].to_numpy().astype(np.int8)
            rows = {
                ID_COL: d[ID_COL].to_numpy(), "step": np.full(len(d), step, dtype=np.int32),
                "y": y, "group": d[GROUP_COL].to_numpy(),
                "logit": z, "abs_logit": abs_logit(z), "true_class_logit": true_class_logit(z, y),
                "log_p_true": log_p_true(z, y), "p1": p1(z), "confidence": confidence(z),
                "p_true": p_true(z, y), "confidence_saturated": confidence_saturated(z),
            }
            for thr in config.thresholds:
                pred = (z >= thr_logits[thr]).astype(np.int8)
                rows[f"correct_{thr}"] = pred == y
            if config.temperature_scaling and math.isfinite(t):
                rows.update({"p1_ts": p1(z / t), "confidence_ts": confidence(z / t),
                             "p_true_ts": p_true(z / t, y)})
            inst.append(pd.DataFrame(rows))
            for thr in config.thresholds:
                correct = rows[f"correct_{thr}"]
                counts = {f"n_{'correct' if c else 'incorrect'}_class{k}":
                          int(((correct == c) & (y == k)).sum())
                          for c in (True, False) for k in (0, 1)}
                rec = {"step": step, "threshold": thr, "n": len(y),
                       "n_correct": int(correct.sum()), "n_incorrect": int((~correct).sum()),
                       **counts}
                rec.update({f"{k}_insufficient": v < config.min_subgroup
                            for k, v in {**counts, "n_correct": rec["n_correct"],
                                         "n_incorrect": rec["n_incorrect"]}.items()})
                subg.append(rec)
        ckpt["temperature"] = temps
        ckpt["temperature_status"] = temp_status

        # Bootstrap at labelled checkpoints; identical resamples for every checkpoint and
        # for every run on the same split (paired comparisons).
        boot_rows = []
        if config.bootstrap_n > 0:
            fns = _bootstrap_metric_fns()
            label_steps = sorted(set(labelled.values()))
            for eset in EVAL_SETS:
                base = preds[(preds["step"] == steps[0]) & (preds[PART_COL] == "test")]
                if eset == "subset":
                    base = base[base[ID_COL].isin(subset_ids)]
                order = base[ID_COL].to_numpy()
                y = base[Y_COL].to_numpy().astype(np.int8)
                groups = base[GROUP_COL].to_numpy()
                rng = make_rng(config.bootstrap_seed, split_id, eval_set_id, eset, "bootstrap")
                idx = bootstrap_indices(y, groups, config.bootstrap_n, rng)
                z_by_step = {}
                for step in label_steps:
                    ps = preds[(preds["step"] == step) & (preds[PART_COL] == "test")]
                    z_by_step[step] = ps.set_index(ID_COL).loc[order, "logit"].to_numpy(
                        dtype=np.float64)
                for step in label_steps:
                    res = bootstrap_metrics(z_by_step[step], y, groups, fns, idx,
                                            config.bootstrap_level)
                    names = [k for k, v in labelled.items() if v == step]
                    for metric, r in res.items():
                        boot_rows.append({"eval_set": eset, "comparison": "+".join(names),
                                          "step": step, "step_b": None, "metric": metric, **r})
                for other in ("min_val_loss", "max_val_roc_auc", "final"):
                    a, b = labelled["primary"], labelled[other]
                    if a == b:
                        continue
                    res = paired_bootstrap_difference(z_by_step[a], z_by_step[b], y, fns, idx,
                                                      config.bootstrap_level)
                    for metric, r in res.items():
                        boot_rows.append({"eval_set": eset, "comparison": f"primary-{other}",
                                          "step": a, "step_b": b, "metric": metric, **r})
                boot_rows.append({"eval_set": eset, "comparison": "resampling", "step": None,
                                  "step_b": None, "metric": "n_groups",
                                  "estimate": float(len(np.unique(groups))), "ci_low": None,
                                  "ci_high": None, "n_valid": config.bootstrap_n})

        write_parquet(ckpt, out / "checkpoints.parquet")
        write_parquet(pd.DataFrame(glob), out / "global_metrics.parquet")
        write_parquet(pd.concat(inst, ignore_index=True), out / "instances.parquet")
        write_parquet(pd.DataFrame(subg), out / "subgroups.parquet")
        boot = pd.DataFrame(boot_rows)
        if len(boot):
            boot["step"] = boot["step"].astype("Int64")
            boot["step_b"] = boot["step_b"].astype("Int64")
        write_parquet(boot, out / "bootstrap.parquet")
        write_json({
            "run_id": run_id, "split_id": split_id, "eval_set_id": eval_set_id,
            "selection_id": selection_id, "config": config, "labelled_checkpoints": labelled,
            "n_test": len(preds[(preds['step'] == steps[0])
                                    & (preds[PART_COL] == 'test')]),
            "n_subset": len(subset_ids),
            "notes": [
                "Raw probabilities are primary; temperature-scaled quantities (suffix _ts) "
                "are a sensitivity analysis only.",
                "Correctness at p0_5: predicted positive when z >= 0 (p1 >= 0.5).",
                "Regimes are defined from validation information only; 'late' does not "
                "imply overfitting.",
                "Undefined metrics are NaN with a status; never replaced by zero.",
            ],
        }, out / "evaluation.json")
        return {"labelled_checkpoints": labelled, "n_steps": len(steps)}

    store.get_or_create(EVAL_STAGE, eval_id, writer,
                        config={"stage_version": EVAL_STAGE_VERSION, "config": config},
                        parents=[run_id, eval_set_id, selection_id])
    return eval_id


def load_evaluation_table(store: ArtifactStore, evaluation_id: str, name: str) -> pd.DataFrame:
    return read_parquet(store.path(EVAL_STAGE, evaluation_id) / f"{name}.parquet")
