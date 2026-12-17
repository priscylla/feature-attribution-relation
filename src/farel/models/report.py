"""Run summaries: convergence (training/validation only), selection and costs.

Nothing here reads test-partition quantities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from farel.models.probability import confidence_saturated
from farel.models.selection import compute_selection
from farel.models.specs import CheckpointSelectionRule
from farel.models.training import RUN_STAGE, load_metrics, load_predictions, load_run_info
from farel.storage import ArtifactStore


def _nearest_step(steps: np.ndarray, target: float) -> int:
    return int(steps[np.argmin(np.abs(steps - target))])


def run_summary(store: ArtifactStore, run_id: str,
                rule: CheckpointSelectionRule | None = None) -> dict[str, object]:
    """Convergence, selections (primary, exact max ROC-AUC, min loss), saturation, cost.

    Saturation statistics use validation logits only.
    """
    rule = rule or CheckpointSelectionRule()
    info = load_run_info(store, run_id)
    m = load_metrics(store, run_id).sort_values("step").reset_index(drop=True)
    marker = store.marker(RUN_STAGE, run_id)
    steps = m["step"].to_numpy()
    final = int(steps.max())
    by_step = m.set_index("step")
    half = _nearest_step(steps[steps > 0], final / 2)
    tenth = _nearest_step(steps[steps > 0], final / 10)

    def rel_drop(a: int, b: int, col: str = "train_loss") -> float:
        la, lb = by_step.loc[a, col], by_step.loc[b, col]
        return float((la - lb) / la) if la > 0 else float("nan")

    sel = compute_selection(m, rule)
    files = marker["files"]
    summ = marker["summary"]
    out: dict[str, object] = {
        "run_id": run_id, "dataset_key": info["dataset_key"],
        "model": info["spec"]["model"]["kind"], "seed": info["spec"]["seed"],
        "n_train": info["n_instances"]["train"], "n_features": info["n_features"],
        "n_parameters": info["n_parameters"], "steps_per_epoch": info["steps_per_epoch"],
        "final_step": final, "final_epochs": float(by_step.loc[final, "epochs"]),
        "train_loss_step0": float(by_step.loc[0, "train_loss"]),
        "train_loss_final": float(by_step.loc[final, "train_loss"]),
        "train_loss_rel_drop_half_to_final": rel_drop(half, final),
        "half_step": half,
        "train_loss_rel_drop_tenth_to_final": rel_drop(tenth, final),
        "tenth_step": tenth,
        "train_roc_auc_final": float(by_step.loc[final, "train_roc_auc"]),
        "val_roc_auc_step0": float(by_step.loc[0, "val_roc_auc"]),
        "val_roc_auc_max": sel["max_val_roc_auc"],
        "n_steps_within_tolerance": len(sel["steps_within_tolerance"]),
        "val_roc_auc_final": float(by_step.loc[final, "val_roc_auc"]),
        "val_loss_final": float(by_step.loc[final, "val_loss"]),
        "all_losses_finite": bool(np.isfinite(m[["train_loss", "val_loss"]].to_numpy()).all()),
    }
    labels = {"primary": "primary", "max_val_roc_auc": "max_auc", "min_val_loss": "min_loss"}
    chosen = {labels[k]: sel[k]["step"] for k in labels if sel[k] is not None}
    val = load_predictions(store, run_id, sorted(set(chosen.values()) | {final}))
    val = val[val["partition"] == "val"]
    for label, step in [*chosen.items(), ("final", final)]:
        row = by_step.loc[step]
        z = val.loc[val["step"] == step, "logit"].to_numpy()
        az = np.abs(z.astype(np.float64))
        out.update({
            f"{label}_step": int(step), f"{label}_epochs": float(row["epochs"]),
            f"{label}_val_roc_auc": float(row["val_roc_auc"]),
            f"{label}_val_loss": float(row["val_loss"]),
            f"{label}_val_median_abs_logit": float(np.median(az)),
            f"{label}_val_max_abs_logit": float(az.max()),
            f"{label}_val_frac_saturated": float(confidence_saturated(z).mean()),
            f"{label}_val_frac_abs_logit_gt10": float((az > 10).mean()),
        })
    out.update({
        "runtime_s": summ.get("runtime_s"), "train_loop_s": summ.get("train_loop_s"),
        "checkpoint_eval_s": summ.get("checkpoint_eval_s"),
        "steps_per_s": summ.get("steps_per_s"),
        "peak_rss_mb_process": summ.get("peak_rss_mb_process"),
        "artifact_mb": sum(f["size"] for f in files.values()) / 1e6,
        "checkpoints_mb": sum(f["size"] for k, f in files.items()
                              if k.startswith("checkpoints/")) / 1e6,
        "predictions_mb": files["predictions.parquet"]["size"] / 1e6,
    })
    return out


def learning_curves(store: ArtifactStore, run_ids: list[str]) -> pd.DataFrame:
    frames = []
    for rid in run_ids:
        info = load_run_info(store, rid)
        m = load_metrics(store, rid)
        m.insert(0, "run_id", rid)
        m.insert(1, "dataset_key", info["dataset_key"])
        m.insert(2, "model", info["spec"]["model"]["kind"])
        m.insert(3, "seed", info["spec"]["seed"])
        frames.append(m)
    return pd.concat(frames, ignore_index=True)
