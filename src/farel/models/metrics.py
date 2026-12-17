"""Per-checkpoint training/validation metrics, thresholds and checkpoint selection.

M3 computes no metric on the test partition (ADR-011): test logits are stored for
M4, but selection, thresholds and defaults use training and validation data only.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve

from farel.models.probability import bce


def roc_auc(z: np.ndarray, y: np.ndarray) -> float:
    """ROC-AUC of the logits (NaN if only one class is present)."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(z, dtype=np.float64)))


def balanced_accuracy_threshold(z: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Threshold maximising balanced accuracy (Youden's J) on the given data.

    Predicted positive when ``logit >= threshold_logit``. Ties in J resolve to the
    highest threshold (first in ``roc_curve`` order).
    """
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        nan = float("nan")
        return {"threshold_logit": nan, "threshold_p1": nan, "balanced_accuracy": nan}
    fpr, tpr, thr = roc_curve(y, np.asarray(z, dtype=np.float64), drop_intermediate=False)
    j = tpr - fpr
    i = int(np.argmax(j))
    t = float(thr[i])
    return {"threshold_logit": t, "threshold_p1": float(expit(t)),
            "balanced_accuracy": float((tpr[i] + 1.0 - fpr[i]) / 2.0)}


def prior_threshold(y_train: np.ndarray) -> dict[str, float]:
    """Training class prior as a threshold on p1 (predict positive when p1 > prior)."""
    prior = float(np.mean(y_train))
    return {"prior": prior, "threshold_p1": prior,
            "threshold_logit": float(math.log(prior / (1.0 - prior)))}


def checkpoint_metrics(z_train: np.ndarray, y_train: np.ndarray,
                       z_val: np.ndarray, y_val: np.ndarray) -> dict[str, float]:
    thr = balanced_accuracy_threshold(z_val, y_val)
    return {
        "train_loss": bce(z_train, y_train),
        "train_roc_auc": roc_auc(z_train, y_train),
        "val_loss": bce(z_val, y_val),
        "val_roc_auc": roc_auc(z_val, y_val),
        "val_balacc_threshold_logit": thr["threshold_logit"],
        "val_balacc_threshold_p1": thr["threshold_p1"],
        "val_balacc_at_threshold": thr["balanced_accuracy"],
    }


def _argbest(metrics: pd.DataFrame, column: str, maximise: bool, min_step: int = 1) -> int | None:
    cand = metrics[(metrics["step"] >= min_step) & metrics[column].notna()]
    if cand.empty:
        return None
    best = cand[column].max() if maximise else cand[column].min()
    return int(cand.loc[cand[column] == best, "step"].min())


def select_checkpoint(metrics: pd.DataFrame, min_step: int = 1) -> int | None:
    """Exact highest validation ROC-AUC among post-initialisation checkpoints; ties: earliest.

    Kept as a reference; the primary rule is ``select_within_tolerance``.
    """
    return _argbest(metrics, "val_roc_auc", maximise=True, min_step=min_step)


def min_val_loss_checkpoint(metrics: pd.DataFrame, min_step: int = 1) -> int | None:
    """Lowest validation log-loss among post-initialisation checkpoints (sensitivity)."""
    return _argbest(metrics, "val_loss", maximise=False, min_step=min_step)


def select_within_tolerance(metrics: pd.DataFrame, tolerance: float = 0.001,
                            min_step: int = 1, column: str = "val_roc_auc") -> int | None:
    """Earliest step >= ``min_step`` with ``column`` >= max - ``tolerance`` (practical rule)."""
    cand = metrics[(metrics["step"] >= min_step) & metrics[column].notna()]
    if cand.empty:
        return None
    best = cand[column].max()
    # A tiny slack guards against float rounding at exactly max - tolerance.
    return int(cand.loc[cand[column] >= best - tolerance - 1e-12, "step"].min())
