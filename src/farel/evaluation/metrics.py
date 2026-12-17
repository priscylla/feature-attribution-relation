"""Predictive-performance metrics from logits (float64, numerically stable).

Every function returns NaN (never 0) when a metric is undefined, together with a
status string where the reason matters (e.g. a single class, or non-convergence).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from farel.models.probability import bce, p1

UNDEFINED = float("nan")


def _xy(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(z, dtype=np.float64), np.asarray(y).astype(np.int8)


def _two_classes(y: np.ndarray) -> bool:
    return bool(len(y)) and 0 < int(y.sum()) < len(y)


def roc_auc_delong(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """ROC-AUC and its DeLong standard error (midrank algorithm; Sun and Xu, 2014).

    Assumes independent instances; duplicate groups are handled by the bootstrap.
    """
    z, y = _xy(z, y)
    if not _two_classes(y):
        return UNDEFINED, UNDEFINED
    pos, neg = z[y == 1], z[y == 0]
    m, n = len(pos), len(neg)
    tz = rankdata(np.concatenate([pos, neg]))
    tx, ty = rankdata(pos), rankdata(neg)
    auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    v10 = (tz[:m] - tx) / n
    v01 = 1.0 - (tz[m:] - ty) / m
    var = (np.var(v10, ddof=1) / m if m > 1 else 0.0) + (np.var(v01, ddof=1) / n if n > 1 else 0.0)
    return float(auc), float(math.sqrt(var))


def roc_auc(z: np.ndarray, y: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney statistic with midranks (fast; used in the bootstrap)."""
    z, y = _xy(z, y)
    if not _two_classes(y):
        return UNDEFINED
    r = rankdata(z)
    m = int(y.sum())
    n = len(y) - m
    return float((r[y == 1].sum() - m * (m + 1) / 2) / (m * n))


def log_loss(z: np.ndarray, y: np.ndarray) -> float:
    z, y = _xy(z, y)
    return bce(z, y) if len(y) else UNDEFINED


def brier(z: np.ndarray, y: np.ndarray) -> float:
    z, y = _xy(z, y)
    return float(np.mean((p1(z) - y) ** 2)) if len(y) else UNDEFINED


def average_precision(z: np.ndarray, y: np.ndarray) -> float:
    z, y = _xy(z, y)
    return float(average_precision_score(y, z)) if _two_classes(y) else UNDEFINED


def ece_equal_mass(z: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error with equal-mass bins (ordered by logit, stable sort)."""
    z, y = _xy(z, y)
    if not len(y):
        return UNDEFINED
    order = np.argsort(z, kind="stable")
    p = p1(z)
    total = 0.0
    for idx in np.array_split(order, min(n_bins, len(y))):
        if len(idx):
            total += len(idx) * abs(float(y[idx].mean()) - float(p[idx].mean()))
    return total / len(y)


def calibration_intercept_slope(z: np.ndarray, y: np.ndarray,
                                max_iter: int = 100) -> tuple[float, float, str]:
    """Logistic recalibration y ~ a + b z (Newton-Raphson). Undefined under separation."""
    z, y = _xy(z, y)
    if not _two_classes(y):
        return UNDEFINED, UNDEFINED, "undefined: single class"
    pos, neg = z[y == 1], z[y == 0]
    if pos.min() >= neg.max() or pos.max() <= neg.min():
        # (Quasi-)complete separation by the single predictor z: no finite MLE.
        return UNDEFINED, UNDEFINED, "undefined: separation (no finite estimate)"
    X = np.column_stack([np.ones_like(z), z])
    beta = np.zeros(2)
    for _ in range(max_iter):
        eta = X @ beta
        p = p1(eta)
        w = p * (1.0 - p)
        grad = X.T @ (y - p)
        hess = X.T @ (X * w[:, None])
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return UNDEFINED, UNDEFINED, "undefined: singular information matrix"
        beta = beta + step
        if not np.all(np.isfinite(beta)) or np.abs(beta).max() > 1e6:
            return UNDEFINED, UNDEFINED, "undefined: separation (no finite estimate)"
        if np.abs(step).max() < 1e-10:
            return float(beta[0]), float(beta[1]), "ok"
    return UNDEFINED, UNDEFINED, "undefined: no convergence"


def threshold_metrics(z: np.ndarray, y: np.ndarray, threshold_logit: float) -> dict[str, float]:
    """Predicted positive when ``z >= threshold_logit`` (0 = p1 >= 0.5)."""
    z, y = _xy(z, y)
    if not len(y) or math.isnan(threshold_logit):  # +-inf are valid thresholds
        nan = UNDEFINED
        return {"accuracy": nan, "balanced_accuracy": nan, "tpr": nan, "tnr": nan,
                "frac_pred_pos": nan}
    pred = (z >= threshold_logit).astype(np.int8)
    pos, neg = y == 1, y == 0
    tpr = float(pred[pos].mean()) if pos.any() else UNDEFINED
    tnr = float(1 - pred[neg].mean()) if neg.any() else UNDEFINED
    return {"accuracy": float((pred == y).mean()),
            "balanced_accuracy": (tpr + tnr) / 2 if pos.any() and neg.any() else UNDEFINED,
            "tpr": tpr, "tnr": tnr, "frac_pred_pos": float(pred.mean())}


def fit_temperature(z_val: np.ndarray, y_val: np.ndarray) -> tuple[float, str]:
    """Temperature T > 0 minimising validation log-loss of z / T (bounded search on log T)."""
    z, y = _xy(z_val, y_val)
    if not _two_classes(y):
        return UNDEFINED, "undefined: single class in validation"
    if not np.any(z):
        return 1.0, "ok: constant zero logits (temperature has no effect)"
    res = minimize_scalar(lambda lt: bce(z / math.exp(lt), y), bounds=(-7.0, 7.0),
                          method="bounded", options={"xatol": 1e-8})
    t = math.exp(res.x)
    status = "ok" if res.success and abs(res.x) < 6.99 else "ok: at search bound"
    return t, status
