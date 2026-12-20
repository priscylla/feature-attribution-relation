"""Rough resource estimates for planned tasks (dry run; M7, ADR-015).

Coefficients were measured on the M5/M6 pilot (one laptop, one thread per process; d in
10-57) and extrapolated with a power of d. They are planning aids, not guarantees: at
d >> 57 (benchmark: up to 500) and on other hardware they can be off by a factor of
several. Every estimate carries its basis; tasks whose sizes are unknown get no estimate.
"""

from __future__ import annotations

from typing import Any

# Attribution: ms per instance-state at d = 36, exponent of d/36 (clipped to [0, 1]), and
# stored bytes per instance-state per feature. Pilot means over 3 datasets x 3 seeds.
ATTRIBUTION = {
    ("saliency", "logistic"): (0.067, 0.0, 1.4), ("saliency", "mlp"): (0.069, 0.0, 9.1),
    ("smoothgrad", "logistic"): (0.68, 0.03, 1.5), ("smoothgrad", "mlp"): (0.99, 0.09, 9.5),
    ("input_x_gradient", "logistic"): (0.035, 0.0, 3.9),
    ("input_x_gradient", "mlp"): (0.067, 0.0, 9.1),
    ("integrated_gradients", "logistic"): (1.06, 0.0, 3.9),
    ("integrated_gradients", "mlp"): (2.19, 0.0, 9.6),
    ("deeplift", "logistic"): (0.049, 0.0, 4.0), ("deeplift", "mlp"): (0.094, 0.0, 9.3),
    ("gradient_shap", "logistic"): (6.2, 0.13, 9.1), ("gradient_shap", "mlp"): (9.9, 0.19, 9.6),
    ("deep_shap", "logistic"): (0.87, 0.0, 4.0), ("deep_shap", "mlp"): (1.93, 0.08, 9.2),
    # KernelSHAP: the coalition budget grows with d (ADR-013); exponent 1 is a lower bound
    ("kernel_shap", "logistic"): (27.1, 1.0, 6.0), ("kernel_shap", "mlp"): (162.0, 1.0, 9.5),
    ("feature_ablation", "logistic"): (0.052, 0.0, 4.2),
    ("feature_ablation", "mlp"): (0.13, 0.2, 9.0),
    ("lime", "logistic"): (8.2, 0.61, 9.7), ("lime", "mlp"): (14.9, 0.6, 10.0),
}
# Per-stage fixed costs (s, MB) from pilot markers; training per run at 10,000 steps.
FIXED = {"data": (5.0, 15.0), "background": (0.02, 0.03), "select": (0.01, 0.0),
         "evaluate": (12.0, 1.0), "analysis": (60.0, 30.0), "subset_size": (20.0, 2.0),
         "figures": (30.0, 6.0)}
TRAIN = {"logistic": (1.1, 5.7), "mlp": (2.5, 9.0)}


def _agreement_ms(d: int) -> float:
    """Pairwise agreement of 10 methods per instance-state (M6 probe: 0.52 ms at d = 57,
    4.0 ms at d = 200, 20 ms at d = 500; Kendall tau-b is quadratic in d)."""
    return 5.15e-3 * d + 6.97e-5 * d * d + 0.1


def _agreement_mem_gb(d: int) -> float:
    return 0.3 + 1.7 * (d / 500.0) ** 2


def estimate(task: Any) -> dict[str, Any]:
    """{cpu_s, mem_gb, storage_mb, basis} for one task (None where unknown)."""
    u = task.units
    n, d = u.get("n"), u.get("d")
    steps = u.get("n_steps")
    basis = "pilot coefficients; " + u.get("dims_basis", "")
    if task.stage in FIXED:
        cpu, mb = FIXED[task.stage]
        if task.stage == "analysis":
            cpu, mb = cpu * max(1, u.get("n_runs", 1)) / 36, mb * max(1, u.get("n_runs", 1)) / 36
        return {"cpu_s": cpu, "mem_gb": 1.5 if task.stage == "analysis" else 0.5,
                "storage_mb": mb, "basis": basis}
    if task.stage == "train":
        cpu, mb = TRAIN.get(u.get("model", "mlp"), TRAIN["mlp"])
        return {"cpu_s": cpu, "mem_gb": 0.5, "storage_mb": mb, "basis": basis}
    if not n or not d or not steps:
        return {"cpu_s": None, "mem_gb": None, "storage_mb": None,
                "basis": "unknown sizes"}
    is_ = n * steps
    if task.stage == "attribute":
        ms, alpha, bpf = ATTRIBUTION[(u["method"], u["model"])]
        mem = 3.5 * (d / 500) if u["method"] == "kernel_shap" else 1.0
        return {"cpu_s": is_ * ms * (d / 36) ** alpha / 1e3, "mem_gb": max(0.5, mem),
                "storage_mb": is_ * d * bpf / 1e6, "basis": basis}
    if task.stage == "vector_diagnostics":
        return {"cpu_s": is_ * 2e-6 * d + 0.01, "mem_gb": 0.3, "storage_mb": is_ * 55 / 1e6,
                "basis": basis}
    if task.stage == "agreements":
        return {"cpu_s": is_ * _agreement_ms(d) / 1e3, "mem_gb": _agreement_mem_gb(d),
                "storage_mb": is_ * 0.39e3 / 1e6, "basis": basis}
    if task.stage == "analysis_runs":
        return {"cpu_s": 0.5 + is_ * 1.5e-4, "mem_gb": 0.3 + is_ * 45 * 26 * 8 / 1e9,
                "storage_mb": is_ * 0.11e3 / 1e6, "basis": basis}
    return {"cpu_s": None, "mem_gb": None, "storage_mb": None, "basis": "no model"}
