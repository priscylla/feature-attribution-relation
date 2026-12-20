"""Method adapters (ADR-010, ADR-013): one registered adapter per method.

Every adapter receives a float64 model whose single output is the attribution target
(the positive-class logit, or the probability output for the sensitivity analysis: p1, or
p1 - 1 = -sigmoid(-z) for instances with z > 0; see ``farel.attribution.stage``), a batch of
instances, the shared background, and one seed per instance (common random numbers:
the seed depends on the split, method and instance only). It returns signed
attributions (n, d), towards the positive class, and per-instance diagnostics.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from farel.attribution.specs import (
    DeepLiftSpec,
    DeepShapSpec,
    FeatureAblationSpec,
    GradientShapSpec,
    InputXGradientSpec,
    IntegratedGradientsSpec,
    KernelShapSpec,
    LimeSpec,
    SaliencySpec,
    SmoothGradSpec,
)
from farel.registry import Registry


@dataclass
class AttributionContext:
    model: nn.Module                 # float64, eval mode, output (n, 1) = target
    background: np.ndarray           # (K, d) float64, shared training-derived sample
    reference: np.ndarray            # (d,) float64: training mean = zeros (standardised)
    train_X: np.ndarray | None = None  # training partition (LIME statistics)
    warnings: list[str] = field(default_factory=list)

    def fn(self, a: np.ndarray) -> np.ndarray:
        """NumPy target function for SHAP and LIME."""
        with torch.no_grad():
            return self.model(torch.as_tensor(np.asarray(a, dtype=np.float64))).numpy().ravel()


@dataclass
class AttributionResult:
    attributions: np.ndarray                     # (n, d) float64, signed
    diagnostics: dict[str, np.ndarray]           # per-instance arrays


Adapter = Callable[[Any, AttributionContext, np.ndarray, np.ndarray], AttributionResult]
ADAPTERS: Registry[Adapter] = Registry("attribution method")


def _t(x: np.ndarray) -> torch.Tensor:
    # Read-only arrays (e.g. backed by parquet buffers) are copied: torch would otherwise
    # emit a once-per-process "non-writable array" warning, so the warnings recorded in an
    # artifact would depend on what the process ran before (M7: runner determinism).
    # Values are unchanged.
    a = np.asarray(x, dtype=np.float64)
    return torch.as_tensor(a if a.flags.writeable else a.copy())


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().numpy().astype(np.float64, copy=False)


def _target_delta(ctx: AttributionContext, X: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return ctx.fn(X) - ctx.fn(ref[None, :])[0]


def _with_seed(seed: int, f: Callable[[], Any]) -> Any:
    """Run ``f`` with torch's and NumPy's global RNGs seeded; both states are restored.

    Captum draws SmoothGrad noise from torch and GradientSHAP's baselines and
    interpolation coefficients from NumPy's global RNG.
    """
    np_state = np.random.get_state()  # noqa: NPY002
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            np.random.seed(int(seed) % (2**32))  # noqa: NPY002
            return f()
    finally:
        np.random.set_state(np_state)  # noqa: NPY002


@ADAPTERS.register("saliency")
def saliency(spec: SaliencySpec, ctx, X, seeds) -> AttributionResult:
    from captum.attr import Saliency

    a = Saliency(ctx.model).attribute(_t(X).requires_grad_(), target=0, abs=False)  # signed
    return AttributionResult(_np(a), {})


@ADAPTERS.register("input_x_gradient")
def input_x_gradient(spec: InputXGradientSpec, ctx, X, seeds) -> AttributionResult:
    from captum.attr import InputXGradient

    a = InputXGradient(ctx.model).attribute(_t(X).requires_grad_(), target=0)
    return AttributionResult(_np(a), {})


@ADAPTERS.register("integrated_gradients")
def integrated_gradients(spec: IntegratedGradientsSpec, ctx, X, seeds) -> AttributionResult:
    from captum.attr import IntegratedGradients

    ig = IntegratedGradients(ctx.model)
    base = _t(np.broadcast_to(ctx.reference, X.shape).copy())
    a, d = ig.attribute(_t(X), baselines=base, target=0, n_steps=spec.n_steps,
                        method=spec.integration, return_convergence_delta=True)
    a, d = _np(a), _np(d)
    span = np.abs(_target_delta(ctx, X, ctx.reference))
    tol = np.maximum(spec.abs_tolerance, spec.rel_tolerance * span)
    steps = np.full(len(X), spec.n_steps, dtype=np.int32)
    for n_steps in spec.escalation_steps:  # deterministic escalation, failing instances only
        bad = np.abs(d) > tol
        if not bad.any():
            break
        a2, d2 = ig.attribute(_t(X[bad]), baselines=base[torch.as_tensor(bad)], target=0,
                              n_steps=n_steps, method=spec.integration,
                              return_convergence_delta=True)
        a[bad], d[bad] = _np(a2), _np(d2)
        steps[bad] = n_steps
    return AttributionResult(a, {"completeness_gap": np.abs(d), "completeness_tolerance": tol,
                                 "completeness_flag": np.abs(d) > tol, "ig_steps": steps})


@ADAPTERS.register("smoothgrad")
def smoothgrad(spec: SmoothGradSpec, ctx, X, seeds) -> AttributionResult:
    from captum.attr import NoiseTunnel, Saliency

    nt = NoiseTunnel(Saliency(ctx.model))
    rows = [_with_seed(s, lambda x=x: nt.attribute(
        _t(x[None, :]).requires_grad_(), nt_type="smoothgrad", nt_samples=spec.n_samples,
        stdevs=spec.noise_sd, target=0, abs=False)) for x, s in zip(X, seeds, strict=True)]
    return AttributionResult(np.vstack([_np(r) for r in rows]), {})


@ADAPTERS.register("gradient_shap")
def gradient_shap(spec: GradientShapSpec, ctx, X, seeds) -> AttributionResult:
    from captum.attr import GradientShap

    gs = GradientShap(ctx.model)
    bg = _t(ctx.background)
    out, gap = [], []
    for x, s in zip(X, seeds, strict=True):
        a = _with_seed(s, lambda x=x: gs.attribute(_t(x[None, :]), baselines=bg,
                                                   n_samples=spec.n_samples,
                                                   stdevs=spec.noise_sd, target=0))
        out.append(_np(a))
    A = np.vstack(out)
    gap = A.sum(1) - (ctx.fn(X) - ctx.fn(ctx.background).mean())
    # Completeness holds only in expectation: recorded descriptively, never flagged.
    return AttributionResult(A, {"expected_completeness_gap": np.abs(gap)})


@ADAPTERS.register("deeplift")
def deeplift(spec: DeepLiftSpec, ctx, X, seeds) -> AttributionResult:
    from captum.attr import DeepLift

    base = _t(np.broadcast_to(ctx.reference, X.shape).copy())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        a, d = DeepLift(ctx.model, multiply_by_inputs=True).attribute(
            _t(X), baselines=base, target=0, return_convergence_delta=True)
    ctx.warnings.extend(sorted({str(m.message)[:120] for m in w}))
    d = np.abs(_np(d))
    tol = np.maximum(1e-6, 1e-6 * np.abs(_target_delta(ctx, X, ctx.reference)))
    return AttributionResult(_np(a), {"completeness_gap": d, "completeness_tolerance": tol,
                                      "completeness_flag": d > tol})


@ADAPTERS.register("feature_ablation")
def feature_ablation(spec: FeatureAblationSpec, ctx, X, seeds) -> AttributionResult:
    from captum.attr import FeatureAblation

    base = _t(np.broadcast_to(ctx.reference, X.shape).copy())
    a = FeatureAblation(ctx.model).attribute(_t(X), baselines=base, target=0)
    return AttributionResult(_np(a), {})


@ADAPTERS.register("deep_shap")
def deep_shap(spec: DeepShapSpec, ctx, X, seeds) -> AttributionResult:
    import shap

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        explainer = shap.DeepExplainer(ctx.model, _t(ctx.background))
        values = explainer.shap_values(_t(X), check_additivity=False)
    ctx.warnings.extend(sorted({str(m.message)[:120] for m in w}))
    A = np.asarray(values, dtype=np.float64).reshape(len(X), -1)
    gap = np.abs(A.sum(1) - (ctx.fn(X) - ctx.fn(ctx.background).mean()))
    tol = np.maximum(1e-6, 1e-6 * np.abs(ctx.fn(X)))
    return AttributionResult(A, {"completeness_gap": gap, "completeness_tolerance": tol,
                                 "completeness_flag": gap > tol})


@ADAPTERS.register("kernel_shap")
def kernel_shap(spec: KernelShapSpec, ctx, X, seeds) -> AttributionResult:
    import shap

    explainer = shap.KernelExplainer(ctx.fn, ctx.background, link=spec.link)
    n = spec.resolved_samples(X.shape[1])
    out = []
    state = np.random.get_state()  # noqa: NPY002 (SHAP uses the global RNG)
    try:
        for x, s in zip(X, seeds, strict=True):
            np.random.seed(int(s) % (2**32))  # noqa: NPY002 (seeded per instance, restored)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                v = explainer.shap_values(x[None, :], nsamples=n, l1_reg=spec.l1_reg, silent=True)
            out.append(np.asarray(v, dtype=np.float64).reshape(-1))
    finally:
        np.random.set_state(state)  # noqa: NPY002
    A = np.vstack(out)
    gap = np.abs(A.sum(1) - (ctx.fn(X) - ctx.fn(ctx.background).mean()))
    tol = np.maximum(1e-6, 1e-6 * np.abs(ctx.fn(X)))
    return AttributionResult(A, {"completeness_gap": gap, "completeness_tolerance": tol,
                                 "completeness_flag": gap > tol,
                                 "n_samples": np.full(len(X), n, dtype=np.int32)})


@ADAPTERS.register("lime")
def lime(spec: LimeSpec, ctx, X, seeds) -> AttributionResult:
    from lime.lime_tabular import LimeTabularExplainer
    from sklearn.linear_model import Ridge

    if ctx.train_X is None:
        raise ValueError("LIME needs the training partition (perturbation statistics)")
    d = X.shape[1]
    explainer = LimeTabularExplainer(
        ctx.train_X, mode="regression", discretize_continuous=spec.discretize_continuous,
        sample_around_instance=spec.sample_around_instance,
        feature_selection=spec.feature_selection,
        kernel_width=spec.kernel_width_factor * np.sqrt(d), random_state=0)
    out, score, intercept = [], [], []
    for x, s in zip(X, seeds, strict=True):
        rs = np.random.RandomState(int(s) % (2**32))
        explainer.random_state = rs
        explainer.base.random_state = rs
        exp = explainer.explain_instance(
            x, ctx.fn, num_features=d, num_samples=spec.n_samples,
            model_regressor=Ridge(alpha=spec.ridge_alpha, fit_intercept=True, random_state=rs))
        coef = np.zeros(d)
        # Regression mode stores the coefficients under key 1 and their negation under
        # key 0; key 1 is the signed effect on the target (validated by tests).
        for j, v in exp.local_exp[1]:
            coef[j] = v
        out.append(coef)
        score.append(exp.score)
        intercept.append(float(np.ravel(exp.intercept[1])[0]) if isinstance(exp.intercept, dict)
                         else float(exp.intercept))
    return AttributionResult(np.vstack(out), {"surrogate_r2": np.asarray(score, dtype=float),
                                              "surrogate_intercept": np.asarray(intercept)})


def run_adapter(spec: Any, ctx: AttributionContext, X: np.ndarray,
                seeds: np.ndarray) -> AttributionResult:
    res = ADAPTERS.get(spec.method)(spec, ctx, np.asarray(X, dtype=np.float64), seeds)
    if res.attributions.shape != X.shape or not np.isfinite(res.attributions).all():
        raise FloatingPointError(f"{spec.method}: invalid attributions "
                                 f"{res.attributions.shape} (expected {X.shape})")
    return res
