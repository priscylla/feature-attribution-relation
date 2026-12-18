"""Numerical validation of the ten attribution adapters (ADR-013)."""

from __future__ import annotations

import itertools
import math
from collections import OrderedDict

import numpy as np
import pytest
import torch
from torch import nn

from farel.attribution.methods import ADAPTERS, AttributionContext, run_adapter
from farel.attribution.specs import (
    DEFAULT_METHODS,
    FAMILIES,
    GradientShapSpec,
    KernelShapSpec,
    LimeSpec,
    SmoothGradSpec,
    StabilityCriterion,
)
from farel.attribution.stability import calibrate, escalate, instance_stability, stability_summary

D = 6


def _linear(d=D, seed=1):
    torch.manual_seed(seed)
    m = nn.Sequential(OrderedDict([("out", nn.Linear(d, 1))])).double().eval()
    return m


def _mlp(d=D, seed=2):
    torch.manual_seed(seed)
    return nn.Sequential(OrderedDict([
        ("linear0", nn.Linear(d, 16)), ("relu0", nn.ReLU()),
        ("linear1", nn.Linear(16, 16)), ("relu1", nn.ReLU()),
        ("out", nn.Linear(16, 1))])).double().eval()


def _ctx(model, d=D, n_bg=40, seed=0):
    rng = np.random.default_rng(seed)
    return AttributionContext(model=model, background=rng.normal(size=(n_bg, d)),
                              reference=np.zeros(d), train_X=rng.normal(size=(800, d)))


def _X(n=5, d=D, seed=7):
    return np.random.default_rng(seed).normal(size=(n, d))


SEEDS = np.arange(5, dtype=np.uint64) + 11


def test_all_ten_methods_are_registered_with_families():
    names = [s.method for s in DEFAULT_METHODS]
    assert len(names) == 10 and set(names) == set(ADAPTERS.names()) == set(FAMILIES)
    assert set(FAMILIES.values()) == {"gradient_sensitivity", "reference_based_contribution",
                                      "shapley_estimator", "other_model_agnostic"}


def test_logistic_closed_forms_for_all_ten_methods():
    model = _linear()
    ctx = _ctx(model)
    X = _X()
    w = model.out.weight.detach().numpy().ravel()
    bbar = ctx.background.mean(0)
    res = {s.method: run_adapter(s, ctx, X, SEEDS).attributions for s in DEFAULT_METHODS}
    np.testing.assert_allclose(res["saliency"], np.tile(w, (5, 1)), atol=1e-12)  # signed
    np.testing.assert_allclose(res["smoothgrad"], np.tile(w, (5, 1)), atol=1e-12)
    for m in ("input_x_gradient", "integrated_gradients", "deeplift", "feature_ablation"):
        np.testing.assert_allclose(res[m], w * X, atol=1e-8, err_msg=m)
    for m in ("deep_shap", "kernel_shap"):
        np.testing.assert_allclose(res[m], w * (X - bbar), atol=1e-8, err_msg=m)
    np.testing.assert_allclose(res["gradient_shap"], w * (X - bbar), atol=0.15)
    np.testing.assert_allclose(res["lime"], np.tile(w, (5, 1)), atol=0.02)
    # LIME sign convention (key 1): coefficients have the sign of the true weights
    assert (np.sign(res["lime"]) == np.sign(np.tile(w, (5, 1)))).all()


def test_signed_saliency_differs_from_captum_default_absolute():
    from captum.attr import Saliency

    model = _linear()
    X = _X()
    ours = run_adapter(DEFAULT_METHODS[0], _ctx(model), X, SEEDS).attributions
    captum_default = Saliency(model).attribute(torch.as_tensor(X).requires_grad_(), target=0)
    assert (ours < 0).any() and (captum_default.numpy() >= 0).all()


def test_deepshap_matches_captum_deepliftshap_and_is_additive():
    from captum.attr import DeepLiftShap

    model = _mlp()
    ctx = _ctx(model)
    X = _X()
    spec = next(s for s in DEFAULT_METHODS if s.method == "deep_shap")
    res = run_adapter(spec, ctx, X, SEEDS)
    ref = DeepLiftShap(model).attribute(torch.as_tensor(X), baselines=torch.as_tensor(
        ctx.background), target=0).detach().numpy()
    np.testing.assert_allclose(res.attributions, ref, atol=1e-10)
    assert not res.diagnostics["completeness_flag"].any()


def _exact_shapley(f, x, background):
    d = len(x)
    phi = np.zeros(d)
    for j in range(d):
        others = [k for k in range(d) if k != j]
        for r in range(d):
            for S in itertools.combinations(others, r):
                wgt = math.factorial(r) * math.factorial(d - r - 1) / math.factorial(d)
                with_j = background.copy()
                with_j[:, [*S, j]] = x[[*S, j]]
                without = background.copy()
                without[:, list(S)] = x[list(S)]
                phi[j] += wgt * (f(with_j).mean() - f(without).mean())
    return phi


def test_kernelshap_converges_to_exact_interventional_shapley_values():
    model = _mlp(d=5)
    ctx = _ctx(model, d=5, n_bg=20)
    X = _X(n=2, d=5)
    res = run_adapter(KernelShapSpec(n_samples=4000), ctx, X, SEEDS[:2])
    for i in range(2):
        np.testing.assert_allclose(res.attributions[i], _exact_shapley(ctx.fn, X[i],
                                                                       ctx.background),
                                   atol=1e-6)
    assert not res.diagnostics["completeness_flag"].any()


def test_completeness_diagnostics_only_where_applicable():
    model = _mlp()
    ctx = _ctx(model)
    X = _X()
    for spec in DEFAULT_METHODS:
        diag = run_adapter(spec, ctx, X, SEEDS).diagnostics
        applicable = spec.method in ("integrated_gradients", "deeplift", "deep_shap",
                                     "kernel_shap")
        assert ("completeness_flag" in diag) == applicable, spec.method
    gs = run_adapter(GradientShapSpec(n_samples=50), ctx, X, SEEDS).diagnostics
    assert "expected_completeness_gap" in gs and "completeness_flag" not in gs


def test_integrated_gradients_escalates_only_failing_instances():
    from farel.attribution.specs import IntegratedGradientsSpec

    model = _mlp()
    ctx = _ctx(model)
    X = _X() * 3
    tight = IntegratedGradientsSpec(n_steps=4, escalation_steps=(400,), abs_tolerance=1e-12,
                                    rel_tolerance=1e-12)
    diag = run_adapter(tight, ctx, X, SEEDS).diagnostics
    assert set(np.unique(diag["ig_steps"])) <= {4, 400} and (diag["ig_steps"] == 400).any()


def test_stochastic_methods_are_deterministic_given_seeds_and_vary_with_seeds():
    # d = 14 so that KernelSHAP must sample coalitions (2^14 > budget); for small d it
    # enumerates every coalition exactly and the seed has no effect.
    model = _mlp(d=14)
    ctx = _ctx(model, d=14)
    X = _X(d=14)
    for spec in (SmoothGradSpec(n_samples=20), GradientShapSpec(n_samples=50),
                 KernelShapSpec(n_samples=200), LimeSpec(n_samples=300)):
        a = run_adapter(spec, ctx, X, SEEDS).attributions
        b = run_adapter(spec, ctx, X, SEEDS).attributions
        c = run_adapter(spec, ctx, X, SEEDS + 1000).attributions
        np.testing.assert_array_equal(a, b, err_msg=spec.method)
        assert not np.array_equal(a, c), spec.method


def test_common_random_numbers_do_not_depend_on_the_model_state():
    """Same instance seeds give the same perturbations for any model: identical models at
    two 'checkpoints' get identical attributions, independently of the batch content."""
    model = _mlp()
    X = _X()
    spec = SmoothGradSpec(n_samples=20)
    a = run_adapter(spec, _ctx(model), X, SEEDS).attributions
    b = run_adapter(spec, _ctx(_mlp()), X[::-1].copy(), SEEDS[::-1].copy()).attributions
    np.testing.assert_array_equal(a, b[::-1])


def test_hooks_leave_the_model_unchanged():
    model = _mlp()
    X = _X()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    out_before = model(torch.as_tensor(X)).detach()
    for spec in DEFAULT_METHODS:
        run_adapter(spec, _ctx(model), X, SEEDS)
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])
    assert torch.equal(model(torch.as_tensor(X)).detach(), out_before)
    assert not model._forward_hooks and not model._backward_hooks
    for mod in model.modules():
        assert not mod._forward_hooks and not mod._backward_hooks


def test_probability_target_scales_gradients_by_a_positive_factor():
    model = _mlp()
    prob = nn.Sequential(OrderedDict([("net", model), ("sigmoid", nn.Sigmoid())])).eval()
    X = _X()
    a = run_adapter(DEFAULT_METHODS[0], _ctx(model), X, SEEDS).attributions
    b = run_adapter(DEFAULT_METHODS[0], _ctx(prob), X, SEEDS).attributions
    z = model(torch.as_tensor(X)).detach().numpy().ravel()
    s = 1 / (1 + np.exp(-z))
    np.testing.assert_allclose(b, a * (s * (1 - s))[:, None], rtol=1e-10)


# --------------------------------------------------------------------------- stability


def test_instance_stability_rules():
    assert instance_stability(np.zeros(4), np.zeros(4)) == (1.0, "identical")
    assert instance_stability(np.array([1.0, 2, 3]), np.array([1.0, 2, 3])) == (1.0, "identical")
    assert instance_stability(np.zeros(3), np.array([0.0, 1, 0])) == (-1.0, "undefined_constant")
    rho, status = instance_stability(np.array([1.0, 2, 3, 4]), np.array([1.0, 2, 4, 3]))
    assert status == "ok" and rho == pytest.approx(0.8)
    rho, _ = instance_stability(np.array([1.0, 1, 2, 3]), np.array([1.0, 1, 2, 3.5]))
    assert rho == pytest.approx(1.0)  # ties handled with average ranks
    s = stability_summary(np.array([[1.0, 2, 3], [0, 0, 0], [1, 2, 3]]),
                          np.array([[1.0, 2, 3], [0, 0, 1], [3, 2, 1]]), 0.95)
    assert s["n_undefined"] == 1 and s["n_identical"] == 1 and s["median_rho"] == -1.0
    assert not s["pass"]


def test_escalation_protocol_is_deterministic_and_bounded():
    crit = StabilityCriterion()
    calls = []

    def check(spec):
        calls.append(spec.n_samples)
        return [{"pass": spec.n_samples >= 800}]

    out = calibrate(SmoothGradSpec(n_samples=50), crit, check)
    assert calls == [50, 200, 800] and out["converged"]
    assert out["frozen_spec"].n_samples == 800
    calls.clear()
    out = calibrate(LimeSpec(n_samples=5000), crit, lambda s: [{"pass": False}])
    assert not out["converged"] and out["frozen_spec"].n_samples == 80_000
    assert len(out["levels"]) == 3
    k = escalate(KernelShapSpec(), 4)
    assert k.sample_multiplier == 4 and k.resolved_samples(10) == 4 * (20 + 2048)
    with pytest.raises(ValueError):
        escalate(DEFAULT_METHODS[0], 4)
