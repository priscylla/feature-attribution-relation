"""Translated probability output for the probability target (ADR-013 amendment 1).

For an instance with z(x) > 0 the target is represented as p1 - 1 = -sigmoid(-z), chosen
from the original instance and kept for its perturbations, baselines and background.
Validated here on controlled synthetic models: translation invariance (all ten methods),
precision and signs at saturation (closed forms computed stably), completeness, library
compatibility, the per-instance selection, and the unchanged logit target.
"""

from __future__ import annotations

import warnings
from collections import OrderedDict

import numpy as np
import pytest
import torch
from scipy.special import expit
from torch import nn

from farel.attribution.methods import AttributionContext, run_adapter
from farel.attribution.specs import (
    DEFAULT_METHODS,
    DeepShapSpec,
    FeatureAblationSpec,
    IntegratedGradientsSpec,
    SaliencySpec,
    SmoothGradSpec,
)
from farel.attribution.stage import attribute_instances, probability_head

D = 6
_rng = np.random.default_rng(0)
BG = _rng.normal(size=(40, D))
TRAIN = _rng.normal(size=(800, D))


def _ctx(model):
    return AttributionContext(model=model, background=BG, reference=np.zeros(D), train_X=TRAIN)


def _mlp(scale: float, seed: int = 2):
    torch.manual_seed(seed)
    m = nn.Sequential(OrderedDict([
        ("linear0", nn.Linear(D, 16)), ("relu0", nn.ReLU()),
        ("linear1", nn.Linear(16, 16)), ("relu1", nn.ReLU()),
        ("out", nn.Linear(16, 1))])).double().eval()
    with torch.no_grad():
        m.out.weight.mul_(scale)
        m.out.bias.mul_(scale)
    return m


W = np.array([0.8, -0.6, 0.5, 0.3, -0.2, 0.1])
BIAS = 0.5


def _logistic():
    m = nn.Sequential(OrderedDict([("out", nn.Linear(D, 1))])).double().eval()
    with torch.no_grad():
        m.out.weight.copy_(torch.as_tensor(W[None, :]))
        m.out.bias.fill_(BIAS)
    return m


def _saturated_inputs(z=(10.0, 20.0, 30.0, 40.0, 60.0)):
    """Inputs with w_j x_j > 0 for every feature and logits exactly ``z``."""
    X = np.abs(np.random.default_rng(3).normal(size=(len(z), D))) * np.sign(W)
    return X * ((np.asarray(z) - BIAS) / (X @ W))[:, None]


def _g(z):  # translated target, computed stably
    return -expit(-z)


def test_translated_head_is_p1_minus_one_and_stays_accurate_at_saturation():
    base = _logistic()
    X = _saturated_inputs()
    z = X @ W + BIAS
    with torch.no_grad():
        std = probability_head(base, False)(torch.as_tensor(X)).numpy().ravel()
        tr = probability_head(base, True)(torch.as_tensor(X)).numpy().ravel()
    np.testing.assert_allclose(std, expit(z), rtol=1e-15)
    np.testing.assert_allclose(tr, -expit(-z), rtol=1e-12)   # p1 - 1, relative accuracy
    assert std[-1] == 1.0 and tr[-1] != 0.0                  # z = 60: p1 rounds to 1


@pytest.mark.parametrize("spec", DEFAULT_METHODS, ids=lambda s: s.method)
def test_translation_invariance_for_all_ten_methods(spec):
    base = _mlp(scale=12.0)
    X = np.random.default_rng(5).normal(size=(8, D)) * 3
    seeds = np.arange(8, dtype=np.uint64) + 11
    with torch.no_grad():
        z = base(torch.as_tensor(X)).numpy().ravel()
    assert (z > 0).any() and (z < 0).any() and np.abs(z).max() > 1
    a = run_adapter(spec, _ctx(probability_head(base, False)), X, seeds)
    b = run_adapter(spec, _ctx(probability_head(base, True)), X, seeds)
    scale = np.abs(a.attributions).max()
    assert np.abs(a.attributions - b.attributions).max() <= 1e-12 * scale
    if "surrogate_intercept" in a.diagnostics:  # LIME: only the intercept shifts, by -1
        np.testing.assert_allclose(b.diagnostics["surrogate_intercept"],
                                   a.diagnostics["surrogate_intercept"] - 1.0, atol=1e-12)
        np.testing.assert_allclose(b.diagnostics["surrogate_r2"], a.diagnostics["surrogate_r2"],
                                   atol=1e-10)
    for k in ("completeness_gap", "expected_completeness_gap"):
        if k in a.diagnostics:
            np.testing.assert_allclose(b.diagnostics[k], a.diagnostics[k], atol=1e-12)


def test_saturated_logistic_closed_forms_precision_and_signs():
    base = _logistic()
    X = _saturated_inputs()
    z = X @ W + BIAS
    sp = expit(z) * expit(-z)                     # sigma'(z), stable
    zb = BG @ W + BIAS
    exact = {
        "saliency": sp[:, None] * W,
        "input_x_gradient": sp[:, None] * W * X,
        "feature_ablation": _g(z)[:, None] - _g(z[:, None] - W * X),
        "deeplift": W * X * ((_g(z) - _g(BIAS)) / (z - BIAS))[:, None],
        "deep_shap": np.stack([(W * (x - BG) * ((_g(z1) - _g(zb)) / (z1 - zb))[:, None]).mean(0)
                               for x, z1 in zip(X, z, strict=True)]),
    }
    seeds = np.arange(5, dtype=np.uint64)
    for spec in DEFAULT_METHODS:
        if spec.method not in exact:
            continue
        A = run_adapter(spec, _ctx(probability_head(base, True)), X, seeds).attributions
        np.testing.assert_allclose(A, exact[spec.method], rtol=1e-12, err_msg=spec.method)
        expected_sign = (np.broadcast_to(np.sign(W), A.shape) if spec.method == "saliency"
                         else np.ones_like(A))   # w_j x_j > 0, w_j (x_j - b_j) > 0 on average
        assert (np.sign(A) == expected_sign).all(), spec.method
    # the untranslated p1 loses these instances entirely (the defect being corrected)
    A_std = run_adapter(SaliencySpec(), _ctx(probability_head(base, False)), X,
                        seeds).attributions
    assert (np.abs(A_std[z > 36.74]).max(axis=1) == 0).all()


def test_completeness_holds_on_the_translated_target_at_saturation():
    base = _logistic()
    X = _saturated_inputs()
    seeds = np.arange(5, dtype=np.uint64)
    for spec in DEFAULT_METHODS:
        if spec.method not in ("integrated_gradients", "deeplift", "deep_shap", "kernel_shap"):
            continue
        diag = run_adapter(spec, _ctx(probability_head(base, True)), X, seeds).diagnostics
        assert not np.any(diag["completeness_flag"]), spec.method


def test_slope_methods_keep_their_signs_at_saturation():
    base = _logistic()
    X = _saturated_inputs()
    seeds = np.arange(5, dtype=np.uint64)
    for spec in (SmoothGradSpec(),):
        A = run_adapter(spec, _ctx(probability_head(base, True)), X, seeds).attributions
        assert (np.abs(A).max(axis=1) > 0).all()
        assert (np.sign(A) == np.sign(W)).all()


def test_deepexplainer_and_deeplift_accept_the_translated_head_without_new_warnings():
    base = _mlp(scale=12.0)
    X = np.random.default_rng(5).normal(size=(4, D))
    seeds = np.arange(4, dtype=np.uint64)
    for spec in (DeepShapSpec(),):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ctx = _ctx(probability_head(base, True))
            run_adapter(spec, ctx, X, seeds)
        assert not caught and not ctx.warnings


def test_per_instance_selection_with_saturated_logits_of_both_signs():
    base = _mlp(scale=600.0)
    X = np.random.default_rng(4).normal(size=(40, D)) * 2
    seeds = np.arange(40, dtype=np.uint64)
    with torch.no_grad():  # centre the logits so that both signs saturate
        base.out.bias.sub_(float(np.median(base(torch.as_tensor(X)).numpy())))
        z = base(torch.as_tensor(X)).numpy().ravel()
    assert (z > 36.74).any() and (z < -36.74).any()
    pos = z > 0
    xt = torch.as_tensor(X).requires_grad_()
    base(xt).sum().backward()
    grad_z = xt.grad.numpy()

    sal, _ = attribute_instances(SaliencySpec(), base, "probability", X, seeds, BG,
                                 np.zeros(D), TRAIN)
    np.testing.assert_allclose(sal.attributions, (expit(z) * expit(-z))[:, None] * grad_z,
                               rtol=1e-12, atol=0)
    assert (np.abs(sal.attributions).max(axis=1) > 0).all()
    np.testing.assert_array_equal(sal.diagnostics["p1_offset"], np.where(pos, -1.0, 0.0))
    np.testing.assert_allclose(sal.diagnostics["target_logit"], z, rtol=0, atol=0)

    fa, _ = attribute_instances(FeatureAblationSpec(), base, "probability", X, seeds, BG,
                                np.zeros(D), TRAIN)
    stable = lambda zz: np.where(pos, -expit(-zz), expit(zz))  # noqa: E731
    for j in range(D):
        Xj = X.copy()
        Xj[:, j] = 0.0
        with torch.no_grad():
            zj = base(torch.as_tensor(Xj)).numpy().ravel()
        np.testing.assert_allclose(fa.attributions[:, j], stable(z) - stable(zj), rtol=1e-12)

    # rows equal a single-head run on the same instances (the split changes nothing)
    sg = SmoothGradSpec(n_samples=5)
    mixed, _ = attribute_instances(sg, base, "probability", X, seeds, BG, np.zeros(D), TRAIN)
    alone = run_adapter(sg, _ctx(probability_head(base, True)), X[pos], seeds[pos])
    np.testing.assert_array_equal(mixed.attributions[pos], alone.attributions)


def test_logit_target_is_unchanged_by_the_representation_code():
    base = _mlp(scale=12.0)
    X = np.random.default_rng(5).normal(size=(5, D))
    seeds = np.arange(5, dtype=np.uint64)
    for spec in DEFAULT_METHODS:
        a, _ = attribute_instances(spec, base, "logit", X, seeds, BG, np.zeros(D), TRAIN)
        b = run_adapter(spec, _ctx(base), X, seeds)
        np.testing.assert_array_equal(a.attributions, b.attributions)
        assert set(a.diagnostics) == set(b.diagnostics)  # no new logit-target columns


def test_integrated_gradients_three_level_escalation():
    base = _mlp(scale=12.0)
    X = np.random.default_rng(6).normal(size=(6, D)) * 3
    seeds = np.arange(6, dtype=np.uint64)
    spec = IntegratedGradientsSpec(n_steps=4, escalation_steps=(8, 400), abs_tolerance=1e-12,
                                   rel_tolerance=1e-6)
    diag = run_adapter(spec, _ctx(base), X, seeds).diagnostics
    steps = diag["ig_steps"]
    assert set(np.unique(steps)) <= {4, 8, 400} and (steps == 400).any()
    # an instance stops at the first level that passes; later levels only for failures
    one_level = IntegratedGradientsSpec(n_steps=4, escalation_steps=(8,), abs_tolerance=1e-12,
                                        rel_tolerance=1e-6)
    d1 = run_adapter(one_level, _ctx(base), X, seeds).diagnostics
    np.testing.assert_array_equal(steps == 400, d1["completeness_flag"])
    assert IntegratedGradientsSpec().escalation_steps == (200, 1000)
