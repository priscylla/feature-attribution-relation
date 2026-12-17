"""M3 building blocks: architectures, schedules, probabilities, metrics, selection, configs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from pydantic import ValidationError
from sklearn.metrics import log_loss

from farel.models.architectures import build_model, n_parameters
from farel.models.experiment import ExperimentConfig
from farel.models.metrics import (
    balanced_accuracy_threshold,
    min_val_loss_checkpoint,
    prior_threshold,
    select_checkpoint,
)
from farel.models.probability import bce, confidence, log_p0, log_p1, p0, p1, p_true
from farel.models.schedule import attribution_steps, training_steps
from farel.models.specs import (
    AttributionCheckpointSchedule,
    LogisticSpec,
    MLPSpec,
    RunSpec,
    TrainingCheckpointSchedule,
    TrainingConfig,
)

# --------------------------------------------------------------------------- architectures


def test_logistic_is_a_single_linear_layer():
    m = build_model(LogisticSpec(), 7, init_seed=1)
    linears = [x for x in m.modules() if isinstance(x, torch.nn.Linear)]
    assert len(linears) == 1 and (linears[0].in_features, linears[0].out_features) == (7, 1)
    assert n_parameters(m) == 8
    assert m(torch.zeros(4, 7)).shape == (4, 1)


def test_mlp_structure_relus_are_distinct_and_not_inplace():
    m = build_model(MLPSpec(hidden=(128, 128)), 10, init_seed=1)
    relus = [x for x in m.modules() if isinstance(x, torch.nn.ReLU)]
    assert len(relus) == 2 and relus[0] is not relus[1]
    assert not any(r.inplace for r in relus)
    assert n_parameters(m) == 10 * 128 + 128 + 128 * 128 + 128 + 128 + 1
    assert all(p.dtype == torch.float32 for p in m.parameters())


def test_initialisation_is_seeded_and_leaves_global_rng_untouched():
    state = torch.random.get_rng_state()
    a, b = build_model(MLPSpec(), 5, 3), build_model(MLPSpec(), 5, 3)
    c = build_model(MLPSpec(), 5, 4)
    assert torch.equal(torch.random.get_rng_state(), state)
    for (ka, va), (_, vb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert torch.equal(va, vb), ka
    assert not all(torch.equal(va, vc) for va, vc in zip(a.state_dict().values(),
                                                          c.state_dict().values(), strict=True))


# --------------------------------------------------------------------------- schedules


def test_default_training_schedule():
    steps = training_steps(TrainingCheckpointSchedule(), 10_000)
    assert len(steps) == 30
    assert steps[:6] == (0, 1, 2, 3, 4, 5) and steps[-3:] == (5298, 7279, 10_000)
    assert list(steps) == sorted(set(steps))


def test_training_schedule_small_budget_keeps_initial_and_final():
    assert training_steps(TrainingCheckpointSchedule(n_points=30), 3) == (0, 1, 2, 3)
    assert training_steps(TrainingCheckpointSchedule(n_points=1), 50) == (0, 1, 50)


def test_attribution_schedule_is_independent_subset():
    stored = training_steps(TrainingCheckpointSchedule(), 10_000)
    assert attribution_steps(AttributionCheckpointSchedule(), stored) == stored
    sub = attribution_steps(AttributionCheckpointSchedule(kind="log_subset", n_points=8),
                            stored, selected_step=161)
    assert set(sub) <= set(stored) and {0, 161, 10_000} <= set(sub) and len(sub) < len(stored)
    explicit = AttributionCheckpointSchedule(kind="explicit", steps=(0, 45, 10_000))
    assert attribution_steps(explicit, stored) == (0, 45, 10_000)
    with pytest.raises(ValueError, match="not stored"):
        attribution_steps(AttributionCheckpointSchedule(kind="explicit", steps=(46,)), stored)
    with pytest.raises(ValidationError):
        AttributionCheckpointSchedule(kind="log_subset")


# --------------------------------------------------------------------------- probabilities


def test_probabilities_are_stable_for_extreme_logits():
    z = np.array([-1e4, -40.0, 0.0, 40.0, 1e4])
    for f in (p1, p0, log_p1, log_p0, confidence):
        assert np.isfinite(f(z)).all(), f.__name__
    assert p0(np.array([40.0]))[0] > 0  # 1 - p1 would round to 0
    assert log_p0(np.array([1e4]))[0] == pytest.approx(-1e4)
    assert bce(np.array([1e4]), np.array([0])) == pytest.approx(1e4)


def test_probabilities_match_naive_formulas_in_range():
    rng = np.random.default_rng(0)
    z = rng.normal(scale=3, size=200)
    y = rng.integers(0, 2, size=200)
    p = 1 / (1 + np.exp(-z))
    np.testing.assert_allclose(p1(z), p, rtol=1e-12)
    np.testing.assert_allclose(p_true(z, y), np.where(y == 1, p, 1 - p), rtol=1e-10)
    np.testing.assert_allclose(confidence(z), np.maximum(p, 1 - p), rtol=1e-12)
    assert bce(z, y) == pytest.approx(log_loss(y, p), rel=1e-10)


# --------------------------------------------------------------------------- metrics


def test_balanced_accuracy_threshold():
    z = np.array([-3.0, -2.0, -1.0, 0.5, 1.0, 2.0])
    y = np.array([0, 0, 0, 1, 1, 1])
    t = balanced_accuracy_threshold(z, y)
    assert t["threshold_logit"] == 0.5 and t["balanced_accuracy"] == 1.0
    assert t["threshold_p1"] == pytest.approx(1 / (1 + np.exp(-0.5)))
    assert np.isnan(balanced_accuracy_threshold(z, np.zeros(6))["threshold_logit"])
    pr = prior_threshold(np.array([0, 0, 0, 1]))
    assert pr["threshold_p1"] == 0.25 and pr["threshold_logit"] == pytest.approx(np.log(1 / 3))


def test_selection_excludes_initialisation_and_prefers_earliest():
    m = pd.DataFrame({"step": [0, 1, 5, 10, 20],
                      "val_roc_auc": [0.99, 0.70, 0.90, 0.90, 0.85],
                      "val_loss": [0.1, 0.6, 0.4, 0.3, 0.3]})
    assert select_checkpoint(m) == 5
    assert min_val_loss_checkpoint(m) == 10
    assert select_checkpoint(m[m.step == 0]) is None


# --------------------------------------------------------------------------- configs


def test_defaults_are_the_approved_decisions():
    t = TrainingConfig()
    assert (t.optimizer.lr, t.optimizer.weight_decay, t.batch_size, t.max_steps) == (
        1e-3, 1e-4, 256, 10_000)
    assert (t.checkpoints.n_points, t.dtype, t.num_threads) == (30, "float32", 1)
    assert MLPSpec().hidden == (128, 128)


def test_experiment_config_validation():
    base = {"name": "x", "models": [{"kind": "logistic"}], "seeds": [0]}
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(base)  # no data source
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({**base, "manifest": "m.yaml"})  # no dataset keys
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({**base, "data_config": "d.yaml", "seeds": [1, 1]})
    cfg = ExperimentConfig.model_validate(
        {**base, "data_config": "d.yaml", "models": [{"kind": "logistic"}, {"kind": "mlp"}],
         "seeds": [0, 1]})
    specs = cfg.run_specs()
    assert len(specs) == 4 and all(isinstance(s, RunSpec) for s in specs)
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({**base, "data_config": "d.yaml", "typo": 1})
