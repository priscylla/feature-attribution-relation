"""Attribution stages on trained synthetic runs (M5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from farel.attribution.specs import (
    AttributionSettings,
    GradientShapSpec,
    KernelShapSpec,
    LimeSpec,
    SmoothGradSpec,
)
from farel.attribution.stage import (
    ATTR_STAGE,
    BG_STAGE,
    attribute_run,
    attribution_columns,
    load_attribution_meta,
    load_attributions,
    load_background,
    materialize_background,
    true_class_attributions,
)
from farel.data.feature_types import FeatureOverrides
from farel.data.pipeline import DataBuildConfig, build_data, load_eval_set, load_prepared
from farel.data.rules import DatasetRules
from farel.data.specs import EvalSubsetConfig, SyntheticDatasetSpec
from farel.models.experiment import ExperimentConfig
from farel.models.specs import (
    LogisticSpec,
    MLPSpec,
    RunSpec,
    TrainingCheckpointSchedule,
    TrainingConfig,
)
from farel.models.training import load_model, load_run_info, train_run
from farel.storage import ArtifactStore

DATA = DataBuildConfig(
    datasets=(SyntheticDatasetSpec(n_samples=500, n_features=5, n_informative=3,
                                   n_interactions=1, seed=8),),
    eval_subset=EvalSubsetConfig(max_size=12),
)
TRAIN = TrainingConfig(max_steps=30, checkpoints=TrainingCheckpointSchedule(n_points=4))
FAST = AttributionSettings(
    methods=(*(s for s in AttributionSettings().methods
               if s.method not in ("smoothgrad", "gradient_shap", "kernel_shap", "lime")),
             SmoothGradSpec(n_samples=10), GradientShapSpec(n_samples=50),
             KernelShapSpec(n_samples=300), LimeSpec(n_samples=300)),
    background={"size": 20},
)


def _setup(store: ArtifactStore, model=None):
    d = build_data(DATA, store, Path("unused")).iloc[0]
    rid = train_run(store, d.prepared_id, d.dataset_key,
                    RunSpec(model=model or MLPSpec(hidden=(8,)), training=TRAIN, seed=0))
    bg = materialize_background(store, d.prepared_id, FAST.background)
    return d, rid, bg


@pytest.fixture
def setup(store):
    return _setup(store)


def _attribute_all(store, d, rid, bg, settings=FAST):
    steps = load_run_info(store, rid)["checkpoint_steps"]
    return {s.method: attribute_run(store, rid, d.prepared_id, d.eval_set_id, bg, s, settings,
                                    steps) for s in settings.methods}, steps


def test_all_methods_all_checkpoints_complete_and_checked(store, setup):
    d, rid, bg = setup
    ids, steps = _attribute_all(store, d, rid, bg)
    subset = load_eval_set(store, d.eval_set_id)
    n_features = len(load_prepared(store, d.prepared_id).feature_names)
    for method, aid in ids.items():
        df = load_attributions(store, aid)
        assert len(df) == len(steps) * len(subset), method
        assert list(df.columns[2:]) == attribution_columns(n_features)
        assert np.isfinite(df[attribution_columns(n_features)].to_numpy()).all()
        meta = load_attribution_meta(store, aid)
        assert meta["float64_check_all_pass"], method
        assert meta["n_completeness_flags"] in (None, 0), method
        assert store.verify(ATTR_STAGE, aid) == []
    assert len(store.list_ids(BG_STAGE)) == 1


def test_background_is_shared_and_drawn_from_training(store, setup):
    d, rid, bg = setup
    other = train_run(store, d.prepared_id, d.dataset_key,
                      RunSpec(model=LogisticSpec(), training=TRAIN, seed=1))
    assert materialize_background(store, d.prepared_id, FAST.background) == bg  # shared
    assert other != rid
    data = load_prepared(store, d.prepared_id)
    train_ids, _, _ = data.part("train")
    from farel.storage import read_parquet

    ids = read_parquet(store.path(BG_STAGE, bg) / "background.parquet")["_instance_id"]
    assert set(ids) <= set(train_ids) and len(set(ids)) == FAST.background.size
    assert load_background(store, bg).shape == (20, len(data.feature_names))


def test_caching_and_bitwise_reproducibility(tmp_path, store, setup):
    d, rid, bg = setup
    ids, _ = _attribute_all(store, d, rid, bg)
    n = len(store.list_ids(ATTR_STAGE))
    again, _ = _attribute_all(store, d, rid, bg)
    assert again == ids and len(store.list_ids(ATTR_STAGE)) == n  # reused
    other = ArtifactStore(tmp_path / "other")
    d2, rid2, bg2 = _setup(other)
    ids2, _ = _attribute_all(other, d2, rid2, bg2)
    assert ids2 == ids
    for m in ids:
        assert store.marker(ATTR_STAGE, ids[m])["files"] == other.marker(
            ATTR_STAGE, ids2[m])["files"], m


def test_stored_logistic_attributions_match_closed_forms(store):
    d, rid, bg = _setup(store, model=LogisticSpec())
    ids, steps = _attribute_all(store, d, rid, bg)
    data = load_prepared(store, d.prepared_id)
    subset = load_eval_set(store, d.eval_set_id)
    pos = {int(i): k for k, i in enumerate(data.instance_id)}
    X = data.X[[pos[int(i)] for i in subset]].astype(np.float64)
    step = steps[-1]
    w = load_model(store, rid, step).out.weight.detach().double().numpy().ravel()
    cols = attribution_columns(X.shape[1])

    def at(method):
        df = load_attributions(store, ids[method])
        return df[df.step == step][cols].to_numpy()

    np.testing.assert_allclose(at("saliency"), np.tile(w, (len(X), 1)), atol=1e-10)
    for m in ("input_x_gradient", "integrated_gradients", "deeplift", "feature_ablation"):
        np.testing.assert_allclose(at(m), w * X, atol=1e-7, err_msg=m)
    bbar = load_background(store, bg).mean(0)
    for m in ("deep_shap", "kernel_shap"):
        np.testing.assert_allclose(at(m), w * (X - bbar), atol=1e-7, err_msg=m)
    assert (np.sign(at("lime")) == np.sign(np.tile(w, (len(X), 1)))).mean() > 0.95


def test_probability_target_is_a_separate_artifact_with_p1(store, setup):
    d, rid, bg = setup
    steps = [load_run_info(store, rid)["checkpoint_steps"][-1]]
    sal = FAST.methods[0]
    a = attribute_run(store, rid, d.prepared_id, d.eval_set_id, bg, sal, FAST, steps)
    prob = FAST.model_copy(update={"target": "probability"})
    b = attribute_run(store, rid, d.prepared_id, d.eval_set_id, bg, sal, prob, steps)
    assert a != b and load_attribution_meta(store, b)["target"] == "probability"
    A = load_attributions(store, a)[attribution_columns(5)].to_numpy()
    B = load_attributions(store, b)[attribution_columns(5)].to_numpy()
    ratio = B / A
    assert np.all(ratio > 0) and np.allclose(ratio, ratio[:, :1])  # positive scalar per row


def test_true_class_attributions_flip_sign_for_class_zero():
    a = np.array([[1.0, -2.0], [3.0, 0.5]])
    np.testing.assert_array_equal(true_class_attributions(a, np.array([1, 0])),
                                  [[1.0, -2.0], [-3.0, -0.5]])


def test_experiment_driver_and_stability_calibration(tmp_path, store):
    from farel.attribution.experiment import (
        attribute_experiment,
        calibrate_budgets,
        float64_checks,
    )

    data_cfg = tmp_path / "data.yaml"
    data_cfg.write_text(yaml.safe_dump(DATA.model_dump(mode="json")))
    cfg = ExperimentConfig(name="t", data_config=str(data_cfg),
                           models=(MLPSpec(hidden=(8,)),), training=TRAIN, seeds=(0,),
                           attribution=FAST)
    args = (store, tmp_path / "cache", FeatureOverrides(), DatasetRules(rules_version=0))
    from farel.models.experiment import run_experiment

    run_experiment(cfg, *args)
    rows = attribute_experiment(cfg, *args, labelled_only=True, methods=["saliency", "lime"])
    assert set(rows.method) == {"saliency", "lime"} and (rows.n_steps <= 4).all()
    checks = float64_checks(cfg, *args)
    assert checks["pass"].all() and (checks.n_sign_changes == 0).all()
    with torch.random.fork_rng():
        results = calibrate_budgets(cfg, *args)
    assert {r["method"] for r in results} == {"smoothgrad", "gradient_shap", "kernel_shap",
                                              "lime"}
    for r in results:
        assert r["levels"][0]["runs"][0]["n"] == 12
