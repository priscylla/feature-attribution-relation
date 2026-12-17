"""Training runs: reproducibility, checkpoints, records, restart, identity (synthetic data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from farel.data.pipeline import DataBuildConfig, build_data, load_prepared
from farel.data.specs import EvalSubsetConfig, SyntheticDatasetSpec
from farel.models.architectures import build_model
from farel.models.specs import (
    AdamWSpec,
    LogisticSpec,
    MLPSpec,
    RunSpec,
    TrainingCheckpointSchedule,
    TrainingConfig,
)
from farel.models.training import (
    RUN_STAGE,
    checkpoint_name,
    load_metrics,
    load_model,
    load_predictions,
    load_run_info,
    run_id_for,
    run_seeds,
    train_run,
)
from farel.storage import ArtifactStore, read_parquet

DATA = DataBuildConfig(
    datasets=(SyntheticDatasetSpec(n_samples=500, n_features=5, n_informative=3,
                                   n_interactions=1, seed=2),),
    eval_subset=EvalSubsetConfig(max_size=60),
)
TRAIN = TrainingConfig(max_steps=40, checkpoints=TrainingCheckpointSchedule(n_points=6))


def _prepared(store: ArtifactStore):
    return build_data(DATA, store, Path("unused-cache")).iloc[0]


@pytest.fixture
def prepared(store):
    return _prepared(store)


def _spec(model=None, seed=0, training=TRAIN) -> RunSpec:
    return RunSpec(model=model or MLPSpec(hidden=(16, 16)), training=training, seed=seed)


def test_bitwise_reproducible_across_stores(tmp_path, prepared, store):
    other = ArtifactStore(tmp_path / "other")
    d2 = _prepared(other)
    assert d2.prepared_id == prepared.prepared_id
    for model in (LogisticSpec(), MLPSpec(hidden=(16, 16))):
        a = train_run(store, prepared.prepared_id, prepared.dataset_key, _spec(model))
        b = train_run(other, d2.prepared_id, d2.dataset_key, _spec(model))
        assert a == b
        assert store.marker(RUN_STAGE, a)["files"] == other.marker(RUN_STAGE, b)["files"]


def test_checkpoint_zero_is_the_initialisation_and_reload_reproduces_logits(store, prepared):
    spec = _spec()
    rid = train_run(store, prepared.prepared_id, prepared.dataset_key, spec)
    info = load_run_info(store, rid)
    init_seed = run_seeds(spec, prepared.prepared_id)["init"]
    init = build_model(spec.model, info["n_features"], init_seed)
    saved = load_file(str(store.path(RUN_STAGE, rid) / checkpoint_name(0)))
    for k, v in init.state_dict().items():
        assert torch.equal(saved[k], v), k
    data = load_prepared(store, prepared.prepared_id)
    preds = load_predictions(store, rid)
    for step in info["checkpoint_steps"]:
        model = load_model(store, rid, step)
        with torch.no_grad():
            z = model(torch.from_numpy(data.X.astype(np.float32))).reshape(-1).numpy()
        stored = preds[preds.step == step].sort_values("_instance_id")
        order = np.argsort(data.instance_id)
        np.testing.assert_array_equal(stored["logit"].to_numpy(), z[order])
    with pytest.raises(ValueError):
        load_model(store, rid, 3)  # not a scheduled step


def test_records_cover_every_instance_and_checkpoint(store, prepared):
    rid = train_run(store, prepared.prepared_id, prepared.dataset_key, _spec())
    info = load_run_info(store, rid)
    data = load_prepared(store, prepared.prepared_id)
    preds = load_predictions(store, rid)
    steps = info["checkpoint_steps"]
    assert steps[0] == 0 and steps[-1] == TRAIN.max_steps
    assert len(preds) == len(data.instance_id) * len(steps)
    for s in steps:
        p = preds[preds.step == s]
        assert sorted(p["_instance_id"]) == sorted(data.instance_id)
        assert set(p["partition"]) == {"train", "val", "test"}
    assert preds["logit"].dtype == np.float32
    metrics = load_metrics(store, rid)
    assert list(metrics.step) == steps
    assert not [c for c in metrics.columns if "test" in c]  # no test metric in M3
    assert info["selection"]["selected_step"] >= 1


def test_step_examples_and_epoch_accounting_with_partial_batches(store, prepared):
    spec = _spec(training=TRAIN.model_copy(update={"batch_size": 128}))
    rid = train_run(store, prepared.prepared_id, prepared.dataset_key, spec)
    info = load_run_info(store, rid)
    n_train = info["n_instances"]["train"]
    assert n_train % 128 != 0  # the setting exercises a partial last batch
    mb = read_parquet(store.path(RUN_STAGE, rid) / "minibatch_loss.parquet")
    per_epoch = [128] * (n_train // 128) + [n_train % 128]
    expected = np.cumsum((per_epoch * 20)[: TRAIN.max_steps])
    np.testing.assert_array_equal(mb["examples_seen"].to_numpy(), expected)
    np.testing.assert_allclose(mb["epochs"].to_numpy(), expected / n_train)
    assert info["steps_per_epoch"] == len(per_epoch)
    m = load_metrics(store, rid).set_index("step")
    assert m.loc[0, "examples_seen"] == 0
    assert m.loc[TRAIN.max_steps, "examples_seen"] == expected[-1]


def test_interrupted_run_leaves_no_artifact_and_rerun_is_identical(tmp_path, store, prepared):
    spec = _spec()

    def crash(step: int) -> None:
        if step == 17:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_run(store, prepared.prepared_id, prepared.dataset_key, spec, step_callback=crash)
    rid = run_id_for(prepared.prepared_id, prepared.dataset_key, spec)
    assert not store.is_complete(RUN_STAGE, rid)
    assert not store.path(RUN_STAGE, rid).exists()
    assert train_run(store, prepared.prepared_id, prepared.dataset_key, spec) == rid
    clean = ArtifactStore(tmp_path / "clean")
    d = _prepared(clean)
    train_run(clean, d.prepared_id, d.dataset_key, spec)
    assert store.marker(RUN_STAGE, rid)["files"] == clean.marker(RUN_STAGE, rid)["files"]


def test_run_id_changes_with_every_configuration_field(prepared):
    base = _spec()
    variants = [
        _spec(seed=1), _spec(model=LogisticSpec()), _spec(model=MLPSpec(hidden=(16,))),
        _spec(training=TRAIN.model_copy(update={"max_steps": 41})),
        _spec(training=TRAIN.model_copy(update={"batch_size": 64})),
        _spec(training=TRAIN.model_copy(update={"optimizer": AdamWSpec(lr=2e-3)})),
        _spec(training=TRAIN.model_copy(update={"optimizer": AdamWSpec(weight_decay=0.0)})),
        _spec(training=TRAIN.model_copy(
            update={"checkpoints": TrainingCheckpointSchedule(n_points=7)})),
        _spec(training=TRAIN.model_copy(update={"num_threads": 2})),
        _spec(training=TRAIN.model_copy(update={"eval_chunk_size": 100})),
    ]
    ids = {run_id_for(prepared.prepared_id, prepared.dataset_key, s) for s in [base, *variants]}
    assert len(ids) == len(variants) + 1
    assert run_id_for("prep-other", prepared.dataset_key, base) != run_id_for(
        prepared.prepared_id, prepared.dataset_key, base)


def test_global_torch_state_is_restored(store, prepared):
    threads, det = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    train_run(store, prepared.prepared_id, prepared.dataset_key, _spec())
    assert torch.get_num_threads() == threads
    assert torch.are_deterministic_algorithms_enabled() == det


def test_same_seed_gives_same_batch_order_across_models(prepared):
    a = run_seeds(_spec(model=LogisticSpec()), prepared.prepared_id)
    b = run_seeds(_spec(model=MLPSpec()), prepared.prepared_id)
    assert a["batches"] == b["batches"] and a["init"] != b["init"]


def test_experiment_driver_report_and_reproducibility_check(tmp_path, store):
    import yaml

    from farel.data.feature_types import FeatureOverrides
    from farel.data.rules import DatasetRules
    from farel.models.experiment import (
        ExperimentConfig,
        check_reproducibility,
        planned_runs,
        run_experiment,
    )
    from farel.models.report import learning_curves, run_summary

    data_cfg = tmp_path / "data.yaml"
    data_cfg.write_text(yaml.safe_dump(DATA.model_dump(mode="json")))
    cfg = ExperimentConfig(name="t", data_config=str(data_cfg),
                           models=(LogisticSpec(), MLPSpec(hidden=(8,))),
                           training=TRAIN, seeds=(0, 1))
    args = (store, tmp_path / "cache", FeatureOverrides(), DatasetRules(rules_version=0))
    planned, _ = planned_runs(cfg, *args)
    assert len(planned) == 4 and not store.list_ids(RUN_STAGE)  # planning never trains
    first = run_experiment(cfg, *args)
    assert first.created.all() and list(first.run_id) == list(planned.run_id)
    assert not run_experiment(cfg, *args).created.any()  # complete runs are reused
    assert first.selection_id.notna().all()
    summary = run_summary(store, first.run_id.iloc[1])
    assert summary["final_step"] == TRAIN.max_steps and summary["all_losses_finite"]
    assert 1 <= summary["primary_step"] <= summary["max_auc_step"]
    assert summary["min_loss_step"] >= 1
    assert 0.0 <= summary["final_val_frac_saturated"] <= 1.0
    curves = learning_curves(store, list(first.run_id))
    assert len(curves) == 4 * len(load_run_info(store, first.run_id.iloc[0])["checkpoint_steps"])
    check = check_reproducibility(cfg, store, ArtifactStore(tmp_path / "scratch"),
                                  tmp_path / "cache", FeatureOverrides(),
                                  DatasetRules(rules_version=0), sample=2)
    assert list(check.status) == ["identical", "identical"]


def test_selection_stage_reselects_without_retraining(tmp_path, store, prepared):
    import yaml

    from farel.data.feature_types import FeatureOverrides
    from farel.data.rules import DatasetRules
    from farel.models.experiment import ExperimentConfig, select_experiment
    from farel.models.selection import (
        SELECTION_STAGE,
        compute_selection,
        load_selection,
        select_run,
        selection_id_for,
    )
    from farel.models.specs import CheckpointSelectionRule

    rid = train_run(store, prepared.prepared_id, prepared.dataset_key, _spec())
    run_files = store.marker(RUN_STAGE, rid)["files"]
    default, loose = CheckpointSelectionRule(), CheckpointSelectionRule(tolerance=0.05)
    a, b = select_run(store, rid, default), select_run(store, rid, loose)
    assert a != b and a == selection_id_for(rid, default)
    assert select_run(store, rid, default) == a  # reused
    assert store.marker(RUN_STAGE, rid)["files"] == run_files  # run untouched
    sa, sb = load_selection(store, a), load_selection(store, b)
    assert sa["primary"]["step"] <= sa["max_val_roc_auc"]["step"]
    assert sb["primary"]["step"] <= sa["primary"]["step"]  # wider tolerance: not later
    assert sa["primary"]["step"] in sa["steps_within_tolerance"]
    assert sa["max_val_roc_auc"]["step"] == load_run_info(store, rid)["selection"]["selected_step"]
    assert sa["min_val_loss"]["step"] == load_run_info(store, rid)["selection"]["min_val_loss_step"]
    assert sa == load_selection(store, a) and "not statistical equivalence" in sa["rule_note"]
    assert compute_selection(load_metrics(store, rid), default)["primary"] == sa["primary"]

    data_cfg = tmp_path / "data.yaml"
    data_cfg.write_text(yaml.safe_dump(DATA.model_dump(mode="json")))
    cfg = ExperimentConfig(name="t", data_config=str(data_cfg), models=(MLPSpec(hidden=(16, 16)),),
                           training=TRAIN, seeds=(0,))
    out = select_experiment(cfg, store, tmp_path / "cache", FeatureOverrides(),
                            DatasetRules(rules_version=0))
    assert list(out.selection_id) == [a] and not out.selection_created.any()
    assert store.list_ids(RUN_STAGE) == [rid]  # selection never trains
    missing = cfg.model_copy(update={"seeds": (5,)})
    with pytest.raises(ValueError, match="not trained"):
        select_experiment(missing, store, tmp_path / "cache", FeatureOverrides(),
                          DatasetRules(rules_version=0))
    assert len(store.list_ids(SELECTION_STAGE)) == 2
