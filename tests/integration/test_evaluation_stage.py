"""Evaluation stage on a trained synthetic run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from farel.data.pipeline import DataBuildConfig, build_data, load_eval_set
from farel.data.specs import EvalSubsetConfig, SyntheticDatasetSpec
from farel.evaluation.specs import EvaluationConfig
from farel.evaluation.stage import EVAL_STAGE, evaluate_run, load_evaluation_table
from farel.models.selection import SELECTION_STAGE, load_selection, select_run
from farel.models.specs import (
    CheckpointSelectionRule,
    MLPSpec,
    RunSpec,
    TrainingCheckpointSchedule,
    TrainingConfig,
)
from farel.models.training import RUN_STAGE, load_run_info, train_run
from farel.storage import ArtifactStore

DATA = DataBuildConfig(
    datasets=(SyntheticDatasetSpec(n_samples=700, n_features=5, n_informative=3,
                                   n_interactions=1, seed=4),),
    eval_subset=EvalSubsetConfig(max_size=80),
)
SPEC = RunSpec(model=MLPSpec(hidden=(16,)), seed=0,
               training=TrainingConfig(max_steps=60,
                                       checkpoints=TrainingCheckpointSchedule(n_points=6)))
CFG = EvaluationConfig(bootstrap_n=100)


def _evaluated(store: ArtifactStore):
    d = build_data(DATA, store, Path("unused")).iloc[0]
    rid = train_run(store, d.prepared_id, d.dataset_key, SPEC)
    sid = select_run(store, rid, CheckpointSelectionRule())
    eid = evaluate_run(store, rid, d.split_id, d.eval_set_id, sid, CFG)
    return d, rid, sid, eid


@pytest.fixture
def evaluated(store):
    return _evaluated(store)


def test_evaluation_tables_are_complete(store, evaluated):
    d, rid, sid, eid = evaluated
    steps = load_run_info(store, rid)["checkpoint_steps"]
    g = load_evaluation_table(store, eid, "global_metrics")
    assert set(g.step) == set(steps) and set(g.eval_set) == {"test", "subset"}
    assert set(g.threshold) == {"none", "p0_5", "val_balacc", "train_prior"}
    assert (g.loc[g.value.isna(), "status"] != "ok").all()
    subset = set(load_eval_set(store, d.eval_set_id).tolist())
    inst = load_evaluation_table(store, eid, "instances")
    assert len(inst) == len(subset) * len(steps) and set(inst["_instance_id"]) == subset
    for col in ("logit", "abs_logit", "true_class_logit", "p1", "confidence", "p_true",
                "log_p_true", "confidence_saturated", "correct_p0_5", "p_true_ts"):
        assert col in inst
    np.testing.assert_array_equal(inst.correct_p0_5, (inst.logit >= 0) == (inst.y == 1))
    sub = load_evaluation_table(store, eid, "subgroups")
    cells = ["n_correct_class0", "n_correct_class1", "n_incorrect_class0", "n_incorrect_class1"]
    assert (sub[cells].sum(axis=1) == sub.n).all()
    assert (sub.n_correct_class1_insufficient == (sub.n_correct_class1 < 30)).all()
    ck = load_evaluation_table(store, eid, "checkpoints")
    sel = load_selection(store, sid)
    assert int(ck.loc[ck.is_primary, "step"].iloc[0]) == sel["primary"]["step"]
    assert ck.loc[ck.step == 0, "regime"].iloc[0] == "initial"
    boot = load_evaluation_table(store, eid, "bootstrap")
    assert {"test", "subset"} == set(boot.eval_set)
    assert (boot.loc[boot.metric == "roc_auc", "n_valid"] > 0).all()


def test_evaluation_never_feeds_selection(store, evaluated):
    _, rid, sid, eid = evaluated
    assert store.marker(EVAL_STAGE, eid)["parents"][-1] == sid
    assert store.marker(SELECTION_STAGE, sid)["parents"] == [rid]  # validation metrics only
    assert set(store.list_ids(SELECTION_STAGE)) == {sid}
    assert store.list_ids(RUN_STAGE) == [rid]


def test_evaluation_is_bitwise_reproducible(tmp_path, store, evaluated):
    *_, eid = evaluated
    other = ArtifactStore(tmp_path / "other")
    *_, eid2 = _evaluated(other)
    assert eid == eid2
    assert store.marker(EVAL_STAGE, eid)["files"] == other.marker(EVAL_STAGE, eid2)["files"]
