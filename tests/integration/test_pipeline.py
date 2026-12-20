"""Stage runner (M7): end-to-end execution of a synthetic experiment from configuration,
dry-run planning, cache reuse, worker counts, task orders, interruption and resumption,
failures, partial experiments, sharding and streaming-analysis equivalence."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from farel.analysis.stage import (
    ANALYSIS_RUN_STAGE,
    ANALYSIS_STAGE,
    STREAMED,
    analysis_run_id_for,
    load_analysis_meta,
    load_analysis_table,
    stream_concat,
)
from farel.data.pipeline import dataset_key
from farel.data.specs import SyntheticDatasetSpec
from farel.pipeline.execute import FAIL_ENV, run, shard_of
from farel.pipeline.plan import STAGES, Context, Selection, build_plan, classify
from farel.pipeline.summary import stage_summary, stale_temporaries
from farel.storage import ArtifactStore, read_parquet

REPO = Path(__file__).resolve().parents[2]
DATASETS = [dict(source="synthetic", n_samples=400, n_features=5, n_informative=3,
                 n_interactions=1, seed=21 + i) for i in range(2)]
STAGE_DIRS = ("datasets", "splits", "prepared", "eval_sets", "runs", "selections",
              "evaluations", "backgrounds", "attributions", "vector_diagnostics", "agreements",
              ANALYSIS_RUN_STAGE, ANALYSIS_STAGE)


def write_experiment(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    data = {"datasets": DATASETS, "splits": [{"seed": 0}], "eval_subset": {"max_size": 32}}
    (root / "data.yaml").write_text(yaml.safe_dump(data))
    keys = [dataset_key(SyntheticDatasetSpec(**d)) for d in DATASETS]
    units = {"units": [{"dataset_key": k, "family": f"family-{i}", "origin": "simulated"}
                       for i, k in enumerate(keys)]}
    (root / "units.yaml").write_text(yaml.safe_dump(units))
    exp = {
        "name": "pipeline-test", "data_config": str(root / "data.yaml"),
        "models": [{"kind": "mlp", "hidden": [8]}, {"kind": "logistic"}],
        "training": {"max_steps": 30, "checkpoints": {"kind": "log", "n_points": 8}},
        "seeds": [0],
        "evaluation": {"bootstrap_n": 0},
        "attribution": {"background": {"size": 16}, "methods": [
            {"method": "saliency"}, {"method": "input_x_gradient"},
            {"method": "integrated_gradients"}, {"method": "smoothgrad", "n_samples": 4},
            {"method": "gradient_shap", "n_samples": 20}, {"method": "deeplift"},
            {"method": "feature_ablation"}, {"method": "deep_shap"},
            {"method": "kernel_shap", "n_samples": 64}, {"method": "lime", "n_samples": 100}]},
        "analysis": {"n_boot": 100, "units_manifest": str(root / "units.yaml")},
    }
    (root / "experiment.yaml").write_text(yaml.safe_dump(exp))
    return root / "experiment.yaml"


def context(config: Path, store: Path) -> Context:
    return Context(str(config), str(store), str(store.parent / "cache"),
                   str(REPO / "configs/datasets/feature_overrides.yaml"),
                   str(REPO / "configs/datasets/dataset_rules.yaml"))


def file_hashes(store: Path, stages=STAGE_DIRS) -> dict[tuple[str, str], dict[str, str]]:
    s = ArtifactStore(store)
    return {(st, i): {k: v["sha256"] for k, v in s.marker(st, i)["files"].items()}
            for st in stages for i in s.list_ids(st)}


def clone_upstream(src: Path, dst: Path, stages: tuple[str, ...]) -> None:
    dst.mkdir(parents=True)
    for st in stages:
        if (src / st).is_dir():
            shutil.copytree(src / st, dst / st, ignore=shutil.ignore_patterns(".tmp"))


@pytest.fixture(scope="module")
def exp(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    config = write_experiment(root / "configs")
    store = root / "reference" / "artifacts"
    rep = run(context(config, store), workers=0)
    return {"root": root, "config": config, "store": store, "report": rep}


def test_dry_run_plans_without_executing(tmp_path):
    config = write_experiment(tmp_path / "configs")
    store = tmp_path / "empty" / "artifacts"
    ctx = context(config, store)
    cfg, st, _c, o, r = ctx.load()
    tasks = classify(build_plan(cfg, st, o, r), st, Selection())
    assert not store.exists()  # planning never writes
    status = {(t.stage, t.key.get("target")): t.status for t in tasks}
    assert status[("data", None)] == "ready"
    assert status[("train", None)] == "waiting"
    assert status[("attribute", "logit")] == "waiting"  # logit steps known from the schedule
    assert status[("attribute", "probability")] == "unresolved"  # needs the selection
    assert status[("analysis", None)] == "unresolved"
    summ = stage_summary(tasks).set_index("stage")
    assert list(summ.index) == list(STAGES)
    assert summ.loc["attribute", "todo"] == 2 * 2 * 2 * 10  # datasets x models x targets x 10
    assert summ.loc["attribute", "est_cpu_h"] > 0


def test_end_to_end_complete_and_cached(exp):
    rep = exp["report"]
    assert not rep.failed and rep.selection_complete and rep.experiment_complete
    assert set(rep.final.status) == {"cached"}
    meta = load_analysis_meta(ArtifactStore(exp["store"]), rep.analysis_id)
    assert meta["completeness"]["complete"] and meta["completeness"]["n_planned"] == 8
    assert meta["units"]["mapping"][0]["family"].startswith("family-")
    assert len(meta["analysis_run_ids"]) == 8
    # every planned stage produced its artifacts; nothing executed twice
    stages = [r["stage"] for r in rep.results]
    assert stages.count("attribute") == 80 and stages.count("analysis") == 1
    again = run(context(exp["config"], exp["store"]), workers=0)
    assert again.results == [] and again.analysis_id == rep.analysis_id
    s = ArtifactStore(exp["store"])
    for st in STAGE_DIRS:
        for i in s.list_ids(st):
            assert s.verify(st, i) == [], (st, i)
    assert stale_temporaries(exp["store"]) == []


def test_worker_count_and_order_do_not_change_artifacts(exp, tmp_path):
    store = tmp_path / "artifacts"
    rep = run(context(exp["config"], store), workers=2, order="random", order_seed=7)
    assert rep.experiment_complete and rep.analysis_id == exp["report"].analysis_id
    assert file_hashes(store) == file_hashes(exp["store"])


def test_interrupted_run_resumes_to_identical_artifacts(exp, tmp_path, monkeypatch):
    store = tmp_path / "artifacts"
    ctx = context(exp["config"], store)
    monkeypatch.setenv(FAIL_ENV, "attribute:attr-lime")
    first = run(ctx, workers=0)
    assert first.stopped_on_failure and not first.selection_complete
    assert not first.experiment_complete and first.analysis_id is None
    assert {r["stage"] for r in first.failed} == {"attribute"}
    assert not ArtifactStore(store).list_ids(ANALYSIS_STAGE)
    assert stale_temporaries(store) == []  # failed writers leave nothing behind
    monkeypatch.delenv(FAIL_ENV)
    second = run(ctx, workers=2)
    assert second.experiment_complete
    done_first = {r["uid"] for r in first.results if r["ok"]}
    assert not done_first & {r["uid"] for r in second.results}  # completed work is reused
    assert file_hashes(store) == file_hashes(exp["store"])


def test_keep_going_blocks_only_dependants(exp, tmp_path, monkeypatch):
    store = tmp_path / "artifacts"
    clone_upstream(exp["store"], store, STAGE_DIRS[:8])  # data .. backgrounds
    ref_attr = sorted(ArtifactStore(exp["store"]).list_ids("attributions"))
    victim = next(a for a in ref_attr if a.startswith("attr-kernel-shap"))
    monkeypatch.setenv(FAIL_ENV, victim)
    rep = run(context(exp["config"], store), workers=0, keep_going=True)
    assert [r["uid"] for r in rep.failed] == [f"attribute:{victim}"]
    st = rep.final.set_index("uid")
    assert st.loc[f"attribute:{victim}", "status"] == "blocked"
    blocked = rep.final[rep.final.status == "blocked"]
    assert set(blocked.stage) == {"attribute", "vector_diagnostics", "agreements",
                                  "analysis_runs"}
    assert (rep.final[rep.final.stage == "analysis"].status == "unresolved").all()
    assert not rep.selection_complete and not rep.experiment_complete
    # every other attribution was produced
    assert len(ArtifactStore(store).list_ids("attributions")) == len(ref_attr) - 1


def test_partial_experiment_is_refused_or_flagged(exp, tmp_path):
    store = tmp_path / "artifacts"
    clone_upstream(exp["store"], store, STAGE_DIRS[:-1])  # everything but the analysis
    ctx = context(exp["config"], store)
    first_dataset = sorted(exp_keys(exp))[0]
    # remove nothing: restrict the per-run analyses to one dataset by cloning only those
    part = tmp_path / "partial" / "artifacts"
    clone_upstream(exp["store"], part, STAGE_DIRS[:-2])
    sel = Selection(datasets=(first_dataset,))
    rep = run(context(exp["config"], part), sel, workers=0)
    assert not rep.experiment_complete
    an = rep.final[rep.final.stage == "analysis"].iloc[0]
    assert an.status == "unresolved" and "per-run analyses missing" in an.reason
    rep2 = run(context(exp["config"], part), sel, workers=0, allow_partial=True)
    assert rep2.analysis_id is not None and not rep2.experiment_complete
    assert rep2.analysis_id != exp["report"].analysis_id
    meta = load_analysis_meta(ArtifactStore(part), rep2.analysis_id)
    assert not meta["completeness"]["complete"] and len(meta["completeness"]["missing"]) == 4
    assert any(n.startswith("PARTIAL") for n in meta["notes"])
    # the complete store yields exactly the reference analysis
    full = run(ctx, workers=0)
    assert full.analysis_id == exp["report"].analysis_id and full.experiment_complete


def exp_keys(exp) -> set[str]:
    return {dataset_key(SyntheticDatasetSpec(**d)) for d in DATASETS}


def test_shards_partition_the_work(exp, tmp_path):
    store = tmp_path / "artifacts"
    clone_upstream(exp["store"], store, STAGE_DIRS[:9])  # through attributions
    ctx = context(exp["config"], store)
    sel = Selection(stages=("vector_diagnostics",))
    a = run(ctx, sel, workers=0, shard=(0, 2))
    b = run(ctx, sel, workers=0, shard=(1, 2))
    ua, ub = {r["uid"] for r in a.results}, {r["uid"] for r in b.results}
    assert ua and ub and not ua & ub
    assert all(shard_of(u, 2) == 0 for u in ua) and all(shard_of(u, 2) == 1 for u in ub)
    assert b.selection_complete
    assert file_hashes(store, ("vector_diagnostics",)) == file_hashes(
        exp["store"], ("vector_diagnostics",))


@pytest.mark.parametrize("chunk", [1, 2, 3, 100])
def test_streaming_equals_in_memory_concatenation(exp, tmp_path, chunk):
    s = ArtifactStore(exp["store"])
    meta = load_analysis_meta(s, exp["report"].analysis_id)
    dirs = [s.path(ANALYSIS_RUN_STAGE, i) for i in meta["analysis_run_ids"]]
    for name, fname in STREAMED.items():
        out = tmp_path / f"{name}-{chunk}.parquet"
        stream_concat([d / f"{name}.parquet" for d in dirs], out, chunk)
        parts = [read_parquet(d / f"{name}.parquet") for d in dirs]
        expected = pd.concat(parts, ignore_index=True)
        got = read_parquet(out)
        # identical to pd.concat (after the parquet round trip of the monolithic writer)
        ref = tmp_path / f"{name}-ref.parquet"
        from farel.storage import write_parquet
        write_parquet(expected, ref)
        pd.testing.assert_frame_equal(got, read_parquet(ref), check_exact=True)
        stored = load_analysis_table(s, exp["report"].analysis_id, fname)
        pd.testing.assert_frame_equal(got, stored, check_exact=True)
        assert hashlib.sha256(out.read_bytes()).hexdigest() == hashlib.sha256(
            (s.path(ANALYSIS_STAGE, exp["report"].analysis_id) / f"{fname}.parquet")
            .read_bytes()).hexdigest()  # bytes independent of the chunk size


def test_analysis_identity_tracks_vector_diagnostics_and_units(exp):
    s = ArtifactStore(exp["store"])
    meta = load_analysis_meta(s, exp["report"].analysis_id)
    from types import SimpleNamespace

    from farel.analysis.specs import AnalysisConfig
    from farel.analysis.stage import analysis_id_for

    run_meta = [s.marker(ANALYSIS_RUN_STAGE, i) for i in meta["analysis_run_ids"]]
    parents = run_meta[0]["parents"]
    r = SimpleNamespace(target=run_meta[0]["config"]["target"],
                        run_id=run_meta[0]["config"]["run_id"], agreement_id=parents[0],
                        evaluation_id=parents[1], vector_diagnostics_ids=parents[2:])
    cfg = AnalysisConfig(n_boot=100, units_manifest=meta["config"]["units_manifest"])
    assert analysis_run_id_for(r, cfg) == meta["analysis_run_ids"][0] or \
        analysis_run_id_for(r, cfg) in meta["analysis_run_ids"]
    changed = SimpleNamespace(**{**r.__dict__, "vector_diagnostics_ids":
                                 [*parents[2:-1], "vecdiag-other"]})
    assert analysis_run_id_for(changed, cfg) != analysis_run_id_for(r, cfg)
    base = analysis_id_for(meta["analysis_run_ids"], cfg, meta["units"], meta["completeness"])
    assert base == exp["report"].analysis_id
    units = {**meta["units"], "mapping": [{**m, "family": "same-family"}
                                          for m in meta["units"]["mapping"]]}
    assert analysis_id_for(meta["analysis_run_ids"], cfg, units, meta["completeness"]) != base


def test_hypotheses_and_estimates_present(exp):
    s = ArtifactStore(exp["store"])
    hyp = load_analysis_table(s, exp["report"].analysis_id, "hypotheses")
    assert list(hyp[hyp.family == "primary"].hypothesis) == ["H1", "H2", "H3a", "H3b"]
    assert hyp["p_raw"].isna().all()  # 2 families: untestable, never "no association"
    fam = load_analysis_table(s, exp["report"].analysis_id, "family_estimates")
    assert fam["n_families"].max() == 2 if "n_families" in fam else len(fam) > 0
    assert np.isfinite(load_analysis_table(s, exp["report"].analysis_id,
                                           "state_agreement")["mean"]).any()
