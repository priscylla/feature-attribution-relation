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
M8_DIRS = ("subset_size", "figures")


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
        # M8: n_eval = 32 here, so 16 and 24 exercise undefined states (< 30 instances)
        "subset_size": {"sizes": [16, 24, 32], "replicates": 20},
    }
    (root / "experiment.yaml").write_text(yaml.safe_dump(exp))
    return root / "experiment.yaml"


def context(config: Path, store: Path) -> Context:
    return Context(str(config), str(store), str(store.parent / "cache"),
                   str(REPO / "configs/datasets/feature_overrides.yaml"),
                   str(REPO / "configs/datasets/dataset_rules.yaml"))


def file_hashes(store: Path, stages=(*STAGE_DIRS, *M8_DIRS)
                ) -> dict[tuple[str, str], dict[str, str]]:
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
    assert (rep.final[rep.final.stage == "analysis"].status == "unresolved_blocked").all()
    assert not rep.selection_complete and not rep.experiment_complete
    assert rep.shard_state == "failed" and rep.exit_code == 1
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
    assert an.status == "unresolved_blocked" and "per-run analyses missing" in an.reason
    assert rep.exit_code == 1
    rep2 = run(context(exp["config"], part), sel, workers=0, allow_partial=True)
    assert rep2.analysis_id is not None and not rep2.experiment_complete
    assert rep2.exit_code == 0 and rep2.shard_state == "complete"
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
    import pyarrow.parquet as pq

    from farel.analysis.stage import PROVENANCE_COLUMNS
    from farel.storage import write_parquet

    aid = exp["report"].analysis_id
    for name, fname in STREAMED.items():
        out = tmp_path / f"{name}-{chunk}.parquet"
        stored_path = s.path(ANALYSIS_STAGE, aid) / f"{fname}.parquet"
        md = {k.decode(): v.decode() for k, v in pq.read_schema(str(stored_path)).metadata.items()}
        extra = {"analysis_id": aid, "experiment_complete": True,
                 "sap_version": md["farel.sap_version"]}
        stream_concat([d / f"{name}.parquet" for d in dirs], out, chunk, extra=extra,
                      metadata=md)
        parts = [read_parquet(d / f"{name}.parquet") for d in dirs]
        ref = tmp_path / f"{name}-ref.parquet"
        write_parquet(pd.concat(parts, ignore_index=True), ref)
        got = read_parquet(out)
        # identical to pd.concat (after the parquet round trip of the monolithic writer)
        expected = read_parquet(ref)
        if expected.columns.empty:  # no run has rows: only the provenance columns remain
            assert got.empty and list(got.columns) == list(PROVENANCE_COLUMNS)
        else:
            pd.testing.assert_frame_equal(got.drop(columns=list(PROVENANCE_COLUMNS)),
                                          expected, check_exact=True)
        stored = load_analysis_table(s, aid, fname)
        pd.testing.assert_frame_equal(got, stored, check_exact=True)
        assert hashlib.sha256(out.read_bytes()).hexdigest() == hashlib.sha256(
            stored_path            .read_bytes()).hexdigest()  # bytes independent of the chunk size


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


# --------------------------------------------------------------------------- shards (M7 review)

M67 = ("vector_diagnostics", "agreements", ANALYSIS_RUN_STAGE, ANALYSIS_STAGE,
       *M8_DIRS)  # store stage names
M67_TASKS = ("vector_diagnostics", "agreements", "analysis_runs", "analysis",
             "subset_size", "figures")  # planner stage names
# trained runs and backgrounds, but no selections (and hence no evaluations)
NO_SELECTIONS = ("datasets", "splits", "prepared", "eval_sets", "runs", "backgrounds")


def cli_run(config: Path, store: Path, *args: str) -> int:
    from farel.cli import main

    ctx = context(config, store)
    return main(["pipeline", "run", "--config", ctx.config, "--store", ctx.store,
                 "--cache", ctx.cache, "--overrides", ctx.overrides, "--rules", ctx.rules,
                 "--workers", "0", *args])


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1)])
def test_per_stage_shards_any_order_and_final_equivalence(exp, tmp_path, order):
    store = tmp_path / "artifacts"
    clone_upstream(exp["store"], store, STAGE_DIRS[:9])  # through attributions
    for stage in M67_TASKS:
        codes = [cli_run(exp["config"], store, "--stages", stage, "--shard", f"{i}/3")
                 for i in order]
        assert codes == [0, 0, 0], (stage, codes)  # each shard: complete or empty
    final = run(context(exp["config"], store), workers=0)
    assert final.results == [] and final.analysis_id == exp["report"].analysis_id
    assert final.exit_code == 0 and final.shard_state == "complete" and final.experiment_complete
    assert file_hashes(store, M67) == file_hashes(exp["store"], M67)


def test_first_shard_completes_while_others_pending(exp, tmp_path):
    store = tmp_path / "artifacts"
    clone_upstream(exp["store"], store, STAGE_DIRS[:9])
    sel = Selection(stages=("vector_diagnostics",))
    rep = run(context(exp["config"], store), sel, workers=0, shard=(0, 2))
    assert rep.exit_code == 0 and rep.shard_state == "complete"
    assert rep.counts["assigned"] == rep.counts["assigned_cached"] > 0
    assert not rep.selection_complete  # shard 1 is still pending
    rep1 = run(context(exp["config"], store), sel, workers=0, shard=(1, 2))
    assert rep1.exit_code == 0 and rep1.selection_complete


def test_empty_shard_is_distinct_from_complete(exp, tmp_path):
    store = tmp_path / "artifacts"
    clone_upstream(exp["store"], store, STAGE_DIRS[:-1])  # everything but the analysis
    owner = shard_of(f"analysis:{exp['report'].analysis_id}", 8)
    other = (owner + 1) % 8
    assert cli_run(exp["config"], store, "--stages", "analysis", "--shard", f"{other}/8") == 0
    rep = run(context(exp["config"], store), Selection(stages=("analysis",)), workers=0,
              shard=(other, 8))
    assert rep.shard_state == "empty" and rep.counts["assigned"] == 0
    assert not rep.selection_complete
    rep = run(context(exp["config"], store), Selection(stages=("analysis",)), workers=0,
              shard=(owner, 8))
    assert rep.shard_state == "complete" and rep.analysis_id == exp["report"].analysis_id


def test_unavailable_upstream_is_unresolved_blocked(exp, tmp_path):
    store = tmp_path / "artifacts"
    clone_upstream(exp["store"], store, NO_SELECTIONS)
    code = cli_run(exp["config"], store, "--stages", "attribute")
    assert code == 1  # probability attributions need the selection, which is not selected
    rep = run(context(exp["config"], store), Selection(stages=("attribute",)), workers=0)
    assert rep.shard_state == "failed" and rep.counts["unresolved_blocked"] == 2 * 2 * 10
    assert rep.counts["unresolved_pending"] == 0
    blocked = rep.final[rep.final.status == "unresolved_blocked"]
    assert set(blocked.stage) == {"attribute"} and blocked.reason.str.contains(
        "select").all()
    assert len(ArtifactStore(store).list_ids("attributions")) == 2 * 2 * 10  # logit done


def test_pending_unresolved_work_is_waiting_not_empty(exp, tmp_path):
    store = tmp_path / "artifacts"
    clone_upstream(exp["store"], store, NO_SELECTIONS)
    ctx = context(exp["config"], store)
    cfg, st, _c, o, r = ctx.load()
    sel = Selection(stages=("select", "attribute"))
    selects = [t.uid for t in build_plan(cfg, st, o, r) if t.stage == "select"]
    shard = next(i for i in range(4) if any(shard_of(u, 4) != i for u in selects))
    rep = run(ctx, sel, workers=0, shard=(shard, 4))
    assert rep.counts["unresolved_pending"] > 0  # their selections belong to other shards
    assert rep.shard_state == "waiting" and rep.exit_code == 3
    assert cli_run(exp["config"], store, "--stages", "select", "attribute", "--shard",
                   f"{shard}/4") == 3


def test_shard_failure_and_resumption(exp, tmp_path, monkeypatch):
    store = tmp_path / "artifacts"
    clone_upstream(exp["store"], store, STAGE_DIRS[:9])
    ref = sorted(ArtifactStore(exp["store"]).list_ids("vector_diagnostics"))
    victim = next(v for v in ref if shard_of(f"vector_diagnostics:{v}", 2) == 0)
    monkeypatch.setenv(FAIL_ENV, victim)
    assert cli_run(exp["config"], store, "--stages", "vector_diagnostics", "--shard",
                   "0/2", "--keep-going") == 1
    monkeypatch.delenv(FAIL_ENV)
    assert cli_run(exp["config"], store, "--stages", "vector_diagnostics", "--shard",
                   "1/2") == 0  # the other shard is unaffected
    assert cli_run(exp["config"], store, "--stages", "vector_diagnostics", "--shard",
                   "0/2") == 0  # resumed: only the failed task is redone
    assert file_hashes(store, ("vector_diagnostics",)) == file_hashes(
        exp["store"], ("vector_diagnostics",))


def _spawn_shard(config: Path, store: Path, *args: str):
    import subprocess
    import sys

    ctx = context(config, store)
    argv = ["pipeline", "run", "--config", ctx.config, "--store", ctx.store, "--cache",
            ctx.cache, "--overrides", ctx.overrides, "--rules", ctx.rules, "--workers", "0",
            *args]
    code = f"import sys; from farel.cli import main; sys.exit(main({argv!r}))"
    return subprocess.Popen([sys.executable, "-c", code], cwd=REPO,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def test_concurrent_shards_share_one_store(exp, tmp_path):
    store = tmp_path / "artifacts"
    clone_upstream(exp["store"], store, STAGE_DIRS[:9])
    procs = [_spawn_shard(exp["config"], store, "--stages", "vector_diagnostics",
                          "agreements", "--shard", f"{i}/2") for i in range(2)]
    codes = [p.wait(timeout=600) for p in procs]
    assert set(codes) <= {0, 3}  # an agreement may wait on the other shard's diagnostics
    # resume both until done (waiting shards finish once the other shard has progressed)
    assert [cli_run(exp["config"], store, "--stages", "vector_diagnostics", "agreements",
                    "--shard", f"{i}/2") for i in range(2)] == [0, 0]
    stages = ("vector_diagnostics", "agreements")
    assert file_hashes(store, stages) == file_hashes(exp["store"], stages)
    s = ArtifactStore(store)
    assert all(s.verify(st, i) == [] for st in stages for i in s.list_ids(st))
    assert stale_temporaries(store) == []


def test_concurrent_all_stage_shards_from_scratch(exp, tmp_path):
    store = tmp_path / "artifacts"
    procs = [_spawn_shard(exp["config"], store, "--shard", f"{i}/2") for i in range(2)]
    codes = [p.wait(timeout=900) for p in procs]
    assert set(codes) <= {0, 3}
    final = run(context(exp["config"], store), workers=0)
    assert final.exit_code == 0 and final.analysis_id == exp["report"].analysis_id
    assert file_hashes(store) == file_hashes(exp["store"])


# --------------------------------------------------------------------------- exact input keys

def _run_ns(store: ArtifactStore, rid: str):
    from types import SimpleNamespace

    from farel.storage import read_json

    m = read_json(store.path(ANALYSIS_RUN_STAGE, rid) / "analysis_run.json")
    return SimpleNamespace(**{k: m[k] for k in (
        "run_id", "target", "dataset_key", "model", "seed", "agreement_id", "evaluation_id",
        "vector_diagnostics_ids")})


def _tamper(path: Path, fn) -> None:
    from farel.storage import write_parquet

    df = read_parquet(path)
    write_parquet(fn(df.copy()), path)


def _dup_first(df):  # row 1 becomes a copy of row 0: same count, one duplicate, one missing
    df.iloc[1] = df.iloc[0]
    return df


def _move(col, value):
    def f(df):
        df.loc[: N_PAIRS - 1, col] = value  # one instance-checkpoint moved outside the product
        return df
    return f


N_PAIRS = 45


@pytest.mark.parametrize("case", ["duplicate_pair", "unexpected_instance", "unexpected_step",
                                  "evaluation_duplicate", "vd_swapped", "vd_other_run"])
def test_exact_keys_detect_mismatched_inputs(exp, tmp_path, case):
    from farel.analysis.inputs import InputError, verify_run_inputs
    from farel.analysis.specs import AnalysisConfig
    from farel.analysis.stage import materialize_analysis_run

    store_dir = tmp_path / "artifacts"
    clone_upstream(exp["store"], store_dir, STAGE_DIRS[:-1])
    s = ArtifactStore(store_dir)
    rid = sorted(s.list_ids(ANALYSIS_RUN_STAGE))[0]
    r = _run_ns(s, rid)
    verify_run_inputs(s, r)  # intact inputs pass
    pairs = s.path("agreements", r.agreement_id) / "pairs.parquet"
    if case == "duplicate_pair":
        _tamper(pairs, _dup_first)
    elif case == "unexpected_instance":
        _tamper(pairs, _move("_instance_id", 10**9))
    elif case == "unexpected_step":
        _tamper(pairs, _move("step", 999_999))
    elif case == "evaluation_duplicate":
        _tamper(s.path("evaluations", r.evaluation_id) / "instances.parquet", _dup_first)
    elif case == "vd_swapped":
        v = list(r.vector_diagnostics_ids)
        v[0], v[1] = v[1], v[0]
        r.vector_diagnostics_ids = v
    elif case == "vd_other_run":
        other = _run_ns(s, sorted(s.list_ids(ANALYSIS_RUN_STAGE))[-1])
        assert other.run_id != r.run_id or other.target != r.target
        r.vector_diagnostics_ids = [other.vector_diagnostics_ids[0],
                                    *r.vector_diagnostics_ids[1:]]
    with pytest.raises(InputError):
        verify_run_inputs(s, r)
    # the per-run stage refuses to compute from such inputs and writes nothing
    fresh = ArtifactStore(tmp_path / "fresh")
    clone_upstream(store_dir, tmp_path / "fresh", STAGE_DIRS[:-2])
    cfg = AnalysisConfig(n_boot=100,
                         units_manifest=str(exp["root"] / "configs" / "units.yaml"))
    with pytest.raises(InputError):
        materialize_analysis_run(fresh, r, cfg)
    assert fresh.list_ids(ANALYSIS_RUN_STAGE) == []


def test_partial_analysis_is_labelled_everywhere(exp, tmp_path):
    from farel.analysis.stage import NEW_COLUMNS
    from farel.cli import export_analysis

    part = tmp_path / "artifacts"
    clone_upstream(exp["store"], part, STAGE_DIRS[:-2])
    first = sorted(exp_keys(exp))[0]
    rep = run(context(exp["config"], part), Selection(datasets=(first,)), workers=0,
              allow_partial=True)
    s = ArtifactStore(part)
    names = [f.stem for f in s.path(ANALYSIS_STAGE, rep.analysis_id).glob("*.parquet")]
    assert len(names) == 24  # v6: + target_comparison_local; v7: + 4 k_matched tables;
    # v8: + labelled_coverage, probability_bins, probability_bin_summary/_hierarchy
    for name in names:
        t = load_analysis_table(s, rep.analysis_id, name)
        assert set(NEW_COLUMNS["*"]) <= set(t.columns), name
        assert not t["experiment_complete"].any() and (t["analysis_id"] == rep.analysis_id).all()
    import pyarrow.parquet as pq
    md = pq.read_schema(str(s.path(ANALYSIS_STAGE, rep.analysis_id) / "hypotheses.parquet")
                        ).metadata
    assert md[b"farel.experiment_complete"] == b"false"
    hyp = load_analysis_table(s, rep.analysis_id, "hypotheses")
    assert hyp["reject"].isna().all() and not hyp["reportable_as_confirmatory"].any()
    out = tmp_path / "export"
    assert export_analysis(s, rep.analysis_id, out) is False
    files = sorted(p.name for p in out.iterdir())
    assert "PROVENANCE.json" in files
    assert all(f.startswith("PARTIAL__") for f in files if f.endswith(".csv"))
    # the complete reference analysis exports without prefixes and is labelled complete
    ref = ArtifactStore(exp["store"])
    out2 = tmp_path / "export-complete"
    assert export_analysis(ref, exp["report"].analysis_id, out2) is True
    assert not any(p.name.startswith("PARTIAL__") for p in out2.iterdir())
    assert load_analysis_table(ref, exp["report"].analysis_id,
                               "state_agreement")["experiment_complete"].all()


# --------------------------------------------------------------------------- M8

def _subset_meta(store: ArtifactStore) -> dict[str, dict]:
    from farel.analysis.subset_size import load_subset_meta

    return {i: load_subset_meta(store, i) for i in store.list_ids("subset_size")}


def test_subset_orderings_shared_seeded_and_canonical(exp):
    from farel.analysis.specs import SubsetSizeConfig
    from farel.analysis.subset_size import load_subset_table, orderings
    from farel.data.pipeline import STAGE_EVAL

    s = ArtifactStore(exp["store"])
    metas = _subset_meta(s)
    assert len(metas) == 4 and all(m["target"] == "logit" for m in metas.values())
    by_eval: dict[str, list] = {}
    for i, m in metas.items():
        by_eval.setdefault(m["eval_set_id"], []).append(load_subset_table(s, i, "orderings"))
    for frames in by_eval.values():  # both models of a dataset: identical sampled IDs
        assert len(frames) == 2 and frames[0].equals(frames[1])
    ev = next(iter(by_eval))
    o = by_eval[ev][0]
    order = read_parquet(s.path(STAGE_EVAL, ev) / "eval_order.parquet").sort_values("rank")
    canon = o[o.b == 0].sort_values("rank")._instance_id.to_numpy()
    assert list(canon) == [i for i in order._instance_id if i in set(canon)]
    assert sorted(o.b.unique()) == list(range(21))  # canonical + 20 random
    # depends only on (dedicated seed, eval_set_id, b); another seed gives other orders
    cfg = SubsetSizeConfig(sizes=(16, 24, 32), replicates=20)
    assert orderings(s, ev, cfg).equals(o)
    other = orderings(s, ev, cfg.model_copy(update={"seed": 1}))
    assert not other[other.b > 0].equals(o[o.b > 0])
    assert other[other.b == 0].equals(o[o.b == 0])
    # every random prefix is class-proportional within one instance
    y = read_parquet(s.path(STAGE_EVAL, ev) / "eval_set.parquet").set_index("_instance_id")["_y"]
    p1 = y.mean()
    for _b, g in o[o.b > 0].groupby("b"):
        ys = y.loc[g.sort_values("rank")._instance_id].to_numpy()
        k = np.arange(1, len(ys) + 1)
        assert np.all(np.abs(np.cumsum(ys) - k * p1) <= 1 + 1e-9)


def test_subset_endpoint_and_summaries(exp):
    from types import SimpleNamespace

    from farel.analysis.specs import AnalysisConfig, SubsetSizeConfig
    from farel.analysis.subset_size import (
        _per_run,
        load_subset_table,
        summarise,
        verify_endpoint,
    )

    s = ArtifactStore(exp["store"])
    sid, meta = next(iter(_subset_meta(s).items()))
    assert meta["endpoint_verification"]["exact"] and meta["sizes"] == [16, 24, 32]
    row = SimpleNamespace(**{k: meta[k] for k in ("run_id", "target", "dataset_key", "model",
                                                  "seed", "analysis_run_id",
                                                  "evaluation_id")})
    cfg = SubsetSizeConfig(sizes=(16, 24, 32), replicates=20)
    res = _per_run(s, row, meta["eval_set_id"], cfg, AnalysisConfig())
    assert verify_endpoint(s, row, res, AnalysisConfig())["exact"]
    bad = dict(res)
    reps = res["replicates"].copy()
    i = reps.index[(reps.n == 32) & (reps.estimand == "h3a") & np.isfinite(reps.value)][0]
    reps.loc[i, "value"] += 1e-12  # the smallest change is detected
    bad["replicates"] = reps
    with pytest.raises(ValueError, match="endpoint"):
        verify_endpoint(s, row, bad, AnalysisConfig())
    summ = load_subset_table(s, sid, "summary")
    assert summ.equals(summarise(res, cfg))
    # canonical replicate kept separate; 20 random replicates per row
    assert (summ.n_replicates == 20).all()
    r = summ[(summ.estimand == "h3a") & (summ.n == 24) & (summ.metric == "fa_k3")].iloc[0]
    rr = res["replicates"]
    rnd = rr[(rr.estimand == "h3a") & (rr.n == 24) & (rr.metric == "fa_k3") & (rr.b > 0)]
    ok = rnd[np.isfinite(rnd.value)]
    assert r.n_defined == len(ok) and r.defined_share == len(ok) / 20
    if len(ok) and np.isfinite(r.reference):
        assert r.dev_median == pytest.approx(np.median(ok.value - r.reference), abs=0)
    can = rr[(rr.estimand == "h3a") & (rr.n == 24) & (rr.metric == "fa_k3") & (rr.b == 0)]
    assert _same_float(r.canonical_value, can.value.iloc[0])
    # n below the 30-instance minimum: undefined states, never imputed, reasons kept
    st = summ[(summ.estimand == "state_mean") & (summ.n == 16)]
    assert (st.defined_share == 0).all() and st.dev_median.isna().all()
    assert st.undefined_reasons.str.contains("n_instances < 30").all()
    end = summ[summ.n == summ.n_eval]
    assert (end.overlap_fraction == 1).all()
    assert np.allclose(end.dev_median.dropna(), 0) and np.allclose(end.absdev_mean.dropna(), 0)
    # the near-zero flag is descriptive only: sign agreement is still reported
    flagged = summ[summ.near_zero_reference & (summ.n_defined > 0)]
    assert flagged.sign_agreement.notna().all()
    unflagged = summ[np.isfinite(summ.reference) & (summ.reference.abs() >= 0.05)]
    assert not unflagged.near_zero_reference.any()


def _same_float(a, b) -> bool:
    return (np.isnan(a) and np.isnan(b)) or a == b


def test_figures_manifest_verification_and_reproducible_exports(exp, tmp_path, monkeypatch):
    from farel.figures import build
    from farel.figures.stage import load_figures_meta
    from farel.figures.style import save

    s = ArtifactStore(exp["store"])
    (fid,) = s.list_ids("figures")
    meta = load_figures_meta(s, fid)
    tiers = [v["tier"] for v in meta["figures"].values()]
    assert tiers.count("main") == 4 and tiers.count("supplementary") == 4
    assert tiers.count("alternative: linear x axis") == 1  # M4 (layout B, symlog default)
    st1 = meta["tables"]["ST1_k_matched"]
    assert st1["values_verified"] > 0 and st1["tier"] == "supplementary table"
    for f in st1["files"]:
        assert (s.path("figures", fid) / f).stat().st_size > 0
    assert all(v["values_verified"] > 0 for v in meta["figures"].values())
    assert meta["experiment_complete"] and "outcome-independent" in meta["selection_rule"]
    assert meta["styles"] == ["development", "publication"]
    for name, e in meta["figures"].items():
        files = [*e["files_development"], *e["files_publication"], f"{name}.csv"]
        assert len(files) == 4 * e["pages"] + 1
        for f in files:
            assert (s.path("figures", fid) / f).stat().st_size > 0
        for a in e["layout_publication"]:  # fits the text area; >= 7 pt; no layout faults
            assert a["fits_text_area"] and a["min_font_pt"] >= 7, (name, a)
            assert not (a["small_text_pt"] or a["clipped"] or a["overlapping"]
                        or a["low_contrast"]), (name, a)
    s3 = pd.read_csv(s.path("figures", fid) / "S3_sap_sensitivity.csv")
    o = s3[s3.level == "overall"]
    assert (o.n_families_defined <= o.n_families_eligible).all()
    assert (o.n_families_eligible <= o.n_families_planned).all()
    # byte-reproducible export of the same figure twice
    inp = build.Inputs(s, exp["report"].analysis_id, meta["subset_size_ids"])
    outs = []
    for k in range(2):
        fig, _ = build.build_m1(inp)
        outs.append([p.read_bytes() for p in save(fig, tmp_path / f"m1_{k}")])
    assert outs[0] == outs[1]
    # source verification catches a value that differs from the analysis table
    real = build.Inputs.fresh

    def tampered(self, name):  # H1 is undefined here (8 checkpoints): alter a status
        t = real(self, name)
        if name == "run_estimates":
            t = t.copy()
            t["status"] = t["status"] + " (altered)"
        return t
    inp2 = build.Inputs(s, exp["report"].analysis_id, meta["subset_size_ids"])
    _fig, src = build.build_m1(inp2)  # built from the true tables
    monkeypatch.setattr(build.Inputs, "fresh", tampered)  # the re-read source differs
    with pytest.raises(build.SourceMismatch):
        build.verify_m1(inp2, src)


def test_dataset_selection_is_outcome_independent(exp):
    from farel.figures.build import Inputs

    inp = Inputs(ArtifactStore(exp["store"]), exp["report"].analysis_id, {}, max_datasets=6)
    keys = [f"ds{i:02d}" for i in range(11)]
    runs = pd.DataFrame({"dataset_key": keys, "d": [5, 7, 7, 8, 10, 12, 20, 41, 57, 200, 500],
                         "model": "mlp", "target": "logit", "seed": 0})
    inp._cache["runs"] = runs
    assert inp.datasets() == ["ds00", "ds03", "ds05", "ds08", "ds10"]  # d percentiles
    inp._cache["runs"] = runs.iloc[:4]
    assert inp.datasets() == ["ds00", "ds01", "ds02", "ds03"]  # all, ordered by d, then key


def test_adr017_outputs_on_the_experiment(exp, tmp_path):
    """ADR-017 on a complete experiment: no expected labelled-checkpoint estimand is
    uncomputed; probability bins and their summaries; family-level reasons; and the
    degenerate-vector report through its CLI, with denominators equal to the vectors."""
    from farel import cli
    from farel.agreement.stage import load_vector_diagnostics
    from farel.analysis.labelled import LABELS

    s = ArtifactStore(exp["store"])
    aid = exp["report"].analysis_id
    cov = load_analysis_table(s, aid, "labelled_coverage")
    assert len(cov) and set(cov.checkpoint) == set(LABELS)
    assert not (cov.category == "uncomputed").any()
    runs = cov.groupby(["run_id", "target"]).size()
    assert (runs == runs.iloc[0]).all()  # the same expected grid for every run and target
    pb = load_analysis_table(s, aid, "probability_bins")
    assert set(pb.scale) == {"raw", "temperature_scaled"}
    assert set(pb.quantity) == {"confidence", "p_true", "p1"}
    ps = load_analysis_table(s, aid, "probability_bin_summary")
    assert len(ps) and {"n_families_defined", "total_n", "class"} <= set(ps.columns)
    fi = load_analysis_table(s, aid, "family_inference")
    assert {"ineligible_family_reasons", "families_without_estimates",
            "n_families_experiment"} <= set(fi.columns)
    fe = load_analysis_table(s, aid, "family_estimates")
    assert set(fe.eligibility) <= {"eligible", "ineligible: no defined dataset"}
    out = tmp_path / "report"
    rc = cli.main(["agreement", "report", "--config", str(exp["config"]),
                   "--store", str(exp["store"]), "--cache", str(exp["store"].parent / "cache"),
                   "--out", str(out)])
    assert rc == 0
    obs = pd.read_csv(out / "degenerate_observations_logit.csv")
    n_vectors = 0
    import json
    for m in (json.loads((s.path(ANALYSIS_RUN_STAGE, i) / "analysis_run.json").read_text())
              for i in s.list_ids(ANALYSIS_RUN_STAGE)):
        if m["target"] == "logit":
            n_vectors += sum(len(load_vector_diagnostics(s, v))
                             for v in m["vector_diagnostics_ids"])
    for g, o in obs.groupby("grouping"):
        assert o.groupby("value").denominator.first().sum() == n_vectors, g
    assert set(obs.grouping) == {"method", "dataset_key", "model", "seed", "step", "regime",
                                 "target", "confidence_bin", "correct_p0_5", "y",
                                 "predicted_class"}
