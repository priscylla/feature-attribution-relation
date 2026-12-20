"""M7 units: streaming concatenation edge cases, completeness records, internal input
checks, units files, selections and shards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from farel.analysis import stage as st
from farel.analysis.inputs import InputError, check_units, completeness_record
from farel.analysis.stage import dataset_units, stream_concat
from farel.pipeline.execute import shard_of
from farel.pipeline.plan import Selection, Task
from farel.storage import read_parquet, write_parquet


def _parts(tmp_path, frames):
    paths = []
    for i, f in enumerate(frames):
        p = tmp_path / f"part{i}.parquet"
        write_parquet(f, p)
        paths.append(p)
    return paths


def _reference(tmp_path, frames):
    ref = tmp_path / "ref.parquet"
    write_parquet(pd.concat([read_parquet(p) for p in _parts(tmp_path, frames)],
                            ignore_index=True), ref)
    return read_parquet(ref)


HETEROGENEOUS = [
    pd.DataFrame({"step": np.array([1, 2], np.int32), "x": [0.5, np.nan], "s": ["a", "b"],
                  "flag": [True, False]}),
    pd.DataFrame(),  # a run without rows for this table (e.g. no confidence bands)
    pd.DataFrame({"step": np.array([3], np.int32), "x": [1.5], "s": ["c"], "extra": [7]}),
    pd.DataFrame({"step": pd.Series([], dtype=object), "x": pd.Series([], dtype=object),
                  "s": pd.Series([], dtype=object)}),  # empty with object columns
    pd.DataFrame({"step": np.array([4, 5], np.int32), "x": [2.0, 3.0], "s": [None, "e"],
                  "flag": [None, True]}),
]


@pytest.mark.parametrize("chunk", [1, 2, 3, 10])
def test_stream_concat_matches_concat_on_heterogeneous_parts(tmp_path, chunk):
    paths = _parts(tmp_path, HETEROGENEOUS)
    out = tmp_path / f"out{chunk}.parquet"
    assert stream_concat(paths, out, chunk) == 5
    pd.testing.assert_frame_equal(read_parquet(out), _reference(tmp_path, HETEROGENEOUS),
                                  check_exact=True)


def test_stream_concat_bytes_independent_of_chunk_and_row_groups(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "ROW_GROUP_ROWS", 3)  # force several row groups
    frames = [pd.DataFrame({"a": np.arange(k, dtype=np.int64), "b": np.linspace(0, 1, k)})
              for k in (2, 5, 1, 4)]
    paths = _parts(tmp_path, frames)
    outs = []
    for chunk in (1, 2, 4):
        out = tmp_path / f"o{chunk}.parquet"
        stream_concat(paths, out, chunk)
        outs.append(out.read_bytes())
    assert outs[0] == outs[1] == outs[2]
    import pyarrow.parquet as pq
    assert pq.ParquetFile(str(tmp_path / "o1.parquet")).num_row_groups == 4  # 12 rows / 3


def test_stream_concat_all_empty(tmp_path):
    paths = _parts(tmp_path, [pd.DataFrame(), pd.DataFrame()])
    out = tmp_path / "o.parquet"
    assert stream_concat(paths, out) == 0
    assert read_parquet(out).empty


def _units(rows):
    return pd.DataFrame(rows, columns=["dataset_key", "model", "condition_id", "seed", "target",
                                       "run_id"])


PLANNED = _units([("a", "mlp", "c1", 0, "logit", ""), ("a", "mlp", "c1", 0, "probability", ""),
                  ("b", "mlp", "c1", 0, "logit", ""), ("b", "mlp", "c1", 0, "probability", "")])


def test_completeness_record_missing_and_complete():
    avail = PLANNED.iloc[:3].assign(run_id=["r1", "r1", "r2"])
    rec = completeness_record(PLANNED, avail)
    assert not rec["complete"] and rec["missing"] == [["b", "c1", 0, "probability"]]
    assert rec["n_planned"] == 4 and rec["n_available"] == 3 and rec["n_missing"] == 1
    full = completeness_record(PLANNED, PLANNED.assign(run_id=["r1", "r1", "r2", "r2"]))
    assert full["complete"] and full["missing"] == []


@pytest.mark.parametrize(("planned", "available", "match"), [
    (pd.concat([PLANNED, PLANNED.iloc[:1]]), PLANNED.assign(run_id=list("wxyz")),
     "duplicated planned"),
    (PLANNED, pd.concat([PLANNED, PLANNED.iloc[:1]]).assign(run_id=list("vwxyz")),
     "duplicated available"),
    (PLANNED, PLANNED.assign(run_id=["r", "q", "r", "s"], target=["logit", "x", "logit", "y"]),
     "duplicated"),
    (PLANNED, pd.concat([PLANNED, _units([("z", "mlp", "c1", 0, "logit", "")])])
     .assign(run_id=list("vwxyz")), "unplanned"),
    (pd.concat([PLANNED, _units([("a", "mlp", "c2", 0, "logit", "")])]),
     PLANNED.assign(run_id=list("wxyz")), "several training conditions"),
])
def test_completeness_record_input_errors(planned, available, match):
    with pytest.raises(InputError, match=match):
        completeness_record(planned, available)


def test_duplicated_run_target_rows_are_refused():
    dup = PLANNED.assign(run_id=["r1", "r1", "r1", "r1"], target="logit",
                         dataset_key=["a", "b", "c", "d"])
    with pytest.raises(InputError):
        completeness_record(dup, dup)


def test_check_units():
    units = pd.DataFrame({"dataset_key": ["a", "b"], "family": ["f", "f"], "origin": None})
    check_units(units, {"a", "b"})
    with pytest.raises(InputError, match="more than once"):
        check_units(pd.concat([units, units.iloc[:1]]), {"a"})
    with pytest.raises(InputError, match="missing"):
        check_units(units, {"a", "c"})


def test_hierarchy_refuses_duplicated_runs():
    from farel.analysis.inference import hierarchy

    runs = pd.DataFrame({"spec": "s", "family": "f", "origin": "o", "dataset_key": "a",
                         "run_id": ["r1", "r1"], "value": [0.1, 0.1], "status": "ok",
                         "perfect": False})
    with pytest.raises(ValueError, match="extra weight"):
        hierarchy(runs, ["spec"])
    assert len(hierarchy(runs.assign(run_id=["r1", "r2"]), ["spec"])["datasets"]) == 1


def test_partial_hypotheses_never_reject():
    from farel.analysis.specs import AnalysisConfig
    from farel.analysis.stage import hypotheses_table

    cfg = AnalysisConfig()
    rows = []
    for h in st.hypothesis_specs():
        if h["spec"] is not None:
            rows.append({**h["spec"], "sign_test_status": "ok", "sign_test_p": 0.001,
                         "n_families_defined": 15, "mean": 0.3, "median": 0.3,
                         "n_positive": 15, "n_negative": 0, "sign_test_min_p": 6e-5})
    inference = pd.DataFrame(rows)
    full = hypotheses_table(inference, cfg, complete=True)
    assert full.loc[full.hypothesis == "H1", "reject"].iloc[0]
    assert set(full.loc[full.reportable_as_confirmatory, "hypothesis"]) == {"H1", "H3a",
                                                                          "H3b"}
    part = hypotheses_table(inference, cfg, complete=False)
    assert part["reject"].isna().all() and not part["reportable_as_confirmatory"].any()
    assert part["status"].str.startswith("partial experiment: not confirmatory").all()
    assert np.allclose(part["p_raw"].dropna(), full["p_raw"].dropna())  # kept for diagnostics


def test_units_file(tmp_path):
    p = tmp_path / "units.yaml"
    p.write_text("units:\n  - {dataset_key: a, family: f1, origin: simulated}\n"
                 "  - {dataset_key: b, family: f1, origin: simulated}\n")
    df = dataset_units(p)
    assert list(df.family) == ["f1", "f1"]
    p.write_text("units:\n  - {dataset_key: a, family: f1}\n  - {dataset_key: a, family: f2}\n")
    with pytest.raises(ValueError, match="duplicate"):
        dataset_units(p)
    bench = dataset_units("configs/benchmark/benchmark-v6.yaml")
    assert len(bench) == 19 and bench.family.nunique() == 15


def test_selection_and_shards():
    t = Task("attribute", {"dataset_key": "a", "model": "mlp", "seed": 0, "target": "logit",
                           "method": "lime"}, [("attributions", "attr-x")], [], {})
    assert Selection().includes(t)
    assert Selection(methods=("lime",), seeds=(0,)).includes(t)
    assert not Selection(methods=("saliency",)).includes(t)
    assert not Selection(stages=("train",)).includes(t)
    data = Task("data", {"dataset_key": "a"}, [], [], {})
    assert Selection(methods=("saliency",)).includes(data)  # fields absent: not filtered
    uids = [f"attribute:attr-{i}" for i in range(400)]
    counts = np.bincount([shard_of(u, 4) for u in uids], minlength=4)
    assert counts.sum() == 400 and counts.min() > 60  # deterministic, roughly balanced
    assert [shard_of(u, 4) for u in uids] == [shard_of(u, 4) for u in uids]


# --------------------------------------------------------------------------- shard states

def _task(uid: str, stage: str, status: str, resolved: bool = True) -> Task:
    t = Task(stage, {"dataset_key": "a"}, [("x", uid)] if resolved else [], [], {})
    t.status = status
    return t


def test_completion_states():
    from farel.pipeline.execute import EXIT_CODES, completion

    sel = Selection()
    uids = [f"attr-{i}" for i in range(40)]
    mine = [u for u in uids if shard_of(f"attribute:{u}", 2) == 0]
    theirs = [u for u in uids if shard_of(f"attribute:{u}", 2) == 1]
    cached_mine = [_task(u, "attribute", "cached") for u in mine]
    ready_theirs = [_task(u, "attribute", "ready") for u in theirs]
    # shard 0 done, shard 1 pending: shard 0 complete, selection incomplete
    st, c, done = completion(cached_mine + ready_theirs, sel, (0, 2), set())
    assert (st, done, c["assigned"]) == ("complete", False, len(mine))
    # nothing assigned and nothing unresolved: empty (exit 0, distinct from complete)
    st, c, _ = completion(ready_theirs, sel, (0, 2), set())
    assert st == "empty" and c["assigned"] == 0 and EXIT_CODES[st] == 0
    # nothing assigned but pending unresolved work: waiting, never empty
    pend = _task("?", "attribute", "unresolved", resolved=False)
    st, c, _ = completion([*ready_theirs, pend], sel, (0, 2), set())
    assert st == "waiting" and c["unresolved_pending"] == 1 and EXIT_CODES[st] == 3
    # unresolvable work (blocked upstream): failed, whatever the shard holds
    blk = _task("?", "attribute", "unresolved_blocked", resolved=False)
    st, c, _ = completion([*cached_mine, blk], sel, (0, 2), set())
    assert st == "failed" and EXIT_CODES[st] == 1
    # an assigned failure or blocked task: failed
    st, _, _ = completion(cached_mine, sel, (0, 2), {f"attribute:{mine[0]}"})
    assert st == "failed"
    st, _, _ = completion([*cached_mine[1:], _task(mine[0], "attribute", "blocked")], sel,
                          (0, 2), set())
    assert st == "failed"
    # assigned work waiting on another shard: waiting
    st, _, _ = completion([*cached_mine[1:], _task(mine[0], "attribute", "waiting")], sel,
                          (0, 2), set())
    assert st == "waiting"
    # without a shard: the whole selection
    st, _, done = completion(cached_mine + [_task(u, "attribute", "cached") for u in theirs],
                             sel, None, set())
    assert st == "complete" and done
    # tasks outside the selection never count
    st, c, _ = completion(cached_mine + ready_theirs, Selection(stages=("train",)), None, set())
    assert st == "empty" and c["assigned"] == 0


def test_selection_rejects_unknown_names():
    with pytest.raises(ValueError, match="unknown stage"):
        Selection(stages=("analyses",))  # the store's stage name, not the planner's
    with pytest.raises(ValueError, match="unknown target"):
        Selection(targets=("prob",))
    from farel.cli import main
    with pytest.raises(SystemExit):
        main(["pipeline", "run", "--config", "x.yaml", "--stages", "analyses"])
