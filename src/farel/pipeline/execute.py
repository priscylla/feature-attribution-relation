"""Execution of a plan: deterministic waves, process workers, resumability (M7, ADR-015).

The runner repeatedly re-plans and executes the ready tasks of the earliest stage that has
any (a *wave*), until nothing is ready. Every task calls the stage's own ``materialize`` /
``*_run`` function, which writes through ``ArtifactStore.get_or_create``: the artifact is
built in a temporary directory and renamed into place with its completion marker, so an
interrupted task leaves no partial artifact, and a rerun resumes from what is complete.
Two runners (or Slurm shards) producing the same artifact are safe: the first rename wins
and the other result is discarded (duplicated work, never a corrupt or mixed artifact).

Determinism: an artifact's content depends only on its inputs (content-addressed IDs,
seeds derived from identities), never on the order of tasks, the number of workers, the
shard or the analysis chunk size. ``threads`` fixes the intra-op threads of numerical
libraries in every task; ``None`` keeps the library defaults (as the stage commands do).

Failures: a failed task is recorded in the journal; with ``keep_going`` independent tasks
continue and dependants are reported as blocked; otherwise the runner stops after the
current wave. Partial execution is never reported as a complete experiment.

Completion levels (see ``Report``):

* ``shard_state`` of this invocation's *assigned* tasks (selected, resolved and, with a shard,
  in that shard): ``complete``, ``empty`` (nothing assigned and no unresolved selected work),
  ``waiting`` (assigned tasks wait on work outside the shard or selection, or selected work
  is still unresolved but pending) or ``failed`` (an assigned task failed or is blocked, or
  selected work cannot resolve because an upstream task is blocked, excluded or failed).
  Unresolved tasks have no identity yet, so they cannot be assigned to a shard; they count
  against every shard of the selection.
* ``selection_complete``: every selected task (all shards) is cached and none is unresolved.
* ``experiment_complete``: the combined analysis exists and covers every planned unit.

Exit codes (``EXIT_CODES``): 0 complete or empty, 1 failed, 3 waiting, 130 interrupted.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import resource
import sys
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

from farel.pipeline.plan import STAGES, Context, Selection, Task, build_plan, classify

FAIL_ENV = "FAREL_PIPELINE_FAIL"  # test hook: comma-separated uid substrings to fail
EXIT_CODES = {"complete": 0, "empty": 0, "failed": 1, "waiting": 3}


def _maxrss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


_LOADED: dict[Context, Any] = {}


def _loaded(ctx: Context) -> Any:
    if ctx not in _LOADED:
        _LOADED[ctx] = ctx.load()
    return _LOADED[ctx]


def _execute(ctx: Context, stage: str, payload: dict[str, Any]) -> str | list[str]:
    """Run one task through its stage function; return the produced artifact ID(s)."""
    cfg, store, cache, overrides, rules = _loaded(ctx)
    if stage == "data":
        from farel.data.pipeline import build_data, dataset_key
        from farel.models.experiment import experiment_data_config

        dc = experiment_data_config(cfg)
        spec = next(s for s in dc.datasets if dataset_key(s) == payload["dataset_key"])
        row = build_data(dc.model_copy(update={"datasets": (spec,)}), store, cache, overrides,
                         rules).iloc[0]
        return [row.dataset_id, row.split_id, row.eval_set_id, row.prepared_id]
    if stage == "train":
        from farel.models.specs import RunSpec
        from farel.models.training import train_run

        spec = RunSpec(model=cfg.models[payload["model_index"]], training=cfg.training,
                       seed=payload["seed"])
        return train_run(store, payload["prepared_id"], payload["dataset_key"], spec)
    if stage == "select":
        from farel.models.selection import select_run

        return select_run(store, payload["run_id"], cfg.selection)
    if stage == "evaluate":
        from farel.evaluation.stage import evaluate_run

        return evaluate_run(store, payload["run_id"], payload["split_id"],
                            payload["eval_set_id"], payload["selection_id"], cfg.evaluation)
    if stage == "background":
        from farel.attribution.stage import materialize_background

        return materialize_background(store, payload["prepared_id"], cfg.attribution.background)
    if stage == "attribute":
        from farel.attribution.stage import attribute_run

        settings = cfg.attribution.model_copy(update={"target": payload["target"]})
        spec = next(s for s in settings.methods if s.method == payload["method"])
        return attribute_run(store, payload["run_id"], payload["prepared_id"],
                             payload["eval_set_id"], payload["background_id"], spec, settings,
                             list(payload["steps"]))
    if stage == "vector_diagnostics":
        from farel.agreement.stage import materialize_vector_diagnostics

        return materialize_vector_diagnostics(store, payload["attribution_id"], cfg.agreement)
    if stage == "agreements":
        from farel.agreement.stage import materialize_agreements

        return materialize_agreements(store, list(payload["attribution_ids"]), cfg.agreement)
    if stage == "analysis_runs":
        from farel.analysis.stage import materialize_analysis_run

        return materialize_analysis_run(store, SimpleNamespace(**payload["row"]), cfg.analysis)
    if stage == "analysis":
        from farel.analysis.stage import dataset_units, run_analysis

        return run_analysis(store, pd.DataFrame(payload["rows"]), cfg.analysis,
                            dataset_units(cfg.analysis.units_manifest),
                            planned=pd.DataFrame(payload["planned"]),
                            allow_partial=payload["allow_partial"],
                            chunk=cfg.pipeline.analysis_chunk,
                            units_manifest=cfg.analysis.units_manifest)
    if stage == "subset_size":
        from farel.analysis.subset_size import materialize_subset_size

        return materialize_subset_size(store, SimpleNamespace(**payload["row"]),
                                       payload["eval_set_id"], cfg.subset_size, cfg.analysis)
    if stage == "figures":
        from farel.figures.stage import materialize_figures

        return materialize_figures(store, payload["analysis_id"], payload["subset_ids"],
                                   cfg.figures)
    raise ValueError(f"unknown stage {stage}")


def run_task(ctx: Context, uid: str, stage: str, payload: dict[str, Any],
             expected: list[str], threads: int | None) -> dict[str, Any]:
    """Worker entry point: execute, time and check one task; never raises."""
    t0, c0 = time.perf_counter(), time.process_time()
    res: dict[str, Any] = {"uid": uid, "stage": stage, "pid": os.getpid()}
    try:
        inject = [s for s in os.environ.get(FAIL_ENV, "").split(",") if s]
        if any(s in uid for s in inject):
            raise RuntimeError(f"injected failure ({FAIL_ENV})")
        if threads is not None:
            import torch
            from threadpoolctl import threadpool_limits

            torch.set_num_threads(threads)
            with threadpool_limits(limits=threads):
                out = _execute(ctx, stage, payload)
        else:
            out = _execute(ctx, stage, payload)
        produced = out if isinstance(out, list) else [out]
        if produced[-len(expected):] != expected:
            raise RuntimeError(f"planned {expected} but the stage produced {produced}")
        res.update(ok=True)
    except BaseException as e:  # reported, never propagated from a worker
        res.update(ok=False, error=f"{type(e).__name__}: {e}",
                   traceback=traceback.format_exc(limit=8))
    res.update(wall_s=round(time.perf_counter() - t0, 3),
               cpu_s=round(time.process_time() - c0, 3), maxrss_bytes=_maxrss_bytes())
    return res


def shard_of(uid: str, n: int) -> int:
    return int(hashlib.sha256(uid.encode()).hexdigest()[:12], 16) % n


@dataclass
class Report:
    journal: Path
    results: list[dict[str, Any]] = field(default_factory=list)
    final: pd.DataFrame = field(default_factory=pd.DataFrame)
    interrupted: bool = False
    stopped_on_failure: bool = False
    selection_complete: bool = False
    experiment_complete: bool = False
    analysis_id: str | None = None
    shard: tuple[int, int] | None = None
    shard_state: str = ""
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def failed(self) -> list[dict[str, Any]]:
        return [r for r in self.results if not r["ok"]]

    @property
    def exit_code(self) -> int:
        return 130 if self.interrupted else EXIT_CODES[self.shard_state]


def completion(tasks: list[Task], selection: Selection, shard: tuple[int, int] | None,
               failed: set[str]) -> tuple[str, dict[str, int], bool]:
    """(shard_state, counts, selection_complete) of classified ``tasks``; see the module
    docstring."""
    sel = [t for t in tasks if selection.includes(t)]
    resolved = [t for t in sel if t.outputs]
    assigned = [t for t in resolved if shard is None or shard_of(t.uid, shard[1]) == shard[0]]
    counts = {
        "assigned": len(assigned),
        "assigned_cached": sum(t.status == "cached" for t in assigned),
        "assigned_failed": sum(t.uid in failed for t in assigned),
        "assigned_blocked": sum(t.status == "blocked" and t.uid not in failed
                                for t in assigned),
        "assigned_waiting": sum(t.status in ("ready", "waiting") for t in assigned),
        "unresolved_pending": sum(t.status == "unresolved" for t in sel),
        "unresolved_blocked": sum(t.status == "unresolved_blocked" for t in sel),
    }
    if counts["assigned_failed"] or counts["assigned_blocked"] or counts["unresolved_blocked"]:
        state = "failed"
    elif counts["assigned_waiting"] or counts["unresolved_pending"]:
        state = "waiting"
    elif not assigned:
        state = "empty"
    else:
        state = "complete"
    selection_complete = all(t.status == "cached" for t in sel)
    return state, counts, selection_complete


def _journal(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True, default=str) + "\n")


def _run_batch(ctx: Context, batch: list[Task], workers: int, threads: int | None,
               on_result: Callable[[dict[str, Any]], None]) -> None:
    args = [(ctx, t.uid, t.stage, t.payload, [i for _, i in t.outputs], threads)
            for t in batch]
    if workers <= 0:  # in-process (debugging and tests)
        for a in args:
            on_result(run_task(*a))
        return
    with ProcessPoolExecutor(max_workers=min(workers, len(args)),
                             mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(run_task, *a) for a in args]
        try:
            for f in as_completed(futures):
                on_result(f.result())
        except BaseException:
            for f in futures:
                f.cancel()
            raise


def run(ctx: Context, selection: Selection | None = None, workers: int = 1,
        keep_going: bool = False, shard: tuple[int, int] | None = None,
        order: str = "canonical", order_seed: int = 0, threads: int | None = None,
        allow_partial: bool = False,
        progress: Callable[[str], None] | None = None) -> Report:
    """Execute every ready task of the plan (restricted by ``selection`` and ``shard``)."""
    log = progress or (lambda _m: None)
    selection = selection or Selection()
    cfg, store, _cache, overrides, rules = ctx.load()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    report = Report(journal=store.root / ".runner" / f"{stamp}-{os.getpid()}.jsonl",
                    shard=shard)
    _journal(report.journal, {"event": "start", "context": ctx.__dict__,
                              "selection": selection.__dict__, "workers": workers,
                              "keep_going": keep_going, "shard": shard, "order": order,
                              "threads": threads, "allow_partial": allow_partial})
    failed: set[str] = set()
    rng = random.Random(order_seed)

    def on_result(res: dict[str, Any]) -> None:
        report.results.append(res)
        _journal(report.journal, {"event": "task", **res})
        log(f"{'done  ' if res['ok'] else 'FAILED'} {res['uid']} ({res['wall_s']} s)"
            + ("" if res["ok"] else f": {res['error']}"))
        if not res["ok"]:
            failed.add(res["uid"])

    try:
        while True:
            tasks = classify(build_plan(cfg, store, overrides, rules, allow_partial), store,
                             selection, failed)
            ready = [t for t in tasks if t.status == "ready"]
            if shard is not None:
                ready = [t for t in ready if shard_of(t.uid, shard[1]) == shard[0]]
            if not ready:
                break
            stage = min(ready, key=lambda t: STAGES.index(t.stage)).stage
            batch = sorted((t for t in ready if t.stage == stage), key=lambda t: t.uid)
            if order == "random":
                rng.shuffle(batch)
            elif order == "reverse":
                batch.reverse()
            log(f"wave: {stage}, {len(batch)} tasks")
            n_failed = len(failed)
            _run_batch(ctx, batch, workers, threads, on_result)
            if len(failed) > n_failed and not keep_going:
                report.stopped_on_failure = True
                break
    except KeyboardInterrupt:
        report.interrupted = True
        _journal(report.journal, {"event": "interrupted"})
    final = classify(build_plan(cfg, store, overrides, rules, allow_partial), store, selection,
                     failed)
    from farel.pipeline.plan import plan_table

    report.final = plan_table(final)
    report.shard_state, report.counts, report.selection_complete = completion(
        final, selection, shard, failed)
    analysis = next(t for t in final if t.stage == "analysis")
    if analysis.status == "cached":
        report.analysis_id = analysis.artifact_id
        report.experiment_complete = bool(store.marker("analyses", analysis.artifact_id)
                                          ["summary"].get("complete", False))
    _journal(report.journal, {"event": "end", "shard": shard, "shard_state": report.shard_state,
                              "counts": report.counts, "exit_code": report.exit_code,
                              "selection_complete": report.selection_complete,
                              "experiment_complete": report.experiment_complete,
                              "interrupted": report.interrupted,
                              "n_failed": len(report.failed),
                              "status_counts": report.final.groupby("status").size().to_dict()})
    return report
