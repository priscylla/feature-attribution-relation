"""Planning: every artifact an experiment requires, with explicit dependencies (M7, ADR-015).

``build_plan`` derives, from the experiment configuration alone plus the markers and small
metadata of artifacts already in the store, one task per artifact (the data task produces
the four data artifacts of a dataset). Artifact identities are computed exactly as the
stages compute them, without executing anything. A task whose identity depends on the
output of an incomplete task (the probability target's labelled checkpoints need the
selection; the combined analysis needs every per-run analysis) is ``unresolved`` until
that output exists.

Statuses (``classify``): ``cached`` (complete in the store), ``ready`` (dependencies
complete, selected), ``waiting`` (dependencies will be produced by selected tasks),
``blocked`` (a dependency is missing and will not be produced: not selected, failed, or the
experiment is incomplete), ``unresolved`` (identity not yet computable; every missing upstream
task is pending, so it will resolve as the work proceeds), ``unresolved_blocked`` (identity not
computable and some upstream task is blocked, excluded or failed: it cannot resolve within the
selection), ``excluded`` (not selected).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

from farel.agreement.pairs import METHODS
from farel.agreement.stage import (
    AGR_STAGE,
    VD_STAGE,
    agreement_id_for,
    vector_diagnostics_id_for,
)
from farel.analysis.inputs import InputError, completeness_record, condition_id
from farel.analysis.stage import (
    ANALYSIS_RUN_STAGE,
    ANALYSIS_STAGE,
    analysis_id_for,
    analysis_run_id_for,
    dataset_units,
    units_record,
)
from farel.attribution.experiment import labelled_steps
from farel.attribution.stage import (
    ATTR_STAGE,
    BG_STAGE,
    attribution_id_for,
    background_id_for,
)
from farel.data.feature_types import FeatureOverrides
from farel.data.pipeline import (
    STAGE_DATASETS,
    STAGE_EVAL,
    STAGE_PREPARED,
    STAGE_SPLITS,
    planned_data_ids,
)
from farel.data.rules import DatasetRules
from farel.evaluation.stage import EVAL_STAGE, evaluation_id_for
from farel.models.experiment import ExperimentConfig, experiment_data_config, load_experiment
from farel.models.schedule import attribution_steps, training_steps
from farel.models.selection import SELECTION_STAGE, load_selection, selection_id_for
from farel.models.training import RUN_STAGE, load_run_info, run_id_for
from farel.storage import ArtifactStore, read_json

STAGES = ("data", "train", "select", "evaluate", "background", "attribute",
          "vector_diagnostics", "agreements", "analysis_runs", "analysis", "subset_size",
          "figures")
STATUSES = ("cached", "ready", "waiting", "blocked", "unresolved", "unresolved_blocked",
            "excluded")
PENDING = ("ready", "waiting", "unresolved")  # will be produced if the work proceeds


@dataclass(frozen=True)
class Context:
    """Paths that define an execution; picklable for worker processes."""

    config: str
    store: str
    cache: str
    overrides: str
    rules: str

    def load(self) -> tuple[ExperimentConfig, ArtifactStore, Path, FeatureOverrides,
                            DatasetRules]:
        return (load_experiment(self.config), ArtifactStore(self.store), Path(self.cache),
                FeatureOverrides.from_yaml(self.overrides), DatasetRules.from_yaml(self.rules))


@dataclass(frozen=True)
class Selection:
    """Restricts execution (never the experiment's definition). Empty = everything."""

    datasets: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    seeds: tuple[int, ...] = ()
    targets: tuple[str, ...] = ()
    methods: tuple[str, ...] = ()
    stages: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        unknown = sorted(set(self.stages) - set(STAGES))
        if unknown:  # an unknown name would otherwise silently select nothing
            raise ValueError(f"unknown stage(s) {unknown}; stages are {list(STAGES)}")
        bad_targets = sorted(set(self.targets) - {"logit", "probability"})
        if bad_targets:
            raise ValueError(f"unknown target(s) {bad_targets}")

    def includes(self, task: Task) -> bool:
        k = task.key
        checks = (("datasets", "dataset_key"), ("models", "model"), ("seeds", "seed"),
                  ("targets", "target"), ("methods", "method"))
        for attr, field_ in checks:
            allowed = getattr(self, attr)
            if allowed and field_ in k and k[field_] not in allowed:
                return False
        return not self.stages or task.stage in self.stages


@dataclass
class Task:
    stage: str
    key: dict[str, Any]
    outputs: list[tuple[str, str]]  # (store stage, artifact id); empty when unresolved
    deps: list[str]
    payload: dict[str, Any]
    reason: str = ""  # why unresolved / blocked
    status: str = ""
    error: str = ""  # input error: the task can never run as planned
    units: dict[str, Any] = field(default_factory=dict)  # sizes for cost estimates

    @property
    def artifact_id(self) -> str | None:
        return self.outputs[-1][1] if self.outputs else None

    @property
    def uid(self) -> str:
        if self.outputs:
            return f"{self.stage}:{self.outputs[-1][1]}"
        k = ",".join(f"{a}={self.key[a]}" for a in sorted(self.key))
        return f"{self.stage}:?{k}"

    def complete(self, store: ArtifactStore) -> bool:
        return bool(self.outputs) and all(store.is_complete(s, i) for s, i in self.outputs)


def _dims(store: ArtifactStore, prepared_id: str, eval_set_id: str,
          fallback: tuple[int | None, int | None]) -> dict[str, Any]:
    """Explanation-subset size n and model input dimension d (store, else configuration)."""
    if store.is_complete(STAGE_PREPARED, prepared_id) and store.is_complete(STAGE_EVAL,
                                                                            eval_set_id):
        return {"n": int(store.marker(STAGE_EVAL, eval_set_id)["summary"]["n_selected"]),
                "d": int(store.marker(STAGE_PREPARED, prepared_id)["summary"][
                    "n_output_features"]), "dims_basis": "store"}
    return {"n": fallback[0], "d": fallback[1], "dims_basis": "configuration (approximate)"}


def _config_dims(cfg: ExperimentConfig) -> dict[str, tuple[int | None, int | None]]:
    """Approximate (n, d) before the data exist: manifest or synthetic specification."""
    from farel.data.pipeline import dataset_key
    from farel.data.specs import SyntheticDatasetSpec

    out: dict[str, tuple[int | None, int | None]] = {}
    dc = experiment_data_config(cfg)
    size = dc.eval_subset.max_size
    entries = {}
    if cfg.manifest:
        from farel.data.manifest import BenchmarkManifest
        entries = {e.dataset_key: e for e in BenchmarkManifest.from_yaml(cfg.manifest).entries}
    for spec in dc.datasets:
        key = dataset_key(spec)
        if key in entries:
            e = entries[key]
            out[key] = (min(size, e.expected_test_size), e.n_features)
        elif isinstance(spec, SyntheticDatasetSpec):
            out[key] = (size, spec.n_features)
        else:
            out[key] = (size, None)
    return out


def build_plan(cfg: ExperimentConfig, store: ArtifactStore, overrides: FeatureOverrides,
               rules: DatasetRules, allow_partial: bool = False) -> list[Task]:
    """Every task of the experiment (all targets in ``cfg.pipeline.targets``), unclassified."""
    tasks: list[Task] = []
    dc = experiment_data_config(cfg)
    data = planned_data_ids(dc, overrides, rules)
    approx = _config_dims(cfg)
    stored = training_steps(cfg.training.checkpoints, cfg.training.max_steps)
    by_method = {s.method: s for s in cfg.attribution.methods}
    if set(by_method) != set(METHODS):
        raise ValueError("the experiment must configure exactly the ten approved methods")
    run_specs = [(i, m, s) for i, m in enumerate(cfg.models) for s in cfg.seeds]
    from farel.models.specs import RunSpec

    per_run_rows: list[dict[str, Any]] = []
    per_run_tasks: list[Task] = []
    subset_tasks: dict[str, Task] = {}
    for d in data.itertuples():
        dims = _dims(store, d.prepared_id, d.eval_set_id, approx[d.dataset_key])
        data_task = Task("data", {"dataset_key": d.dataset_key},
                         [(STAGE_DATASETS, d.dataset_id), (STAGE_SPLITS, d.split_id),
                          (STAGE_EVAL, d.eval_set_id), (STAGE_PREPARED, d.prepared_id)],
                         [], {"dataset_key": d.dataset_key}, units=dims)
        bg_id = background_id_for(d.prepared_id, cfg.attribution.background)
        bg_task = Task("background", {"dataset_key": d.dataset_key}, [(BG_STAGE, bg_id)],
                       [data_task.uid], {"prepared_id": d.prepared_id}, units=dims)
        tasks += [data_task, bg_task]
        for model_index, model, seed in run_specs:
            spec = RunSpec(model=model, training=cfg.training, seed=seed)
            key = {"dataset_key": d.dataset_key, "model": model.kind, "seed": seed}
            run_id = run_id_for(d.prepared_id, d.dataset_key, spec)
            train = Task("train", dict(key), [(RUN_STAGE, run_id)], [data_task.uid],
                         {"dataset_key": d.dataset_key, "prepared_id": d.prepared_id,
                          "model_index": model_index, "seed": seed},
                         units={**dims, "model": model.kind})
            sel_id = selection_id_for(run_id, cfg.selection)
            select = Task("select", dict(key), [(SELECTION_STAGE, sel_id)], [train.uid],
                          {"run_id": run_id}, units=dims)
            ev_id = evaluation_id_for(run_id, d.eval_set_id, sel_id, cfg.evaluation)
            evaluate = Task("evaluate", dict(key), [(EVAL_STAGE, ev_id)],
                            [select.uid, data_task.uid],
                            {"run_id": run_id, "split_id": d.split_id,
                             "eval_set_id": d.eval_set_id, "selection_id": sel_id}, units=dims)
            tasks += [train, select, evaluate]
            run_complete = store.is_complete(RUN_STAGE, run_id)
            sel_complete = store.is_complete(SELECTION_STAGE, sel_id)
            if run_complete:
                actual = tuple(load_run_info(store, run_id)["checkpoint_steps"])
                if actual != stored:
                    raise ValueError(f"{run_id}: stored checkpoints differ from the schedule")
            primary = (load_selection(store, sel_id)["primary"]["step"] if sel_complete
                       else None)
            for target in cfg.pipeline.targets:
                tkey = {**key, "target": target}
                steps: list[int] | None
                reason = ""
                if target == "probability":
                    if sel_complete and run_complete:
                        steps = labelled_steps(store, run_id, sel_id)
                    else:
                        steps, reason = None, "labelled checkpoints need the selection"
                else:
                    try:
                        steps = list(attribution_steps(cfg.attribution_checkpoints, stored,
                                                       primary))
                    except ValueError:
                        steps, reason = None, "attribution schedule needs the selection"
                settings = cfg.attribution.model_copy(update={"target": target})
                attr_tasks = []
                for method in METHODS:
                    mkey = {**tkey, "method": method}
                    deps = [train.uid, bg_task.uid, data_task.uid]
                    if target == "probability" or steps is None:
                        deps.append(select.uid)
                    units = {**dims, "model": model.kind, "method": method,
                             "n_steps": len(steps) if steps else 4 if target == "probability"
                             else len(stored)}
                    if steps is None:
                        attr_tasks.append(Task("attribute", mkey, [], deps, {}, reason,
                                               units=units))
                        continue
                    aid = attribution_id_for(run_id, d.eval_set_id, bg_id, by_method[method],
                                             settings, steps)
                    attr_tasks.append(Task(
                        "attribute", mkey, [(ATTR_STAGE, aid)], deps,
                        {"run_id": run_id, "prepared_id": d.prepared_id,
                         "eval_set_id": d.eval_set_id, "background_id": bg_id,
                         "method": method, "target": target, "steps": steps}, units=units))
                tasks += attr_tasks
                vd_tasks = []
                for at in attr_tasks:
                    if at.artifact_id is None:
                        vd_tasks.append(Task("vector_diagnostics", dict(at.key), [], [at.uid],
                                             {}, "attribution unresolved", units=at.units))
                    else:
                        vid = vector_diagnostics_id_for(at.artifact_id, cfg.agreement)
                        vd_tasks.append(Task("vector_diagnostics", dict(at.key),
                                             [(VD_STAGE, vid)], [at.uid],
                                             {"attribution_id": at.artifact_id}, units=at.units))
                tasks += vd_tasks
                agr_units = {**dims, "model": model.kind, "n_steps": attr_tasks[0].units[
                    "n_steps"]}
                if any(a.artifact_id is None for a in attr_tasks):
                    agree = Task("agreements", dict(tkey), [], [a.uid for a in attr_tasks], {},
                                 "attributions unresolved", units=agr_units)
                    arun = Task("analysis_runs", dict(tkey), [],
                                [agree.uid, evaluate.uid, *[v.uid for v in vd_tasks]], {},
                                "agreements unresolved", units=agr_units)
                else:
                    attr_ids = [a.artifact_id for a in attr_tasks]
                    agr_id = agreement_id_for(attr_ids, cfg.agreement)
                    agree = Task("agreements", dict(tkey), [(AGR_STAGE, agr_id)],
                                 [a.uid for a in attr_tasks], {"attribution_ids": attr_ids},
                                 units=agr_units)
                    row = {"dataset_key": d.dataset_key, "model": model.kind, "seed": seed,
                           "run_id": run_id, "target": target, "agreement_id": agr_id,
                           "evaluation_id": ev_id,
                           "vector_diagnostics_ids": [v.artifact_id for v in vd_tasks]}
                    rid = analysis_run_id_for(SimpleNamespace(**row), cfg.analysis)
                    arun = Task("analysis_runs", dict(tkey), [(ANALYSIS_RUN_STAGE, rid)],
                                [agree.uid, evaluate.uid, *[v.uid for v in vd_tasks]],
                                {"row": row}, units=agr_units)
                    per_run_rows.append(row)
                tasks += [agree, arun]
                per_run_tasks.append(arun)
                if target == "logit":  # M8: subset-size stability (logit only, ADR-016)
                    if arun.artifact_id is None:
                        st = Task("subset_size", dict(tkey), [], [arun.uid], {},
                                  "per-run analysis unresolved", units=agr_units)
                    else:
                        from farel.analysis.subset_size import SUBSET_STAGE, subset_size_id_for

                        sid = subset_size_id_for(arun.artifact_id, ev_id, d.eval_set_id,
                                                 cfg.subset_size, cfg.analysis)
                        st = Task("subset_size", dict(tkey), [(SUBSET_STAGE, sid)],
                                  [arun.uid, evaluate.uid, data_task.uid],
                                  {"row": {"run_id": run_id, "target": target,
                                           "dataset_key": d.dataset_key, "model": model.kind,
                                           "seed": seed, "analysis_run_id": arun.artifact_id,
                                           "evaluation_id": ev_id},
                                   "eval_set_id": d.eval_set_id}, units=agr_units)
                    subset_tasks[run_id] = st
                    tasks.append(st)
    analysis = _analysis_task(cfg, store, per_run_tasks, per_run_rows, planned_units(cfg),
                              allow_partial)
    tasks.append(analysis)
    if subset_tasks:
        tasks.append(_figures_task(cfg, analysis, subset_tasks))
    return tasks


def planned_units(cfg: ExperimentConfig,
                  targets: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """Every unit (dataset_key, model, condition_id, seed, target) the experiment requires,
    from its configuration alone (``farel.analysis.inputs``)."""
    from farel.data.pipeline import dataset_key
    from farel.models.specs import RunSpec

    out = []
    for spec in experiment_data_config(cfg).datasets:
        for model in cfg.models:
            for seed in cfg.seeds:
                cid = condition_id(RunSpec(model=model, training=cfg.training, seed=seed))
                for target in (targets or cfg.pipeline.targets):
                    out.append({"dataset_key": dataset_key(spec), "model": model.kind,
                                "condition_id": cid, "seed": int(seed), "target": target})
    return out


def _analysis_task(cfg: ExperimentConfig, store: ArtifactStore, per_run: list[Task],
                   rows: list[dict[str, Any]], planned: list[dict[str, Any]],
                   allow_partial: bool) -> Task:
    """The combined analysis: resolvable once every per-run analysis that can exist does."""
    done = [t for t in per_run if t.complete(store)]
    key: dict[str, Any] = {}
    if len(done) < len(per_run) and not allow_partial:
        return Task("analysis", key, [], [t.uid for t in per_run], {},
                    f"{len(per_run) - len(done)} of {len(per_run)} per-run analyses missing")
    if not done:
        return Task("analysis", key, [], [t.uid for t in per_run], {},
                    "no per-run analysis available")
    # partial analyses depend only on the per-run artifacts that exist (the runner executes
    # this stage last, after every per-run analysis that could be produced)
    deps = [t.uid for t in done]
    by_id = {t.artifact_id: t for t in done}
    present = [r for r in rows if analysis_run_id_for(SimpleNamespace(**r), cfg.analysis) in by_id]
    available = []
    for r in present:
        rid = analysis_run_id_for(SimpleNamespace(**r), cfg.analysis)
        meta = read_json(store.path(ANALYSIS_RUN_STAGE, rid) / "analysis_run.json")
        available.append({k: meta[k] for k in ("dataset_key", "model", "condition_id", "seed",
                                                "target", "run_id")})
    try:
        completeness = completeness_record(pd.DataFrame(planned), pd.DataFrame(available))
    except InputError as e:  # duplicated or unplanned inputs: never runnable
        return Task("analysis", key, [], deps, {}, f"input error: {e}", error=str(e))
    run_ids = sorted(by_id)
    units = units_record(dataset_units(cfg.analysis.units_manifest),
                         cfg.analysis.units_manifest)
    aid = analysis_id_for(run_ids, cfg.analysis, units, completeness)
    payload = {"rows": present, "planned": planned, "allow_partial": allow_partial}
    reason = "" if completeness["complete"] or allow_partial else (
        f"incomplete experiment: {completeness['n_missing']} planned units missing "
        f"(allow_partial off)")
    return Task("analysis", key, [(ANALYSIS_STAGE, aid)], deps, payload, reason,
                units={"complete": completeness["complete"], "n_runs": len(present)})


def _figures_task(cfg: ExperimentConfig, analysis: Task,
                  subset_tasks: dict[str, Task]) -> Task:
    """Figures of the combined analysis (M8): needs the analysis and the subset-size
    artifacts of the runs it covers."""
    if analysis.artifact_id is None or analysis.error:
        return Task("figures", {}, [], [analysis.uid], {}, "analysis unresolved")
    runs = {r["run_id"] for r in analysis.payload.get("rows", []) if r["target"] == "logit"}
    used = {r: t for r, t in subset_tasks.items() if r in runs}
    deps = [analysis.uid, *[t.uid for t in used.values()]]
    if any(t.artifact_id is None for t in used.values()):
        return Task("figures", {}, [], deps, {}, "subset-size artifacts unresolved")
    from farel.figures.specs import FigureConfig  # noqa: F401  (config type)

    ids = {r: t.artifact_id for r, t in used.items()}
    fid = _figures_id(analysis.artifact_id, list(ids.values()), cfg)
    return Task("figures", {}, [("figures", fid)], deps,
                {"analysis_id": analysis.artifact_id, "subset_ids": ids})


def _figures_id(analysis_id: str, subset_ids: list[str], cfg: ExperimentConfig) -> str:
    from farel.figures.stage import figures_id_for

    return figures_id_for(analysis_id, subset_ids, cfg.figures)


def classify(tasks: list[Task], store: ArtifactStore, selection: Selection,
             failed: Iterable[str] = ()) -> list[Task]:
    """Assign statuses in place (see the module docstring) and return the tasks."""
    failed = set(failed)
    by_uid = {t.uid: t for t in tasks}
    for t in tasks:  # topological: tasks are built upstream first
        if t.complete(store):
            t.status = "cached"
            continue
        if not selection.includes(t):
            t.status = "excluded"
            continue
        if t.error:
            t.status = "unresolved_blocked"  # counts as a failure, never as empty work
            continue
        if not t.outputs:
            bad = [by_uid[u] for u in t.deps if u in by_uid
                   and by_uid[u].status not in ("cached", *PENDING)]
            if bad:
                t.status = "unresolved_blocked"
                t.reason = (f"{t.reason}; " if t.reason else "") + (
                    f"dependency {bad[0].uid} is {bad[0].status}")
            else:
                t.status = "unresolved"
            continue
        if t.uid in failed:
            t.status, t.reason = "blocked", "failed in this session"
            continue
        if t.stage == "analysis" and t.reason:
            t.status = "blocked"
            continue
        pending = [by_uid[u] for u in t.deps if u in by_uid and by_uid[u].status != "cached"]
        missing_unknown = [u for u in t.deps if u not in by_uid]
        if missing_unknown:
            t.status, t.reason = "blocked", f"unknown dependency {missing_unknown[0]}"
        elif not pending:
            t.status = "ready"
        elif all(p.status in PENDING for p in pending):
            t.status = "waiting"
        else:
            bad = next(p for p in pending if p.status not in PENDING)
            t.status = "blocked"
            t.reason = f"dependency {bad.uid} is {bad.status}" + (
                f" ({bad.reason})" if bad.reason else "")
    return tasks


def plan_table(tasks: list[Task]) -> pd.DataFrame:
    rows = []
    for t in tasks:
        rows.append({"stage": t.stage, "status": t.status, "uid": t.uid,
                     **{k: t.key.get(k) for k in ("dataset_key", "model", "seed", "target",
                                                  "method")},
                     "reason": t.reason, "n_deps": len(t.deps)})
    return pd.DataFrame(rows)
