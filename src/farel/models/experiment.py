"""Experiment configuration and driver: (dataset x model x seed) training runs."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
from pydantic import Field, model_validator

from farel.agreement.specs import AgreementConfig
from farel.analysis.specs import AnalysisConfig, SubsetSizeConfig
from farel.attribution.specs import AttributionSettings
from farel.config import load_config
from farel.config.base import FrozenConfig
from farel.data.feature_types import FeatureOverrides
from farel.data.manifest import BenchmarkManifest
from farel.data.pipeline import DataBuildConfig, build_data, dataset_key
from farel.data.rules import DatasetRules
from farel.evaluation.specs import EvaluationConfig
from farel.figures.specs import FigureConfig
from farel.models.selection import SELECTION_STAGE, select_run, selection_id_for
from farel.models.specs import (
    AttributionCheckpointSchedule,
    CheckpointSelectionRule,
    ModelSpec,
    RunSpec,
    TrainingConfig,
)
from farel.models.training import RUN_STAGE, run_id_for, train_run
from farel.pipeline.specs import PipelineSettings
from farel.storage import ArtifactStore


class ExperimentConfig(FrozenConfig):
    """Training experiment.

    Data come either from a data-build configuration (``data_config``) or from a
    benchmark manifest restricted to ``datasets`` (dataset keys).
    """

    name: str
    data_config: str | None = None
    manifest: str | None = None
    datasets: tuple[str, ...] = ()
    models: tuple[ModelSpec, ...] = Field(min_length=1)
    training: TrainingConfig = TrainingConfig()
    seeds: tuple[int, ...] = Field(min_length=1)
    selection: CheckpointSelectionRule = CheckpointSelectionRule()
    evaluation: EvaluationConfig = EvaluationConfig()
    attribution: AttributionSettings = AttributionSettings()
    attribution_checkpoints: AttributionCheckpointSchedule = AttributionCheckpointSchedule()
    agreement: AgreementConfig = AgreementConfig()
    analysis: AnalysisConfig = AnalysisConfig()
    pipeline: PipelineSettings = PipelineSettings()  # runner only; never in an ID
    subset_size: SubsetSizeConfig = SubsetSizeConfig()  # M8 (ADR-016)
    figures: FigureConfig = FigureConfig()  # M8 (ADR-016)

    @model_validator(mode="after")
    def _check(self) -> ExperimentConfig:
        if (self.data_config is None) == (self.manifest is None):
            raise ValueError("give exactly one of data_config or manifest")
        if self.manifest is not None and not self.datasets:
            raise ValueError("a manifest-based experiment must list its dataset keys")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("duplicate seeds")
        return self

    def run_specs(self) -> list[RunSpec]:
        return [RunSpec(model=m, training=self.training, seed=s)
                for m in self.models for s in self.seeds]


def experiment_data_config(cfg: ExperimentConfig) -> DataBuildConfig:
    if cfg.data_config is not None:
        return load_config(cfg.data_config, DataBuildConfig)
    manifest = BenchmarkManifest.from_yaml(cfg.manifest)
    full = manifest.data_build_config()
    by_key = {dataset_key(s): s for s in full.datasets}
    missing = [k for k in cfg.datasets if k not in by_key]
    if missing:
        raise ValueError(f"datasets not in {manifest.manifest_id}: {missing}")
    return full.model_copy(update={"datasets": tuple(by_key[k] for k in cfg.datasets)})


def planned_runs(
    cfg: ExperimentConfig,
    store: ArtifactStore,
    cache_dir: Path,
    overrides: FeatureOverrides,
    rules: DatasetRules,
) -> tuple[pd.DataFrame, list[RunSpec]]:
    """Every (dataset, split, model, seed) of the experiment with its run ID (no training).

    Data stages are built (or reused); the returned specs align with the rows.
    """
    data = build_data(experiment_data_config(cfg), store, cache_dir, overrides, rules)
    rows, specs = [], []
    for d in data.itertuples():
        for spec in cfg.run_specs():
            rows.append({"dataset_key": d.dataset_key, "prepared_id": d.prepared_id,
                         "split_id": d.split_id, "eval_set_id": d.eval_set_id,
                         "model": spec.model.kind, "seed": spec.seed,
                         "run_id": run_id_for(d.prepared_id, d.dataset_key, spec)})
            specs.append(spec)
    return pd.DataFrame(rows), specs


def run_experiment(
    cfg: ExperimentConfig,
    store: ArtifactStore,
    cache_dir: Path,
    overrides: FeatureOverrides,
    rules: DatasetRules,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Build the data, then train every (dataset, split, model, seed); complete runs are reused."""
    log = progress or (lambda _m: None)
    runs, specs = planned_runs(cfg, store, cache_dir, overrides, rules)
    created = []
    for r, spec in zip(runs.itertuples(), specs, strict=True):
        done = store.is_complete(RUN_STAGE, r.run_id)
        if not done:
            log(f"training {r.run_id}")
        run_id = train_run(store, r.prepared_id, r.dataset_key, spec)
        assert run_id == r.run_id
        created.append(not done)
        log(f"{'trained' if not done else 'reused '} {run_id}")
    runs = runs.assign(created=created)
    return runs.assign(selection_id=[select_run(store, r, cfg.selection) for r in runs.run_id])


def select_experiment(
    cfg: ExperimentConfig,
    store: ArtifactStore,
    cache_dir: Path,
    overrides: FeatureOverrides,
    rules: DatasetRules,
) -> pd.DataFrame:
    """Apply the experiment's selection rule to its existing runs (never trains)."""
    runs, _ = planned_runs(cfg, store, cache_dir, overrides, rules)
    missing = [r for r in runs.run_id if not store.is_complete(RUN_STAGE, r)]
    if missing:
        raise ValueError(f"{len(missing)} runs not trained yet: {missing[:3]}")
    created, ids = [], []
    for r in runs.run_id:
        sid = selection_id_for(r, cfg.selection)
        created.append(not store.is_complete(SELECTION_STAGE, sid))
        ids.append(select_run(store, r, cfg.selection))
    return runs.assign(selection_id=ids, selection_created=created)


def load_experiment(path: str | Path) -> ExperimentConfig:
    return load_config(path, ExperimentConfig)


def check_reproducibility(
    cfg: ExperimentConfig,
    store: ArtifactStore,
    scratch: ArtifactStore,
    cache_dir: Path,
    overrides: FeatureOverrides,
    rules: DatasetRules,
    sample: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Retrain runs of ``store`` in the empty ``scratch`` store and compare every file.

    The whole chain (dataset, split, prepared data, run) is rebuilt in ``scratch``,
    so identical run IDs and identical SHA-256 of every run file demonstrate
    bitwise reproducibility on this platform. ``sample`` takes the first runs in
    the experiment's deterministic order.
    """
    log = progress or (lambda _m: None)
    if scratch.list_ids(RUN_STAGE):
        raise ValueError("the scratch store must be empty")
    data = build_data(experiment_data_config(cfg), scratch, cache_dir, overrides, rules)
    pairs = [(d, spec) for d in data.itertuples() for spec in cfg.run_specs()]
    if sample is not None:
        pairs = pairs[:sample]
    rows = []
    for d, spec in pairs:
        run_id = train_run(scratch, d.prepared_id, d.dataset_key, spec)
        if not store.is_complete(RUN_STAGE, run_id):
            rows.append({"run_id": run_id, "status": "missing in store"})
            continue
        a = store.marker(RUN_STAGE, run_id)["files"]
        b = scratch.marker(RUN_STAGE, run_id)["files"]
        differing = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        rows.append({"run_id": run_id, "n_files": len(a),
                     "status": "identical" if not differing else "DIFFERENT",
                     "differing_files": ";".join(differing)})
        log(f"{rows[-1]['status']}: {run_id}")
    return pd.DataFrame(rows)
