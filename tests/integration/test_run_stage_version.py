"""Guard: the ``runs`` stage output must not change without bumping RUN_STAGE_VERSION.

A short run of each architecture on a fixed synthetic dataset is digested
(predictions, metrics, minibatch losses, run.json and checkpoint tensors; floats
rounded to 6 decimals) and compared with ``tests/data/run_stage_digest.json``.
Timing in the marker summary is excluded. After a deliberate change, bump
``RUN_STAGE_VERSION`` in ``farel/models/training.py`` and refresh:
``FAREL_UPDATE_STAGE_DIGESTS=1 uv run pytest tests/integration/test_run_stage_version.py``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from farel.data.pipeline import DataBuildConfig, build_data
from farel.data.specs import EvalSubsetConfig, SyntheticDatasetSpec
from farel.hashing import content_hash
from farel.models.specs import (
    LogisticSpec,
    MLPSpec,
    RunSpec,
    TrainingCheckpointSchedule,
    TrainingConfig,
)
from farel.models.training import RUN_STAGE, RUN_STAGE_VERSION, train_run
from farel.storage import ArtifactStore, read_json, read_parquet

DIGEST = Path(__file__).resolve().parents[1] / "data" / "run_stage_digest.json"
DATA = DataBuildConfig(
    datasets=(SyntheticDatasetSpec(n_samples=400, n_features=4, n_informative=2, seed=5),),
    eval_subset=EvalSubsetConfig(max_size=50),
)
TRAIN = TrainingConfig(max_steps=25, checkpoints=TrainingCheckpointSchedule(n_points=5))


def _round(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    return obj


def _array_digest(a: np.ndarray) -> list:
    a = np.asarray(a)
    if np.issubdtype(a.dtype, np.floating):
        rounded = np.round(a.astype(np.float64), 6).ravel()
        return [None if np.isnan(v) else float(v) for v in rounded]
    return [v.item() if hasattr(v, "item") else str(v) for v in a.ravel()]


def _run_digest(path: Path) -> str:
    parts = {}
    for f in sorted(path.rglob("*")):
        if not f.is_file() or f.name == "_COMPLETE.json":
            continue
        rel = f.relative_to(path).as_posix()
        if f.suffix == ".parquet":
            df = read_parquet(f)
            parts[rel] = {c: _array_digest(df[c].to_numpy()) for c in df.columns}
        elif f.suffix == ".json":
            parts[rel] = _round(read_json(f))
        elif f.suffix == ".safetensors":
            parts[rel] = {k: _array_digest(v) for k, v in sorted(load_file(str(f)).items())}
    return content_hash(parts, length=None)


def test_run_stage_output_matches_version(tmp_path):
    store = ArtifactStore(tmp_path / "a")
    d = build_data(DATA, store, tmp_path / "cache").iloc[0]
    digests = []
    for model in (LogisticSpec(), MLPSpec(hidden=(8, 8))):
        rid = train_run(store, d.prepared_id, d.dataset_key,
                        RunSpec(model=model, training=TRAIN, seed=0))
        digests.append(_run_digest(store.path(RUN_STAGE, rid)))
    current = {"version": RUN_STAGE_VERSION, "digest": content_hash(digests, length=None)}
    if os.environ.get("FAREL_UPDATE_STAGE_DIGESTS") == "1":
        DIGEST.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        return
    recorded = json.loads(DIGEST.read_text())
    if recorded["version"] != current["version"]:
        raise AssertionError(f"runs: version {recorded['version']} -> {current['version']}; "
                             "refresh the digest (FAREL_UPDATE_STAGE_DIGESTS=1)")
    assert recorded["digest"] == current["digest"], (
        "runs: output changed but RUN_STAGE_VERSION was not bumped "
        "(cached runs would be reused silently)")
