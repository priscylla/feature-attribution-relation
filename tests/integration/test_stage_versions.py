"""Guard: a stage's output must not change without bumping its implementation version.

Each data stage is run on a fixed offline configuration, and a digest of
everything it writes (data files, JSON files and the marker summary; floats
rounded to 6 decimals for cross-platform stability) is compared with
``tests/data/stage_digests.json``.

* Output changed, version unchanged -> fail: bump ``STAGE_VERSIONS[stage]`` in
  ``farel/data/pipeline.py`` (cached artifacts would otherwise be reused
  silently), then refresh the digests.
* Version bumped -> refresh the digests:
  ``FAREL_UPDATE_STAGE_DIGESTS=1 uv run pytest tests/integration/test_stage_versions.py``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from farel.data.pipeline import STAGE_VERSIONS, DataBuildConfig, build_data
from farel.data.specs import EvalSubsetConfig, OpenMLDatasetSpec, SplitConfig, SyntheticDatasetSpec
from farel.hashing import content_hash
from farel.storage import ArtifactStore, read_json, read_parquet
from farel.storage.store import MARKER

DIGESTS = Path(__file__).resolve().parents[1] / "data" / "stage_digests.json"
# Upstream stages of each stage: an output change explained by an upstream version
# bump is legitimate (IDs change through the upstream IDs) and needs no own bump.
UPSTREAM = {"datasets": set(), "splits": {"datasets"}, "prepared": {"datasets", "splits"},
            "eval_sets": {"datasets", "splits"}}

CONFIG = DataBuildConfig(
    datasets=(
        SyntheticDatasetSpec(n_samples=1500, n_features=6, n_informative=3, correlation=0.2,
                             n_interactions=1, seed=3),
        OpenMLDatasetSpec(data_id=999),
    ),
    splits=(SplitConfig(seed=0), SplitConfig(seed=1, max_train_instances=150)),
    eval_subset=EvalSubsetConfig(max_size=120),
)


def _round(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    return obj


def _file_digest(path: Path) -> str:
    if path.suffix == ".parquet":
        df = read_parquet(path)
        cols = {}
        for c in df.columns:
            values = df[c].to_numpy()
            if np.issubdtype(values.dtype, np.floating):
                values = np.round(values.astype(np.float64), 6)
                cols[c] = [None if np.isnan(v) else float(v) for v in values]
            else:
                cols[c] = [v.item() if hasattr(v, "item") else str(v) for v in values]
        return content_hash({"columns": list(df.columns), "data": cols}, length=None)
    if path.suffix == ".json":
        return content_hash(_round(read_json(path)), length=None)
    return content_hash(path.read_bytes().hex(), length=None)


def stage_digests(store: ArtifactStore) -> dict[str, str]:
    out = {}
    for stage in STAGE_VERSIONS:
        per_artifact = []
        for art in store.list_ids(stage):
            path = store.path(stage, art)
            files = {f.name: _file_digest(f) for f in sorted(path.iterdir())
                     if f.is_file() and f.name != MARKER}
            summary = _round(store.marker(stage, art)["summary"])
            per_artifact.append(content_hash({"files": files, "summary": summary}, length=None))
        out[stage] = content_hash(sorted(per_artifact), length=None)
    return out


def test_stage_outputs_match_versions(tmp_path, fake_openml):
    store = ArtifactStore(tmp_path / "a")
    build_data(CONFIG, store, tmp_path / "cache")
    actual = stage_digests(store)
    current = {s: {"version": v, "digest": actual[s]} for s, v in STAGE_VERSIONS.items()}

    if os.environ.get("FAREL_UPDATE_STAGE_DIGESTS") == "1":
        DIGESTS.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        return

    recorded = json.loads(DIGESTS.read_text())
    bumped = {s for s, now in current.items()
              if s in recorded and recorded[s]["version"] != now["version"]}
    problems = []
    for stage, now in current.items():
        before = recorded.get(stage)
        if before is None:
            problems.append(f"{stage}: no recorded digest")
        elif stage in bumped:
            problems.append(f"{stage}: version {before['version']} -> {now['version']}; "
                            "refresh digests (FAREL_UPDATE_STAGE_DIGESTS=1)")
        elif before["digest"] != now["digest"]:
            if UPSTREAM[stage] & bumped:
                problems.append(f"{stage}: output changed because upstream "
                                f"{sorted(UPSTREAM[stage] & bumped)} was bumped; refresh digests "
                                "(no version bump needed for this stage)")
            else:
                problems.append(f"{stage}: output changed but STAGE_VERSIONS[{stage!r}] was not "
                                "bumped (cached artifacts would be reused silently)")
    assert not problems, "\n".join(problems)


def test_digest_helper_is_sensitive_to_content(tmp_path):
    df = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
    from farel.storage import write_parquet

    write_parquet(df, tmp_path / "1.parquet")
    write_parquet(df.assign(a=[1.0, 2.5]), tmp_path / "2.parquet")
    assert _file_digest(tmp_path / "1.parquet") != _file_digest(tmp_path / "2.parquet")
