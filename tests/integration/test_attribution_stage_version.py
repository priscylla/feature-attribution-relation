"""Guard: ``backgrounds`` / ``attributions`` output must not change without a version bump.

Refresh after a deliberate change (and a version bump in farel/attribution/stage.py):
``FAREL_UPDATE_STAGE_DIGESTS=1 uv run pytest tests/integration/test_attribution_stage_version.py``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from farel.attribution.specs import AttributionSettings, KernelShapSpec, LimeSpec, SmoothGradSpec
from farel.attribution.stage import (
    ATTR_STAGE,
    ATTR_STAGE_VERSION,
    BG_STAGE_VERSION,
    attribute_run,
    materialize_background,
)
from farel.data.pipeline import DataBuildConfig, build_data
from farel.data.specs import EvalSubsetConfig, SyntheticDatasetSpec
from farel.hashing import content_hash
from farel.models.specs import MLPSpec, RunSpec, TrainingCheckpointSchedule, TrainingConfig
from farel.models.training import load_run_info, train_run
from farel.storage import ArtifactStore, read_parquet

DIGEST = Path(__file__).resolve().parents[1] / "data" / "attribution_stage_digest.json"
DATA = DataBuildConfig(
    datasets=(SyntheticDatasetSpec(n_samples=300, n_features=4, n_informative=2, seed=6),),
    eval_subset=EvalSubsetConfig(max_size=6),
)


def _digest(df) -> list:
    out = []
    for c in df.columns:
        v = df[c].to_numpy()
        if np.issubdtype(v.dtype, np.floating):
            out.append([None if np.isnan(x) else round(float(x), 6) for x in v])
        else:
            out.append([x.item() if hasattr(x, "item") else str(x) for x in v])
    return out


def test_attribution_stage_output_matches_version(tmp_path):
    store = ArtifactStore(tmp_path / "a")
    d = build_data(DATA, store, tmp_path / "cache").iloc[0]
    rid = train_run(store, d.prepared_id, d.dataset_key, RunSpec(
        model=MLPSpec(hidden=(6,)), seed=0,
        training=TrainingConfig(max_steps=15, checkpoints=TrainingCheckpointSchedule(n_points=3))))
    settings = AttributionSettings(background={"size": 10})
    bg = materialize_background(store, d.prepared_id, settings.background)
    steps = load_run_info(store, rid)["checkpoint_steps"][-2:]
    parts = []
    specs = [s for s in settings.methods if s.method not in ("smoothgrad", "kernel_shap", "lime",
                                                             "gradient_shap")]
    specs += [SmoothGradSpec(n_samples=5), KernelShapSpec(n_samples=100), LimeSpec(n_samples=50)]
    for spec in specs:
        aid = attribute_run(store, rid, d.prepared_id, d.eval_set_id, bg, spec, settings, steps)
        parts.append(_digest(read_parquet(store.path(ATTR_STAGE, aid) / "attributions.parquet")))
    # Probability target (translated representation, ADR-013 amendment 1): attributions and
    # diagnostics, including target_logit and p1_offset. Kept separate so that the logit
    # digest above demonstrates that logit-target output is unchanged.
    prob = settings.model_copy(update={"target": "probability"})
    prob_parts = []
    for spec in specs:
        aid = attribute_run(store, rid, d.prepared_id, d.eval_set_id, bg, spec, prob, steps)
        for f in ("attributions.parquet", "diagnostics.parquet"):
            prob_parts.append(_digest(read_parquet(store.path(ATTR_STAGE, aid) / f)))
    current = {"versions": [BG_STAGE_VERSION, ATTR_STAGE_VERSION],
               "digest": content_hash(parts, length=None),
               "probability_digest": content_hash(prob_parts, length=None)}
    if os.environ.get("FAREL_UPDATE_STAGE_DIGESTS") == "1":
        DIGEST.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        return
    recorded = json.loads(DIGEST.read_text())
    if recorded["versions"] != current["versions"]:
        raise AssertionError("attribution stage versions changed; refresh the digest")
    assert recorded["digest"] == current["digest"], (
        "attribution output changed but the stage versions were not bumped")
    assert recorded["probability_digest"] == current["probability_digest"], (
        "probability-target output changed without a version or representation change")
