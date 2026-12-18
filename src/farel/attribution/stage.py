"""Stages ``backgrounds`` and ``attributions`` (M5, ADR-013).

``backgrounds/<id>``  background.parquet (_instance_id + standardised features of the
                      shared training-derived sample), background.json
``attributions/<id>`` one artifact per (run, method, configuration):
    attributions.parquet  rows (step, _instance_id); columns a0000.. = signed attribution
                          of each effective feature (names in method.json), float64
    diagnostics.parquet   per (step, instance): method-specific diagnostics (completeness
                          or additivity only where theoretically applicable)
    model_checks.parquet  per step: float64-conversion check against the stored float32
                          logits (all prepared instances)
    method.json           resolved configuration, family, feature names, warnings
"""

from __future__ import annotations

import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from torch import nn

from farel.attribution.methods import AttributionContext, run_adapter
from farel.attribution.specs import COMPLETENESS, FAMILIES, AttributionSettings, BackgroundConfig
from farel.data.pipeline import STAGE_PREPARED, load_eval_set, load_prepared
from farel.ids import make_id
from farel.models.training import load_model, load_predictions
from farel.seeding import derive_seed, make_rng
from farel.storage import ArtifactStore, read_json, read_parquet, write_json, write_parquet

BG_STAGE, ATTR_STAGE = "backgrounds", "attributions"
BG_STAGE_VERSION, ATTR_STAGE_VERSION = 1, 1


def attribution_columns(d: int) -> list[str]:
    return [f"a{j:04d}" for j in range(d)]


# --------------------------------------------------------------------------- background


def background_id_for(prepared_id: str, config: BackgroundConfig) -> str:
    return make_id("background", {"stage_version": BG_STAGE_VERSION, "config": config},
                   [prepared_id])


def materialize_background(store: ArtifactStore, prepared_id: str,
                           config: BackgroundConfig) -> str:
    bg_id = background_id_for(prepared_id, config)

    def writer(out: Path) -> dict[str, Any]:
        data = load_prepared(store, prepared_id)
        split_id = store.marker(STAGE_PREPARED, prepared_id)["parents"][1]
        ids, X, _ = data.part("train")
        order = np.argsort(ids)
        ids, X = ids[order], X[order]
        k = min(config.size, len(ids))
        rng = make_rng(config.seed, split_id, "background")
        pick = np.sort(rng.choice(len(ids), size=k, replace=False))
        df = pd.DataFrame(X[pick].astype(np.float64), columns=attribution_columns(X.shape[1]))
        df.insert(0, "_instance_id", ids[pick])
        write_parquet(df, out / "background.parquet")
        write_json({"prepared_id": prepared_id, "split_id": split_id, "config": config,
                    "feature_names": data.feature_names, "n_train": len(ids), "size": k},
                   out / "background.json")
        return {"size": k, "n_train": len(ids)}

    store.get_or_create(BG_STAGE, bg_id, writer,
                        config={"stage_version": BG_STAGE_VERSION, "config": config},
                        parents=[prepared_id])
    return bg_id


def load_background(store: ArtifactStore, background_id: str) -> np.ndarray:
    df = read_parquet(store.path(BG_STAGE, background_id) / "background.parquet")
    return df.drop(columns=["_instance_id"]).to_numpy(dtype=np.float64)


# --------------------------------------------------------------------------- models


def target_model(store: ArtifactStore, run_id: str, step: int, target: str) -> nn.Module:
    """The checkpoint as a float64 model whose single output is the attribution target."""
    base = load_model(store, run_id, step).double().eval()
    if target == "logit":
        return base
    if target == "probability":  # positive-class probability p1 = sigmoid(z)
        return nn.Sequential(OrderedDict([("net", base), ("sigmoid", nn.Sigmoid())])).eval()
    raise ValueError(f"unknown target {target!r}")


def float64_check(store: ArtifactStore, run_id: str, step: int, X: np.ndarray,
                  instance_id: np.ndarray, tolerance: float) -> dict[str, Any]:
    """Compare the float64 model's logits with the stored float32 logits (no retraining)."""
    import torch

    model = load_model(store, run_id, step).double().eval()
    with torch.no_grad():
        z64 = model(torch.as_tensor(X.astype(np.float64))).numpy().ravel()
    stored = load_predictions(store, run_id, [step]).set_index("_instance_id")
    z32 = stored.loc[instance_id, "logit"].to_numpy(dtype=np.float64)
    diff = np.abs(z64 - z32)
    rel = diff / np.maximum(1.0, np.abs(z32))
    return {"step": step, "n": len(z32), "max_abs_diff": float(diff.max()),
            "max_rel_diff": float(rel.max()),
            "n_sign_changes": int(((z64 >= 0) != (z32 >= 0)).sum()),
            "tolerance": tolerance, "pass": bool(rel.max() <= tolerance)}


# --------------------------------------------------------------------------- seeds


def instance_seeds(settings: AttributionSettings, split_id: str, method: str,
                   instance_ids: np.ndarray, stream: str = "primary") -> np.ndarray:
    """Common random numbers: independent of run, model, checkpoint and target."""
    return np.array([derive_seed(settings.seed, split_id, method, str(int(i)), stream)
                     for i in instance_ids], dtype=np.uint64)


# --------------------------------------------------------------------------- attributions


def attribution_id_for(run_id: str, eval_set_id: str, background_id: str, spec: Any,
                       settings: AttributionSettings, steps: list[int]) -> str:
    cfg = {"stage_version": ATTR_STAGE_VERSION, "method": spec, "target": settings.target,
           "precision": settings.precision, "seed": settings.seed, "steps": list(steps),
           "float64_tolerance": settings.float64_tolerance}
    return make_id(f"attr-{spec.method}", cfg, [run_id, eval_set_id, background_id])


def subset_inputs(store: ArtifactStore, prepared_id: str, eval_set_id: str):
    data = load_prepared(store, prepared_id)
    subset = load_eval_set(store, eval_set_id)  # sorted instance ids
    pos = {int(i): k for k, i in enumerate(data.instance_id)}
    rows = np.array([pos[int(i)] for i in subset])
    _, train_X, _ = data.part("train")
    return data, subset, data.X[rows].astype(np.float64), train_X.astype(np.float64)


def attribute_run(
    store: ArtifactStore,
    run_id: str,
    prepared_id: str,
    eval_set_id: str,
    background_id: str,
    spec: Any,
    settings: AttributionSettings,
    steps: list[int],
) -> str:
    attr_id = attribution_id_for(run_id, eval_set_id, background_id, spec, settings, steps)
    split_id = store.marker(STAGE_PREPARED, prepared_id)["parents"][1]

    def writer(out: Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        data, subset, X, train_X = subset_inputs(store, prepared_id, eval_set_id)
        background = load_background(store, background_id)
        reference = np.zeros(X.shape[1])  # training mean in standardised space (ADR-013)
        seeds = instance_seeds(settings, split_id, spec.method, subset)
        cols = attribution_columns(X.shape[1])
        rows, diags, checks, warns = [], [], [], set()
        for step in steps:
            checks.append(float64_check(store, run_id, step, data.X, data.instance_id,
                                        settings.float64_tolerance))
            ctx = AttributionContext(model=target_model(store, run_id, step, settings.target),
                                     background=background, reference=reference,
                                     train_X=train_X)
            res = run_adapter(spec, ctx, X, seeds)
            warns.update(ctx.warnings)
            df = pd.DataFrame(res.attributions, columns=cols)
            df.insert(0, "_instance_id", subset)
            df.insert(0, "step", np.int32(step))
            rows.append(df)
            dg = pd.DataFrame({"step": np.int32(step), "_instance_id": subset, **res.diagnostics})
            diags.append(dg)
        write_parquet(pd.concat(rows, ignore_index=True), out / "attributions.parquet")
        write_parquet(pd.concat(diags, ignore_index=True), out / "diagnostics.parquet")
        checks_df = pd.DataFrame(checks)
        write_parquet(checks_df, out / "model_checks.parquet")
        dg_all = pd.concat(diags, ignore_index=True)
        n_flag = int(dg_all["completeness_flag"].sum()) if "completeness_flag" in dg_all else None
        write_json({
            "run_id": run_id, "method": spec.method, "family": FAMILIES[spec.method],
            "spec": spec, "target": settings.target, "precision": settings.precision,
            "steps": list(steps), "n_instances": len(subset),
            "feature_names": data.feature_names, "background_id": background_id,
            "reference": "training mean (zero vector in standardised space)",
            "completeness_property": COMPLETENESS.get(spec.method),
            "n_completeness_flags": n_flag,
            "float64_check_all_pass": bool(checks_df["pass"].all()),
            "warnings": sorted(warns),
        }, out / "method.json")
        return {"method": spec.method, "n_steps": len(steps), "n_instances": len(subset),
                "n_completeness_flags": n_flag,
                "float64_check_all_pass": bool(checks_df["pass"].all()),
                "runtime_s": round(time.perf_counter() - t0, 3)}

    store.get_or_create(ATTR_STAGE, attr_id, writer,
                        config={"stage_version": ATTR_STAGE_VERSION, "method": spec,
                                "target": settings.target, "steps": list(steps)},
                        parents=[run_id, eval_set_id, background_id])
    return attr_id


def load_attributions(store: ArtifactStore, attribution_id: str) -> pd.DataFrame:
    return read_parquet(store.path(ATTR_STAGE, attribution_id) / "attributions.parquet")


def load_attribution_meta(store: ArtifactStore, attribution_id: str) -> dict[str, Any]:
    return read_json(store.path(ATTR_STAGE, attribution_id) / "method.json")


def true_class_attributions(attributions: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Attributions towards the true class: (2y - 1) x positive-class attributions.

    Exact for the logit target (z_true = (2y - 1) z) and for the probability target
    (p_true = 1 - p1 when y = 0, so its gradient is the negated gradient of p1).
    """
    sign = np.where(np.asarray(y) == 1, 1.0, -1.0)
    return np.asarray(attributions, dtype=np.float64) * sign[:, None]
