"""Stages ``vector_diagnostics`` and ``agreements`` (M6, ADR-014; SAP v2.0 §3-§4).

``vector_diagnostics/<id>`` (parent: one attribution artifact)
    diagnostics.parquet   per (step, instance): vector status, zero and subnormal counts, distinct
                          values, scale-safe norms, magnitude range, tie diagnostics at each k < d,
                          numerical_flags (bit 1: method completeness flag; bit 2: float64
                          check failure of the model state), attribution target
    vector_diagnostics.json

``agreements/<id>`` (parents: the ten attribution artifacts of one run and target, in
``pairs.METHODS`` order)
    pairs.parquet         per (step, instance, pair): every agreement metric (float32;
                          top-k metrics only for k < d) and the pair statuses
    agreement.json        configuration, k eligibility, pair table, attribution IDs

Pair scores are stored unaggregated and never imputed; all exclusions happen at analysis.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from farel.agreement.metrics import metric_columns, pairwise_agreement
from farel.agreement.pairs import METHODS, N_PAIRS, pair_table
from farel.agreement.specs import AgreementConfig
from farel.agreement.vectors import STATUS_NAMES, vector_diagnostics
from farel.attribution.stage import (
    ATTR_STAGE,
    attribution_columns,
    load_attribution_meta,
    load_attributions,
)
from farel.ids import make_id
from farel.storage import ArtifactStore, read_json, read_parquet, write_json, write_parquet

VD_STAGE, AGR_STAGE = "vector_diagnostics", "agreements"
# 2: scale-safe norms (no underflow/overflow); n_subnormal diagnostic; cosine zero-norm status
#    only for all-zero vectors (M6 correction)
VD_STAGE_VERSION, AGR_STAGE_VERSION = 2, 2
FLAG_COMPLETENESS, FLAG_FLOAT64 = 1, 2


def vector_diagnostics_id_for(attribution_id: str, config: AgreementConfig) -> str:
    return make_id("vecdiag", {"stage_version": VD_STAGE_VERSION, "ks": config.ks},
                   [attribution_id])


def _matrix(df: pd.DataFrame) -> np.ndarray:
    cols = [c for c in df.columns if c.startswith("a") and c[1:].isdigit()]
    if cols != attribution_columns(len(cols)):
        raise ValueError("unexpected attribution columns")
    return df[cols].to_numpy(dtype=np.float64)


def numerical_flags(store: ArtifactStore, attribution_id: str) -> pd.DataFrame:
    """Per (step, instance) bitmask of the M5 numerical flags of one attribution artifact."""
    path = store.path(ATTR_STAGE, attribution_id)
    dg = read_parquet(path / "diagnostics.parquet")
    flags = np.zeros(len(dg), dtype=np.uint8)
    if "completeness_flag" in dg:
        flags |= np.where(dg["completeness_flag"].to_numpy(dtype=bool), FLAG_COMPLETENESS, 0
                          ).astype(np.uint8)
    checks = read_parquet(path / "model_checks.parquet")
    failed = set(checks.loc[~checks["pass"].astype(bool), "step"].astype(int))
    if failed:
        flags |= np.where(dg["step"].isin(failed), FLAG_FLOAT64, 0).astype(np.uint8)
    return pd.DataFrame({"step": dg["step"].to_numpy(np.int32),
                         "_instance_id": dg["_instance_id"].to_numpy(),
                         "numerical_flags": flags})


def materialize_vector_diagnostics(store: ArtifactStore, attribution_id: str,
                                   config: AgreementConfig) -> str:
    vd_id = vector_diagnostics_id_for(attribution_id, config)

    def writer(out: Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        meta = load_attribution_meta(store, attribution_id)
        attr = load_attributions(store, attribution_id)
        A = _matrix(attr)
        dg = vector_diagnostics(A, config.ks)
        flags = numerical_flags(store, attribution_id)
        keys = attr[["step", "_instance_id"]].reset_index(drop=True)
        if not (keys["step"].to_numpy() == flags["step"].to_numpy()).all() or not (
                keys["_instance_id"].to_numpy() == flags["_instance_id"].to_numpy()).all():
            raise ValueError("attribution and diagnostics rows are not aligned")
        df = pd.DataFrame({"step": keys["step"].astype(np.int32),
                           "_instance_id": keys["_instance_id"], **dg,
                           "numerical_flags": flags["numerical_flags"].to_numpy()})
        df["attribution_target"] = pd.Categorical([meta["target"]] * len(df))
        write_parquet(df, out / "diagnostics.parquet")
        counts = df["vector_status"].value_counts().to_dict()
        write_json({"attribution_id": attribution_id, "run_id": meta["run_id"],
                    "method": meta["method"], "family": meta["family"],
                    "target": meta["target"], "n_features": int(A.shape[1]),
                    "ks": config.ks, "n_vectors": len(df),
                    "status_counts": {STATUS_NAMES[int(k)]: int(v) for k, v in counts.items()},
                    "flag_bits": {"1": "method completeness flag (M5)",
                                  "2": "float64 check failure of the model state"}},
                   out / "vector_diagnostics.json")
        return {"n_vectors": len(df), "runtime_s": round(time.perf_counter() - t0, 3)}

    store.get_or_create(VD_STAGE, vd_id, writer,
                        config={"stage_version": VD_STAGE_VERSION, "ks": config.ks},
                        parents=[attribution_id])
    return vd_id


def load_vector_diagnostics(store: ArtifactStore, vd_id: str) -> pd.DataFrame:
    return read_parquet(store.path(VD_STAGE, vd_id) / "diagnostics.parquet")


def agreement_id_for(attribution_ids: list[str], config: AgreementConfig) -> str:
    return make_id("agree", {"stage_version": AGR_STAGE_VERSION, "config": config},
                   list(attribution_ids))


def materialize_agreements(store: ArtifactStore, attribution_ids: list[str],
                           config: AgreementConfig) -> str:
    """Pairwise agreement of the ten methods for one run and target (all its steps)."""
    if len(attribution_ids) != len(METHODS):
        raise ValueError("one attribution artifact per method is required")
    agr_id = agreement_id_for(attribution_ids, config)

    def writer(out: Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        metas = [load_attribution_meta(store, a) for a in attribution_ids]
        if [m["method"] for m in metas] != list(METHODS):
            raise ValueError("attribution artifacts must follow pairs.METHODS order")
        for key in ("run_id", "target", "steps", "n_instances"):
            if len({str(m[key]) for m in metas}) != 1:
                raise ValueError(f"attribution artifacts disagree on {key}")
        frames = [load_attributions(store, a) for a in attribution_ids]
        keys = frames[0][["step", "_instance_id"]].reset_index(drop=True)
        for f in frames[1:]:
            if not keys.equals(f[["step", "_instance_id"]].reset_index(drop=True)):
                raise ValueError("attribution rows are not aligned across methods")
        A = np.stack([_matrix(f) for f in frames], axis=1)  # (rows, 10, d)
        d = A.shape[2]
        cols = metric_columns(d, config.ks)
        parts = []
        steps = keys["step"].to_numpy()
        for step in np.unique(steps):
            rows = np.flatnonzero(steps == step)
            res = pairwise_agreement(A[rows], config.ks)
            n = len(rows)
            part = {"step": np.full(n * N_PAIRS, step, dtype=np.int32),
                    "_instance_id": np.repeat(keys["_instance_id"].to_numpy()[rows], N_PAIRS),
                    "pair": np.tile(np.arange(N_PAIRS, dtype=np.uint8), n)}
            for c in cols:
                part[c] = res[c].astype(np.float32).ravel()
            part["rank_status"] = res["rank_status"].ravel()
            part["cosine_status"] = res["cosine_status"].ravel()
            parts.append(pd.DataFrame(part))
        df = pd.concat(parts, ignore_index=True)
        write_parquet(df, out / "pairs.parquet")
        write_json({"run_id": metas[0]["run_id"], "target": metas[0]["target"],
                    "steps": metas[0]["steps"], "n_instances": metas[0]["n_instances"],
                    "n_features": d, "config": config,
                    "k_eligible": {str(k): k < d for k in config.ks},
                    "metric_columns": cols, "methods": list(METHODS),
                    "attribution_ids": dict(zip(METHODS, attribution_ids, strict=True)),
                    "pairs": pair_table().to_dict(orient="records"),
                    "notes": ["Top-k metrics are expected values under independent uniform "
                              "tie-breaking (SAP v2.0 §3.2); three-valued sign.",
                              "Undefined values are NaN with a status; never imputed."]},
                   out / "agreement.json")
        return {"n_rows": len(df), "n_features": d,
                "runtime_s": round(time.perf_counter() - t0, 3)}

    store.get_or_create(AGR_STAGE, agr_id, writer,
                        config={"stage_version": AGR_STAGE_VERSION, "config": config},
                        parents=list(attribution_ids))
    return agr_id


def load_agreements(store: ArtifactStore, agreement_id: str,
                    columns: list[str] | None = None) -> pd.DataFrame:
    return read_parquet(store.path(AGR_STAGE, agreement_id) / "pairs.parquet", columns=columns)


def load_agreement_meta(store: ArtifactStore, agreement_id: str) -> dict[str, Any]:
    return read_json(store.path(AGR_STAGE, agreement_id) / "agreement.json")
