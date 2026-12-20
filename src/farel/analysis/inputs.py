"""Exact verification of analysis inputs and of the experiment's planned units (M7 review,
ADR-015 amendment).

Unit of analysis: (dataset_key, condition_id, seed, target). ``condition_id`` identifies the
training condition (model and training configuration, i.e. the run specification without its
seed); it is read from the run artifact, so it is anchored upstream. It prepares identifiers
for between-condition experiments (E2-E5) without implementing them: until their designs
exist, two conditions of the same model kind on the same (dataset, seed, target) are refused,
so they can never be pooled silently into one model-kind estimand.

Hard errors (never treated as missingness, even for partial analyses): duplicated or
unplanned units, duplicated (run, target) rows, and any mismatch between a run's inputs and
the exact keys expected from its upstream artifacts. Only *missing* planned units make an
experiment partial.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from farel.agreement.pairs import METHODS, N_PAIRS
from farel.agreement.stage import VD_STAGE, load_agreement_meta, load_agreements
from farel.attribution.stage import ATTR_STAGE, load_attribution_meta
from farel.data.pipeline import load_eval_set
from farel.evaluation.stage import EVAL_STAGE, load_evaluation_table
from farel.hashing import content_hash, to_jsonable
from farel.models.training import RUN_STAGE
from farel.storage import ArtifactStore, read_json, read_parquet

UNIT = ["dataset_key", "condition_id", "seed", "target"]


class InputError(ValueError):
    """Duplicated, unplanned or mismatched analysis inputs (never treated as missingness)."""


def condition_id(spec: Any) -> str:
    """Identity of a training condition: the run specification without its seed."""
    d = to_jsonable(spec)
    if not isinstance(d, dict) or "seed" not in d:
        raise ValueError("a run specification with a seed is required")
    return content_hash({k: v for k, v in d.items() if k != "seed"})


def run_condition(store: ArtifactStore, run_id: str) -> str:
    return condition_id(store.marker(RUN_STAGE, run_id)["config"]["spec"])


def product_check(keys: pd.DataFrame, expected: dict[str, set], name: str) -> dict[str, Any]:
    """Compare key rows with the exact Cartesian product of ``expected`` (column -> values).

    Counts duplicated rows, rows outside the product and product keys absent; all three must
    be zero for the keys to equal the product exactly.
    """
    cols = list(expected)
    k = keys[cols]
    inside = np.ones(len(k), dtype=bool)
    for c in cols:
        inside &= k[c].isin(expected[c]).to_numpy()
    n_expected = int(np.prod([len(v) for v in expected.values()]))
    n_unique_inside = len(k[inside].drop_duplicates())
    return {"table": name, "n_rows": len(k), "n_expected": n_expected,
            "n_duplicated": int(k.duplicated().sum()), "n_unexpected": int((~inside).sum()),
            "n_missing": n_expected - n_unique_inside}


def _bad(check: dict[str, Any]) -> bool:
    return bool(check["n_duplicated"] or check["n_unexpected"] or check["n_missing"])


def verify_run_inputs(store: ArtifactStore, r: Any) -> dict[str, Any]:
    """Exact keys and identities of one (run, target)'s analysis inputs; raises InputError.

    Expected sets come from upstream: S = the steps of the ten attribution artifacts (equal
    across methods), I = the instance IDs of their evaluation subset, P = the 45 canonical
    pairs. Checked: agreement rows == S x I x P; evaluation instances unique and, restricted
    to S, == S x I; every vector-diagnostics frame == S x I; methods, attribution IDs, runs,
    targets and evaluation parents consistent with the row.
    """
    problems: list[str] = []
    meta = load_agreement_meta(store, r.agreement_id)
    if meta["run_id"] != r.run_id or meta["target"] != r.target:
        problems.append(f"agreement is for {meta['run_id']}/{meta['target']}")
    if list(meta["methods"]) != list(METHODS):
        problems.append("agreement methods differ from the ten approved methods")
    attr_ids = [meta["attribution_ids"].get(m) for m in METHODS]
    attr_meta = [load_attribution_meta(store, a) for a in attr_ids]
    for m, a, am in zip(METHODS, attr_ids, attr_meta, strict=True):
        if am["method"] != m or am["run_id"] != r.run_id or am["target"] != r.target:
            problems.append(f"attribution {a} is not {m} of {r.run_id}/{r.target}")
    step_sets = {tuple(sorted(int(s) for s in am["steps"])) for am in attr_meta}
    eval_sets = {store.marker(ATTR_STAGE, a)["parents"][1] for a in attr_ids}
    if len(step_sets) != 1 or len(eval_sets) != 1:
        raise InputError(f"{r.run_id}/{r.target}: attribution steps or evaluation subsets "
                         f"differ across methods")
    steps = set(next(iter(step_sets)))
    eval_set_id = next(iter(eval_sets))
    instances = {int(i) for i in load_eval_set(store, eval_set_id)}
    ev_parents = store.marker(EVAL_STAGE, r.evaluation_id)["parents"]
    if ev_parents[0] != r.run_id or ev_parents[1] != eval_set_id:
        problems.append(f"evaluation {r.evaluation_id} is not of {r.run_id} on {eval_set_id}")
    checks = [product_check(
        load_agreements(store, r.agreement_id, columns=["step", "_instance_id", "pair"]),
        {"step": steps, "_instance_id": instances, "pair": set(range(N_PAIRS))}, "agreement")]
    ev = load_evaluation_table(store, r.evaluation_id, "instances")[["step", "_instance_id"]]
    n_dup_ev = int(ev.duplicated().sum())
    ev_check = product_check(ev[ev["step"].isin(steps)], {"step": steps,
                                                          "_instance_id": instances},
                             "evaluation instances (steps of the run)")
    ev_check["n_duplicated"] = max(ev_check["n_duplicated"], n_dup_ev)
    checks.append(ev_check)
    if len(r.vector_diagnostics_ids) != len(METHODS):
        problems.append("vector diagnostics missing for some methods")
    for m, a, vid in zip(METHODS, attr_ids, r.vector_diagnostics_ids, strict=False):
        vm = read_json(store.path(VD_STAGE, vid) / "vector_diagnostics.json")
        if (vm["method"] != m or vm["attribution_id"] != a or vm["run_id"] != r.run_id
                or vm["target"] != r.target):
            problems.append(f"vector diagnostics {vid} are not those of {m} ({a})")
        frame = read_parquet(store.path(VD_STAGE, vid) / "diagnostics.parquet",
                             columns=["step", "_instance_id"])
        checks.append(product_check(frame, {"step": steps, "_instance_id": instances},
                                    f"vector diagnostics {m}"))
    problems += [f"{c['table']}: {c['n_duplicated']} duplicated, {c['n_unexpected']} "
                 f"unexpected, {c['n_missing']} missing keys" for c in checks if _bad(c)]
    if problems:
        raise InputError(f"{r.run_id}/{r.target}: " + "; ".join(problems))
    return {"condition_id": run_condition(store, r.run_id), "eval_set_id": eval_set_id,
            "steps": sorted(steps), "n_instances": len(instances), "methods": list(METHODS),
            "key_checks": checks, "complete": True, "problems": []}


def _keys(df: pd.DataFrame) -> list[tuple]:
    return [(str(a), str(b), int(c), str(d)) for a, b, c, d in
            df[UNIT].itertuples(index=False, name=None)]


def completeness_record(planned: pd.DataFrame, available: pd.DataFrame) -> dict[str, Any]:
    """Planned versus available units; raises InputError on duplicates, unplanned units or
    two conditions of one model kind. ``planned`` and ``available`` have UNIT columns and
    ``model``; ``available`` also ``run_id``."""
    for name, df in (("planned", planned), ("available", available)):
        dup = df[df.duplicated(UNIT, keep=False)]
        if len(dup):
            raise InputError(f"duplicated {name} units: {sorted(set(_keys(dup)))[:4]}")
        kind = df.drop_duplicates([*UNIT, "model"])
        clash = kind[kind.duplicated(["dataset_key", "model", "seed", "target"], keep=False)]
        if len(clash):
            raise InputError(f"{name}: several training conditions of one model kind on the "
                             f"same dataset, seed and target ({sorted(set(_keys(clash)))[:4]}); "
                             f"condition handling (E2-E5) is not designed yet")
    if available.duplicated(["run_id", "target"]).any():
        raise InputError("duplicated (run, target) rows")
    want, have = set(_keys(planned)), set(_keys(available))
    unplanned = sorted(have - want)
    if unplanned:
        raise InputError(f"unplanned units present: {unplanned[:4]}")
    missing = sorted(want - have)
    return {"unit": UNIT, "planned": [list(k) for k in sorted(want)],
            "n_planned": len(want), "n_available": len(have),
            "missing": [list(k) for k in missing], "n_missing": len(missing),
            "complete": not missing}


def check_units(units: pd.DataFrame, datasets: set[str]) -> None:
    """The dataset -> family mapping is unique and covers every analysed dataset once."""
    if units["dataset_key"].duplicated().any():
        raise InputError("dataset-family mapping lists a dataset more than once")
    if units["family"].isna().any():
        raise InputError("dataset-family mapping has datasets without a family")
    absent = sorted(datasets - set(units["dataset_key"]))
    if absent:
        raise InputError(f"datasets missing from the dataset-family mapping: {absent}")
