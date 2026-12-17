"""Checkpoint selection (stage ``selections``, ADR-011 amendment).

Selection is derived from a run's stored per-checkpoint validation metrics, so a
selection rule can be applied or revised **without retraining**. Each (run, rule)
pair gives one small artifact ``selections/<selection_id>/selection.json`` with:

* ``primary``: the earliest post-initialisation checkpoint whose validation ROC-AUC
  is within the rule's absolute tolerance (default 0.001) of the maximum. This is a
  practical rule, not a claim of statistical equivalence;
* ``max_val_roc_auc``: the exact maximum-validation-ROC-AUC checkpoint (ties:
  earliest), kept as a reference;
* ``min_val_loss``: the minimum-validation-log-loss checkpoint (sensitivity analysis).

Only training/validation quantities are read; test logits are never used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from farel.ids import make_id
from farel.models.metrics import min_val_loss_checkpoint, select_checkpoint, select_within_tolerance
from farel.models.specs import CheckpointSelectionRule
from farel.models.training import RUN_STAGE, load_metrics
from farel.storage import ArtifactStore, read_json, write_json

SELECTION_STAGE = "selections"
SELECTION_STAGE_VERSION = 1
_COLUMNS = ("step", "examples_seen", "epochs", "train_loss", "train_roc_auc", "val_loss",
            "val_roc_auc")


def selection_id_for(run_id: str, rule: CheckpointSelectionRule) -> str:
    return make_id("sel", {"stage_version": SELECTION_STAGE_VERSION, "rule": rule}, [run_id])


def compute_selection(metrics, rule: CheckpointSelectionRule) -> dict[str, Any]:
    m = metrics.sort_values("step").reset_index(drop=True)
    eligible = m[(m["step"] >= rule.min_step) & m[rule.metric].notna()]
    steps = {
        "primary": select_within_tolerance(m, rule.tolerance, rule.min_step, rule.metric),
        "max_val_roc_auc": select_checkpoint(m, rule.min_step),
        "min_val_loss": min_val_loss_checkpoint(m, rule.min_step),
    }
    by_step = m.set_index("step")
    best = float(eligible[rule.metric].max()) if len(eligible) else float("nan")
    within = eligible.loc[eligible[rule.metric] >= best - rule.tolerance - 1e-12, "step"]
    out: dict[str, Any] = {
        "rule": rule,
        "rule_note": ("practical selection rule: earliest checkpoint within an absolute "
                      "tolerance of the maximum validation ROC-AUC; not statistical equivalence"),
        "max_val_roc_auc": best,
        "steps_within_tolerance": [int(s) for s in within],
    }
    for name, step in steps.items():
        if step is None:
            out[name] = None
            continue
        row = by_step.loc[step]
        out[name] = {"step": int(step), **{c: (int(row[c]) if c == "examples_seen"
                                               else float(row[c]))
                                           for c in _COLUMNS if c != "step"}}
    return out


def select_run(store: ArtifactStore, run_id: str, rule: CheckpointSelectionRule) -> str:
    """Write (or reuse) the selection artifact of ``run_id`` under ``rule``; returns its ID."""
    if not store.is_complete(RUN_STAGE, run_id):
        raise ValueError(f"run {run_id} is not complete")
    sel_id = selection_id_for(run_id, rule)

    def writer(out: Path) -> dict[str, Any]:
        result = {"run_id": run_id, **compute_selection(load_metrics(store, run_id), rule)}
        write_json(result, out / "selection.json")
        return {k: (result[k]["step"] if result[k] else None)
                for k in ("primary", "max_val_roc_auc", "min_val_loss")}

    store.get_or_create(SELECTION_STAGE, sel_id, writer,
                        config={"stage_version": SELECTION_STAGE_VERSION, "rule": rule},
                        parents=[run_id])
    return sel_id


def load_selection(store: ArtifactStore, selection_id: str) -> dict[str, Any]:
    return read_json(store.path(SELECTION_STAGE, selection_id) / "selection.json")
