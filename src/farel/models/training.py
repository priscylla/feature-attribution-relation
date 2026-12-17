"""Training runs (stage ``runs``, ADR-011).

A run trains one model with one seed on one prepared dataset and writes::

    runs/<run_id>/
        checkpoints/step_XXXXXX.safetensors   weights at every scheduled step (step 0 = init)
        predictions.parquet   instance_id, partition, step, logit (float32), all partitions
        metrics.parquet       per checkpoint: step, examples_seen, epochs, train/val loss and
                              ROC-AUC, validation balanced-accuracy threshold
        minibatch_loss.parquet  every optimisation step: step, examples_seen, epochs, loss
        run.json              specification, architecture, seeds, counts, and the exact
                              maximum-validation-ROC-AUC and minimum-validation-loss steps
                              (references; the primary selection is the `selections` stage)

Data files contain no wall-clock values and are bitwise reproducible on the same
platform and library versions; timing and memory are kept in the marker summary.

Restart semantics: a run is built atomically by the artifact store. An
interrupted run leaves no artifact, and rerunning it reproduces it bit for bit
(deterministic restart). No metric is computed on the test partition.
"""

from __future__ import annotations

import math
import resource
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from farel.data.pipeline import ID_COL, PART_COL, load_prepared
from farel.ids import make_id
from farel.models.architectures import build_model, describe, n_parameters
from farel.models.metrics import (
    checkpoint_metrics,
    min_val_loss_checkpoint,
    prior_threshold,
    select_checkpoint,
)
from farel.models.schedule import training_steps
from farel.models.specs import RunSpec
from farel.seeding import derive_seed
from farel.storage import ArtifactStore, read_json, read_parquet, write_json, write_parquet

RUN_STAGE = "runs"
# Bump whenever a code change alters what a run writes (ADR-009);
# tests/integration/test_run_stage_version.py guards it.
RUN_STAGE_VERSION = 1
PARTITIONS = ("train", "val", "test")


class NonFiniteLossError(FloatingPointError):
    pass


def run_seeds(spec: RunSpec, prepared_id: str) -> dict[str, int]:
    """Independent seeds per purpose.

    The batch order depends on (seed, prepared data) only, so models trained with
    the same seed see the same sequence of minibatches (paired comparison).
    """
    return {
        "init": derive_seed(spec.seed, prepared_id, spec.model.kind, "init"),
        "batches": derive_seed(spec.seed, prepared_id, "batches"),
    }


def run_id_for(prepared_id: str, dataset_key: str, spec: RunSpec) -> str:
    return make_id(f"run-{dataset_key}-{spec.model.kind}-s{spec.seed}",
                   {"stage_version": RUN_STAGE_VERSION, "spec": spec}, [prepared_id])


def checkpoint_name(step: int) -> str:
    return f"checkpoints/step_{step:06d}.safetensors"


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10  # bytes on macOS, KiB on Linux


def _logits(model: nn.Module, X: torch.Tensor, chunk: int) -> np.ndarray:
    out = []
    with torch.no_grad():
        for start in range(0, X.shape[0], chunk):
            out.append(model(X[start:start + chunk]).reshape(-1))
    return torch.cat(out).numpy().astype(np.float32, copy=False)


class _Deterministic:
    """Deterministic single-process CPU execution; restores global torch settings."""

    def __init__(self, num_threads: int) -> None:
        self.num_threads = num_threads

    def __enter__(self) -> None:
        self._threads = torch.get_num_threads()
        self._det = torch.are_deterministic_algorithms_enabled()
        torch.set_num_threads(self.num_threads)
        torch.use_deterministic_algorithms(True)

    def __exit__(self, *exc: object) -> None:
        torch.set_num_threads(self._threads)
        torch.use_deterministic_algorithms(self._det)


def train_run(
    store: ArtifactStore,
    prepared_id: str,
    dataset_key: str,
    spec: RunSpec,
    step_callback: Callable[[int], None] | None = None,
) -> str:
    """Train (or reuse) one run; returns its ID. ``step_callback(step)`` runs after each step."""
    run_id = run_id_for(prepared_id, dataset_key, spec)
    seeds = run_seeds(spec, prepared_id)
    cfg = spec.training

    def writer(out: Path) -> dict[str, Any]:
        t_start = time.perf_counter()
        data = load_prepared(store, prepared_id)
        X_all = torch.from_numpy(np.ascontiguousarray(data.X, dtype=np.float32))
        y_all = data.y.astype(np.int8)
        masks = {p: data.partition == p for p in PARTITIONS}
        n_train = int(masks["train"].sum())
        if n_train == 0 or len(np.unique(y_all[masks["train"]])) < 2:
            raise ValueError(f"{dataset_key}: training partition needs both classes")
        X_train = X_all[torch.from_numpy(masks["train"])]
        y_train = torch.from_numpy(y_all[masks["train"]].astype(np.float32))
        batch = min(cfg.batch_size, n_train)
        steps = training_steps(cfg.checkpoints, cfg.max_steps)
        step_set = set(steps)
        (out / "checkpoints").mkdir()

        pred_frames: list[pd.DataFrame] = []
        metric_rows: list[dict[str, Any]] = []
        mb_loss = np.empty(cfg.max_steps, dtype=np.float64)
        mb_examples = np.empty(cfg.max_steps, dtype=np.int64)
        eval_time = 0.0

        with _Deterministic(cfg.num_threads):
            model = build_model(spec.model, X_all.shape[1], seeds["init"])
            opt = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.lr,
                                    betas=cfg.optimizer.betas, eps=cfg.optimizer.eps,
                                    weight_decay=cfg.optimizer.weight_decay)
            loss_fn = nn.BCEWithLogitsLoss()
            gen = torch.Generator().manual_seed(seeds["batches"])

            def record(step: int, examples: int) -> None:
                nonlocal eval_time
                t0 = time.perf_counter()
                model.eval()
                weights = {k: v.detach().contiguous().clone()
                           for k, v in model.state_dict().items()}
                save_file(weights, str(out / checkpoint_name(step)))
                z = _logits(model, X_all, cfg.eval_chunk_size)
                if not np.isfinite(z).all():
                    raise NonFiniteLossError(f"{dataset_key}: non-finite logits at step {step}")
                pred_frames.append(pd.DataFrame({
                    ID_COL: data.instance_id, PART_COL: data.partition,
                    "step": np.full(len(z), step, dtype=np.int32), "logit": z}))
                row = {"step": step, "examples_seen": examples, "epochs": examples / n_train}
                row.update(checkpoint_metrics(z[masks["train"]], y_all[masks["train"]],
                                              z[masks["val"]], y_all[masks["val"]]))
                metric_rows.append(row)
                model.train()
                eval_time += time.perf_counter() - t0

            examples = 0
            record(0, 0)
            perm = torch.empty(0, dtype=torch.int64)
            pos = n_train  # forces a new permutation at the first step
            t_train = time.perf_counter()
            for step in range(1, cfg.max_steps + 1):
                if pos >= n_train:
                    perm = torch.randperm(n_train, generator=gen)
                    pos = 0
                idx = perm[pos:pos + batch]  # the last batch of an epoch may be smaller
                pos += len(idx)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(X_train[idx]).reshape(-1), y_train[idx])
                loss.backward()
                opt.step()
                loss_value = float(loss.detach())
                if not math.isfinite(loss_value):
                    raise NonFiniteLossError(f"{dataset_key}: non-finite loss at step {step}")
                examples += len(idx)
                mb_loss[step - 1] = loss_value
                mb_examples[step - 1] = examples
                if step in step_set:
                    record(step, examples)
                if step_callback is not None:
                    step_callback(step)
            loop_time = time.perf_counter() - t_train

        metrics = pd.DataFrame(metric_rows)
        write_parquet(pd.concat(pred_frames, ignore_index=True), out / "predictions.parquet")
        write_parquet(metrics, out / "metrics.parquet")
        write_parquet(pd.DataFrame({
            "step": np.arange(1, cfg.max_steps + 1, dtype=np.int32),
            "examples_seen": mb_examples, "epochs": mb_examples / n_train, "loss": mb_loss,
        }), out / "minibatch_loss.parquet")
        selected = select_checkpoint(metrics)
        min_loss_step = min_val_loss_checkpoint(metrics)
        sel_row = metrics.loc[metrics.step == selected].iloc[0] if selected is not None else None
        info = {
            "run_id": run_id, "dataset_key": dataset_key, "prepared_id": prepared_id,
            "spec": spec, "stage_version": RUN_STAGE_VERSION,
            "architecture": describe(model), "n_parameters": n_parameters(model),
            "n_features": int(X_all.shape[1]), "feature_names": data.feature_names,
            "n_instances": {p: int(m.sum()) for p, m in masks.items()},
            "batch_size_effective": batch, "steps_per_epoch": math.ceil(n_train / batch),
            "checkpoint_steps": list(steps), "seeds": seeds,
            "train_prior_threshold": prior_threshold(y_all[masks["train"]]),
            "selection": {
                "rule": "max validation ROC-AUC among steps >= 1; ties: earliest step",
                "selected_step": selected,
                "selected_val_roc_auc": None if sel_row is None else float(sel_row.val_roc_auc),
                "selected_epochs": None if sel_row is None else float(sel_row.epochs),
                "min_val_loss_step": min_loss_step,
            },
            "final": {"examples_seen": int(examples), "epochs": examples / n_train},
        }
        write_json(info, out / "run.json")
        total = time.perf_counter() - t_start
        return {
            "dataset_key": dataset_key, "model": spec.model.kind, "seed": spec.seed,
            "selected_step": selected, "n_parameters": n_parameters(model),
            "runtime_s": round(total, 3), "train_loop_s": round(loop_time - eval_time, 3),
            "checkpoint_eval_s": round(eval_time, 3),
            "steps_per_s": round(cfg.max_steps / max(loop_time - eval_time, 1e-9), 1),
            "peak_rss_mb_process": round(_peak_rss_mb(), 1),
            "torch_threads": cfg.num_threads,
        }

    store.get_or_create(RUN_STAGE, run_id, writer,
                        config={"stage_version": RUN_STAGE_VERSION, "spec": spec,
                                "dataset_key": dataset_key},
                        parents=[prepared_id])
    return run_id


# --------------------------------------------------------------------------- loading


def load_run_info(store: ArtifactStore, run_id: str) -> dict[str, Any]:
    return read_json(store.path(RUN_STAGE, run_id) / "run.json")


def load_metrics(store: ArtifactStore, run_id: str) -> pd.DataFrame:
    return read_parquet(store.path(RUN_STAGE, run_id) / "metrics.parquet")


def load_predictions(store: ArtifactStore, run_id: str,
                     steps: list[int] | None = None) -> pd.DataFrame:
    df = read_parquet(store.path(RUN_STAGE, run_id) / "predictions.parquet")
    return df if steps is None else df[df["step"].isin(steps)].reset_index(drop=True)


def load_model(store: ArtifactStore, run_id: str, step: int) -> nn.Module:
    """The model of ``run_id`` at checkpoint ``step`` (eval mode)."""
    info = load_run_info(store, run_id)
    spec = RunSpec.model_validate(info["spec"])
    if step not in info["checkpoint_steps"]:
        raise ValueError(f"step {step} is not a stored checkpoint of {run_id}")
    model = build_model(spec.model, info["n_features"], info["seeds"]["init"])
    model.load_state_dict(load_file(str(store.path(RUN_STAGE, run_id) / checkpoint_name(step))))
    return model.eval()
