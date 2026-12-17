"""Model, optimiser, training and checkpoint-schedule configurations (M3, ADR-011).

Defaults are the approved M3 decisions (proposal revision 3, D1-D10). Every field
is part of a run's identity: changing any value changes the run ID.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from farel.config.base import FrozenConfig


class LogisticSpec(FrozenConfig):
    """Logistic regression: one ``Linear(d, 1)`` (the linear reference model, D1)."""

    kind: Literal["logistic"] = "logistic"


class MLPSpec(FrozenConfig):
    """ReLU MLP: ``Linear -> ReLU`` per hidden layer, then ``Linear(., 1)`` (D1)."""

    kind: Literal["mlp"] = "mlp"
    hidden: tuple[Annotated[int, Field(gt=0)], ...] = Field(default=(128, 128), min_length=1)


ModelSpec = Annotated[LogisticSpec | MLPSpec, Field(discriminator="kind")]


class AdamWSpec(FrozenConfig):
    kind: Literal["adamw"] = "adamw"
    lr: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=1e-4, ge=0)
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = Field(default=1e-8, gt=0)


class TrainingCheckpointSchedule(FrozenConfig):
    """Checkpoints of a training run (D4).

    Step 0 (the initialised model) is always included and retained; the other
    steps are ``unique(round(geomspace(1, max_steps, n_points)))``, which always
    contains the final step.
    """

    kind: Literal["log"] = "log"
    n_points: int = Field(default=30, ge=1)


class TrainingConfig(FrozenConfig):
    optimizer: AdamWSpec = AdamWSpec()
    batch_size: int = Field(default=256, gt=0,
                            description="Effective size: min(batch_size, n_train)")
    max_steps: int = Field(default=10_000, gt=0,
                           description="Optimisation-step budget (provisional until the pilot)")
    checkpoints: TrainingCheckpointSchedule = TrainingCheckpointSchedule()
    dtype: Literal["float32"] = "float32"
    num_threads: int = Field(default=1, ge=1)
    eval_chunk_size: int = Field(default=65_536, gt=0,
                                 description="Rows per forward pass when computing logits")


class RunSpec(FrozenConfig):
    """One training run: a model, a training configuration and a seed."""

    model: ModelSpec
    training: TrainingConfig = TrainingConfig()
    seed: int = Field(ge=0)


class AttributionCheckpointSchedule(FrozenConfig):
    """Which stored checkpoints are explained (consumed in M5).

    Configured independently of the training schedule; it can only select steps
    that the training schedule stored.

    * ``all``: every stored checkpoint;
    * ``explicit``: ``steps`` (each must be stored);
    * ``log_subset``: ``n_points`` stored steps closest to a log-spaced grid over
      the positive steps, plus the anchors in ``include``.
    """

    kind: Literal["all", "explicit", "log_subset"] = "all"
    steps: tuple[Annotated[int, Field(ge=0)], ...] = ()
    n_points: int | None = Field(default=None, ge=1)
    include: tuple[Literal["initial", "selected", "final"], ...] = ("initial", "selected",
                                                                    "final")

    @model_validator(mode="after")
    def _check(self) -> AttributionCheckpointSchedule:
        if self.kind == "explicit" and not self.steps:
            raise ValueError("explicit attribution schedule needs steps")
        if self.kind == "log_subset" and self.n_points is None:
            raise ValueError("log_subset attribution schedule needs n_points")
        return self


class CheckpointSelectionRule(FrozenConfig):
    """Checkpoint selection from stored validation metrics (ADR-011, amendment).

    Primary: the *earliest* checkpoint with step >= ``min_step`` whose validation
    ROC-AUC lies within ``tolerance`` (absolute) of the maximum validation ROC-AUC over
    those checkpoints. The tolerance is a practical rule that removes arbitrary choices
    on flat plateaus; it does **not** assert statistical equivalence. The exact
    maximum-ROC-AUC checkpoint and the minimum-validation-log-loss checkpoint
    (sensitivity analysis) are always recorded as well.
    """

    metric: Literal["val_roc_auc"] = "val_roc_auc"
    tolerance: float = Field(default=0.001, ge=0)
    min_step: int = Field(default=1, ge=1, description="Step 0 (initialisation) is excluded")
