"""Training and attribution checkpoint schedules (independently configurable)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from farel.models.specs import AttributionCheckpointSchedule, TrainingCheckpointSchedule


def training_steps(schedule: TrainingCheckpointSchedule, max_steps: int) -> tuple[int, ...]:
    """Step 0 plus ``unique(round(geomspace(1, max_steps, n_points)))`` (final step included)."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    grid = np.unique(np.round(np.geomspace(1, max_steps, schedule.n_points)).astype(np.int64))
    steps = {0, int(max_steps), *(int(s) for s in grid)}
    return tuple(sorted(steps))


def attribution_steps(
    schedule: AttributionCheckpointSchedule,
    stored_steps: Sequence[int],
    selected_step: int | None = None,
) -> tuple[int, ...]:
    """Steps to explain; always a subset of ``stored_steps``."""
    stored = sorted({int(s) for s in stored_steps})
    if not stored:
        raise ValueError("no stored checkpoints")
    stored_set = set(stored)
    if schedule.kind == "all":
        return tuple(stored)
    if schedule.kind == "explicit":
        missing = sorted(set(schedule.steps) - stored_set)
        if missing:
            raise ValueError(f"attribution steps not stored by the training schedule: {missing}")
        return tuple(sorted(set(schedule.steps)))
    # log_subset
    positive = np.array([s for s in stored if s > 0])
    chosen: set[int] = set()
    if len(positive):
        targets = np.geomspace(positive.min(), positive.max(), schedule.n_points)
        logs = np.log(positive)
        for t in targets:
            chosen.add(int(positive[int(np.argmin(np.abs(logs - np.log(t))))]))
    anchors = {"initial": stored[0], "final": stored[-1], "selected": selected_step}
    for name in schedule.include:
        step = anchors[name]
        if step is None:
            raise ValueError(f"attribution schedule includes {name!r} but it is unknown")
        if step not in stored_set:
            raise ValueError(f"{name} step {step} is not a stored checkpoint")
        chosen.add(int(step))
    return tuple(sorted(chosen))
