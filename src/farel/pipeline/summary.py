"""Dry-run summaries of a plan (M7, ADR-015)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from farel.pipeline.cost import estimate
from farel.pipeline.plan import STAGES, STATUSES, Task


def stage_summary(tasks: list[Task]) -> pd.DataFrame:
    """Per stage: task counts by status and estimated resources of the work not yet done."""
    rows = []
    for stage in STAGES:
        ts = [t for t in tasks if t.stage == stage]
        if not ts:
            continue
        todo = [t for t in ts if t.status in ("ready", "waiting", "unresolved")]
        est = [estimate(t) for t in todo]
        known = [e for e in est if e["cpu_s"] is not None]
        rows.append({"stage": stage, **{s: sum(t.status == s for t in ts) for s in STATUSES},
                     "todo": len(todo), "todo_unknown_size": len(est) - len(known),
                     "est_cpu_h": round(sum(e["cpu_s"] for e in known) / 3600, 3),
                     "est_peak_mem_gb": round(max((e["mem_gb"] for e in known), default=0), 2),
                     "est_storage_gb": round(sum(e["storage_mb"] for e in known) / 1e3, 3)})
    return pd.DataFrame(rows)


def missing_dependencies(tasks: list[Task]) -> pd.DataFrame:
    """Blocked and unresolved tasks with their reasons (grouped)."""
    rows = [{"stage": t.stage, "status": t.status, "reason": t.reason} for t in tasks
            if t.status in ("blocked", "unresolved", "unresolved_blocked")]
    if not rows:
        return pd.DataFrame(columns=["stage", "status", "reason", "n_tasks"])
    return (pd.DataFrame(rows).groupby(["stage", "status", "reason"], sort=False).size()
            .rename("n_tasks").reset_index())


def stale_temporaries(store_root: str | Path) -> list[Path]:
    """Temporary build directories left by interrupted writers (never artifacts; reported,
    not removed)."""
    root = Path(store_root)
    if not root.is_dir():
        return []
    return sorted(p for p in root.glob("*/.tmp/*") if p.is_dir())
