"""Content-addressed artifact store with atomic writes and completion markers.

Layout::

    <root>/<stage>/<artifact_id>/
        _COMPLETE.json      # marker: config, parents, environment, timing
        ...                 # files written by the stage

An artifact directory is first built under ``<root>/<stage>/.tmp/`` and moved
into place with an atomic rename only after the writer finished and the marker
was written. A directory without a marker never exists at the final path, so a
crash mid-write cannot leave a half-written artifact that looks complete.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from farel.storage.io import read_json, write_json

MARKER = "_COMPLETE.json"
_TRACKED_PACKAGES = (
    "farel",
    "numpy",
    "pandas",
    "pyarrow",
    "scikit-learn",
    "scipy",
    "openml",
    "torch",
    "captum",
    "shap",
    "lime",
)


@dataclass(frozen=True)
class ArtifactRef:
    stage: str
    artifact_id: str
    path: Path
    created: bool  # True if produced by this call, False if reused from cache


def _package_versions() -> dict[str, str]:
    versions = {}
    for name in _TRACKED_PACKAGES:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            continue
    return versions


def _git_commit() -> dict[str, Any] | None:
    repo = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(repo), "status", "--porcelain"],
                capture_output=True, text=True, check=True, timeout=5,
            ).stdout.strip()
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return {"commit": commit, "dirty": dirty}


def environment_info() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": _package_versions(),
        "git": _git_commit(),
    }


class ArtifactStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path(self, stage: str, artifact_id: str) -> Path:
        if "/" in artifact_id or artifact_id.startswith("."):
            raise ValueError(f"Invalid artifact id {artifact_id!r}")
        return self.root / stage / artifact_id

    def is_complete(self, stage: str, artifact_id: str) -> bool:
        return (self.path(stage, artifact_id) / MARKER).is_file()

    def marker(self, stage: str, artifact_id: str) -> dict[str, Any]:
        return read_json(self.path(stage, artifact_id) / MARKER)

    def list_ids(self, stage: str) -> list[str]:
        stage_dir = self.root / stage
        if not stage_dir.is_dir():
            return []
        return sorted(
            p.name for p in stage_dir.iterdir()
            if p.is_dir() and not p.name.startswith(".") and (p / MARKER).is_file()
        )

    def get_or_create(
        self,
        stage: str,
        artifact_id: str,
        writer: Callable[[Path], dict[str, Any] | None],
        *,
        config: Any = None,
        parents: Sequence[str] = (),
    ) -> ArtifactRef:
        """Return the artifact if complete, otherwise build it atomically.

        ``writer(tmp_dir)`` writes all files into ``tmp_dir`` and may return a
        dict of summary information that is stored in the marker.
        """
        final = self.path(stage, artifact_id)
        if (final / MARKER).is_file():
            return ArtifactRef(stage, artifact_id, final, created=False)
        if final.exists():
            # Directory without marker: only possible if created outside this API.
            raise RuntimeError(f"Incomplete artifact directory without marker: {final}")

        tmp_root = self.root / stage / ".tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        tmp = tmp_root / f"{artifact_id}.{uuid.uuid4().hex}"
        tmp.mkdir()
        try:
            started = time.time()
            summary = writer(tmp)
            marker = {
                "stage": stage,
                "artifact_id": artifact_id,
                "config": config,
                "parents": list(parents),
                "summary": summary or {},
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "duration_s": round(time.time() - started, 3),
                "environment": environment_info(),
            }
            write_json(marker, tmp / MARKER)
            try:
                os.rename(tmp, final)
            except OSError:
                # Another worker finished the same artifact first; keep theirs.
                if (final / MARKER).is_file():
                    shutil.rmtree(tmp, ignore_errors=True)
                    return ArtifactRef(stage, artifact_id, final, created=False)
                raise
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return ArtifactRef(stage, artifact_id, final, created=True)
