"""Content-addressed artifact store with atomic writes and completion markers.

Layout::

    <root>/<stage>/<artifact_id>/
        _COMPLETE.json      # marker: config, parents, environment, timing
        ...                 # files written by the stage

An artifact directory is first built under ``<root>/<stage>/.tmp/`` and moved
into place with an atomic rename only after the writer finished and the marker
was written. A directory without a marker never exists at the final path, so a
crash mid-write cannot leave a half-written artifact that looks complete.

Integrity: the marker lists every file of the artifact with its size and
SHA-256. On reuse, the file set and sizes are checked (cheap); ``verify``
recomputes the hashes (full check, also available as ``farel store verify``).
A failed check raises ``ArtifactIntegrityError``; artifacts are never silently
rebuilt or overwritten.
"""

from __future__ import annotations

import hashlib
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
    "safetensors",
    "captum",
    "shap",
    "lime",
)


class ArtifactIntegrityError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_manifest(directory: Path) -> dict[str, dict[str, Any]]:
    """{relative path: {size, sha256}} for every file except the marker."""
    out = {}
    for f in sorted(directory.rglob("*")):
        if f.is_file() and f.name != MARKER:
            out[f.relative_to(directory).as_posix()] = {"size": f.stat().st_size,
                                                        "sha256": _sha256(f)}
    return out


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
    def __init__(self, root: str | Path, check_on_reuse: bool = True) -> None:
        self.root = Path(root)
        self.check_on_reuse = check_on_reuse

    def path(self, stage: str, artifact_id: str) -> Path:
        if "/" in artifact_id or artifact_id.startswith("."):
            raise ValueError(f"Invalid artifact id {artifact_id!r}")
        return self.root / stage / artifact_id

    def is_complete(self, stage: str, artifact_id: str) -> bool:
        return (self.path(stage, artifact_id) / MARKER).is_file()

    def marker(self, stage: str, artifact_id: str) -> dict[str, Any]:
        return read_json(self.path(stage, artifact_id) / MARKER)

    def check(self, stage: str, artifact_id: str, full: bool = False) -> list[str]:
        """Return integrity problems (empty list = OK).

        ``full=False`` compares the file set and sizes; ``full=True`` also
        recomputes SHA-256 hashes.
        """
        path = self.path(stage, artifact_id)
        if not (path / MARKER).is_file():
            return ["missing completion marker"]
        expected = self.marker(stage, artifact_id).get("files")
        if expected is None:
            return ["marker has no file manifest (created before integrity tracking)"]
        problems = []
        actual = {f.relative_to(path).as_posix(): f for f in path.rglob("*")
                  if f.is_file() and f.name != MARKER}
        for name in sorted(set(expected) - set(actual)):
            problems.append(f"missing file: {name}")
        for name in sorted(set(actual) - set(expected)):
            problems.append(f"unexpected file: {name}")
        for name in sorted(set(expected) & set(actual)):
            if actual[name].stat().st_size != expected[name]["size"]:
                problems.append(f"size mismatch: {name}")
            elif full and _sha256(actual[name]) != expected[name]["sha256"]:
                problems.append(f"hash mismatch: {name}")
        return problems

    def verify(self, stage: str, artifact_id: str) -> list[str]:
        return self.check(stage, artifact_id, full=True)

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
            if self.check_on_reuse:
                problems = self.check(stage, artifact_id)
                if problems:
                    raise ArtifactIntegrityError(f"{stage}/{artifact_id}: {problems}")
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
                "files": file_manifest(tmp),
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
