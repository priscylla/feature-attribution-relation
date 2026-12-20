"""Provenance of the frozen statistical analysis plan (SAP v2.0, ADR-014).

Every ``analyses`` artifact records this version and hash. ``tests/unit/test_protocol.py``
fails if ``docs/analysis-protocol.md`` changes without a version bump here, so that an
unapproved amendment cannot silently enter an analysis.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

SAP_VERSION = "2.0"
SAP_FROZEN_ON = "2026-12-20"
SAP_FREEZE_COMMIT = "b89611ba284c3b70a139d07ee7eb0dd2cfdb2917"
SAP_SHA256 = "241012b6a3b464be9e06ae71451f977f31f74c4b37239dc05120c7f7839e618a"
SAP_PATH = Path(__file__).resolve().parents[3] / "docs" / "analysis-protocol.md"


def protocol_record() -> dict[str, str]:
    return {"sap_version": SAP_VERSION, "sap_frozen_on": SAP_FROZEN_ON,
            "sap_freeze_commit": SAP_FREEZE_COMMIT, "sap_sha256": SAP_SHA256}


def protocol_file_sha256(path: Path = SAP_PATH) -> str | None:
    """SHA-256 of the protocol file, or None when it is not available (installed package)."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
