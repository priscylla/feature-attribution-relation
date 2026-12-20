"""The frozen SAP must not change without a version bump (ADR-014)."""

from farel.analysis.protocol import SAP_PATH, SAP_SHA256, SAP_VERSION, protocol_file_sha256


def test_frozen_protocol_unchanged():
    assert SAP_PATH.is_file()
    text = SAP_PATH.read_text(encoding="utf-8")
    assert f"version {SAP_VERSION}" in text and "FROZEN" in text
    assert protocol_file_sha256() == SAP_SHA256, (
        "docs/analysis-protocol.md changed: an amendment needs a new version, approval, "
        "and an update of farel.analysis.protocol")
