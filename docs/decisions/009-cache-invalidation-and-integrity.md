# ADR-009: Cache invalidation (stage implementation versions) and artifact integrity

- Status: Accepted
- Date: 2026-12-17
- Decided by: project lead (requested); design proposed and implemented by the assistant

## Context
Artifact IDs were derived from configuration content plus upstream IDs (ADR-001). A change to stage *code* that alters outputs did not change IDs, so stale cached artifacts could be reused silently. The alternative of hashing the code or the git commit would invalidate the entire cache on unrelated changes, including documentation edits. Cached artifacts could also be corrupted or edited on disk without detection.

## Decision
1. **Stage implementation versions.** `STAGE_VERSIONS` in `farel/data/pipeline.py` holds one integer per stage (datasets, splits, prepared, eval_sets). Each stage's version is included in the configuration hashed into its artifact IDs. A code change that alters what a stage writes bumps **only that stage's** version. Its own artifacts and every downstream artifact (whose IDs include upstream IDs) are then rebuilt; upstream stages and unrelated stages are reused. Documentation, refactoring and other changes that do not alter outputs bump nothing. Later stages (models, attributions, agreement) follow the same pattern.
2. **Automated guard.** `tests/integration/test_stage_versions.py` runs every data stage on a fixed offline configuration and compares a content digest of each stage's outputs (floats rounded to 6 decimals) with `tests/data/stage_digests.json`. If a stage's output changes without a version bump, the test fails. After an intentional bump, the digests are refreshed with `FAREL_UPDATE_STAGE_DIGESTS=1`.
3. **Artifact integrity.** Each completion marker lists every file of the artifact with its size and SHA-256. On reuse, the store checks the file set and sizes, which is cheap. `ArtifactStore.verify` and `farel store verify` recompute all hashes. Any mismatch (a missing, unexpected, resized or altered file) raises `ArtifactIntegrityError` or is reported. Corrupted artifacts are never silently rebuilt or overwritten; they must be inspected and removed explicitly.
4. **Dependencies.** Library versions are recorded in every marker, but they are not part of IDs. A dependency upgrade that changes outputs is detected by the digest guard for the covered stages; a deliberate re-run on a new environment uses a fresh store.

## Consequences
- Version bumps are a manual step, backed by the automated guard. The guard covers the data stages on a small configuration, so it cannot detect a change that only appears on other inputs.
- Hash verification costs I/O proportional to artifact size. The per-reuse check therefore compares sizes only, and full verification is run explicitly (for example before an analysis or after copying artifacts between machines).
