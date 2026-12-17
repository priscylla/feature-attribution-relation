# ADR-004: Dataset discovery and selection

- Status: Accepted for infrastructure; inclusion criteria and final inventory **pending approval**
- Status update (2026-12-17): inclusion criteria approved in [ADR-008](008-benchmark-selection.md); final benchmark-v5 approved (ADR-008, fifth amendment)
- Date: 2026-12-16
- Decided by: project lead

## Context
Picking arbitrary datasets from OpenML invites selection bias and duplicates. Near-duplicate datasets (versions, transformed copies, subsets) inflate the apparent number of independent learning tasks, and with it the apparent generalizability (RQ1).

## Decision
1. **Candidate pool:** taken from established benchmark collections, with the provenance of every candidate preserved:
   - OpenML-CC18 (OpenML suite 99)
   - Grinsztajn numerical classification (OpenML suite 337)
   - AutoML Benchmark, all classification (OpenML suite 271)
   - TabZilla full collection (176 datasets). This is not an OpenML suite, so its task IDs are vendored from the TabZilla repository into `configs/datasets/sources/tabzilla.yaml` with source URL and commit, and verified against OpenML on load.
2. **Discovery** accepts OpenML suite IDs, task IDs and dataset IDs, and merges candidates, keeping every (source, source_id) pair that led to each dataset.
3. **Eligibility** criteria are configurable and include: a native binary target; numeric-only predictors (ADR-002); limits on number of instances, number of features and missingness.
4. **Duplicate detection** combines shared dataset IDs across sources, OpenML version chains (same name, different version), normalised names, and data fingerprints (shape, feature names, checksum of data, target distribution). Detected groups are **reported for review, not resolved automatically**.
5. **Exclusion report:** one row per candidate, with eligibility status and every reason that applies.
6. **No target count:** the size of the final benchmark follows from the approved criteria.
7. **Phase 1:** infrastructure only, plus 2–3 eligible pilot datasets. The candidate inventory, proposed criteria and exclusion report will be presented for approval before the benchmark is fixed.

## Open points for inventory review
- Suite 337 contains Grinsztajn et al.'s *transformed* datasets (reported as class-balanced, truncated, with some features removed; **to verify**). These may duplicate CC18/AMLB originals, so one version per task must be chosen.
- Multi-class datasets in suites 99 and 271: proposal is to **exclude rather than binarise**, because binarisation creates derived tasks.

## Consequences
- Every dataset retained or excluded has an auditable reason.
- The benchmark inherits the selection biases of the source collections. This will be stated as a limitation.
