# ADR-008: Benchmark selection (criteria C1–C10) and benchmark-v1

- Status: Accepted
- Date: 2026-12-17
- Decided by: project lead (criteria, policies, pilot datasets, HIGGS preference, training cap); dataset-level applications documented in `configs/datasets/benchmark_review.yaml` and [docs/datasets/benchmark-v1.md](../datasets/benchmark-v1.md)

## Decision

**Criteria (approved):**

| # | Criterion |
|---|---|
| C1 | Native binary target. No binarisation by us; versions binarised upstream (OpenML "binarized version" notes, Grinsztajn binarisations, regression targets) are excluded. |
| C2 | Numeric predictors only (ADR-002). Versions whose categorical predictors were removed or encoded upstream are excluded. |
| C3 | Dataset status `active` on OpenML. |
| C4 | No unresolved data convention (ADR-007). |
| C5 | n ≥ 1,000. Very large datasets are kept; training rows are capped instead (below). |
| C6 | Minority class ≥ 150 instances (expected test minority ≥ 30 with a 20% test partition). |
| C7 | 5 ≤ d ≤ 500 predictors. |
| C8 | Predictor missing rate ≤ 20%, evaluated **after** documented missing-value conventions. |
| C9 | One version per related group, preferring original, unbalanced, native binary data. Provenance must be verifiable (concealed-source datasets excluded). |
| C10 | Data checks passed: typing flags resolved by documented overrides; temporal dependence, grouped observations, duplicate/conflicting records and upstream transformations checked and resolved by a recorded decision. |

**Settings:**
- Stratified 60/20/20 split.
- Fixed class-proportional explanation subset of at most 500 test instances (ADR-003).
- Actual minority-class counts and insufficiency flags recorded for both the full test set and the subset.
- **Provisional cap of 100,000 training instances** per dataset (stratified subsample of the training partition; validation and test unchanged).

**Policies:**
- **Families:** related but distinct datasets keep a family identifier for clustered analyses (`nasa-mdp`).
- **HIGGS:** openml-23512 is preferred, subject to provenance verification. It was verified (all complete rows occur among the first 98,060 rows of the UCI file).
- **Duplicates (provisional, applied):** exclude when > 10% of rows duplicate an earlier row or > 1% of rows share features with a differently labelled row. Thresholds are pending confirmation (see benchmark-v1.md, open questions).

**Pilot:**
- MagicTelescope (positive class gamma) and spambase.
- ozone-level-8hr replaced (temporal structure).
- ada evaluated and **not eligible**; replacement pending approval.

**Result:** `configs/benchmark/benchmark-v1.yaml` (status final), 11 datasets.

## Consequences
- The benchmark is small: 11 datasets, of which 2 belong to one family. Claims about generalisability (RQ1) must be scoped accordingly. Expanding the candidate pool is an open question.
- Experiments read the manifest, not discovery output, so the benchmark is fixed even if OpenML collections change. Changing it requires a new manifest id and approval.
