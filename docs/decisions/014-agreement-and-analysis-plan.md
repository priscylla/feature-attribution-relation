# ADR-014: Attribution agreement and the frozen statistical analysis plan (M6)

- **Status:** Accepted (2026-12-20). The statistical analysis plan (SAP) v2.0 is **frozen**.
- **Date:** 2026-12-20
- **Decided by:** the project lead, through [M6 proposal](../proposals/m6-agreement.md) revisions 1–3, the decisions of 2026-12-19 and 2026-12-20 (D1–D11), and the final confirmation of R1–R5, with the revised secondary-testing procedure.

## Context

- M5 produced signed attribution vectors for ten methods: all 30 checkpoints for the logit target, and the labelled checkpoints for the probability target.
- M6 measures agreement between those vectors and fixes the complete statistical analysis plan for RQ1–RQ3 **before** any between-method agreement is computed or inspected.

## Decision

The frozen plan is [docs/analysis-protocol.md](../analysis-protocol.md), version 2.0, which supersedes v1.1. It specifies:
- **Agreement metrics:**
  - **FA** (primary);
  - SA, RA, SRA (secondary);
  - Spearman and Kendall τ-b on |a|, and signed cosine (complementary);
  - chance-adjusted FA (Kuncheva index, descriptive).
- **Explanation lengths:** fixed k = 3 (primary), 5 and 10 (sensitivity), only when k < d.
- **Ties:** exact equality of magnitudes, with expected agreement under independent uniform tie-breaking, computed analytically. The sign is three-valued; the sensitivity versions SA⁰ and SRA⁰ give no credit to zero–zero matches.
- **Degenerate vectors:** five vector statuses, per-vector diagnostics, and reports of counts and percentages.
- **Aggregation:**
  - all 45 pairs are stored;
  - complete case is primary, available pairs a sensitivity analysis;
  - model-state agreement needs ≥ 30 eligible instances;
  - family analyses as specified;
  - sensitivity analyses: numerical-flag exclusion (instance-checkpoint unit) and matched instances (intersection).
- **Estimands:** within-training (H1), between-model (H2, with E4) and local (H3a, H3b; class-size-weighted within-class Spearman, both classes required). The secondary and complementary analyses are as specified.
- **Inference:**
  - **hierarchical arithmetic averaging** (median complementary; Fisher z as a sensitivity analysis);
  - 15 equally weighted families;
  - the exact two-sided sign test (≥ 6 non-zero family effects);
  - family bootstrap intervals (≥ 6 defined family estimates; 10,000 resamples);
  - the sign-flip test as a complementary sensitivity analysis.
- **Multiple testing:**
  - **Holm** across H1, H2, H3a and H3b (α = 0.05);
  - **Benjamini–Yekutieli** (q = 0.05) within each secondary family S1a, S1b, S2, S3a, S3b and S4, with Benjamini–Hochberg as a complementary sensitivity analysis;
  - p = 1 is used only as a computational placeholder for untestable or pending hypotheses. The original undefined p-value, the eligibility and the reason are preserved.

### Final decisions of 2026-12-20 (R1–R5 and the secondary-testing revision)

- **R1:**
  - the minimum of 30 eligible instances for model-state agreement is approved;
  - the subset size, eligible count, excluded count and coverage percentage are preserved;
  - no further coverage-based thresholds are applied.
- **R2:**
  - correct − incorrect differences are computed within each eligible class (≥ 30 correct and ≥ 30 incorrect) and combined by class-size weighting;
  - the class coverage is recorded (both, positive only, negative only, neither);
  - requiring both classes is a sensitivity analysis;
  - the H3a and H3b requirements are unchanged.
- **R3:** p = 1 is a placeholder only. Untestable hypotheses are reported as untestable, not as evidence of no association; the same applies to interim H2.
- **R4:**
  - bootstrap intervals need ≥ 6 defined family estimates (defined zero effects included), with 10,000 resamples;
  - the sign test needs ≥ 6 defined non-zero effects;
  - descriptive estimates are always kept;
  - the small-sample limitations are documented.
- **R5:**
  - defined runs are averaged at the dataset level;
  - planned, eligible and excluded counts, coverage and reasons are kept at every level;
  - **complete-run sensitivity:** datasets with all planned seeds eligible.
- **Secondary testing:** BY is primary within each family and BH is a sensitivity analysis. The relations among FA, SA, RA and SRA do not establish the dependence conditions required for BH; in particular, SA and RA are not nested.

## Freeze statement and provenance

- **Timing.** SAP v2.0 was finalised **after** examining:
  - the pilot's predictive performance (M3/M4);
  - the individual-method numerical diagnostics (M5): zero vectors, ties within a vector, completeness flags, structural zeros.

  It was finalised **before** any between-method agreement was computed or inspected.
- **Freeze record.** The freeze commit, protocol version 2.0 and the protocol file's SHA-256 are recorded below and in `farel.analysis.protocol`. A test fails if the frozen file changes without a version bump. Every `analyses` artifact records the version and hash.
- **Amendments** require versioning, justification and the project lead's explicit approval.

**Freeze record:** see "Provenance record" below (added in the commit immediately after the freeze, because a commit cannot contain its own hash).

## Consequences

- **Scientific:**
  - confirmatory claims are limited to H1, H2, H3a and H3b under the frozen settings;
  - every other analysis is labelled secondary, complementary, sensitivity, supplementary, descriptive or exploratory;
  - pilot results are implementation validation only.
- **Engineering:**
  - new package `farel.agreement` (stages `vector_diagnostics` and `agreements`);
  - `farel.analysis` extended (aggregation, estimands, inference, stage `analyses`);
  - M4 and M5 artifacts are reused, not duplicated.

## Alternatives considered

The alternatives considered and rejected are recorded in the M6 proposal:
- Spearman as the primary metric;
- proportional k;
- the sign-flip test as the primary test;
- Fisher-z averaging as primary;
- BH as the primary secondary correction.

## Provenance record

| Item | Value |
|---|---|
| Protocol | [docs/analysis-protocol.md](../analysis-protocol.md), **version 2.0** |
| Frozen on | 2026-12-20 |
| Freeze commit | `b89611ba284c3b70a139d07ee7eb0dd2cfdb2917` ("Freeze statistical analysis plan v2.0 (ADR-014)") |
| SHA-256 of the frozen file | `241012b6a3b464be9e06ae71451f977f31f74c4b37239dc05120c7f7839e618a` |
| Code record | `farel.analysis.protocol` (`SAP_VERSION`, `SAP_FREEZE_COMMIT`, `SAP_SHA256`); guarded by `tests/unit/test_protocol.py` |

No between-method agreement had been computed when this commit was made.
