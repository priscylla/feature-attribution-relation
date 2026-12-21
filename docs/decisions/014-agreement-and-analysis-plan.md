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

## Implementation (2026-12-20; routine engineering choices)

Commits: `d10bc8d` (step 1: metric library), `a1de125` (steps 2–4: stages, analysis, CLI), `d4bdf03` (fix found in the pilot, below).

- **`farel.agreement`:**
  - `pairs`: the ten methods in a fixed order, 45 pairs, family cells, family-balanced weights.
  - `vectors`: statuses and diagnostics.
  - `topk`: analytic expected FA, SA, RA, SRA, SA⁰ and SRA⁰, computed from inclusion and rank probabilities by matrix products.
  - `metrics`: vectorised pairwise metrics. Kendall τ-b is computed exactly as the cosine of pairwise-sign vectors, in chunks for large d.
  - `stage`: `vector_diagnostics` (version 1) and `agreements` (version 1; float32 storage, verified ≤ 1e-6 against float64).
  - `experiment`: the driver, which never computes attributions, plus the degenerate, tie and distribution reports.
- **`farel.analysis`:**
  - `aggregation`: the instance and state policies, matched instances and heterogeneity.
  - `estimands`: H1 variants, class-adjusted H3, correctness by class with coverage labels, confidence bands, E2–E5 interfaces.
  - `inference`: the three-chain hierarchy, sign test, sign-flip test, family bootstrap, and Holm/BY/BH with placeholders.
  - `stage`: `analyses`, version 2. It records the protocol version and hash, and refuses to run if the protocol file differs from the frozen one.
  - `protocol`: the freeze record.
- **Thresholds:** the SAP thresholds are the defaults of `AnalysisConfig`. Changing one is a protocol amendment.
- **Commands:** `farel agreement run|report` and `farel analysis run|report`.
- **Tests:**
  - Krishna et al. definitions, and exhaustive enumeration of tie orderings;
  - `scipy` references; ranges, orderings and invariances; degenerate vectors;
  - aggregation policies and estimands;
  - synthetic hierarchies with known positive, negative and null relationships;
  - Holm, BY and BH reference values, and the interim upper-bound property;
  - an end-to-end synthetic pipeline with caching, integrity, bitwise reproducibility and stage-version digests;
  - a frozen-protocol hash guard.

## Pilot outcomes (addendum, 2026-12-20)

Evidence is in [docs/pilot/m6-pilot.md](../pilot/m6-pilot.md). These are implementation validation and preliminary descriptions, not confirmatory results. No methodological decision was changed.

- **Closed forms on logistic regression hold:** FA@3 = 1 at every state for the pairs equal by construction.
- **Independent recomputation:** H1 and H3a are recomputed exactly.
- **Logit vectors:** 2,179,800, all valid; no exact tie at the top-k boundary.
- **Probability vectors:** 5 `all_zero` vectors (float64 underflow at |z| > 745), as in M5.
- **Defect found and fixed:** the numerical-flag exclusion was inactive at the state level, because the flags were merged twice. It was fixed in `d4bdf03`, the analyses stage was bumped to version 2, and the superseded artifact is retained.
- **Caching and reproducibility:** reruns reuse every artifact; all 398 M6 artifacts verify; every M6 artifact reproduces bitwise in a fresh store.
- **Benchmark estimates:** agreements ≈ 1.5–2 CPU-hours, ≈ 2.7 GB in total for the M6 stages, ≈ 2 GB peak per agreement process at d = 500.
- **Open for M7:** streaming the analysis tables for benchmark scale.

## Corrections after review (addendum, 2026-12-20)

The project lead reviewed the pilot and requested implementation and reporting corrections. They were made under the frozen SAP v2.0, which is unchanged. No methodological decision changed, no primary or ranking-metric estimate changed, and no correction required a new methodological decision. Code: `95419eb`. Evidence: [m6-pilot.md §11](../pilot/m6-pilot.md).

- **Scale-safe norms** (`vector_diagnostics` and `agreements` stage version 2):
  - norms are computed after an exact power-of-two rescaling, with no epsilon and no change to stored attributions;
  - a zero norm, and therefore `zero_norm`, now means an exactly all-zero vector;
  - results are bitwise identical wherever the plain computation neither underflows nor overflows;
  - a new `n_subnormal` diagnostic is added.

  On the pilot:
  - **unchanged:** all ranking metrics (bitwise) and all logit cosines;
  - **probability-target cosines:** 528 pair values change from undefined (underflow) to defined, and 15 values change by ≤ 4.8e-6;
  - **coverage:** the minimum probability complete-case coverage is 99.53%, as the 5 genuine zero vectors imply. The earlier 97.6% came only from cosine underflow.
- **Exclusion accounting** (`analyses` stage version 3):
  - an `exclusions` table attributes every complete-case exclusion to its non-valid vectors, with the number of undefined pairs: 9q − q(q − 1)/2 for q degenerate methods;
  - pilot: 17 pairs (qsar MLP seed 0, two zero vectors) and 24 pairs (seed 1, three zero vectors).
- **Target comparison:** defined only with ≥ 30 matched instances, with a status and a reason; counts are kept.
- **Analysis classes:** `farel.analysis.classes` assigns the SAP §9.4 class, the hypothesis label, tags and inferential use to every estimand. It replaces the erroneous "every MLP estimand is confirmatory" label.
  - The confirmatory rows are exactly H1, H3a and H3b (H2 pending).
  - Combinations the SAP does not list are exploratory ("anything not listed here").
  - Agreement levels are descriptive.
- **Partial correlation on step:** each estimate records which variable (performance, agreement or both) is collinear with step.
  - In the pilot, all 189 undefined run-level estimates come from 3 logistic spambase training runs (performance monotone in step).
  - The primary MLP FA@3 estimate is defined in all 9 runs.
- **Retained artifacts:** every superseded artifact is kept in the store: vector diagnostics and agreements v1, and analyses v1 and v2.

## Implementation addendum: matched-dataset comparison of k (2026-12-21)

**Approval.** The lead confirmed that SAP v2.0 §3.1 and §9.4 already specify this sensitivity analysis, and approved its implementation before the benchmark. The SAP is unchanged (SHA-256 `241012b6…`).

**Records:** code `1b0e3ac`; analyses v7 (`farel.analysis.k_matched`).

**Population.**
- The matched population is the planned datasets for which every configured k (agreement `ks`: 3, 5, 10) satisfies k < effective d.
- It is derived from the agreement configuration and the effective feature counts recorded by the agreement stage.
- The code checks that the k values agree across agreements, that d agrees within a dataset, and that the recorded k eligibility equals k < d.
- Planned datasets without any run are excluded with a reason.
- Benchmark-v6: 14 datasets in 12 families. Pilot: 2 datasets in 2 families (MagicTelescope excluded: k = 10 ≥ d = 10).

**Estimands.** Every top-k specification for which the experiment has estimates at more than one k. All other specification keys are unchanged.

**Aggregation.**
- The dataset restriction is applied to the run-level estimates before aggregation.
- Aggregation is the analysis' own hierarchy: run → dataset → family, arithmetic, equal family weights.
- The existing rules for undefined estimates and partially defined units apply.

**Reported.**
- Planned, matched, defined and excluded datasets and families, with reasons.
- Run counts.
- Mean, median, SD, Fisher-z mean, and sign counts.
- The contributing datasets, and any differences in them between k values caused by undefined estimates.
- The all-eligible mean, for comparison.

**Unchanged.** No tests or significance claims. The all-eligible analyses and FA@3 on all datasets (primary) are unchanged. The 16 pre-existing tables are identical to analyses v6 apart from `analysis_id`.

**Validation (pilot).**
- An independent pandas recomputation matches all 10,764 defined matched estimates exactly (maximum difference 0) and the pattern of undefined values.
- MLP H1 matched means: FA@3 0.454696, FA@5 0.527478, FA@10 0.676741, equal to the lead's references.
- Synthetic tests cover partially eligible families, unequal numbers of datasets per family, undefined and partially defined units, inconsistent inputs, partial experiments, and an empty population.

## Implementation addendum: Phase 1 closure corrections (2026-12-21)

The SAP audit findings F1–F4 and F7 were implemented under [ADR-017](017-phase1-closure-corrections.md): uniform labelled-checkpoint sensitivities, correctness thresholds, probability-bin summaries with the lead's fixed bins, degenerate-vector report tests, and family-level reasons. These implement analyses that SAP v2.0 already specifies; the SAP itself is unchanged.
