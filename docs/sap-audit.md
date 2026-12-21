# SAP v2.0 implementation audit (end of Phase 1; updated after ADR-017)

- **Date:** 2026-12-21.
- **Scope:** frozen SAP v2.0 ([analysis-protocol.md](analysis-protocol.md); SHA-256 `241012b6…`, unchanged) against the code at the end of Phase 1.
- **Status:** prepared for the project lead's approval.
- **Changes:** nothing was changed because of this audit. Findings that would change the analyses are listed separately in §3, for decision.

**Status values:**
- **implemented:** code, an automated test and pilot evidence;
- **partial:** part of the requirement is implemented;
- **missing:** not implemented;
- **deferred:** depends on a future design or phase.

**Phase:** P1 is due in Phase 1; P2 is the benchmark run; E2–E6 means the requirement waits for those designs.

**Test abbreviations:**
- `t_am` test_agreement_metrics;
- `t_an` test_agreement_numerics;
- `t_ae` test_analysis_estimands;
- `t_ai` test_analysis_inference;
- `t_ac` test_analysis_corrections;
- `t_km` test_k_matched;
- `t_tcl` test_target_comparison_local;
- `t_fig` test_figures;
- `i_aa` integration/test_agreement_analysis;
- `i_pl` integration/test_pipeline.

## 1. Traceability

| SAP § | Requirement | Implementation | Automated test | Validation evidence | Status | Phase |
|---|---|---|---|---|---|---|
| 1 | Benchmark-v6: 19 datasets, 15 families | `configs/benchmark/benchmark-v6.yaml`; `analysis.stage.dataset_units` | test_benchmark_manifest; `t_fig::test_benchmark_top_k_eligibility_matches_the_sap` | manifest hash pinned | implemented | P1 |
| 1 | MLP confirmatory; logistic separate and exploratory | `analysis.classes.classify` | `t_ac` (class tests) | pilot `family_inference.class` | implemented | P1 |
| 1 | 5 seeds per dataset and model (pilot: 3) | experiment configuration | n/a | pilot: 3 seeds | **deferred:** no benchmark experiment configuration yet (§3, F5) | P2 |
| 1 | Families are the independent units, equally weighted; dependence hierarchy | `analysis.inference.hierarchy` | `t_ai::test_fisher_mean_clip_and_hierarchy_counts`, `test_null_hierarchy_estimate_centred` | m6-pilot | implemented | P1 |
| 1, 8 | Reporting by origin, empirical-only, leave-one-family-out | `inference.family_inference` | `t_ai::test_family_inference_summary` | `family_inference` columns | implemented | P1 |
| 2 | Logit target at 30 checkpoints; probability target at 4 labelled checkpoints | attribution stage (ADR-013) | test_attribution_stage, test_probability_representation | m5-pilot | implemented | P1 |
| 2 | Targets compared on matched checkpoints and instances; probability never in H1 | `stage._target_comparison`, `_target_comparison_local` | `t_ac::test_target_comparison_*`, `t_tcl` (8) | m8-pilot §8: 684/684 matched equal to originals | implemented | P1 |
| 3 | FA, SA, RA, SRA; Spearman, Kendall, cosine; FA_adj with k/d | `agreement.metrics`, `agreement.topk` | `t_am` (definitions, scipy, invariances, `test_chance_adjusted_fa`) | m6-pilot | implemented | P1 |
| 3.1 | k = 3 primary; k = 5, 10 sensitivity; computed only when k < d (`k_ineligible`) | `agreement.metrics` (`k_eligible`) | `t_am::test_metric_columns_respect_k_eligibility` | pilot FA@10: MagicTelescope (d = 10) ineligible | implemented | P1 |
| 3.1 | Eligibility 19/15, 18/14, 14/12 | derived from the manifest | `t_fig::test_benchmark_top_k_eligibility_matches_the_sap` | verified against benchmark-v6 | implemented | P1 |
| 3.1, 9.4 | Matched-dataset comparison of k (14 datasets) | `analysis.k_matched` (analyses v7); ST1 | `t_km` (9), `t_fig::test_st1_*`, `i_pl` | pilot: 2 datasets / 2 families; H1 FA matched means 0.454696 / 0.527478 / 0.676741 (= lead's references) | implemented (this revision) | P1 |
| 3.2 | Analytic tie expectations; validated against exhaustive enumeration | `agreement.topk` | `t_am::test_tie_expectations_equal_exhaustive_enumeration`, `test_identical_vectors_with_ambiguous_ranking_score_below_one` | (3, 2, 2, 1), k = 2 → 0.75 | implemented | P1 |
| 3.2 | Three-valued sign; SA⁰, SRA⁰; tie diagnostics per vector and k | `agreement.metrics`, `agreement.vectors` | `t_am::test_sign_convention_zero_matches_only_zero`, `test_vector_diagnostics` | `tie_summary` report | implemented | P1 |
| 3.3 | Five vector statuses; NaN never imputed; zeros retained | `agreement.vectors`, `agreement.metrics` | `t_am::test_degenerate_vectors_give_nan_with_status_never_imputed`, `test_valid_vectors_with_some_zeros_are_retained`; `t_an` (13) | m6-pilot | implemented | P1 |
| 3.3 | Degenerate-vector reports: groupings, denominators, three views | `agreement.experiment.degenerate_report` (CLI `farel agreement report`) | test_degenerate_report (4); `i_pl::test_adr017_outputs_on_the_experiment` (CLI, denominators) | m6-pilot report | implemented (F4 resolved; CLI report, not content-addressed: ADR-017) | P1 |
| 4.1–4.3 | All 45 pairs stored; complete case primary; available pairs; ≥ 30 instances; counts and coverage | `analysis.aggregation` | `t_ae::test_instance_and_state_aggregation_policies` | `state_agreement` | implemented (pair identities recoverable from the agreement pair table) | P1 |
| 4.4 | Pairs; within/between family; combinations; family-balanced; leave-one-method-out | `aggregation.heterogeneity`, `pair_means` | `t_ae::test_heterogeneity_from_pair_means`, `t_am::test_pair_table_and_weights` | `state_heterogeneity` | implemented | P1 |
| 4.5 | Numerical-flag exclusion per instance-checkpoint; a float64 failure excludes the state | `aggregation.instance_flags`, `state_agreement` | `t_ae` (policies); `i_aa` | v2 fix (m6-pilot) | implemented | P1 |
| 4.6 | Matched-instance sensitivity (H1, regimes, initialisation included, target comparison) | `stage._run_analysis` (`matched_instances`) | `i_aa`; `t_ac::test_target_comparison_requires_30_matched_instances` | pilot rows | implemented | P1 |
| 5 | Full-test ROC-AUC primary; subset ROC-AUC sensitivity; DeLong; bootstrap at labelled checkpoints | `evaluation.metrics`, `evaluation.bootstrap` | test_evaluation, test_evaluation_stage | m4-pilot | implemented | P1 |
| 5 | Instance quantities; regimes | `evaluation.stage` | test_evaluation | m4-pilot | implemented | P1 |
| 5 | Correctness threshold sensitivity (validation balanced-accuracy threshold, training prior) | `analysis.labelled.local_and_correctness` (recorded thresholds; `variant` `threshold:*`) | test_labelled (threshold tests) | pilot: m8-pilot §11 (independent recomputation exact) | implemented (F2 resolved, ADR-017) | P1 |
| 6.1 | H1 r_S over 29 checkpoints (≥ 10); r_P, τ_b; initialisation included; subset ROC-AUC; first differences; regimes (≥ 5); partial r_S | `estimands.trajectory_estimates`, `correlation` | `t_ae::test_trajectory_variants`, `test_partial_spearman_formula_and_collinear_control`; `t_ac` | M3 figure; m6-pilot | implemented | P1 |
| 6.2 | E2–E5 condition identity; E4 between-configuration r_S | `condition_id` (M7); interfaces in `estimands` | `t_ae::test_between_model_interfaces` | — | **deferred** (designs) | E2–E6 |
| 6.3 | H3a/H3b class-weighted within-class r_S (≥ 10 per class); pooled and equal-weighted | `estimands.class_adjusted` | `t_ae::test_class_adjusted_estimators` | M4 figure | implemented | P1 |
| 6.3 | Positive-class r_S with z (pooled) | `stage._run_analysis` (predictor `logit`) | `t_ae::test_positive_class_relation_to_true_class_logit` | hypotheses S4 | implemented | P1 |
| 6.3 | Correct − incorrect per eligible class (≥ 30/30), class coverage; both-classes sensitivity; median difference, Cliff's δ | `estimands.correctness_contrasts`; `labelled.local_and_correctness` | `t_ae::test_correctness_contrasts_class_coverage`, `test_cliffs_delta_matches_brute_force`; test_labelled | `correctness` table | implemented (uniform labelled coverage: F1 resolved, ADR-017) | P1 |
| 6.3 | Other labelled checkpoints for RQ3 (sensitivity) | `labelled.local_and_correctness`, `labelled_coverage` | `t_ac::test_local_classes`; test_labelled (distinct and coinciding selections); `i_pl` (no uncomputed estimand) | `labelled_coverage`: 0 uncomputed | implemented (F1 resolved, ADR-017) | P1 |
| 6.3 | Descriptive summaries by probability bin; temperature-scaling sensitivity | `labelled.probability_bins`, `probability_bin_summary` (fixed bins, ADR-017) | test_labelled (bin boundaries, counts, identical eligible instances) | pilot: all 5,000 per-state bin rows (100 labelled states × 2 scales × 25 bins) and all 800 aggregated summaries recomputed independently, exact. At closure the per-state check covered 2,500 rows (one scale per quantity); it was extended to all 5,000 on 2026-12-21 (P2.0) | implemented (F3 resolved, ADR-017) | P1 |
| 6.3 | Confidence bands (supplementary, no test) | `estimands.confidence_bands` | `t_ae::test_confidence_bands_descriptive` | `confidence_bands` | implemented | P1 |
| 7 | Run → dataset → family arithmetic mean; median; Fisher-z (clip 1 − 10⁻⁶); counts, coverage, reasons, perfect and undefined counts; partially defined units | `inference.hierarchy` | `t_ai::test_fisher_mean_clip_and_hierarchy_counts` | `dataset_estimates`, `family_estimates` | implemented | P1 |
| 7 | Complete-run sensitivity | `stage.family_level` (`mean_complete_runs`) | `t_ai` | `family_inference` | implemented | P1 |
| 8 | Mean, median, SD, IQR; sign counts; ineligible families with reasons | `inference.family_inference`, `hierarchy`; `stage.families_without_estimates` | `t_ai::test_family_inference_summary`; test_labelled (F7 tests) | `family_estimates.eligibility`, `family_inference.ineligible_family_reasons` | implemented (F7 resolved, ADR-017) | P1 |
| 8 | Exact sign test (≥ 6 non-zero), minimum attainable p | `inference.sign_test` | `t_ai::test_sign_test_matches_binomial_and_handles_zeros_and_minimum` | pilot: untestable (3 families) | implemented | P1 |
| 8 | Family bootstrap, 10,000 resamples, mean and median, ≥ 6 | `inference.bootstrap_interval` (`n_boot` = 10,000) | `t_ai::test_bootstrap_interval_minimum_and_determinism` | — | implemented | P1 |
| 8 | Exact sign-flip test (≥ 6) | `inference.sign_flip_test` | `t_ai::test_sign_flip_test_is_exact` | — | implemented | P1 |
| 9.1–9.2 | H1, H3a, H3b; Holm m = 4; p = 1 placeholder; H2 pending | `stage.hypotheses_table`, `inference.adjust` | `t_ai::test_holm_reference_values_and_placeholders`; `i_pl` (partial analyses never reject) | pilot: untestable, reject None | implemented | P1 |
| 9.2 | Final Holm recomputation once H2 is available; interim and final both reported | — | — | — | **deferred** | E4 |
| 9.3 | S1a, S1b, S3a, S3b, S4: BY (BH sensitivity); S2 with E4 | `stage.hypothesis_specs`, `adjust` | `t_ai::test_by_and_bh_reference_values`; `t_ac::test_every_hypothesis_spec_is_confirmatory_or_secondary` | `hypotheses` | implemented (S2 deferred to E4) | P1 / E4 |
| 9.3 | Hypothesis families of E2, E3, E5 | — | — | — | **deferred** | E2–E6 |
| 9.4 | Analysis classes, tags, inferential use | `analysis.classes` | `t_ac` (class tests) | `family_inference.class` | implemented | P1 |
| 9.4 | Exploratory mixed-effects models and shift-share decomposition | — | — | — | **deferred** (SAP) | later |
| 10 | Minimum sample requirements (table) | `estimands`, `aggregation`, `inference` | `t_ae::test_correlation_statuses_and_perfect_flag`; `t_ac` | statuses in every table | implemented (H2 ≥ 10 configurations: E4) | P1 / E4 |
| 11 | Undefined values NaN with status, never imputed; eligibility never by outcome | throughout; coverage categories (ADR-017) | `t_am`, `t_ai`, `t_km`, test_labelled | — | implemented | P1 |
| 12 | SAP version and SHA-256 in every analysis; test-partition quantities only from evaluations; pilot never confirmatory | `analysis.protocol`, `stage._check_protocol` | `test_protocol::test_frozen_protocol_unchanged`; `i_pl` (partial labelling) | `analysis.json` | implemented | P1 |

**Summary:** 45 requirement rows. The 2026-12-21 audit counted 36 implemented, 2 partial, 1 missing and 6 deferred. After the ADR-017 corrections (§4):
- **Implemented:** 39.
- **Deferred:** 6 (benchmark seeds and configuration, F5, to the start of Phase 2; E2–E5; final Holm with H2; E2/E3/E5 hypothesis families; mixed-effects models: F6).
- **Partial or missing:** 0.

## 2. Phase 1 requirements and those of future designs

**Phase 1 (pilot-validated).** These are complete, F1–F4 and F7 having been resolved under ADR-017:
- §1–5;
- §6.1;
- §6.3;
- §7–8;
- §9.1–9.4 (excluding H2 and S2);
- §10–12.

**Depend on E2–E6:**
- §6.2 (E2–E5 estimands, with E4 for H2);
- §9.2's final Holm adjustment;
- secondary family S2;
- the E2/E3/E5 hypothesis families;
- H2's minimum of 10 configurations.

The infrastructure exists (`condition_id`; refusal to pool conditions; H2 recorded as pending), but the designs are not approved.

**Phase 2 prerequisite (benchmark):** the benchmark experiment configuration, covering 19 datasets × 2 models × 5 seeds, the probability target at the labelled checkpoints and the subset-size runs.

## 3. Findings requiring the lead's decision (not implemented)

**F1. Some sensitivity estimates at labelled checkpoints other than the primary depend on checkpoint coincidence.**

- **What the code does.** `_run_analysis` computes correctness contrasts for every metric at the primary checkpoint, but only for FA@3 at other checkpoints. Run-level rows at a labelled checkpoint therefore exist for k = 5 and 10, and for SA, RA, SRA and the other metrics, **only in runs where that checkpoint coincides with the primary one**.
- **Same mechanism for local estimands.** Local estimands under the available-pairs and flag-exclusion policies are computed at the primary checkpoint only, so their rows at other labelled checkpoints also exist only where that checkpoint coincides with the primary.
- **Pilot example.** Logistic regression, maximum validation ROC-AUC: FA@5 correctness rows exist for MagicTelescope only.
- **Visible in the matched-k comparison.** 1,284 of its 12,924 rows are "not computed" for this reason: correctness and available-pairs/flag-excluded local estimands at the maximum-validation-ROC-AUC checkpoint.
- **Implication.** The population of these sensitivity specifications depends on which runs' selection rules happen to coincide, which is outcome-related. FA@3 (the SAP outcome for RQ3), every confirmatory and secondary hypothesis, and every primary-checkpoint estimate are unaffected.
- **Recommendation.** Make the coverage uniform: compute these sensitivity estimands for every metric and policy at every labelled checkpoint (an analysis_runs and analyses version bump). The alternative is to report them at non-primary labelled checkpoints only for FA@3 with complete case, consistently in every run.

**F2. Correctness threshold sensitivity (§5) is not analysed.**

- **What exists.** The evaluation stage computes the validation balanced-accuracy threshold and the training prior, but the analysis uses correctness at 0.5 only.
- **Implication.** One pre-specified sensitivity of the secondary correct-vs-incorrect analysis (S4) is unavailable. The primary analyses are unaffected.
- **Recommendation.** Add it as a sensitivity analysis: descriptive, no new tests, an analysis version bump. The alternative is to record it as deferred.

**F3. Probability-bin descriptive summaries and the temperature-scaling sensitivity (§6.3, complementary) are missing from the analysis.**

- **What exists.** Temperature scaling is fitted in the evaluation stage.
- **Implication.** Complementary descriptive RQ3 outputs are absent. No hypothesis is affected; these are the only summaries for which the SAP makes calibration relevant.
- **Recommendation.** Implement them as descriptive tables before the benchmark, or record a deferral.

**F4. The degenerate-vector report (§3.3) has no automated test and is not a content-addressed artifact.**

- **What exists.** It is produced by `farel agreement report`.
- **Implication.** A reporting regression would go unnoticed.
- **Recommendation.** Add unit tests (routine engineering, no methodological change), and optionally make it a pipeline stage.

**F5. No benchmark experiment configuration exists yet.**

- **Implication.** The 5-seed design (§1) and the probability-target scope are specified but not instantiated.
- **Recommendation.** Write it, and review it, at the start of Phase 2, before any benchmark run.

**F6. Deferred by design (no action now):**
- H2 and S2 with E4;
- the final Holm recomputation;
- the E2/E3/E5 hypothesis families;
- mixed-effects models and the shift-share decomposition.

**F7. Reasons for ineligible families.**

- **What exists.** Families without a defined estimate are listed (`ineligible_families`); the reasons exist at dataset level (`exclusion_reasons`), not as a family-level column.
- **Implication.** Reporting convenience only.
- **Recommendation.** Optionally add a family-level reason column. This is engineering only.


## 4. Resolution (2026-12-21)

**The lead's decisions:**
- implement F1, F2, F3, F4 and F7 before closing Phase 1 (ADR-017);
- defer F5 to the beginning of Phase 2, before any benchmark execution;
- keep F6 deferred to the corresponding experimental designs.

**Implementation:** code `e137244`; analysis_runs v3 and analyses v8 (`analysis-ad2f024ebe2e`). Evidence is in [m8-pilot.md §11](pilot/m8-pilot.md).

| Finding | Resolution |
|---|---|
| F1 | Uniform coverage at the four labelled checkpoints. Pilot: 36,288 expected estimands (26,952 defined, 5,880 undefined, 3,456 k-ineligible, 0 not applicable, **0 uncomputed**). The 1,284 previously uncomputed matched-k rows are now 1,080 defined and 204 undefined (correct-vs-incorrect below 30/30). |
| F2 | Correctness at the validation balanced-accuracy threshold and the training prior (sensitivities); 0.5 unchanged |
| F3 | Fixed probability bins; raw (primary) and temperature-scaled (descriptive sensitivity) per labelled state, aggregated run → dataset → family |
| F4 | Comprehensive tests of the degenerate-vector report; kept as a CLI report (a content-addressed stage is not straightforward: ADR-017) |
| F7 | Family eligibility and exclusion reasons; ineligible-family reasons; families without any estimate, with structural reasons |
| F5 | Deferred: the benchmark experiment configuration is the first task of Phase 2, before any benchmark execution |
| F6 | Deferred to the E2–E6 designs |
