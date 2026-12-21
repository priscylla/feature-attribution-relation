# Phase 1 completion report: framework and pilot (M0–M8)

- **Status: Phase 1 closed on 2026-12-21.** The project lead authorised closure once the approved corrections (SAP audit findings F1–F4 and F7, ADR-017) were implemented and validated, provided no further consequential methodological decision arose. Both conditions are met (§3, §7).
- **Approved in Phase 1:** every milestone below; the matched-target and matched-dataset-k analyses; supplementary table ST1; M4 layout B with the symlog axis; STIXGeneral.
- **Phase 2 has not started**, and the full benchmark has not been executed.
- **Scope:** RQ1–RQ3 (ADR-006). E1 and E9 are implemented and pilot-validated. E2–E6 are designs only. E7 and E8 were removed.

## 1. What Phase 1 delivered

| Milestone | Delivered | Record |
|---|---|---|
| M0 | Project setup, decision log, collaboration rules | ADR-005, AGENTS.md |
| M1 | Typed configuration; content-addressed artifact store (atomic writes, SHA-256 manifests, stage versions); seeding | ADR-001, ADR-009 |
| M2 | Data layer and the **frozen benchmark-v6**: 19 datasets in 15 families; explanation subsets as nested prefixes, N = 500 | ADR-002–004, 007, 008 |
| M3 | Logistic regression (reference) and ReLU MLP; 10,000 steps; 30 log-spaced checkpoints; tolerance-based selection | ADR-011, pilot/m3 |
| M4 | Evaluation: full-test ROC-AUC primary; instance quantities; thresholds; temperature scaling | ADR-012, pilot/m4 |
| M5 | Ten attribution methods (Captum, shap, lime); logit target primary, probability target as sensitivity; numerical checks | ADR-010, 013, pilot/m5 |
| M6 | Agreement metrics (FA, SA, RA, SRA; Spearman, Kendall, cosine; exact tie expectations); **SAP v2.0 frozen** (`b89611b`); analysis stage | ADR-014, pilot/m6 |
| M7 | Stage runner: dry run, waves, workers, shards, resumability, exit codes; streaming analysis; exact input keys; partial-experiment safeguards | ADR-015, pilot/m7-runner |
| M8 | Subset-size stability (conditional); scientific figures (four main, four supplementary; development and publication styles; publication layout audited); matched probability-target comparison; matched-dataset comparison of k with table ST1 | ADR-016 (amendments 1–3), ADR-014 addenda, pilot/m8 §1–§10 |
| Closure | SAP implementation audit: uniform labelled-checkpoint sensitivities, correctness thresholds, probability-bin summaries, degenerate-vector report tests, family-level reasons | [sap-audit.md](sap-audit.md), ADR-017, pilot/m8 §11 |

**Final pilot artifacts:**
- `analysis-ad2f024ebe2e` (analysis_runs v3, analyses v8);
- `figures-e45eec9acc88` (figures stage 6).

Superseded artifacts are all retained.

## 2. Frozen decisions

**Benchmark:** benchmark-v6 (19 datasets, 15 families; SHA-256 `3c846400…`).

**Explanation subset:** N = 500 (or the full test set when smaller), with nested stratified prefixes.

**Models and training:**
- MLP (confirmatory) and logistic regression (exploratory reference);
- 10,000 steps, 30 checkpoints;
- selection: the earliest checkpoint within 0.001 of the maximum validation ROC-AUC.

**Attribution:**
- **methods:** ten (Saliency, SmoothGrad, Input × Gradient, IG, DeepLIFT, GradientSHAP, DeepSHAP, KernelSHAP, Feature Ablation, LIME);
- **targets:** logit (primary); probability at the four labelled checkpoints (sensitivity);
- budgets and the IG escalation are fixed.

**SAP v2.0** (frozen; SHA-256 `241012b6…`, guarded by a test):
- **metrics:** FA@3 primary; SA, RA, SRA secondary; k = 5 and 10 as sensitivity, with the matched-dataset comparison on the datasets eligible for every k;
- **aggregation:** 45-pair mean, complete case;
- **hierarchy:** run → dataset → family, arithmetic, with equal family weights;
- **hypotheses:** H1 (within training), H2 (between models, with E4), H3a and H3b (local), on the MLP with the logit target;
- **inference:** exact sign test across families (≥ 6); Holm with m = 4; BY within the secondary families (BH as sensitivity);
- **classes:** SAP §9.4.

**Approved implementation decisions** (ADR-016, ADR-017):
- **figures:** M1–M4 main and S1–S4 supplementary; M4 layout B with the symlog x axis (display only; linear alternative kept); STIXGeneral, embedded TrueType;
- **probability bins:** confidence [0.5, 1.0]; true-class and positive-class probability [0, 1.0]; width 0.1; left-closed, with 1.0 in the final bin;
- **calibration:** raw probabilities primary; validation temperature scaling as a descriptive sensitivity;
- **correctness thresholds:** 0.5 primary; the validation balanced-accuracy threshold and the training prior as sensitivities.

**Subset-size evaluation:** conditional subsampling stability only; it cannot show that N = 500 is sufficient.

## 3. Final validation (2026-12-21)

**Tests:** 542 offline and 2 network tests pass; ruff is clean.

**Integrity:** `store verify` passes all 1,730 artifacts.

**Unchanged estimates:**
- Every pre-existing run-level estimate is identical to analyses v7, including every primary, confirmatory and secondary estimate and the hypotheses table.
- Figure source data, ST1 and the subset-size content are identical apart from provenance IDs.

**Validation of new calculations:** independent SciPy and pandas recomputations from the stored inputs, all exact:
- 100 F1 local estimates (maximum difference 9 × 10⁻¹⁷);
- 100 F2 correctness contrasts;
- all 5,000 F3 per-state bin rows and all 800 aggregated bin summaries (the closure check covered 2,500 per-state rows, one scale per quantity; it was extended to all 5,000 on 2026-12-21, at the start of Phase 2);
- 15,408 matched-k estimates.

**Your reference values:** the matched-k references (H1 FA@3, FA@5, FA@10: 0.454696, 0.527478, 0.676741) are reproduced.

**Coverage (F1):**
- None of the 36,288 expected labelled-checkpoint estimands is uncomputed.
- The 1,284 previously uncomputed matched-k rows are now 1,080 defined and 204 undefined (30/30 rule).

**Reproducibility and caching:**
- All 56 new artifacts are byte-identical across three stores (1 worker; 4 workers; in-process with another hash seed).
- Only dependent tasks were recomputed, and a rerun executes nothing.

**Frozen inputs:** the SAP and benchmark-v6 hashes are unchanged.

## 4. Changes to sensitivity estimates caused by F1

**What changed.** 3,756 family-level sensitivity summaries changed: correctness, available-pairs and flag-exclusion estimands at the minimum-validation-loss and maximum-validation-ROC-AUC checkpoints. None is confirmatory or secondary.

**Why.** These summaries previously contained only the runs whose labelled step coincided with the primary one.

**How much.**
- The number of defined families rose from 1 to 3 in 900 specifications.
- The median absolute change in the family-level mean is 0.020 (maximum 0.93).
- The sign changed in 499.

The v7 summaries for these specifications should not be used. All values are pilot values: descriptive and never inferential.

## 5. Estimated benchmark resources (laptop-measured; extrapolated, not executed)

| Stage | CPU | Storage |
|---|---|---|
| Training, 190 runs | ≈ 6 CPU-minutes | ≈ 1 GB |
| Evaluation | ≈ 0.7 CPU-hours | ≈ 0.2 GB |
| Attribution, logit target | ≈ 78 CPU-hours (plausible 44–98); KernelSHAP ≈ 3.5 GB per process at d = 500 | ≈ 14–16 GB |
| Attribution, probability target (labelled checkpoints) | ≈ 6 CPU-hours | included above |
| Vector diagnostics and agreements | ≈ 1.5–2 CPU-hours | ≈ 2.7 GB |
| Per-run analyses, analysis, subset size, figures | ≈ 1.5–2 CPU-hours | < 1 GB |
| **Total** | **≈ 90 CPU-hours (plausible 55–110)** | **≈ 20 GB** |

On the pilot, the 36 per-run analyses took 37 s in total and the combined analysis 126 s. The combined analysis grows roughly linearly with the number of run-level estimates, about tenfold at benchmark scale.

## 6. Outstanding limitations

1. **Pilot only.** With 3 families, every family-level test is untestable by design; pilot outputs are descriptive and never inferential.
2. **Benchmark experiment configuration (F5).** It does not exist yet: 19 datasets × 2 models × 5 seeds, with the probability target and subset-size runs. It is deferred, as approved, to the beginning of Phase 2, before any benchmark execution.
3. **Deferred designs (F6).** E2–E6 are designs only. H2 and S2 await E4, so the final Holm adjustment is pending; the E2/E3/E5 hypothesis families and the mixed-effects models are deferred.
4. **Cost estimates** are extrapolated beyond the pilot's d = 10–57 and hardware.
5. **Slurm** submission is a template that has not been tested on a cluster.
6. **Correct-vs-incorrect comparisons** (≥ 30/≥ 30 per class) are rarely eligible in the pilot. Low coverage is expected at the benchmark too; it is reported, not relaxed. Alternative thresholds change coverage and, in some specifications, direction (pilot: m8-pilot §11).
7. **Subset-size stability** is conditional on the existing subset.
8. **Degenerate-vector report.** It is a tested CLI report, not a content-addressed artifact (ADR-017 F4).
9. **Figure layout audit.** It covers text only; annotation-to-marker overlap was checked visually. Captions are drafts.
10. **Fonts.** STIXGeneral, TrueType-embedded; Type 1 would need TeX (not installed).

## 7. Decisions taken during the corrections (no consequential methodological decision)

These are routine choices within the approved scope, documented in ADR-017:
- the probability-bin summaries use the four labelled states, with the primary reported as such and the others classified as sensitivity, as SAP §6.3 specifies for model states;
- per-state temperature-scaled bins are stored as the inputs of the across-state calibration sensitivity;
- both targets and both models are summarised, classified by SAP §9.4;
- "not applicable" marks thresholds not recorded by an evaluation configuration.

None changes a hypothesis, an estimand, a threshold or a primary analysis.

## 8. Decisions required to begin Phase 2

1. **Authorise Phase 2.**
2. **Benchmark experiment configuration (F5).** Approve the configuration, which is the first Phase 2 task, before any benchmark execution:
   - 19 datasets, MLP and logistic regression, 5 seeds;
   - the probability target at the labelled checkpoints;
   - the subset-size settings;
   - store and cache locations.
3. **Compute platform.** Choose laptop or cluster:
   - Slurm validation of the array template on a small slice;
   - worker counts and memory limits (KernelSHAP ≈ 3.5 GB per process at d = 500).
4. **Execution plan.** Stage order and checkpoints for review: a dry-run plan, then a small benchmark slice, then the full run; and which interim outputs the lead reviews before the analyses are inspected.
5. **Benchmark run authorisation:** ≈ 90 CPU-hours (plausible 55–110), ≈ 20 GB.
6. **E2–E6 designs**, including E4 for H2 and S2:
   - their configurations;
   - the hypothesis families of E2, E3 and E5;
   - when to recompute the final Holm adjustment.
7. **Reporting for the paper.** Which supplementary outputs go in, and in what order:
   - ST1;
   - the probability-bin summaries;
   - the correctness-threshold sensitivity;
   - the labelled-checkpoint sensitivities.

   Also the final captions.
