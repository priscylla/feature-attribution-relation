# Phase 1 completion report: framework and pilot (M0–M8)

- **Status:** final version for the lead's approval. Approved so far: M8's implementation, the matched-target correction, the visualisation and reporting corrections, M4 layout B with the symlog axis, and STIXGeneral. The SAP's matched-dataset comparison of k is implemented (analyses v7), and the [SAP implementation audit](sap-audit.md) is complete. **Phase 1 is not formally closed** until the lead approves.
- **Date:** 2026-12-21.
- **Scope:** RQ1–RQ3 (ADR-006). Experiments E1 and E9 implemented on the pilot; E2–E6 are designs only; E7 and E8 removed.

## 1. What Phase 1 delivered

| Milestone | Delivered | Record |
|---|---|---|
| M0 | Project setup, decision log, collaboration rules | ADR-005, AGENTS.md |
| M1 | Typed configuration; content-addressed artifact store (atomic writes, SHA-256 manifests, stage versions); seeding | ADR-001, ADR-009 |
| M2 | Data layer and the **frozen benchmark-v6**: 19 datasets in 15 families; explanation subsets: nested prefixes, N = 500 | ADR-002–004, 007, 008 |
| M3 | Logistic regression (reference) and ReLU MLP; 10,000 steps; 30 log-spaced checkpoints; tolerance-based selection | ADR-011, pilot/m3 |
| M4 | Evaluation: full-test ROC-AUC primary; instance quantities (confidence, true-class probability, correctness) | ADR-012, pilot/m4 |
| M5 | Ten attribution methods (Captum, shap, lime); logit target primary, probability target as sensitivity; numerical checks | ADR-010, 013, pilot/m5 |
| M6 | Agreement metrics (FA, SA, RA, SRA; Spearman, Kendall, cosine; exact tie expectations); **SAP v2.0 frozen** (`b89611b`); analysis stage | ADR-014, pilot/m6 |
| M7 | Stage runner: dry run, waves, workers, shards, resumability, exit codes; streaming analysis; exact input keys; partial-experiment safeguards | ADR-015, pilot/m7-runner |
| M8 | Conditional subset-size stability; scientific figures (four main, four supplementary; development and publication styles; publication layout audited to the ICML text area and ≥ 7 pt; S3 family coverage; M4 layout B with symlog axis); matched probability-target comparison; matched-dataset comparison of k (SAP §3.1) with supplementary table ST1 | ADR-014 (implementation addendum), ADR-016 (amendments 1–3), pilot/m8 |

## 2. Frozen decisions

**Benchmark:** benchmark-v6 (19 datasets, 15 families).

**Explanation subset:** N = 500 (or the full test set when smaller), with nested stratified prefixes.

**Models and training:**
- MLP (primary) and logistic regression (exploratory reference);
- 10,000 steps, 30 checkpoints;
- selection: the earliest checkpoint within 0.001 of the maximum validation ROC-AUC.

**Attribution:**
- **methods:** Saliency, SmoothGrad, Input × Gradient, Integrated Gradients, DeepLIFT, GradientSHAP, DeepSHAP, KernelSHAP, Feature Ablation, LIME;
- **targets:** logit (primary); probability at the labelled checkpoints (sensitivity);
- the budgets and the IG escalation are fixed.

**SAP v2.0** (frozen; SHA-256 recorded and guarded):
- **metrics:** FA@3 primary; SA, RA, SRA secondary; k = 5, 10 as sensitivity;
- **aggregation:** 45-pair mean, complete case;
- **hypotheses:** H1 (within training), H2 (between models, with E4), H3a and H3b (local), on the MLP and the logit target;
- **inference:** exact sign test across families (at least 6), Holm over four hypotheses, BY within secondary families (BH as sensitivity);
- **classes:** §9.4 classes as confirmed (unlisted combinations exploratory; levels descriptive).

**Subset-size evaluation:** conditional subsampling stability only; it cannot show that N = 500 is sufficient.

## 3. Reproducibility

**Identity and versioning:**
- every artifact is content-addressed, with SHA-256 manifests and stage versions;
- versions are bumped atomically whenever content changes, and superseded artifacts are retained.

**Pilot results:**
- every M6–M8 artifact is byte-identical across fresh stores, worker counts, orders, shards and interruption or resumption (M7 §9, M8 §8–§10);
- the final analysis (`analysis-6f4d77e107dc`, v7) and figures (`figures-dbbde3ba3b84`, v6) were rebuilt byte-identically in two cloned stores, reusing every upstream artifact;
- the frozen SAP (SHA-256 `241012b6…`) and benchmark-v6 (`3c846400…`) are unchanged;
- figure exports are byte-identical across processes;
- attribution recomputation is byte-identical to M5.

**Tests and integrity:**
- 504 offline tests and 2 network tests pass; ruff is clean;
- `store verify` passes for all 1,674 artifacts.

## 4. Estimated benchmark resources (laptop-measured; extrapolated, not executed)

| Stage | CPU | Storage |
|---|---|---|
| Training, 190 runs | ≈ 6 CPU-minutes | ≈ 1 GB |
| Evaluation | ≈ 0.7 CPU-hour | ≈ 0.2 GB |
| Attribution, logit target | ≈ 78 CPU-hours (plausible 44–98); KernelSHAP ≈ 3.5 GB per process at d = 500 | ≈ 14–16 GB |
| Attribution, probability target (labelled checkpoints) | ≈ 6 CPU-hours | included above |
| Vector diagnostics and agreements | ≈ 1.5–2 CPU-hours | ≈ 2.7 GB |
| Analysis, subset size, figures | ≈ 1 CPU-hour | < 1 GB |
| **Total** | **≈ 90 CPU-hours (plausible 55–110)** | **≈ 20 GB** |

Execution under Slurm uses per-stage array jobs with `afterok` (template untested on a cluster).

## 5. Remaining limitations

1. **Pilot only:** 3 families, so every family-level test is untestable by design; pilot outputs are descriptive and never inferential.
2. **Cost estimates** are extrapolated beyond the pilot's d = 10–57 and hardware.
3. **Slurm** submission is a template and has not been tested on a cluster.
4. **Correctness comparisons** (≥ 30 and ≥ 30 per class) are rarely eligible in the pilot. Low coverage is expected at the benchmark too, and it is reported, not relaxed.
5. **Subset-size stability** is conditional on the existing subset.
6. **E2–E6** are designs only. H2 awaits E4, and its interim adjustment is reported as pending.
7. **Publication fonts:** STIXGeneral with TrueType embedding (approved). Type 1 export would need a TeX installation.
8. **Figure layout audit** covers text only; overlap between annotations and data markers is checked visually. Captions are drafts: the longest (S2, M4) are close to the 1-inch caption allowance.
9. **SAP implementation audit** ([sap-audit.md](sap-audit.md)): 45 requirement rows.
   - Implemented: 36.
   - Partial: 2 (the degenerate-vector report has no automated test; correctness threshold sensitivity).
   - Missing: 1 (probability-bin and temperature-scaling summaries).
   - Deferred: 6 (E2–E6, H2, the benchmark configuration).
   - Separately, F1: some sensitivity estimates at labelled checkpoints other than the primary depend on checkpoint coincidence. Nothing was changed; see the decisions below.
10. **No benchmark experiment configuration** exists yet (Phase 2 prerequisite).

## 6. Decisions for the lead

**From the SAP audit (none implemented; scientific implications in [sap-audit.md §3](sap-audit.md)):**
1. **F1:** make the coverage of correctness, available-pairs and flag-excluded sensitivity estimates at non-primary labelled checkpoints uniform. It currently depends on whether the checkpoint coincides with the primary.
2. **F2:** add the correctness threshold sensitivity (validation balanced-accuracy threshold, training prior), or record it as deferred.
3. **F3:** add the probability-bin descriptive summaries and the temperature-scaling sensitivity for RQ3, or record them as deferred.
4. **F4 and F7:** tests for the degenerate-vector report, and a family-level reason column. Both are routine engineering.

**Phase decisions:**
5. **Phase 1 closure.**
6. **Phase 2 authorisation:**
   - the benchmark experiment configuration (F5);
   - the full benchmark run (≈ 90 CPU-hours, dominated by attribution);
   - the designs of E2–E6, including E4 for H2.
