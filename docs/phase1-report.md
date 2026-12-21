# Phase 1 completion report: framework and pilot (M0–M8)

- **Status:** updated after the visual and reporting revision (ADR-016 amendment 2; figures v5). The technical implementation of M8, the matched-target correction and STIXGeneral are approved. **Phase 1 is not formally closed** until the lead gives final approval.
- **Date:** 2026-12-20.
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
| M8 | Conditional subset-size stability; scientific figures (four main, four supplementary; development and publication styles; publication layout audited to the ICML text area and ≥ 7 pt; S3 family coverage); matched probability-target comparison | ADR-016 (amendments 1–2), pilot/m8 |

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
- every M6–M8 artifact is byte-identical across fresh stores, worker counts, orders, shards and interruption or resumption (M7 §9, M8 §8);
- figure exports are byte-identical across processes;
- attribution recomputation is byte-identical to M5.

**Tests and integrity:**
- 484 offline tests and 2 network tests pass;
- `store verify` passes on all stages.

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
9. **SAP §3.1 matched-dataset comparison of k values** (14 datasets eligible for k = 3, 5 and 10) is not implemented in the analysis layer (see the decisions below).

## 6. Unresolved decisions for the lead

1. **M4 layout:** A (datasets as rows; 7.45 in at benchmark scale) or B (datasets as columns, H3a and H3b as rows; 4.0 in). Also the x axis: symmetric-log (recommended; display only) or linear. The recommendation is B with the symmetric-log axis: compact, with the H3a and H3b rows aligned to the hypotheses.
2. **Matched-dataset k comparison (SAP §3.1):** implement it in the analysis layer before the benchmark (an analysis-stage version bump, no SAP change), or record it as deferred.
3. **pdffonts:** optionally install poppler with Homebrew to cross-check the in-repo font audit.
4. **Phase 1 closure,** and authorisation of Phase 2:
   - the full benchmark run (≈ 90 CPU-hours, dominated by attribution);
   - the designs of E2–E6, including E4 for H2.
