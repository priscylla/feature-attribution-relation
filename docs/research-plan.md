# Research plan

Target venue: ICML 2027. This is the living reference for scope, research questions, the experimental roadmap and the implementation plan. Decisions are recorded in [decisions/](decisions/README.md); a scope change requires a new ADR or an amendment (see ADR-006).

## Objective

Determine **whether, and under what conditions, predictive performance is associated with agreement among feature-attribution methods**, both across models and at the level of individual predictions. The project focuses exclusively on the relationship between predictive performance and attribution agreement, studied at two levels:

- **Global level:** one observation per model state (a trained model or a training checkpoint). Aggregate predictive performance (ROC-AUC primary) against aggregate attribution agreement over a fixed set of evaluation instances.
- **Local level:** one observation per (model state, instance). The predicted probability of the positive class, prediction confidence, the probability assigned to the true class and prediction correctness, against instance-level attribution agreement.

The conditions examined are the experimental factors of the roadmap (dataset, architecture, attribution method, training progression, mechanism used to vary performance) and, at the local level, the prediction regime of each instance (probability, confidence, correctness). Global agreement is the average of local agreement, so a global association can arise from **composition** (better models move instances towards prediction regimes with different agreement) or from **within-regime change** (agreement changes at fixed confidence or correctness). Separating the two describes the conditions under which the association holds; it is associational, not causal.

## Research questions

- **RQ1 Global relationship and generalizability:** Is predictive model performance associated with attribution agreement across datasets, model architectures, and attribution methods?
- **RQ2 Robustness:** Does the global relationship persist independently of training progression and the mechanism used to vary predictive performance?
- **RQ3 Local relationship:** How are predicted probabilities, prediction confidence, and prediction correctness associated with attribution agreement at the individual-instance level?

Removed (ADR-006): the former questions on underlying mechanisms (dataset properties, learned-function characteristics) and on explanation quality (faithfulness).

## Interpretation constraints

- No assumption that the relationships are positive, monotone or universal.
- Correlation is not causation. Confidence is not correctness; calibration is checked, not assumed.
- **Agreement is not faithfulness.** The project makes no claims about explanation quality.
- Repeated observations (checkpoints within runs, runs within datasets, instances across model states) are analysed as dependent, never as independent replications.
- Dataset selection never depends on performance or agreement outcomes.

## Experimental roadmap

Experiment identifiers are permanent; removed experiments keep their IDs.

| ID | Experiment | Status | Serves | Varies performance via |
|---|---|---|---|---|
| E1 | Training dynamics | Active | RQ1, RQ2 | Intermediate checkpoints of the same run |
| E2 | Label noise | Active | RQ2 | Corrupted **training** labels only; validation and test labels are never corrupted |
| E3 | Training dataset size | Active | RQ2 | Subsampled training set (test fixed) |
| E4 | Independent models | Active | RQ1, RQ2 | Architectures, hyperparameters, seeds |
| E5 | Performance-matched models | Active | RQ2 | Selection of stored models matched on **validation** performance (test performance is only reported) |
| E6 | Negative controls and distribution shifts | Active | RQ2 | Conditions expected to decouple performance and agreement |
| E7 | Mechanistic experiments | **Removed** (ADR-006) | – | – |
| E8 | Explanation quality | **Removed** (ADR-006) | – | – |
| E9 | Local prediction analysis | Active | RQ3 (and the global–local link) | Same artifacts as E1 (no retraining or recomputation) |

**What stays in scope:**
- **Dataset metadata** (size, dimensionality, class balance, missingness, feature types, provenance) is preserved for benchmark selection, characterisation and reproducibility. It is **not** used as explanatory meta-features of the relationship.
- **Synthetic datasets** (known data-generating process) are retained for framework validation and for controlled experiments that are relevant to RQ1–RQ3, each designed and approved with the experiment it serves.

**Experiment design constraints (decided 2026-12-17):**
- **E2:** label corruption is applied to the training partition only. Validation and test labels are never corrupted, so model selection and evaluation use clean labels.
- **E5:** models are matched on validation performance. Matching on test performance would select on the evaluation outcome.

**What is not implemented:** dataset meta-feature extraction for agreement-correlation analyses; feature-level analyses (e.g. which features attributions highlight); faithfulness or robustness metrics; explanation-quality stages; dedicated model-complexity analyses. Basic architecture and training metadata (architecture, hyperparameters, seeds, epochs/steps, optimiser, training curves) are recorded with every run.

## Implementation plan (Phase 1)

Phase 1 builds and validates the framework and ends with a small reproducible pilot. It does not run the benchmark or the full experiments.

**Phase 1 closed on 2026-12-21** ([completion report](phase1-report.md); [SAP implementation audit](sap-audit.md)). Phase 2 (benchmark configuration, F5; benchmark execution; E2–E6 designs) needs the lead's authorisation.

**Phase 2 (experimental design and full-scale execution) started on 2026-12-21.** Step P2.0, the benchmark configuration and computational plan, is in [proposals/p2.0-benchmark-execution.md](proposals/p2.0-benchmark-execution.md), with the draft configuration `configs/benchmark/e1-e9.yaml`. It awaits the lead's approval; no experiment has been executed. On 2026-12-21 the lead approved P2.0 decisions D1–D10 ([ADR-018](decisions/018-phase2-e1-e9-production-planning.md)): Euler (ICMC-USP) with PBS Pro as the platform; a fresh store; blinding until the E1/E9 run is complete and E4 is designed. Revision 2 of the proposal covers the Euler and PBS Pro plan, the S0.5 HPC smoke test and the remaining decisions, and awaits approval. No experiment has been executed and no cluster job has been submitted.

| Milestone | Content | Status |
|---|---|---|
| M0 | Project setup, decision log, agent guidelines | Done |
| M1 | Configuration, hashing/IDs, seeding, artifact store | Done |
| M2 | Data layer: discovery and inventory, typing, eligibility, dedup, dataset rules, label mapping, splits, nested explanation subsets, preprocessing | Done (approved 2026-12-17); final benchmark-v6 frozen ([datasets/benchmark-v6.md](datasets/benchmark-v6.md)) |
| M3 | Models (logistic regression as the linear reference, analysed separately; ReLU MLP), training, checkpoint schedule (including step 0), prediction records (logits for every instance and checkpoint; probabilities derived stably), selection on validation ROC-AUC (ADR-011) | **Done** (closed 2026-12-17): 10,000 steps confirmed; primary selection = earliest checkpoint within 0.001 of the maximum validation ROC-AUC, minimum-validation-loss checkpoint as sensitivity ([ADR-011](decisions/011-models-training-and-records.md), [pilot/m3-pilot.md](pilot/m3-pilot.md)) |
| M4 | Global evaluation (ROC-AUC primary; log-loss, Brier, ECE kept for later) on the full test set and the explanation subset; instance-level derived quantities (confidence, p_true, correctness); subgroup-sufficiency assessment for correct/incorrect predictions and for class membership ([ADR-012](decisions/012-evaluation.md), [analysis-protocol.md](analysis-protocol.md)) | **Done** (closed 2026-12-17; validated on the pilot datasets, [pilot/m4-pilot.md](pilot/m4-pilot.md)) |
| M5 | Unified attribution interface with library adapters (ADR-010 and amendment): Captum (Saliency, Input × Gradient, Integrated Gradients, SmoothGrad, GradientSHAP, DeepLIFT, Feature Ablation), `shap` (DeepSHAP via `DeepExplainer`, KernelSHAP), `lime` (LIME); all ten methods primary (45 pairs); pinned versions; full signed attribution vectors stored per run; primary target the positive-class logit, probability-based attribution as a sensitivity analysis | **Done** (closed 2026-12-19): pilot validated; numerical corrections (ADR-013 amendment 1: translated probability output, IG escalation 50 → 200 → 1,000); probability-target sensitivity design extended to the benchmark (amendment 2) ([ADR-013](decisions/013-attribution-generation.md), [m5-pilot](pilot/m5-pilot.md)) |
| M6 | Agreement metrics (FA, RA, SA, SRA, rank and vector metrics) and the per-instance pairwise engine | **Implemented and pilot-validated** (2026-12-20; [ADR-014](decisions/014-agreement-and-analysis-plan.md), [pilot/m6-pilot.md](pilot/m6-pilot.md)); **SAP v2.0 frozen** ([analysis-protocol.md](analysis-protocol.md)) before any between-method agreement was computed; review corrections made (scale-safe norms, exclusion accounting, matched-instance minimum, SAP §9.4 analysis classes, partial-correlation reporting; `95419eb`, m6-pilot §11). **Closed 2026-12-20** under the lead's conditional approval |
| M7 | Stage runner, resumability, Slurm executor stub; streaming analysis | **Closed** (2026-12-20; [ADR-015](decisions/015-stage-runner-and-streaming-analysis.md) with corrections amendment, [pilot/m7-runner.md](pilot/m7-runner.md) §9) |
| M8 | Basic visualisation and nested explanation-subset size evaluation | **Implemented and pilot-validated** (2026-12-20; [ADR-016](decisions/016-visualization-and-subset-size.md), [pilot/m8-pilot.md](pilot/m8-pilot.md)); corrected after review (matched target comparison, scalable figures, full source verification, publication style; m8-pilot §8); implementation, matched-target correction and STIXGeneral approved; visualisation and reporting revision done (figures v5; ADR-016 amendment 2; m8-pilot §9); M4 layout B with the symlog axis approved; SAP §3.1 matched-dataset comparison of k implemented (analyses v7, table ST1; m8-pilot §10); [SAP implementation audit](sap-audit.md) done; audit findings F1–F4 and F7 implemented ([ADR-017](decisions/017-phase1-closure-corrections.md); analyses v8; m8-pilot §11). **M8 closed; Phase 1 closed 2026-12-21** under the lead's authorisation ([Phase 1 completion report](phase1-report.md)); Phase 2 not started |

Scope effects on the plan: no faithfulness stage and no meta-feature module. M5 and M6 store everything RQ1–RQ3 need (signed attributions and per-instance pairwise agreement) and nothing explanation-quality-specific.

**Decisions open before M3** (to be presented for approval):
- model output head (single logit with BCE recommended) and architectures, subject to the attribution-compatibility constraints of ADR-010;
- checkpoint schedule (including step 0);
- classification threshold (0.5 vs validation-optimised);
- whether to include a linear baseline model.

(Handling of duplicate instances is decided: grouped splits keep identical feature vectors in one partition, ADR-008 amendment.)

**Decisions before M5/M6:**
- attribution targets, baselines, background samples, perturbations, sampling budgets and numerical validation: decided (ADR-013 and its amendments);
- k for the top-k agreement metrics: decided by the project lead (2026-12-19): fixed explanation lengths, k = 3 primary, k = 5 and 10 as sensitivity analyses, computed only when k < d ([m6-agreement](proposals/m6-agreement.md), revision 2). The remaining M6 items are open in that proposal.

**Already decided:** primary attribution target is the positive-class logit, with probability-based attribution as a sensitivity analysis (ADR-010); provisional training cap of 100,000 rows (ADR-008); no dedicated model-complexity analysis, only basic architecture and training metadata (ADR-006).

**Benchmark (final, frozen):** criteria C1–C10 approved (ADR-008), with C5 lowered to n ≥ 500 and C6 size-banded (amendments), plus the numerical data-quality criterion C11 (|z| ≤ 100 under the approved preprocessing; seventh amendment). **benchmark-v6** is the final benchmark (2026-12-17): 19 datasets (17 OpenML + 2 UCI; PMLB screened, none eligible), forming 15 independent dataset-family units (11 empirical datasets = 8 units, 5 artificial = 4, 3 simulated = 3). Taiwanese bankruptcy, Polish bankruptcy and APSFailure were excluded under C11 by the project lead; the preprocessing is unchanged (no winsorisation). See [datasets/benchmark-v6.md](datasets/benchmark-v6.md). benchmark-v1 to v5 are superseded and kept for the selection history. Experiments read `configs/benchmark/benchmark-v6.yaml`.

**M3 (closed):** decisions D1–D10 of [proposals/m3-models-and-training.md](proposals/m3-models-and-training.md) (revision 3) implemented ([ADR-011](decisions/011-models-training-and-records.md)), validated on the pilot and probe ([pilot/m3-pilot.md](pilot/m3-pilot.md)), with the final protocol amended after the pilot: 10,000 steps; tolerance-based selection; minimum-validation-loss sensitivity; logits preserved. Logistic regression is analysed separately as the linear reference. Calibration and the final statistical analysis protocol are deferred to M4.

**M5 (closed 2026-12-19):** ten methods, frozen budgets, all 30 checkpoints, numerical diagnostics and flags kept ([ADR-013](decisions/013-attribution-generation.md)). **Attribution targets in the experimental design:**
- **primary:** the positive-class logit, at all 30 checkpoints;
- **sensitivity:** the positive-class probability (translated representation), at the four labelled checkpoints of every run, on all 19 benchmark datasets and all ten methods. Targets are compared on matched checkpoints and instances, with the same configurations, background and random numbers. Probability-target results are not extrapolated to the training trajectory.

**Benchmark attribution estimates** (extrapolated from the pilot; not executed): logit target about 72 CPU-hours (range 40–90) and 12–14 GB; probability target about 6 CPU-hours (range 4–8) and 1.5 GB; total about 78 CPU-hours (44–98) and 14–16 GB. KernelSHAP needs about 3.5 GB per process at d = 500. M6 estimates (agreements and diagnostics) are in the M6 proposal. The full benchmark needs separate authorisation.

**M6:** proposal revision 3 approved with the final decisions R1–R5 and Benjamini–Yekutieli as the primary secondary correction ([ADR-014](decisions/014-agreement-and-analysis-plan.md)). The **statistical analysis plan v2.0 is frozen** ([analysis-protocol.md](analysis-protocol.md); freeze commit `b89611b`, SHA-256 `241012b6…`, recorded in ADR-014 and `farel.analysis.protocol`): four confirmatory hypotheses (H1 within-training, H2 between-model with E4, H3a confidence, H3b true-class probability; FA@3, logit target, 45-pair mean, complete case, MLP, exact sign test across 15 families, Holm), with secondary, complementary, sensitivity, supplementary, descriptive and exploratory analyses distinguished. It was finalised after examining predictive performance and individual-method numerical diagnostics, before any between-method agreement was inspected. Amendments require versioning, justification and the project lead's approval. M7, M8 and the full benchmark need separate authorisation.

**M4:** the proposal was approved with clarifications ([ADR-012](decisions/012-evaluation.md)) and is implemented. The statistical analysis protocol is documented in [analysis-protocol.md](analysis-protocol.md); its primary hypotheses, agreement metrics, attribution method set and multiple-testing procedure are finalised in M5/M6 before agreement results are examined. M5 and the full benchmark experiments need separate authorisation.
