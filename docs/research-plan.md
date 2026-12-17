# Research plan

Target venue: ICML 2027. This is the living reference for scope, research questions, the experimental roadmap and the implementation plan. Decisions are recorded in [decisions/](decisions/README.md); a scope change requires a new ADR or an amendment (see ADR-006).

## Objective

Determine whether, when and why better-performing models exhibit greater agreement among feature-attribution methods. The project focuses **exclusively on the relationship between predictive performance and attribution agreement**, studied at two levels:

- **Global level:** one observation per model state (a trained model or a training checkpoint). Aggregate predictive performance (ROC-AUC primary) against aggregate attribution agreement over a fixed set of evaluation instances.
- **Local level:** one observation per (model state, instance). The predicted probability of the positive class, prediction confidence, the probability assigned to the true class and prediction correctness, against instance-level attribution agreement.

The *why* is addressed only through the link between the two levels. Global agreement is the average of local agreement, so a global association can arise from **composition** (better models move instances towards prediction regimes with different agreement) or from **within-regime change** (agreement changes at fixed confidence or correctness). This decomposition is associational, not causal.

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
| E2 | Label noise | Active | RQ2 | Corrupted training labels (test labels clean) |
| E3 | Training dataset size | Active | RQ2 | Subsampled training set (test fixed) |
| E4 | Independent models | Active | RQ1, RQ2 | Architectures, hyperparameters, seeds |
| E5 | Performance-matched models | Active | RQ2 | Selection of stored models with similar performance |
| E6 | Negative controls and distribution shifts | Active | RQ2 | Conditions expected to decouple performance and agreement |
| E7 | Mechanistic experiments | **Removed** (ADR-006) | – | – |
| E8 | Explanation quality | **Removed** (ADR-006) | – | – |
| E9 | Local prediction analysis | Active | RQ3 (and the global–local link) | Same artifacts as E1 (no retraining or recomputation) |

**What stays in scope:**
- **Dataset metadata** (size, dimensionality, class balance, missingness, feature types, provenance) is preserved for benchmark selection, characterisation and reproducibility. It is **not** used as explanatory meta-features of the relationship.
- **Synthetic datasets** (known data-generating process) are retained for framework validation and for controlled experiments that are relevant to RQ1–RQ3, each designed and approved with the experiment it serves.

**What is not implemented:** dataset meta-feature extraction for agreement-correlation analyses; faithfulness or robustness metrics; explanation-quality stages.

## Implementation plan (Phase 1)

Phase 1 builds and validates the framework and ends with a small reproducible pilot. It does not run the benchmark or the full experiments.

| Milestone | Content | Status |
|---|---|---|
| M0 | Project setup, decision log, agent guidelines | Done |
| M1 | Configuration, hashing/IDs, seeding, artifact store | Done |
| M2 | Data layer: discovery and inventory, typing, eligibility, dedup, dataset rules, label mapping, splits, nested explanation subsets, preprocessing | Done; inventory and criteria under review ([datasets/inventory-review.md](datasets/inventory-review.md)) |
| M3 | Models (logistic regression control, MLPs, further architectures), training, checkpoint schedule (including step 0), prediction records (instance ID, true label, logit, p1, threshold, predicted label) | Next |
| M4 | Global evaluation (ROC-AUC primary; log-loss, Brier, ECE kept for later) on the full test set and the explanation subset; instance-level derived quantities (confidence, p_true, correctness) | Planned |
| M5 | Attribution interface and methods (Captum gradient family, Occlusion, KernelSHAP, LIME), signed attributions stored per run | Planned |
| M6 | Agreement metrics (FA, RA, SA, SRA, rank and vector metrics) and the per-instance pairwise engine | Planned |
| M7 | Stage runner, resumability, Slurm executor stub | Planned |
| M8 | Basic visualisation and the pilot (nested explanation-size evaluation) | Planned |

Scope effects on the plan: no faithfulness stage and no meta-feature module. M5 and M6 store everything RQ1–RQ3 need (signed attributions and per-instance pairwise agreement) and nothing explanation-quality-specific.

**Decisions open before or during M3:**
- model output head (single logit with BCE recommended);
- attribution target and output space (positive-class logit for all methods recommended);
- shared baseline/background specification;
- k for the top-k agreement metrics;
- checkpoint schedule;
- classification threshold (0.5 vs validation-optimised);
- cap on training rows for very large datasets;
- whether to log per-checkpoint model-complexity proxies as **control variables** for the linearity confound (a recommendation in ADR-006; not a research question and not dataset meta-features).

**Dataset decisions pending** (inventory review §7): inclusion criteria, related-dataset policies, the Higgs version, pilot datasets, and the MagicTelescope positive class. After approval: tier-3 checks on all candidates, then the benchmark manifest.
