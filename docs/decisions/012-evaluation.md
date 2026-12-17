# ADR-012: Evaluation of model states and statistical analysis protocol (M4)

- Status: Accepted
- Date: 2026-12-17
- Decided by: project lead. The [M4 proposal](../proposals/m4-evaluation.md) (E1–E12) was approved with the clarifications below. Implementation choices are routine and documented here.

## Decisions (proposal E1–E12, as approved)

- **Unchanged:** benchmark-v6, the training protocol, the architectures, the checkpoint schedule and the selection rules (ADR-011 and its amendment).
- **Test-data access (E1):**
  - test-partition quantities are produced only by the `evaluations` stage and never feed training, selection, thresholds or configuration;
  - pilot test results are not used to modify the training protocol;
  - the full benchmark experiments need separate authorisation.
- **Model states and sets (E2, E3):**
  - all 30 checkpoints of every run are evaluated, with the primary, minimum-loss, exact-maximum and final checkpoints labelled;
  - **full-test ROC-AUC is the primary global performance metric**, and **explanation-subset ROC-AUC is a matched-sample sensitivity analysis**.
- **Metrics (E4):** ROC-AUC primary; log-loss, Brier score, average precision; accuracy, balanced accuracy, TPR and TNR per threshold; ECE (15 equal-mass bins); calibration intercept and slope.
- **Uncertainty (E5):**
  - a DeLong standard error at every checkpoint;
  - a **duplicate-group stratified bootstrap** (B = 2,000) at the labelled checkpoints;
  - **paired resampling** for checkpoint or model comparisons on the same instances.
- **Instance quantities (E6):** p1, confidence, p_true and correctness are preserved, together with their stable logit-scale counterparts (z, |z|, (2y − 1)·z, log p_true) and a saturation flag. **Local analyses prioritise confidence and p_true**, complemented by correct-versus-incorrect comparisons. The **mathematical dependence** among them is handled as described in the [analysis protocol](../analysis-protocol.md) §3.
- **Thresholds (E7):** 0.5 primary (positive when z ≥ 0); the validation balanced-accuracy threshold and the training prior as sensitivities.
- **Saturation (E8):** rank analyses use logit-scale quantities; no clipping.
- **Calibration (E9):** raw probabilities primary; validation-fitted temperature scaling per checkpoint as a sensitivity analysis only.
- **Subgroups (E10):** sizes recorded; cells below 30 flagged; undefined estimates are NaN with a status, never zero.
- **Analysis protocol (E11):**
  - dataset families are the independent units;
  - **leave-one-family-out** sensitivity analysis;
  - results reported **by dataset origin**;
  - logistic regression kept separate;
  - **early and late regimes defined from validation information only**, without assuming that late checkpoints overfit.

  The protocol is documented now. The primary hypotheses, agreement metrics, attribution method set and multiple-testing procedure are finalised in M5/M6, before agreement results are examined.

## Implementation (routine choices)

- **Stage `evaluations`** (version 1): parents are the run, the eval set and the selection; the configuration is `EvaluationConfig` (part of the experiment configuration). Files:
  - `checkpoints.parquet` (regimes, labels, validation metrics, temperature);
  - `global_metrics.parquet` (long format with a status column);
  - `instances.parquet` (explanation subset × checkpoints);
  - `subgroups.parquet`;
  - `bootstrap.parquet`;
  - `evaluation.json`.

  Instance quantities for the full test partition are computed on demand from the stored logits (`farel.models.probability`), not stored.
- **Bootstrap resamples** are seeded from (bootstrap seed, split, eval set, evaluation set). They are therefore identical across checkpoints and across runs on the same split, which makes paired comparisons possible across runs too. Groups are resampled within strata of label composition (all negative, all positive, mixed).
- **Calibration slope:** logistic recalibration of z by Newton–Raphson. It is reported as undefined under (quasi-)complete separation or non-convergence.
- **Temperature:** a bounded search on log T in [−7, 7], minimising validation log-loss.
- **Commands:** `farel evaluate run` and `farel evaluate report` (neither trains).
- **Analysis utilities:** `farel.analysis.association` provides rank associations with a status, Fisher-z hierarchical aggregation, a family-cluster bootstrap, leave-one-family-out and by-origin estimates.

## Consequences

- The DeLong standard error ignores duplicate groups. Duplicate-aware uncertainty comes from the bootstrap at the labelled checkpoints.
- Temperature scaling and isotonic calibration are not used for any primary result.
