# Statistical analysis protocol (version 1.1, 2026-12-17)

**Status:** structure approved with M4 ([ADR-012](decisions/012-evaluation.md)). The **primary hypotheses, agreement metrics, attribution method set and multiple-testing procedure are not yet fixed**. They will be finalised in M5/M6 **before any attribution-agreement result is examined**. Any later change is recorded here as a dated deviation, with its reason.

The protocol serves RQ1–RQ3. It makes no causal, confidence-as-correctness or agreement-as-faithfulness claims.

## 1. Data, units and dependence

- **Benchmark:** benchmark-v6, frozen: 19 datasets in 15 dataset-family units (11 empirical datasets = 8 units, 5 artificial = 4, 3 simulated = 3).
- **Dependence structure:** family ⊃ dataset ⊃ model family ⊃ run (seed) ⊃ checkpoint ⊃ instance. Observations below the family level are dependent and are never treated as independent replications.
- **Independent units for research-level inference:** the **dataset families**. Estimates are aggregated up the hierarchy (instance → model state → run → dataset → family) before inference across families.
- **Model families:** **logistic regression is always analysed and reported separately** from the nonlinear models. It is the linear reference, and its gradient-based attribution agreement is fixed by construction.
- **Reporting by origin:** every family-level summary is also reported separately for empirical, artificial and simulated data.
- **Leave-one-family-out:** every family-level summary is recomputed with each family removed in turn. The range of those estimates is reported.

## 2. Predictive performance (M4)

- **Primary global performance variable:** ROC-AUC on the **full test partition**.
- **Matched-sample sensitivity:** ROC-AUC on the **explanation subset**, which contains exactly the instances on which agreement is measured.
- **Secondary metrics** (descriptive): log-loss, Brier score, average precision; accuracy, balanced accuracy, TPR and TNR at each threshold; calibration (ECE with 15 equal-mass bins, calibration intercept and slope).
- **Uncertainty of performance estimates:**
  - DeLong standard errors for ROC-AUC at every checkpoint (these assume independent instances);
  - at the labelled checkpoints (primary, minimum validation loss, exact maximum validation ROC-AUC, final), a **stratified bootstrap over duplicate-instance groups** (B = 2,000, percentile 95% intervals).

  Identical feature vectors form one group and are resampled together, stratified by the group's label composition.
- **Duplicate groups with conflicting labels** are resampled whole, with all their instances and labels. This is verified by a test and, on the pilot test partitions, in all 2,000 resamples (spambase contains one such group).
- **Paired comparisons:** checkpoints or models evaluated on the same instances are compared with **paired resampling**. The same resampled groups are used for both, and are identical for every checkpoint and every run on the same split and evaluation set.

## 3. Instance-level quantities (RQ3)

**Stored per (model state, explanation-subset instance):**
- the logit z;
- |z|;
- the signed true-class logit (2y − 1)·z;
- log p_true;
- p1, confidence and p_true;
- a saturation flag;
- correctness at each threshold;
- temperature-scaled p1, confidence and p_true (sensitivity analysis).

**Priority for local analyses (final M4 decision, 2026-12-17):**
1. **Primary:** continuous **prediction confidence** (|z| on the logit scale) and **true-class probability** (via (2y − 1)·z).
2. **Secondary:** correct-versus-incorrect comparisons and positive-class-probability analyses.

**Pooling and stratification:**
- **Within each model state**, analyses pool the two classes and **account for the true class** (as a stratification variable or covariate).
- **Class-stratified analyses** are complementary results.
- **Class-stratified correct-versus-incorrect comparisons are reported only when both subgroups have at least 30 instances.** Otherwise the comparison is reported as insufficient for that model state, never imputed.
- **Repeated observations across checkpoints or seeds are never pooled naively.** Estimates are computed per model state and aggregated hierarchically (§1, §7).
- **Every dataset and model state is retained** for each analysis in which it remains eligible. Ineligibility is decided per analysis by the size rules, never by outcome.

Rationale: at the 500-instance explanation subset, incorrect-by-class cells are mostly below 30 (M4 pilot: 68% of model states have at least one flagged cell). The benchmark, the subset size and the training protocol are unchanged.

**Mathematical dependence between these quantities** (threshold 0.5):
- *Correctness* is the sign of (2y − 1)·z, i.e. p_true > 0.5 (the boundary z = 0 is classified positive).
- *p_true* = confidence for correct predictions and 1 − confidence for incorrect ones. On the logit scale, (2y − 1)·z = |z| when correct and −|z| when incorrect.

Consequences:
- Associations with confidence are reported **within correctness strata** (and by class) as well as overall. An overall confidence association can be driven entirely by the mix of correct and incorrect instances.
- p_true already encodes correctness. p_true and correctness are **never entered together as if they were independent predictors**, and confidence × correctness is not combined with p_true in the same model.
- Within incorrect instances, confidence and p_true have reversed order. Opposite-signed associations are expected there and are not separate findings.
- Correctness at the sensitivity thresholds (the validation balanced-accuracy threshold and the training prior) is not a function of p_true at 0.5. It is reported as a sensitivity analysis.

**Probability saturation:**
- Rank-based analyses use the logit-scale quantities |z| and (2y − 1)·z. These keep the order of instances whose float64 probabilities are tied at 0 or 1.
- The saturated fraction is reported per model state.
- Logits are never clipped.

**Calibration:**
- Raw model probabilities are primary.
- Per-checkpoint temperature scaling (fitted on validation) is a **sensitivity analysis only**. It does not change ROC-AUC, correctness at 0.5 or within-model-state ranks, so it matters only for analyses that pool or bin probability values across model states, and for log-loss, Brier score and ECE.

## 4. Training regimes (RQ2, E1)

Regimes are defined from **validation information only**:
- *initial*: step 0;
- *early*: steps 1 up to the primary selected checkpoint;
- *late*: steps after the primary selected checkpoint.

**"Late" does not imply overfitting.** For every checkpoint, the validation ROC-AUC gap to the maximum and the validation log-loss excess over the minimum are recorded. Deterioration is measured, not assumed, and late checkpoints with a negligible gap are reported as such.

## 5. Estimands (structure; specifics fixed in M5/M6)

**Global (RQ1, RQ2):**
- **Trajectory association (E1):** within each run, the rank association across post-initialisation checkpoints between full-test ROC-AUC and aggregate agreement. Computed per regime and overall, then aggregated (Fisher z) run → dataset → family.
- **Between-model association (E4, E5):** at the primary checkpoints, across independent models within a dataset, then aggregated to families.
- **Robustness (E2, E3, E6):** the same estimands per mechanism, compared through family-level estimates and intervals. These experiments are designed and approved separately.

**Local (RQ3, E9):**
- Within each model state: the rank association between instance-level agreement and |z| (overall and within correctness × class strata) and with (2y − 1)·z.
- Differences in mean agreement between correct and incorrect instances within class.
- Aggregation follows the same hierarchy.
- A mixed-effects model (random effects for family, dataset, run and instance) is secondary.

**Global–local link:** a shift-share decomposition of the change in global agreement between two model states. It splits the change into composition (instance shares across regimes of |z| quantiles × correctness) and within-regime change. It is descriptive.

## 6. Sample sizes and undefined quantities

- Subgroup sizes (correct/incorrect × class, per model state and threshold) are always recorded. Cells below **30** are flagged; they are never resampled or rebalanced.
- An estimate that cannot be computed (too few observations, a constant input, a single class, separation in calibration fitting) is **NaN with a status**. It is never replaced by zero.
- Aggregation ignores undefined values but reports how many there were. Exclusions are reported per analysis.
- The minimum number of observations for a rank association is a parameter (default 10), to be fixed with the primary hypotheses.

## 7. Inference

- Effect sizes with confidence intervals are primary; there are no p-value-only claims.
- Family-level summaries use a **family-cluster bootstrap** (resampling families; 10,000 resamples). They are reported with the number of families with positive and with negative estimates, the leave-one-family-out estimates and the by-origin estimates.
- **To be finalised in M5/M6, before agreement results are examined:**
  - the primary hypotheses;
  - the agreement metrics and the attribution method set;
  - the primary method-pair summary;
  - the multiple-testing procedure (the M4 proposal suggested Benjamini–Hochberg, q = 0.05, for secondary analyses).

## 8. Implementation

- `farel.evaluation` (stage `evaluations`): performance, calibration, instance-level quantities, subgroups, regimes, bootstrap.
- `farel.analysis.association`: rank associations with status, Fisher-z hierarchical aggregation, family-cluster bootstrap, leave-one-family-out, by-origin estimates.
- Test-partition quantities are produced only by the `evaluations` stage. Nothing in training, selection, thresholds or configuration reads them, and pilot test results are not used to modify the training protocol.

## Revision history

| Version | Date | Change |
|---|---|---|
| 1 | 2026-12-17 | Structure approved with M4 (ADR-012) |
| 1.1 | 2026-12-17 | Final M4 decisions (ADR-012 amendment): confidence and true-class probability primary in RQ3; correct-vs-incorrect and positive-class-probability analyses secondary; pooled-class analyses within model states accounting for the true class; class-stratified correct-vs-incorrect comparisons only when both subgroups have at least 30 instances; no naive pooling across checkpoints or seeds; eligible datasets and model states retained per analysis; conflicting-label duplicate groups resampled whole. Decided before any attribution agreement was computed. |
