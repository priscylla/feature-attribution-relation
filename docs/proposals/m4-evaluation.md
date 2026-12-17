# M4 proposal: evaluation, instance-level quantities, calibration and statistical analysis protocol

**Status: proposal for approval (2026-12-17). Nothing in this document is implemented.** M4 must not start, and no test-partition metric may be computed, until the project lead approves.

**Fixed constraints:**
- ADR-003: performance is computed on the full test partition (primary) and on the explanation subset (complementary); per-instance records are kept.
- ADR-010: the positive-class logit is the attribution target.
- ADR-011 and its amendment:
  - 30 checkpoints per run;
  - primary selection = the earliest checkpoint within 0.001 of the maximum validation ROC-AUC;
  - minimum-validation-loss checkpoint as sensitivity; exact-maximum checkpoint as reference;
  - logits preserved;
  - logistic regression analysed separately as the linear reference.
- Research plan: dependent observations are never treated as independent; there are no causal, confidence-as-correctness or agreement-as-faithfulness claims.

M4 turns stored logits into the **performance side** of RQ1–RQ3:
- global metrics per model state;
- instance-level quantities per (model state, instance);
- subgroup sufficiency.

It also fixes the **statistical analysis protocol** before any agreement is computed (M5/M6). It computes no attributions or agreement.

## Summary of decisions for approval

| # | Decision | Recommendation |
|---|---|---|
| E1 | Test-data access policy | Test metrics are computed only by the new `evaluations` stage and are never inputs to training, selection or configuration. No test metric of the benchmark is computed before the experiments are authorised. |
| E2 | Model states evaluated | All 30 checkpoints of every run (E1, E9); the three selections labelled |
| E3 | Evaluation sets | Full test partition (primary global estimate) and the explanation subset (aligned with agreement) |
| E4 | Global metrics | ROC-AUC primary; secondary log-loss, Brier score, average precision, accuracy and balanced accuracy at the D6 thresholds; calibration diagnostics |
| E5 | Uncertainty | DeLong standard errors for ROC-AUC at every checkpoint; stratified bootstrap (B = 2,000) for all metrics at the selected and final checkpoints |
| E6 | Instance-level quantities | p1, confidence, p_true, correctness, plus their logit-scale counterparts (z, \|z\|, (2y − 1)·z, log p_true) and a saturation flag |
| E7 | Correctness thresholds | 0.5 primary; the validation balanced-accuracy threshold and the training prior as pre-registered sensitivities |
| E8 | Probability saturation | Rank-based local analyses use logit-scale quantities; saturated fractions are reported per model state |
| E9 | Calibration | Raw model probabilities primary; temperature scaling fitted on validation per checkpoint as a sensitivity analysis, only for analyses that pool or bin probabilities across model states; no isotonic regression |
| E10 | Subgroup sufficiency | Counts of correct/incorrect predictions × class in the explanation subset per model state, flagged below 30; never resampled |
| E11 | Statistical analysis protocol | Hierarchical estimation with the dataset family (15 units) as the independent unit; per-unit rank associations aggregated with family-cluster bootstrap CIs; pre-registered primary analyses; FDR control for secondary analyses (details in §E11) |
| E12 | Implementation and pilot validation | `evaluations` stage; `farel evaluate`; validation on the 24 pilot and probe runs; tests of invariances |

---

## E1. Test-data access policy

**Recommendation:**
- Test-partition quantities are computed only by the new `evaluations` stage. Its outputs are never inputs to training, selection (the `selections` stage reads validation metrics only), hyperparameters, thresholds or dataset choices. This is enforced by the stage graph and covered by tests.
- Test metrics for the **pilot** runs are computed once M4 is approved, to validate the implementation.
- Test metrics for the **benchmark** are computed only when the large-scale experiments are authorised.

**Why:** RQ1–RQ3 relate test performance to agreement. The protocol (E11) should be fixed before either quantity is observed at scale.

## E2. Model states evaluated

- **Recommendation:** all 30 checkpoints of every run, including step 0. E1 and E9 need the full trajectories, and evaluation from stored logits is cheap. The primary, minimum-loss and exact-maximum checkpoints are labelled from the `selections` stage.
- **Alternative:** selected checkpoints only. Cheaper, but E1 and E9 would need a second pass.

## E3. Evaluation sets

- **Recommendation:** every metric is computed on the full test partition and on the explanation subset (ADR-003).
  - The full test partition gives the primary global performance estimate.
  - The explanation subset is where agreement is measured: at most 500 instances, class-proportional, nested.
- In the global analyses (E11), full-test ROC-AUC is the primary performance variable, and subset ROC-AUC is a sensitivity analysis that aligns performance and agreement on exactly the same instances.

## E4. Global metrics

| Metric | Role | Note |
|---|---|---|
| ROC-AUC | **Primary** (approved) | Threshold- and calibration-free |
| Log-loss, Brier score | Secondary (proper scoring rules) | Computed from logits in float64 (stable); log-loss is sensitive to the saturation seen in the pilot |
| Average precision (PR-AUC) | Secondary | Informative for the imbalanced datasets (HTRU2 9.2%, Santander 10.0%, pc3 10.2%, pc4 12.2%) |
| Accuracy, balanced accuracy, TPR, TNR | Secondary, at each E7 threshold | Threshold-dependent; reported per threshold |
| Calibration: ECE (15 equal-mass bins), calibration intercept and slope (logistic recalibration of z) | Descriptive | "Calibration is checked, not assumed" (research plan) |

- **Alternatives:** MCC or F1 as secondary metrics. They are threshold-dependent and less interpretable under imbalance. *Not recommended.*

## E5. Uncertainty of performance estimates

- **Recommendation:**
  - At every checkpoint: the **DeLong** standard error of ROC-AUC (analytic and fast).
  - At the primary, minimum-loss, exact-maximum and final checkpoints: a **stratified bootstrap** over test instances (B = 2,000, seeded, percentile intervals) for all E4 metrics.
- **Cost:** a bootstrap at all 30 checkpoints of 190 runs on test sets of up to 40,000 instances would take hours. Restricting it to four checkpoints reduces this by a factor of 7.5.
- **Implication:** these intervals describe sampling uncertainty of the test set only, not uncertainty across seeds or datasets. That is handled in E11.

## E6. Instance-level quantities (RQ3, E9)

For each model state and each test instance:

| Quantity | Definition | Scale |
|---|---|---|
| p1 | σ(z) | probability |
| confidence | max(p1, 1 − p1) = σ(\|z\|) | probability |
| p_true | probability of the true class = σ((2y − 1)·z) | probability |
| correctness | predicted class (E7 threshold) equals y | binary, per threshold |
| z | positive-class logit (stored) | logit |
| \|z\| | monotone in confidence; does not saturate | logit |
| (2y − 1)·z | monotone in p_true; positive exactly when p_true > 0.5 | logit |
| log p_true | stable log-probability | log |
| saturated | float64 confidence is exactly 1.0 (\|z\| ≥ 36.74) | flag |

- All of these are derived from the stored logits by `farel.models.probability` (already implemented).
- Explanation-subset membership and class labels are joined from the existing artifacts.
- **Storage:** for the full test partition, 77,285 test instances × 30 checkpoints × 10 runs ≈ 23M rows, about 0.9 GB uncompressed (less in Parquet). Every quantity is a deterministic function of the stored logits and labels, so the alternative is to compute them on demand and store only the explanation-subset rows (about 2.3M rows). *Recommendation: store the explanation subset; compute the full test partition on demand.*

## E7. Correctness thresholds

- **Recommendation (as approved in D6):**
  - **0.5 on p1** is primary. Positive means p1 ≥ 0.5, i.e. z ≥ 0.
  - Pre-registered sensitivities: the per-checkpoint validation threshold maximising balanced accuracy (already stored) and the training class prior.
- **Implication:** on imbalanced datasets, correctness at 0.5 is entangled with class membership. Local analyses of correctness are therefore always also reported stratified by class (E10, E11).

## E8. Probability saturation

**Finding (pilot):** at the selected checkpoints, up to 20% of validation instances have confidence exactly 1.0 in float64, and up to 70% have |z| > 10. At late checkpoints, |z| reaches 830.

**Recommendation:**
- Rank-based local analyses (rank correlations, quantile binning, rank-based models) use the **logit-scale** quantities |z| and (2y − 1)·z, which preserve the order where probabilities tie at 0 or 1.
- Analyses on the probability scale (means, fixed probability bins) remain valid, but must report the saturated fraction.
- The saturated fraction and the fraction with |z| > 10 are reported per model state as descriptive diagnostics.
- No clipping or modification of logits.

**Alternative:** clip logits at a fixed bound. It modifies the data and creates artificial ties. *Not recommended.*

## E9. Calibration

| Option | Effect | Assessment |
|---|---|---|
| **(a) Raw model probabilities** | Analyses use the probabilities the model actually produces, i.e. the model whose logit is explained (ADR-010) | **Primary** |
| **(b) Temperature scaling per checkpoint**: z/T with T fitted on validation by log-loss | A monotone, sign-preserving transform per model state | **Sensitivity**, for analyses that pool or bin probabilities across model states |
| (c) Isotonic regression | Non-parametric, piecewise constant; creates ties, and changes ranks across instances only through ties | Not recommended |
| (d) Recalibrating before selection | Would alter the approved selection protocol | Not recommended |

**Key property:** temperature scaling does not change, within a model state:
- the order of instances by z, |z| or (2y − 1)·z;
- ROC-AUC;
- correctness at 0.5 (z/T has the same sign as z).

Within-model-state rank analyses are therefore **invariant** to it. It matters only for:
- analyses that compare or pool probability values across checkpoints or models;
- fixed-bin probability summaries;
- log-loss and Brier score.

Option (b) is cheap (one scalar per checkpoint) and is reported only where it can matter.

## E10. Subgroup sufficiency

- **Recommendation:** for every model state, count the explanation-subset instances in each cell of {correct, incorrect} × {class 0, class 1}, at each E7 threshold. Flag cells below **30** (the approved minimum).
- Flags are descriptive. Subgroups are never resampled or rebalanced; analyses that need a flagged cell follow the E11 rule (pooling or exclusion, reported).
- **Expected:** at late MLP checkpoints and on imbalanced datasets, *incorrect* cells will often be small (for example, in a 500-instance subset at ROC-AUC 0.97).

## E11. Statistical analysis protocol (to be pre-registered)

Agreement metrics and attribution methods are fixed in M5/M6. This protocol fixes the **structure** now, before any agreement is observed. The specific primary metric and method set are added, before agreement is computed, when M5 and M6 are approved.

**Dependence structure:** family (15 units) ⊃ dataset (19) ⊃ model family (logistic regression and MLP, **always analysed separately**) ⊃ seed/run ⊃ checkpoint ⊃ instance. The **dataset family is the independent unit** for inference across datasets. Pseudo-replication across checkpoints, seeds or instances is not allowed.

**Global analyses (RQ1, RQ2):**
- **Within-run trajectory association (E1):** for each run, the Spearman correlation across its 29 post-initialisation checkpoints between full-test ROC-AUC and aggregate agreement (the subset mean of an agreement metric for a method pair).
  - The correlation is averaged over seeds within a dataset (Fisher z), then over datasets within a family, giving one value per family.
  - **Summary:** the mean over the 15 families, with a **family-cluster bootstrap** 95% CI (B = 10,000). Robustness check: a sign test across families.
  - Training phases are reported separately: steps up to the primary selection (the "learning" phase) and after it (the "overfitting" phase), since the pilot shows the two regimes differ.
- **Between-model association (E4, E5):** at the primary checkpoints, the association between performance and agreement across independent models within a dataset, aggregated the same way.
- **Robustness across mechanisms (RQ2: E2, E3, E6):** the same estimand per mechanism, compared through the family-level estimates and their CIs. These experiments are designed and approved separately.

**Local analyses (RQ3, E9):**
- **Within model state:** the Spearman correlation between instance-level agreement and |z| (confidence) or (2y − 1)·z (p_true) over the explanation subset. Saturation-aware (E8) and calibration-invariant (E9).
- **Correctness:** the difference in mean agreement between correct and incorrect instances within a model state, stratified by class, with E10 flags. Cells below 30 are excluded from that model state's estimate, and the exclusions are reported.
- **Aggregation:** model state → run → dataset → family, as above.
- **Secondary model:** a mixed-effects model of instance agreement on |z| and correctness, with random effects for family, dataset, run and instance. It is reported as secondary and not used for primary claims.
- **Global–local link (composition vs within-regime change):** a shift-share decomposition of the change in global agreement between two model states (e.g. step 0 → primary selection). The regimes are quantile bins of |z| (5 bins) and correctness: Δ(global) = Σ Δ(share) × agreement + Σ share × Δ(agreement within regime). It is descriptive and associational.

**Inference and multiplicity:**
- Effect sizes with CIs are primary; there are no p-value-only claims.
- A small set of **pre-registered primary analyses**: one agreement metric, one method-pair summary and the RQ1/RQ3 estimands above. These are finalised before agreement is computed.
- All other analyses are secondary, with Benjamini–Hochberg FDR control (q = 0.05) across reported tests.
- Logistic regression results are always reported separately, as the linear reference. Its gradient-based agreement is fixed by construction.

**Alternatives:**
- Pooling all model states in one regression. This treats dependent observations as independent. *Not recommended.*
- A random-effects meta-analysis of per-dataset correlations (DerSimonian–Laird). Similar in spirit, but it relies on asymptotic variances that are fragile with 29 checkpoints. It could be used as a sensitivity analysis.

## E12. Implementation and pilot validation

**Implementation (after approval):**
- **Stage `evaluations`:**
  - parents: the run, the explanation subset (eval set) and the selection;
  - one artifact per (run, eval-set, evaluation configuration);
  - files: `global_metrics.parquet` (checkpoint × {test, subset} × metric × threshold), `instance_quantities.parquet` (checkpoint × test instance), `bootstrap.parquet` (selected and final checkpoints) and `temperature.parquet` (per checkpoint, validation-fitted).
- **Commands:** `farel evaluate --config` and `farel evaluate report`.

**Tests:**
- metrics against scikit-learn;
- DeLong against the bootstrap on synthetic data;
- invariance of ROC-AUC, correctness at 0.5 and within-state ranks under temperature scaling;
- saturation-aware ranks;
- E10 counts;
- no test quantity reaches the `selections` stage;
- determinism.

**Pilot validation:**
- Compute evaluations for the 24 existing pilot and probe runs (no retraining).
- Report test performance descriptively for validation of the implementation: calibration diagnostics, subgroup sufficiency, saturated fractions and costs.
- **Cost:** seconds to minutes for the pilot; the benchmark estimate is reported with the pilot.

## Questions for approval

1. **E1:** test-data access policy (evaluation stage only; benchmark test metrics only after the experiments are authorised)?
2. **E2/E3:** all 30 checkpoints; full test (primary) plus explanation subset?
3. **E4/E5:** ROC-AUC primary; the secondary metrics and calibration diagnostics; DeLong at every checkpoint and a bootstrap (B = 2,000) at the selected and final checkpoints?
4. **E6/E7/E8:** instance quantities including logit-scale counterparts; correctness thresholds; saturation-aware rank analyses without clipping?
5. **E9:** raw probabilities primary; temperature scaling per checkpoint as a sensitivity analysis only?
6. **E10:** subgroup flags at 30, without resampling?
7. **E11:** the analysis structure (family as unit, separate logistic regression, trajectory and between-model estimands, learning and overfitting phases, local within-state rank associations, shift-share decomposition, family-cluster bootstrap, pre-registered primary analyses, FDR for secondary ones)? Primary metric and method choices to be finalised with M5/M6, before agreement is computed?
8. **E12:** implementation and pilot validation as described?
