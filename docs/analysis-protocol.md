# Statistical analysis protocol (SAP), version 2.0: FROZEN

**Status: frozen (2026-12-20). Approved by the project lead.**
- **Supersedes:** version 1.1 (2026-12-17), consolidating it with the M6 decisions ([ADR-014](decisions/014-agreement-and-analysis-plan.md); [M6 proposal, revision 3](proposals/m6-agreement.md); the final decisions R1–R5 and the secondary-testing revision of 2026-12-20).
- **Provenance:** the freeze commit and this file's SHA-256 are recorded in ADR-014 and in `farel.analysis.protocol`. Every `analyses` artifact records the protocol version and hash.
- **Timing of the freeze.** This protocol was finalised:
  - **after** examining the predictive performance of the pilot runs (M3/M4) and the individual-method numerical diagnostics of the pilot attributions (M5; for example zero vectors, ties within a vector, completeness flags);
  - **before** any between-method agreement was computed or inspected.
- **Amendments.** Any later change must be versioned, justified and explicitly approved by the project lead. It is recorded in the revision history below as a dated deviation.

The protocol serves RQ1–RQ3. It makes no causal, confidence-as-correctness or agreement-as-faithfulness claims, and it does not assume that performance and agreement are positively associated.

## 1. Data, units and dependence

- **Benchmark:** benchmark-v6, frozen: 19 datasets in **15 dataset families** (8 empirical, 4 artificial, 3 simulated units).
- **Models:** the MLP (nonlinear; confirmatory analyses) and **logistic regression**, which is always analysed and reported **separately** as the linear reference. For a linear logit, several method pairs agree by construction.
- **Runs:** 5 training seeds per dataset and model (pilot: 3).
- **Model states:** run × checkpoint. Logit target: 30 checkpoints (step 0 plus 29 post-initialisation steps).
- **Instances:** the fixed explanation subset of each dataset (114–500 instances).
- **Dependence hierarchy:** family ⊃ dataset ⊃ model ⊃ run (seed) ⊃ checkpoint ⊃ instance. Observations below the family level are never treated as independent replications.
- **Independent units for inference:** the **15 dataset families** (a design assumption), **weighted equally**.
- **Reporting:** every family-level summary is also reported by origin (empirical, artificial, simulated), empirical-only, and leave-one-family-out.

## 2. Attribution targets

- **Primary:** the positive-class logit, at all 30 checkpoints.
- **Sensitivity:** the positive-class probability (translated representation, ADR-013 amendment 1):
  - at the four labelled checkpoints (primary, minimum validation loss, exact maximum validation ROC-AUC, final);
  - on all 19 datasets, all ten methods;
  - the MLP, plus logistic regression reported separately (ADR-013 amendment 2).
- **Comparison between targets:** on matched checkpoints and instances. Probability-target results are **not** extrapolated to the training trajectory, and they do not address H1.

## 3. Agreement metrics

**Notation.** These are two different kinds of correlation:
- **agreement metrics** compare two attribution vectors of one instance: ρ^attr, τ_b^attr, cos^attr;
- **association estimates** relate performance or prediction quantities to agreement: r_S, r_P, τ_b^assoc.

**Setting.** For a model state, an instance, a target and two of the ten methods (45 unordered pairs), let a, b ∈ ℝ^d be the signed attribution vectors; d is the number of effective features. Features are ranked by magnitude m_j = |a_j|. Signs use the three-valued sign σ ∈ {−1, 0, +1} of the signed values.

| Role | Metric | Definition |
|---|---|---|
| **Primary** | **FA** (Feature Agreement) | \|TF(a, k) ∩ TF(b, k)\| / k |
| Secondary | SA (Sign Agreement) | \|{j ∈ TF(a,k) ∩ TF(b,k) : σ(a_j) = σ(b_j)}\| / k |
| Secondary | RA (Rank Agreement) | \|{j ∈ TF(a,k) ∩ TF(b,k) : R(a,j) = R(b,j)}\| / k |
| Secondary | SRA (Signed Rank Agreement) | both conditions |
| Complementary | Spearman ρ^attr | Pearson correlation of the mid-ranks of \|a\| and \|b\| (all d features) |
| Complementary | Kendall τ_b^attr | τ-b of \|a\| and \|b\| |
| Complementary | signed cosine | a·b / (‖a‖ ‖b‖) |
| Descriptive | FA_adj (Kuncheva index) | (FA − k/d) / (1 − k/d), reported with the chance level k/d |

TF(a, k) is the set of the k features of largest magnitude, and R is the position in the magnitude ordering (Krishna et al., 2024).

**Relations.** SRA ≤ SA ≤ FA and SRA ≤ RA ≤ FA. **SA and RA are not nested.**

**Invariances.** All metrics are symmetric in (a, b), invariant to a positive rescaling of either vector, and invariant to a common sign flip (so the true-class orientation is irrelevant).

**FA_adj** is affine in FA for a fixed (d, k). It is therefore descriptive only, and never tested separately: within-dataset associations are identical to those of FA. Its uniform-selection null ignores structure in feature importance.

### 3.1 Explanation lengths

- **k = 3** is primary: it is the only one of the approved lengths that is non-trivial (k < d) on all 19 datasets.
- **k = 5 and k = 10** are sensitivity analyses. They cover the 5–10 features practitioners report inspecting (Krishna et al., 2024).
- A top-k metric is computed **only when k < d**; otherwise its status is `k_ineligible`.
- **Eligibility:**
  - k = 3: 19 datasets, 15 families;
  - k = 5: 18 datasets, 14 families;
  - k = 10: 14 datasets, 12 families.
- Comparisons between k values add a **matched-dataset analysis** on the 14 datasets eligible for all three values.

### 3.2 Ties: expected agreement under independent random tie-breaking

**Model.**
- **Ties** are exact equalities of |a_j|.
- **Tie-breaking:** independently for a and b, each tie group is ordered by a uniform random permutation. Ties are never resolved by feature index.
- **Positions:** a group G occupies positions s_G, …, s_G + |G| − 1 (1-based).
- **For j ∈ G:**
  - π(j, r) = 1/|G| for r in G's positions, and 0 otherwise;
  - P(j) = Σ_{r ≤ k} π(j, r) = min(|G|, max(0, k − s_G + 1)) / |G|.

**Expected values:**
- E[FA] = (1/k) Σ_j P_a(j) P_b(j)
- E[SA] = (1/k) Σ_j P_a(j) P_b(j) · 1[σ(a_j) = σ(b_j)]
- E[RA] = (1/k) Σ_j Σ_{r=1}^{k} π_a(j, r) π_b(j, r)
- E[SRA] = (1/k) Σ_j Σ_{r=1}^{k} π_a(j, r) π_b(j, r) · 1[σ(a_j) = σ(b_j)]

**Properties:**
- These are computed analytically, without sampling.
- Without ties they reduce exactly to the definitions above.
- They are validated against exhaustive enumeration of tie orderings.
- Identical explanations with ambiguous rankings can receive less than 1. For example, (3, 2, 2, 1) against itself with k = 2 gives E[FA] = 0.75.

**Zero convention (primary):** the three-valued sign, so 0 matches only 0.

**Sensitivity versions SA⁰ and SRA⁰:** zero–zero matches receive no credit. The indicator 1[σ(a_j) = σ(b_j)] is replaced by 1[σ(a_j) = σ(b_j) ≠ 0].

**Tie diagnostics, stored per vector and k:**
- the size of the tie group at position k;
- whether that group crosses the boundary;
- the relative gap (m_(k) − m_(k+1)) / max|a|.

### 3.3 Degenerate vectors

**Statuses.** Mutually exclusive, assigned in order:
1. `non_finite`: any NaN or ±∞;
2. `all_zero`;
3. `constant_nonzero`: all signed values equal and non-zero;
4. `constant_magnitude`: all |a_j| equal and non-zero, with differing signs;
5. `valid`: every other vector.

**Consequences:**
- **Ranking-based metrics** (FA, SA, RA, SRA, SA⁰, SRA⁰, Spearman, Kendall) are undefined unless both vectors are `valid`.
- **Signed cosine** is undefined for a zero norm or a non-finite vector.
- **Undefined values** are NaN with a status, **never replaced by 0, 1 or −1**.
- **Valid vectors with some zeros** are retained under §3.2.
- **Non-finite vectors** are flagged and investigated.

**Per-vector diagnostics**, kept independently of agreement eligibility:
- `vector_status`;
- `n_features`, `n_zero`, `zero_fraction`;
- `n_unique_values`, `n_unique_magnitudes`;
- `l1_norm`, `l2_norm`, `max_abs`, `magnitude_range`;
- `numerical_flags` (bitmask);
- `attribution_target`;
- the tie diagnostics.

**Degenerate-vector reports:**
- **Content:** counts and percentages, with denominators.
- **Grouped by:** method, dataset, model, seed, checkpoint, regime, target, |z| bin (edges 0, 1, 2, 5, 10, 36.74, 745, ∞), correctness, true class and predicted class.
- **Three views:** observations, unique instances affected at least once, and per-method frequency.
- Degenerate vectors are not interpreted as method failures.

## 4. Aggregation of agreement

1. **Pairs.** All 45 pair scores are stored. Exclusions act only at aggregation.
2. **Instance agreement:** the arithmetic mean over the 45 pairs.
   - **Primary, complete case:** all 45 pairs must be defined for the metric and k.
   - **Sensitivity, available pairs:** the mean over the defined pairs (≥ 1), with the number and identities of the valid and invalid pairs stored.
3. **Model-state (global) agreement:** the arithmetic mean over eligible instances.
   - It requires **≥ 30 eligible instances**; otherwise its status is `undefined: n_instances < 30`.
   - Always stored: the original subset size, the eligible count, the excluded count and the coverage percentage.
   - No other coverage-based threshold is applied.
4. **Additional aggregations:**
   - individual pairs;
   - the 8 within-family pairs and the 37 between-family pairs;
   - the 4 within-family and 6 between-family combinations;
   - **family-balanced** (each of the 10 family combinations weighted equally);
   - leave-one-method-out.

   **Method families** (ADR-013):
   - gradient sensitivity: Saliency, SmoothGrad;
   - reference-based contribution: Input × Gradient, IG, DeepLIFT;
   - Shapley estimators: GradientSHAP, DeepSHAP, KernelSHAP;
   - other model-agnostic methods: Feature Ablation, LIME.

   The taxonomy is operational, not a grouping by the quantity estimated. Under family balancing, methods of two-member families have weight 0.125 and those of three-member families 0.083.
5. **Numerical-flag sensitivity.**
   - **Policy:** complete case.
   - **Exclusion unit:** an **instance-checkpoint** whose ten vectors carry any M5 numerical flag (IG residual completeness; DeepLIFT, DeepSHAP and KernelSHAP completeness). A float64-check failure excludes the whole model state.
   - **Kept:** the unaffected checkpoints and all pair scores.
   - **Not flags:** the GradientSHAP expected-completeness gap, and LIME's R² (no R² threshold).
   - **Primary analysis:** flagged vectors are retained.
6. **Matched-instance sensitivity.**
   - **Matched set:** for each run and each analysis comparing a checkpoint set C, M = ∩_{c ∈ C} E_c, where E_c is the set of complete-case eligible instances at c. Every checkpoint is recomputed over M.
   - **C by analysis:** H1, the 29 post-initialisation checkpoints; a regime, its checkpoints; the initialisation-included analysis, all 30; the target comparison, both targets at the same labelled checkpoint.
   - **Minimum:** if |M| < 30, the status is `undefined: matched set too small`.

## 5. Predictive performance and instance quantities (unchanged from v1.1)

**Global performance:**
- **Primary:** ROC-AUC on the full test partition.
- **Matched-sample sensitivity:** ROC-AUC on the explanation subset.
- Secondary metrics and their uncertainty are as in v1.1 (DeLong; the duplicate-group stratified bootstrap at the labelled checkpoints; paired resampling).

**Instance quantities:**
- z, |z| (confidence), (2y − 1)·z (true-class logit; the same ranking as p_true);
- p1, confidence and p_true;
- correctness at 0.5 (sensitivity thresholds: the validation balanced-accuracy threshold and the training prior);
- temperature-scaled probabilities (sensitivity).

Rank analyses use the logit-scale quantities, and logits are never clipped.

**Dependence between the quantities:**
- correctness is the sign of (2y − 1)·z;
- (2y − 1)·z = |z| for correct predictions and −|z| for incorrect ones;
- p_true and correctness are never entered together as independent predictors.

**Training regimes** (validation-defined):
- *initial*: step 0;
- *early*: steps 1 to the primary checkpoint;
- *late*: after the primary checkpoint.

"Late" does not imply overfitting.

## 6. Estimands

### 6.1 Global, within-model (E1; H1)

**Per run:**
- **r_S** between full-test ROC-AUC and model-state agreement, across the **29 post-initialisation checkpoints**. It needs ≥ 10 eligible checkpoints, and neither series may be constant.
- **Complementary:** r_P and τ_b^assoc.
- **Sensitivity analyses:**
  - initialisation included (30 checkpoints);
  - explanation-subset ROC-AUC;
  - first differences (≥ 10 consecutive-eligible differences).
- **Regimes:** early and late, each needing ≥ 5 eligible checkpoints.
- **Partial r_S controlling for training step:** undefined, with status `undefined: control collinear`, when the control correlation is ±1.

**Interpretation.** H1 is a **within-training association**:
- co-trending of performance and agreement with training can by itself produce it;
- checkpoints are serially dependent and unequally spaced (log schedule);
- checkpoint-level p-values are never used as inferential evidence.

### 6.2 Global, between-model (E2–E5; H2)

**Infrastructure only.** The designs are approved separately.
- **E4 (H2):**
  - **primary:** within each dataset, the r_S across nonlinear configurations between configuration-level mean performance and agreement (means across seeds), with ≥ 10 configurations;
  - **complementary:** the variation across seeds within a configuration, and across all independently trained nonlinear models.
- **E2 and E3:** condition-level estimates across seeds, preserving the pairing of seeds.
- **E5:** matching on validation performance.

### 6.3 Local (E9; H3a, H3b)

**Model states:** the primary validation-selected checkpoint of each run (primary); the other checkpoints for sensitivity and training-dynamics analyses.

**Outcome:** instance agreement (FA@3, complete case).

**Primary estimator (H3a: |z|; H3b: (2y − 1)·z):**
- the **class-size-weighted mean of the within-class r_S**, (n₀ r₀ + n₁ r₁)/(n₀ + n₁);
- **both** class correlations must be defined: each class needs ≥ 10 instances, with neither variable constant within it;
- individual class results and reasons are preserved.

**Complementary:** the unadjusted pooled r_S, and the equal-weighted mean (r₀ + r₁)/2 (both classes required).

**Secondary analyses:**
- **Positive-class probability:** r_S with z, **unadjusted** (pooled within the model state; ≥ 10).
  - Its class-specific correlations equal H3b's up to sign (identical in class 1, negated in class 0).
  - Pooled or weighted aggregates can differ from H3b, because they include between-class differences.
- **Correct versus incorrect:**
  - the difference (correct − incorrect) in mean agreement is computed **within each eligible class**; a class is eligible with ≥ 30 correct and ≥ 30 incorrect instances;
  - the classes are then combined by a class-size-weighted mean;
  - the estimate records its class coverage: `both`, `positive_only`, `negative_only` or `neither` (undefined);
  - **sensitivity:** requiring both classes.

**Complementary:**
- the median difference and Cliff's δ (same eligibility);
- class-stratified results;
- descriptive summaries by probability bin;
- calibration (temperature-scaling) sensitivity, only for summaries pooled or binned on probability values across model states.

**Supplementary, descriptive:** confidence-band comparisons.
- **Scope:** within each eligible class (≥ 30/≥ 30).
- **Bands:** quintile bands of that class's |z|.
- **Per band:** n_correct, n_incorrect, and the mean and median agreement of each group, with their difference.
- **Overlap:** the shared |z| range, and the share of each group in bands containing both groups.
- **Summary:** the mean of the band differences, weighted by incorrect count.
- **Coverage** is reported, and **no test** is run.
- The explanation subset is not enlarged, and the criteria are not relaxed.

Repeated observations are never pooled across checkpoints, seeds or datasets.

## 7. Hierarchical aggregation of estimates

**Order:** run → dataset → family → across families.

**At each level:**
- **primary: the arithmetic mean** of the defined lower-level estimates;
- **complementary:** the median;
- **sensitivity:** the Fisher-z mean, z = artanh(r) with |r| clipped at 1 − 10⁻⁶ (|z| ≤ 7.25).

**Stored at every level:**
- planned, eligible and excluded counts;
- the coverage percentage;
- exclusion reasons;
- the numbers of perfect (|r| = 1, before clipping) and undefined correlations.

**Partially defined units:**
- a dataset estimate averages its **defined runs**;
- a family estimate averages its **defined datasets**.

**Complete-run sensitivity:** restricted to the datasets in which **all planned training seeds** are eligible.

## 8. Inference across families

**Reported for each applicable analysis:**
- the mean and median family-level effects;
- the SD and IQR;
- the number and percentage of positive, negative and exactly-zero effects;
- the eligible and ineligible datasets and families, with reasons;
- leave-one-family-out estimates;
- results by origin;
- empirical-only results.

**Exact two-sided sign test** (directional consistency):
- **H0:** P(family effect > 0) = ½. It assumes only independent families.
- **Requires ≥ 6 defined non-zero family effects.** Exact zeros are excluded from the test and counted separately.
- **The minimum attainable p**, 2·(½)ⁿ, is always reported.

**Family bootstrap interval** (95%; percentile):
- 10,000 resamples of whole families;
- for the mean and the median;
- requires **≥ 6 defined family estimates**, including defined zero effects.

**Exact sign-flip test** (complementary sensitivity analysis, for the confirmatory hypotheses):
- **Statistic:** the mean of the non-zero family effects, compared with its distribution over all 2ⁿ sign assignments.
- **Assumption:** independent family effects, each symmetric about 0 under H0 (sign-flip invariance).
- **Minimum:** ≥ 6 non-zero effects.
- It tests the mean rather than the direction, is more sensitive to one large family, and depends on symmetry.

**When inference is unavailable:** the status is `untestable` (sign test) or no interval, and **descriptive estimates are always reported**.

**Limitations.**
- With few families, percentile bootstrap intervals can under-cover and are discrete.
- The sign test is discrete: with 15 families, the first Holm step (α/4) needs at least 13 in one direction, and fewer than 6 families can never reach p < 0.05.
- The sign test and the bootstrap address different estimands (direction versus mean).

## 9. Hypotheses and multiple testing

### 9.1 Confirmatory hypotheses

Directional research expectations, tested **two-sided**:

| | Hypothesis | Estimand (§6) |
|---|---|---|
| **H1** | Higher predictive performance during training is associated with greater attribution agreement. | r_S(full-test ROC-AUC, model-state agreement), 29 post-initialisation checkpoints, per run |
| **H2** | Independently trained nonlinear configurations with higher predictive performance exhibit greater agreement. | the E4 between-configuration r_S per dataset |
| **H3a** | Predictions with greater confidence exhibit greater agreement. | the class-size-weighted within-class r_S(agreement, \|z\|), primary checkpoint |
| **H3b** | Predictions with greater true-class probability exhibit greater agreement. | the class-size-weighted within-class r_S(agreement, (2y − 1)·z), primary checkpoint |

**Common settings:**
- FA at k = 3;
- the positive-class logit;
- the mean over the 45 pairs;
- complete case;
- MLP;
- arithmetic hierarchical averaging;
- the exact sign test across the 15 families.

**Holm correction** across H1, H2, H3a and H3b, α = 0.05.

### 9.2 Untestable hypotheses and interim results

- **Placeholder.** When a hypothesis is untestable (for example fewer than 6 non-zero family effects), or H2 is pending until E4 is evaluated, **p = 1 is used only as a computational placeholder** inside the correction procedure.
- **Preserved:**
  - the original p-value (undefined);
  - test eligibility;
  - the reason for ineligibility;
  - the placeholder used.
- **Interpretation.** Such hypotheses are reported as **untestable or pending**, never as evidence of no association.
- **Validity.** Holm-adjusted p-values are non-decreasing in every raw p-value, so interim adjusted p-values (with H2 pending) are upper bounds on the final ones, and interim rejections remain valid. The final adjustment is recomputed when H2 is available; both are reported.
- **If E4 is never executed**, H2 remains "not evaluated" and m stays 4.

### 9.3 Secondary hypothesis families

**Procedure:**
- the exact sign test across families (≥ 6 non-zero effects);
- **Benjamini–Yekutieli at q = 0.05** within each family;
- **Benjamini–Hochberg** as a complementary sensitivity analysis.

BY is primary because the relations among FA, SA, RA and SRA do not by themselves establish the positive-dependence (PRDS) condition that BH requires. In particular, SA and RA are not nested, and the tests are two-sided.

The p = 1 placeholder rule of §9.2 applies.

| Family | Tests | m |
|---|---|---|
| S1a | H1 with SA@3, RA@3, SRA@3 | 3 |
| S1b | H1 in the early regime; in the late regime; partial r_S controlling for step (FA@3) | 3 |
| S2 | H2 with SA@3, RA@3, SRA@3 (evaluated with E4) | 3 |
| S3a | H3a with SA@3, RA@3, SRA@3 | 3 |
| S3b | H3b with SA@3, RA@3, SRA@3 | 3 |
| S4 | positive-class logit (unadjusted); correct − incorrect mean difference (class-combined) | 2 |

The hypothesis families of E2, E3 and E5 are defined with their designs.

### 9.4 Analysis classes

| Class | Analyses | Inference |
|---|---|---|
| **Confirmatory** | H1, H2, H3a, H3b | sign test; Holm m = 4 |
| **Secondary** | S1a, S1b, S2, S3a, S3b, S4 | sign test; BY (BH sensitivity) |
| **Complementary** | Spearman, Kendall and cosine agreement; r_P and τ_b^assoc for H1; medians; FA_adj and k/d; unadjusted pooled and equal-weighted RQ3 estimates; median difference and Cliff's δ; the sign-flip test; bootstrap intervals | effect sizes and intervals; no additional tests |
| **Sensitivity** | k = 5 and 10 (and the matched-dataset analysis); SA⁰, SRA⁰; available pairs; numerical-flag exclusion; matched instances; complete runs; initialisation included; subset ROC-AUC; first differences; Fisher-z averaging; the minimum-validation-loss and other labelled checkpoints for RQ3; the probability target (H3a and H3b at the primary checkpoint; global agreement at matched labelled checkpoints; not H1); correctness with both classes required; temperature scaling (binned summaries); empirical-only; leave-one-family-out; by origin | changes in effect size, direction, consistency and coverage; no new significance claims |
| **Supplementary (descriptive)** | confidence-band comparisons | none |
| **Descriptive and heterogeneity** | per pair; family combinations; family-balanced; leave-one-method-out; degenerate-vector, coverage, missingness and flag reports; LIME R² | none |
| **Exploratory** (labelled) | logistic regression (all estimands, including the probability target); mixed-effects models and the shift-share decomposition (deferred); anything not listed here | none confirmatory |

Instances, checkpoints, seeds and method pairs are never treated as independent dataset-level replications.

## 10. Minimum sample requirements

| Estimator | Requirement | Otherwise |
|---|---|---|
| Top-k metric (pair) | k < d; both vectors `valid` | `k_ineligible` or `undefined: degenerate_*` |
| Spearman, Kendall (pair) | both vectors `valid` | `undefined: degenerate_*` |
| Cosine (pair) | both vectors finite with non-zero norm | `undefined: zero_norm` / `non_finite` |
| Instance agreement | complete case: 45 defined pairs; available pairs: ≥ 1 | `incomplete` / `undefined: no pair` |
| Model-state agreement | ≥ 30 eligible instances | `undefined: n_instances < 30` |
| Trajectory r_S, r_P, τ_b (29 checkpoints) | ≥ 10 eligible checkpoints; neither series constant | `undefined: n < 10` / `constant input` |
| Regime r_S | ≥ 5 eligible checkpoints | `undefined: n < 5` |
| Partial r_S | as above, and the control correlation ≠ ±1 | `undefined: control collinear` |
| First-difference r_S | ≥ 10 differences | `undefined: n < 10` |
| H3a, H3b (weighted and equal-weighted) | each class ≥ 10 and non-constant; both classes defined | `undefined: class c (reason)` |
| Pooled r_S (H3a, H3b, positive class) | ≥ 10, non-constant | `undefined` |
| Correct − incorrect (difference, median, Cliff's δ) | per class ≥ 30 correct and ≥ 30 incorrect; at least one eligible class (both classes in the sensitivity analysis) | `insufficient` / class coverage recorded |
| Confidence bands | eligible class | not reported |
| H2 (E4) | ≥ 10 configurations per dataset | `undefined: n < 10` |
| Dataset and family estimates | ≥ 1 defined lower-level estimate (counts stored) | `undefined` |
| Sign test, sign-flip test | ≥ 6 defined non-zero family effects | `untestable` (descriptive kept) |
| Bootstrap interval | ≥ 6 defined family estimates (zeros included) | not reported |

## 11. Undefined quantities

- Every undefined quantity is NaN with a status, and is **never** imputed.
- Aggregation ignores undefined values but stores their counts and reasons.
- Ineligibility is decided by the rules above, never by outcome.

## 12. Implementation and provenance

- **Packages:** `farel.agreement` (stages `vector_diagnostics` and `agreements`) and `farel.analysis` (aggregation, estimands, inference, stage `analyses`).
- **Recorded in every `analyses` artifact:** this protocol's version and SHA-256 (`farel.analysis.protocol`).
- **Test-partition quantities** come only from the `evaluations` stage.
- **Pilot results** are implementation validation and preliminary description, never confirmatory findings. They are not used to modify this protocol.

## References

- Krishna, S., Han, T., et al. (2024). The disagreement problem in explainable machine learning: a practitioner's perspective. *TMLR*.
- Kuncheva, L. I. (2007). A stability index for feature selection. *IASTED AIA*.
- Holm (1979); Benjamini & Hochberg (1995); Benjamini & Yekutieli (2001); Cliff (1993).

## Revision history

| Version | Date | Change |
|---|---|---|
| 1 | 2026-12-17 | Structure approved with M4 (ADR-012) |
| 1.1 | 2026-12-17 | Final M4 decisions (ADR-012 amendment): RQ3 priorities, pooling within model states accounting for the true class, ≥ 30 rule for class-stratified correct-vs-incorrect comparisons, no naive pooling |
| **2.0** | **2026-12-20** | **Frozen.** M6 decisions (ADR-014): agreement metrics, fixed k, ties, degenerate vectors, aggregation, estimands, hypotheses H1, H2, H3a, H3b, inference, multiple testing, minimum sizes. **Deviation from v1.1:** arithmetic instead of Fisher-z hierarchical averaging (Fisher z retained as a sensitivity analysis). Finalised after examining predictive performance and individual-method numerical diagnostics, before any between-method agreement was computed. |
