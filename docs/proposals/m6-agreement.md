# M6 proposal: attribution agreement and the statistical analysis plan (revision 2)

**Status: revision 2, for approval (2026-12-20).** It incorporates the project lead's M6 decisions of 2026-12-19, which supersede the conflicting recommendations of revision 1 (commit `c233ca3`). **Nothing here is implemented, and no between-method agreement has been computed** on pilot or benchmark artifacts. M6 implementation, M7, M8 and the benchmark experiments each require the project lead's authorisation.

**Structure:**
- **Part I** documents each decision. Every item is marked:
  - **[A]**: decided by the project lead; the text adds implementation detail only;
  - **[C]**: a review note, giving a weakness, inconsistency or implication with evidence. It does not change an [A] item;
  - **[D]**: an open decision for the project lead, with alternatives and a recommendation.
- **Part II** is the consolidated **statistical analysis plan (SAP) v2.0, draft**. On approval it becomes version 2.0 of [analysis-protocol.md](../analysis-protocol.md). It is frozen, and its SHA-256 recorded in every analysis artifact, **before the first between-method agreement result is examined**.

**Fixed constraints:**
- RQ1–RQ3 only (ADR-006).
- benchmark-v6, M3, M4 and M5 (ADR-011, ADR-012, ADR-013 with amendments 1–2) are unchanged.
- No feature-level, meta-feature, model-complexity, faithfulness or robustness analyses.
- No causal, confidence-as-correctness or agreement-as-quality claims.
- No assumption that performance and agreement are positively associated.

## Changes from revision 1

| Item | Revision 1 (recommendation) | Revision 2 (project lead's decision) |
|---|---|---|
| Primary agreement metric | Spearman of \|a\| | **Feature Agreement (FA) at k = 3** |
| Secondary metrics | signed Spearman, sign share, FA/RA/SA/SRA, cosine | **SA, RA, SRA** (secondary); **Spearman, Kendall τ-b, signed cosine** (complementary) |
| k | proportional, k_d = min(d − 1, max(3, ⌈0.1d⌉)) | **fixed: k = 3** primary; **5 and 10** sensitivity; only when k < d |
| Degenerate vectors | NaN with pair status | **five vector categories**; full per-vector diagnostics |
| Missing agreement | mean over defined pairs | **complete case** (primary); available pairs (sensitivity) |
| Chance adjustment | none | **FA_adj (Kuncheva index)**, descriptive |
| Confirmatory hypotheses | H1–H3 (three) | **H1, H2, H3a, H3b** (four; H2 evaluated with E4) |
| Primary family-level test | exact sign-flip test | **exact two-sided sign test**; sign-flip as a complementary sensitivity analysis |
| Multiple testing | Holm over three | **Holm over four**, with interim and final handling |

## Part I: decisions, review notes and open items

### 1. Agreement metrics [A]

**Notation.** These are two different kinds of correlation:
- **agreement metrics** compare two attribution vectors of one instance: ρ^attr (Spearman), τ^attr (Kendall τ-b), cos^attr;
- **association estimates** relate performance or prediction quantities to agreement: r_S, r_P, τ_b^assoc.

Code, tables and figures use the prefixes `agree_` and `assoc_` respectively.

**Definitions.** For one model state s, instance i and attribution target, let a, b ∈ ℝ^d be the stored signed attribution vectors of two methods. d is the number of effective (prepared) features. Features are **ranked by magnitude** m_j = |a_j|, and **signs are taken from the signed values**.

- **FA** (primary; Krishna et al., 2024): FA = |TF(a, k) ∩ TF(b, k)| / k, where TF(a, k) is the set of the k features of largest |a_j|.
- **RA** (secondary): |{j ∈ TF(a, k) ∩ TF(b, k) : R(a, j) = R(b, j)}| / k, where R is the position in the magnitude ordering.
- **SA** (secondary): |{j ∈ TF(a, k) ∩ TF(b, k) : sgn a_j = sgn b_j}| / k.
- **SRA** (secondary): both conditions, sign and rank.
- **Spearman ρ^attr** (complementary): the Pearson correlation of the mid-ranks of |a| and |b|, over all d features.
- **Kendall τ_b^attr** (complementary): on |a| and |b|. It is computed exactly as Σ_{i<j} s^a_ij s^b_ij / √(Σ (s^a_ij)² · Σ (s^b_ij)²), with s_ij = sgn(m_i − m_j). This is the standard τ-b (ties contribute 0 to the numerator and are removed from the denominators). It is tested against `scipy.stats.kendalltau`.
- **Signed cosine** (complementary): a·b / (‖a‖ ‖b‖).

**Properties**, each with an automated test:
- FA, SA, RA, SRA ∈ [0, 1], with SRA ≤ RA ≤ FA and SRA ≤ SA ≤ FA;
- ρ^attr, τ^attr, cos^attr ∈ [−1, 1];
- every metric is symmetric in (a, b);
- every metric is invariant to a positive rescaling of either vector;
- every metric is invariant to a common sign flip of both vectors. This makes the true-class orientation (2y − 1)·a irrelevant.

### 2. Top-k selection [A] + [C]

**Decision:**
- fixed explanation lengths: **k = 3** (primary), **k = 5** and **k = 10** (sensitivity);
- no proportional k;
- a top-k metric is computed only when **k < d**. Otherwise the status is `k_ineligible`. At k = d, FA = 1 trivially.

**Eligibility in benchmark-v6** (d ranges from 5 to 500):

| k | Eligible datasets | Families | Ineligible |
|---|---|---|---|
| 3 | 19 | 15 | none |
| 5 | 18 | 14 | phoneme (d = 5) |
| 10 | 14 | 12 | phoneme (5), Rice (7), Raisin (7), HTRU2 (8), MagicTelescope (10); the Koklu family stays through Pumpkin Seeds (12) |

**Comparisons between k values** also use a **matched-dataset analysis** on the 14 datasets (12 families) eligible for all three values. Eligibility and the reasons for ineligibility are stored.

**Motivation.**
- Users typically inspect a small number of the most influential features.
- In Krishna et al.'s (2024) interviews, practitioners said they "typically look at the top 5 to 10 features", and called the top features the most critical information.
- Previous work uses fixed explanation lengths:
  - Krishna et al. report k = 5 of 7 features for COMPAS and k ∈ {3, 7, 11} for text; they also vary k, including as a percentage (25–100%) of the features;
  - Slack et al. (2020) report how often a feature appears in the top 3;
  - Rajbahadur et al. (2022) measure top-k overlap with k ∈ {1, 3}.
- **No claim is made about how often these values are used across the literature;** no systematic review supports such a claim.

**[C1] k = 3 is below the 5–10 that practitioners reported.** It remains defensible:
- it is the only value eligible for all 19 datasets and 15 families;
- k = 5 and k = 10 cover the range practitioners reported.

**[C2] FA@3 is coarse at small d, and its chance level depends on d.**
- At d = 5, two top-3 sets must share at least one feature, so FA ∈ {1/3, 2/3, 1}, and the chance level is 0.6.
- At d = 500, the chance level is 0.006.
- FA **levels** are therefore not comparable across datasets; cross-dataset level comparisons use FA_adj (§8).
- The confirmatory **association** estimates are computed within datasets and are unaffected.
- The coarse instance-level values produce ties among instances. These are handled by mid-ranks in the association estimates.

### 3. Pairwise agreement, families and aggregation [A] + [C]

**Stored:** all **45 unique pairs** for every (model state, instance, target, metric, k). Every individual pairwise score is kept, so later analyses need no recomputation.

**Primary aggregation:**
1. the arithmetic mean over the 45 pairs, per instance;
2. the arithmetic mean over eligible instances, per model state (the global agreement).

**Additional analyses:**
- individual pairs;
- the 8 within-family pairs and the 37 between-family pairs;
- the 4 within-family and 6 between-family combinations;
- **family-balanced** aggregation (equal weight for each of the 10 unordered family combinations);
- leave-one-method-out (10 means over 36 pairs each).

**Families** (ADR-013, unchanged):

| Family | Methods | Within-family pairs |
|---|---|---|
| Gradient sensitivity | Saliency, SmoothGrad | 1 |
| Reference-based contribution | Input × Gradient, Integrated Gradients, DeepLIFT | 3 |
| Shapley estimators | GradientSHAP, DeepSHAP, KernelSHAP | 3 |
| Other model-agnostic methods | Feature Ablation, LIME | 1 |

Between-family combinations: 6 + 6 + 4 + 9 + 6 + 6 = 37 pairs.

**[C3] Effective weights.**
- Under the 45-pair mean, each method appears in 9 pairs and has weight 0.10.
- Under the family-balanced mean, each cell gets 1/10, split over its pairs:
  - methods in the two-member families (Saliency, SmoothGrad, Feature Ablation, LIME) get weight **0.125**;
  - methods in the three-member families get **0.083**;
  - the single within-family pairs, Saliency–SmoothGrad and Feature Ablation–LIME, each carry **10%** of the weight, against 2.2% under the 45-pair mean.

  The family-balanced result is therefore sensitive to those two pairs. This is reported with the result.

**[C4] The taxonomy is operational.** It groups methods by mechanism (gradient, reference or background, perturbation), not by the quantity estimated. The mathematical relations (M5 proposal §A13) are documented with the results:
- **Slope estimators:** Saliency and SmoothGrad estimate ∂z/∂x. LIME's local linear coefficients also estimate a slope, although LIME is in the "other" family.
- **Contributions relative to a reference point** (reference 0 = the training mean in standardised space): Input × Gradient, IG, DeepLIFT and Feature Ablation. For a linear logit all four equal w_j·x_j.
- **Contributions relative to the background distribution:** GradientSHAP, DeepSHAP, KernelSHAP. For a linear logit all three equal w_j·(x_j − mean of the background); the background mean is ≈ 0, so they nearly coincide with the reference-point group.
- **Consequence:** some between-family pairs (for example IG–KernelSHAP, Saliency–LIME) are mathematically closer than the within-family pair Feature Ablation–LIME. Within- versus between-family contrasts must not be read as contrasts of mathematical similarity.
- No additional grouping is introduced; the approved four families are kept.

### 4. Tie handling [A] (derivations)

**Detection:** exact equality of |a_j| (primary). Ties are never resolved by feature index.

**Expected agreement under independent, uniform random tie-breaking.** Sort the magnitudes in descending order. A tie group G occupies positions s_G, …, e_G (1-based). For a feature j in G:
- **rank probability:** π(j, r) = 1/|G| for r ∈ {s_G, …, e_G}, and 0 otherwise;
- **inclusion probability:** P(j) = Σ_{r ≤ k} π(j, r) = clip(k − s_G + 1, 0, |G|) / |G|.

Because the tie-breaks of a and b are independent, linearity of expectation gives:
- E[FA] = (1/k) Σ_j P_a(j) · P_b(j)  (the expression approved by the project lead);
- E[SA] = (1/k) Σ_j P_a(j) · P_b(j) · 1[sgn a_j = sgn b_j];
- E[RA] = (1/k) Σ_j Σ_{r=1}^{k} π_a(j, r) · π_b(j, r);
- E[SRA] = (1/k) Σ_j Σ_{r=1}^{k} π_a(j, r) · π_b(j, r) · 1[sgn a_j = sgn b_j].

**Derivation.** Each metric is (1/k) times a sum, over features, of indicator events:
- FA: j is in both top-k sets;
- RA: j has the same rank r ≤ k in both;
- SA and SRA: the same events, plus the sign condition, which is fixed by the values.

The expectation of each indicator is a product of marginals, because the tie-breaks are independent. Only the marginals P and π are needed; the dependence between features within one vector does not matter. Without ties, P and π are 0/1, and the formulas reduce to Krishna et al.'s definitions.

**Computation:** analytic, with no random sampling. For the 10 methods of an instance, the vectors P (d) and π (d × k) give all 45 pairs with matrix products.

**Validation:** on small synthetic vectors, the analytic values are compared with exhaustive enumeration of every tie-breaking permutation (∏_G |G|! per vector, both vectors enumerated).

**Consequence (documented).** Identical explanations with ambiguous rankings can receive expected agreement below 1. For example, a = b = (3, 2, 2, 1) with k = 2 gives E[FA] = (1 + ¼ + ¼)/2 = **0.75**, and E[RA] = 0.75 as well. This follows from the approved independent tie-breaking, not from an error.

**Rank correlations.** Spearman uses mid-ranks; Kendall uses τ-b (§1). Both are the standard tie-aware definitions.

**Tie diagnostics, stored per vector and per k:**
- the size of the tie group containing position k;
- whether that group crosses the top-k boundary;
- the relative gap (m_(k) − m_(k+1)) / max|a|.

These support alternative near-tie thresholds in future work without recomputation.

**[D2] The sign of an individual zero attribution** in SA and SRA:

| Option | Rule | Assessment |
|---|---|---|
| **(a) Three-valued sign (recommended)** | sgn ∈ {−1, 0, +1}; 0 matches only 0 | The standard sign function. Symmetric, and keeps SA ≤ FA. Two methods that both attribute exactly zero agree that the feature has no attributed effect. |
| (b) A zero never matches | 0 counts as a sign disagreement, even against 0 | Conservative. But two identical vectors then get SA < FA, which is hard to justify. |
| (c) A zero matches any sign | 0 is a wildcard | Inflates SA. Absence of effect is treated as agreement with either direction. |

- **Practical relevance:** a zero can enter a top-k set only if fewer than k features of that vector are non-zero, because zeros sit at the bottom of the magnitude ordering.
- **Pilot evidence** (per-vector, no comparison between methods):
  - exact zeros in the logit target occur only as one zero per vector, for GradientSHAP, DeepSHAP and KernelSHAP, on spambase and qsar-biodeg;
  - no logit vector has fewer than 3 non-zero features;
  - so convention (a), (b) or (c) changes no pilot top-k value at k = 3. It matters only for near-degenerate vectors.

### 5. Degenerate attribution vectors [A] + [C]

**Categories.** These are mutually exclusive, assigned in this order:

| Status | Definition |
|---|---|
| `non_finite` | at least one NaN or ±∞ |
| `all_zero` | every a_j = 0 |
| `constant_nonzero` | every a_j equal and non-zero |
| `constant_magnitude` | every \|a_j\| equal and non-zero, with differing signs |
| `valid` | every other finite vector, including vectors with some zeros |

**Consequences:**
- **Ranking-based metrics** (FA, SA, RA, SRA, Spearman, Kendall) are **undefined** whenever either vector is not `valid`.
- **Signed cosine** is undefined when either vector has zero norm or is `non_finite`. It stays defined for `constant_nonzero` and `constant_magnitude` vectors.
- **Undefined values** are stored as NaN with a pair status, and are **never** replaced by 0, 1 or −1.
- **`non_finite` vectors** are flagged and investigated. None occurred in M5.
- **Valid vectors with some zero values** are retained under the tie protocol (§4).

**[C5] A boundary effect.**
- A `constant_magnitude` vector is undefined.
- A valid vector in which all but one feature are tied is defined, and its expected FA is close to the chance level k/d.

The stored diagnostics (number of distinct magnitudes, magnitude range) allow alternative thresholds in future research without recomputing attributions.

**[C6] Structural zeros are not failures.**
- In the pilot, features that are constant in the 100-instance background (`word_freq_3d` in spambase, `V19` in qsar-biodeg) receive exactly zero from all three background-based Shapley estimators, whenever the instance takes the background value.
- This follows from the estimators' definitions, not from numerics.
- Sparse benchmark datasets (for example Santander, d = 200) may have several such features per vector. The diagnostics will quantify this, and these zeros enter Spearman and Kendall as ties.

**Per-vector diagnostics, stored for every (run, checkpoint, instance, method, target):**
- `vector_status`;
- `n_features`, `n_zero`, `zero_fraction`;
- `n_unique_values`, `n_unique_magnitudes`;
- `l1_norm`, `l2_norm`, `max_abs`, `magnitude_range`;
- `numerical_flags`, a bitmask of the M5 flags (IG completeness; DeepLIFT, DeepSHAP and KernelSHAP completeness; float64 check);
- `attribution_target`;
- the tie diagnostics of §4.

Dataset, split, model, seed and run are taken from the run metadata through the parent attribution artifact, so M4 and M5 data are not duplicated. These diagnostics are kept whether or not a vector is eligible for agreement.

**Degenerate-vector reports.**
- **Counts and percentages** of every category, by:
  - method, dataset, model, seed, checkpoint and regime;
  - attribution target;
  - prediction confidence, in |z| bins with fixed edges 0, 1, 2, 5, 10, 36.74 and 745;
  - correctness at 0.5, true class and predicted class.
- **Three views:**
  - instance-checkpoint observations affected;
  - unique instances affected at least once during training;
  - the frequency per method.
- **Denominators** are always reported.
- Degenerate vectors are not interpreted as method failures. These descriptive diagnostics do not introduce a feature-level analysis.

### 6. Missing agreement and coverage [A] + [D]

**Policies:**
- **primary: complete case.** An instance contributes to a metric only if all 45 pairs are defined for that metric (and k).
- **sensitivity: available pairs.** The mean over the defined pairs, storing the number and identities of the valid and invalid pairs.

**Quantified:**
- eligible instance counts and percentages;
- missingness by method and by pair;
- coverage by checkpoint, by |z| bin and by target;
- the difference in mean agreement between the policies;
- the difference in the performance–agreement association estimates between the policies.

All observations, exclusion reasons and eligibility flags are kept.

**[D5] Minimum sizes.**
- **Recommended:**
  - a model state's global agreement is defined only with **≥ 30 eligible instances** (consistent with the protocol's subgroup minimum of 30); otherwise its status is `undefined: n_instances < 30`;
  - a full-trajectory association needs **≥ 10 eligible checkpoints** (the protocol §6 default);
  - each regime needs **≥ 5** (decided by the project lead).
- **Alternatives:**
  - any eligible instance (≥ 1), which risks unstable global values;
  - a coverage fraction such as ≥ 50% of the subset, which ties the threshold to the subset size.

**[D8] Matched-instance sensitivity across checkpoints.** Recompute H1 using only the instances that are complete-case at **all** 29 post-initialisation checkpoints of the run, so that the instance composition is fixed along the trajectory. It is reported together with the number of instances retained.

**Selection bias.** If degenerate vectors concentrate in a regime, complete-case aggregation removes those instances selectively. The regimes concerned are:
- high |z| under the probability target (underflow at |z| > 745);
- possibly initialisation;
- particular datasets.

The global agreement then describes a confidence-filtered population, and associations with confidence or with performance can be biased. Coverage by |z| bin and checkpoint, the available-pair policy and the matched-instance analysis are reported for this reason. In the M5 logit pilot, no vector was degenerate.

### 7. Numerical validation flags [A] + [D]

- Otherwise valid vectors with M5 flags are **retained** in the primary analysis.
- **Sensitivity analysis:** flagged observations are excluded, chiefly the residual IG completeness failures (0.29% of MLP instance-checkpoints in the pilot).
- **[D7] Exclusion unit.**
  - **Recommended:** the flagged **vector** (method × model state × instance).
    - Under complete case, the instance drops out for that model state.
    - Under available pairs, the method's 9 pairs drop out and the other 36 remain.
  - **Alternative:** drop the whole instance-checkpoint under both policies, which is simpler but discards more.
- **LIME:** no R² eligibility threshold. The R² stays in the M5 diagnostics for future investigation.
- **No selection on outcomes:** no numerical configuration is chosen for its effect on the performance–agreement relationship.

### 8. Chance-adjusted agreement [A]

**Definition:** FA_adj = (FA − k/d) / (1 − k/d), equivalent to Kuncheva's (2007) consistency index. It is reported with the chance level k/d, the expected FA when both top-k sets are drawn independently and uniformly.

**Properties:**
- it is affine in FA, and therefore also in the tie-aware E[FA];
- it ranges from −k/(d − k) (when 2k ≤ d) to 1, with 0 at chance;
- it is undefined for k ≥ d, consistent with §2.

**Use: descriptive only.** It puts agreement levels on a common scale across d and k. Within a dataset, d and k are fixed, so every association estimate (Spearman, Pearson, Kendall, sign tests) is identical for FA and FA_adj. No separate test is run.

**Limitation.** The uniform null ignores real structure, such as a few dominant features shared by any sensible method. Above-chance agreement is therefore not evidence of explanation quality.

No chance correction is introduced for SA, RA or SRA.

### 9. Global analysis: within-model relationships (E1, H1) [A] + [C] + [D]

**Estimate.** For each independent training run, the Spearman correlation r_S, across checkpoints, between full-test ROC-AUC and global agreement.

**Checkpoints and regimes:**
- **primary:** the 29 post-initialisation checkpoints;
- **initialisation:** a separate reference, and included only in a sensitivity analysis;
- **regimes:** early and late, using the existing validation-based definitions (protocol §4), each with ≥ 5 eligible checkpoints.

**Also computed:**
- partial Spearman controlling for training step;
- first-difference correlations (sensitivity);
- Pearson and Kendall τ-b (complementary);
- explanation-subset ROC-AUC (matched-sample sensitivity).

Undefined correlations are kept with their reason.

**[C7] Limitations, documented with the results.**
- **Shared trends.** ROC-AUC and agreement both change with training. Any two quantities that trend with training are correlated across checkpoints, so H1 estimates association **along training**, not a coupling beyond the common trend.
- **The partial correlation removes only a linear trend in ranks.** It is **undefined when ROC-AUC is strictly monotone in step** (|r| = 1), recorded with status `undefined: control collinear`. That is plausible in the early regime.
- **First differences and checkpoint spacing.** With the log-spaced checkpoints, the first differences span 1-step intervals early and over 2,000 steps late.
- **Serial dependence.** Consecutive checkpoints are dependent. Checkpoint-level p-values are never used as inferential evidence; inference is at the family level (§13).

**[D1] Averaging scale across the hierarchy.** This changes protocol v1.1, which averages correlations with Fisher z.
- **Recommended:** the **arithmetic mean of r_S** at each level (run → dataset → family), with Fisher z as a sensitivity analysis.
- **Evidence:**
  - with 29 checkpoints, r_S = ±1 is attainable;
  - the implementation clips |r| at 0.999999, which gives z = 7.25, against z = 1.83 for r = 0.95, so a single perfectly monotone run dominates a Fisher-z mean;
  - Fisher z's variance stabilisation assumes i.i.d. bivariate-normal samples, which serially dependent checkpoints are not;
  - the hierarchy uses equal weights, not variances.
- **Unaffected:** the sign test on family estimates. **Affected:** the family estimates whose datasets disagree in sign, and the bootstrap intervals.
- **Alternative:** keep Fisher z, with clipping at a fixed value (the current behaviour).

### 10. Global analysis: between-model relationships (E2–E5) [A] + [C]

M6 provides the statistical infrastructure only. **E2–E5 are neither implemented nor executed in M6**; their configurations are approved separately.
- **E4 (H2):**
  - **primary:** within each dataset, the association across nonlinear configurations between configuration-level mean performance and agreement (means across training seeds);
  - **complementary:** the variation across seeds within a configuration; the variation across all independently trained nonlinear models within the dataset.
- **E2 and E3:** condition-level estimates across seeds, preserving the paired seed information (each seed observed under every condition).
- **E5:** matching on validation performance, and the agreement differences between matched models.
- **Logistic regression:** a separate analytical reference. Several method pairs agree by construction for a linear logit (§3).

**Infrastructure.** Every estimand function takes generic unit keys (dataset, condition, configuration, seed, step), so E2–E5 need no restructuring.

**[C8]** The between-configuration association needs enough configurations per dataset (at least the minimum of §6). This constraint is passed to the E4 design approval.

### 11. Instance-level analysis, RQ3 (E9, H3a, H3b) [A] + [D]

**Model states:**
- **primary:** the primary validation-selected checkpoint of each run;
- **sensitivity and training-dynamics analyses:** the other checkpoints.

**Outcome:** the instance-level agreement (FA@3, mean over the 45 pairs, complete case).

**Primary relationships, on the logit scale:**
- confidence: |z|;
- true-class probability: the signed true-class logit (2y − 1)·z, which has the same ranking as p_true;
- both keep the order of instances whose float64 probabilities saturate.

**Secondary relationships:**
- positive-class probability (via z);
- correct versus incorrect predictions: mean difference, median difference and Cliff's δ.

**Supplementary:** confidence-conditioned correctness.

**Complementary:**
- unadjusted results;
- class-stratified results;
- descriptive summaries by probability bin;
- the approved calibration sensitivity analysis. Temperature scaling leaves within-state ranks unchanged, so it matters only for summaries binned or pooled on probability values across model states.

**Dependence between the predictors** (protocol §3):
- correctness is the sign of (2y − 1)·z;
- (2y − 1)·z equals |z| for correct predictions and −|z| for incorrect ones.

Consequently:
- H3a and H3b are strongly dependent when accuracy is high;
- p_true and correctness are never entered together as independent predictors;
- no repeated observations are pooled across checkpoints, seeds or datasets.

**[D3] Class-adjusted estimator for H3a and H3b.**
- **Recommended:** within each model state, compute r_S separately within each true class (each class needs ≥ 10 instances, otherwise that class's estimate is NaN with a status). The state estimate is the mean of the defined class estimates, weighted by class size n_c / Σ n_c. The unadjusted pooled r_S and the per-class values are complementary.
  - **Why:** agreement and |z| may both differ systematically by class. The weighted within-class estimate removes between-class differences in level, which a pooled correlation would mix into the association.
- **Alternatives:**
  - partial Spearman on the class indicator: residualises pooled ranks, which removes only a mean shift in ranks;
  - stratified Kendall τ (concordance counted only among same-class pairs): natural pair weighting, but it departs from the Spearman scale used elsewhere.

**[D10] Positive-class probability (secondary).** Within class 1, z has the same ranking as (2y − 1)·z; within class 0, the opposite ranking. A class-adjusted positive-class association is therefore n₁·r_{H3b,1} − n₀·r_{H3b,0} (normalised), a contrast of H3b's components, and redundant with H3b.
- **Recommended:** analyse the positive-class probability **unadjusted** (pooled within the model state), with the per-class values reported descriptively.
- **Alternative:** class-adjusted as for H3a and H3b, stating the algebraic relation.

**[D4] Confidence-conditioned correctness (supplementary).**
- **Recommended: stratification.**
  - Within each model state and true class, bin |z| into quintiles of that state's |z|.
  - In each cell (class × bin) containing both correct and incorrect instances, compute the mean agreement of the correct instances minus that of the incorrect ones.
  - Average the cell differences, weighted by each cell's number of incorrect instances, so that the estimand refers to the incorrect predictions compared with correct ones of similar confidence and the same class.
  - Report only when the common-support cells contain ≥ 30 correct and ≥ 30 incorrect instances, and report the excluded mass.
- **Alternatives:**
  - nearest-neighbour matching on |z| within class: fine-grained, but unstable with few incorrect instances and dependent on a caliper;
  - regression of agreement on correctness + a spline in |z| + class: efficient, but it imposes a functional form and extrapolates outside the common support.

**Correct versus incorrect, class-stratified:** reported only when both subgroups have ≥ 30 instances (decided).

**[C9] Expected coverage is low.** At the primary checkpoints of the MLP pilot runs, incorrect predictions per class were:
- MagicTelescope: 44–51 (class 0) and 14–22 (class 1);
- spambase: 8–22;
- qsar-biodeg: 11–18.

Only 3 of 9 MLP runs met the ≥ 30 rule, each for one class. High-ROC-AUC benchmark datasets will often be ineligible, so the correctness analyses may reach too few families for a test (§13, D6b).

### 12. Confirmatory hypotheses [A]

| | Hypothesis (directional research expectation) | Estimand | Unit, then aggregation |
|---|---|---|---|
| **H1** | Higher predictive performance during training is associated with greater attribution agreement. | r_S(full-test ROC-AUC, global agreement), across the 29 post-initialisation checkpoints | run → dataset (mean over seeds) → family |
| **H2** | Independently trained nonlinear configurations with higher predictive performance exhibit greater agreement. | the between-configuration association within each dataset (E4, §10) | dataset → family |
| **H3a** | Predictions with greater confidence exhibit greater agreement. | class-adjusted r_S(instance agreement, \|z\|) at the primary checkpoint (D3) | run → dataset → family |
| **H3b** | Predictions with greater true-class probability exhibit greater agreement. | class-adjusted r_S(instance agreement, (2y − 1)·z) at the primary checkpoint | run → dataset → family |

**Settings common to all four:**
- FA at k = 3;
- the positive-class logit target;
- the mean over the 45 pairs;
- complete case;
- nonlinear models (MLP);
- **two-sided** tests.

**Reporting.**
- Positive, negative and inconclusive findings are reported without favouring the expected direction.
- H2 is evaluated when E4 is implemented and stays in the confirmatory family.
- Agreement results are not examined in order to revise configurations or hypotheses.

### 13. Statistical inference [A] + [C] + [D]

**Hierarchy:** instances and checkpoints → independent training runs → seeds and configurations → datasets → **dataset families** (the 15 independent units, a design assumption) → the overall benchmark. **Families are weighted equally.**

**Reported for each applicable analysis:**
- the mean and median family-level effects;
- the standard deviation and IQR;
- the number and percentage of positive, negative and exactly-zero effects;
- the eligible and ineligible datasets and families;
- 95% family-level bootstrap intervals (10,000 resamples of whole families, so the internal structure is preserved), for the mean and the median;
- the **exact two-sided sign test**, excluding exact zeros, whose count is reported;
- leave-one-family-out estimates;
- results by origin;
- an empirical-only sensitivity analysis (8 families).

**Estimands and assumptions:**
- **Exact sign test:** tests H0: P(family effect > 0) = ½, i.e. the median direction. It assumes only independent families and no symmetry, and it measures directional consistency.
- **Bootstrap interval:** quantifies uncertainty in the **mean** effect. Percentile intervals from 15 clusters can under-cover; this is documented.
- These are different estimands. Disagreement between them, such as a consistent direction with a mean interval that includes 0, is reported as such.

**[C10] Discreteness of the sign test** (two-sided p for x of n families in one direction):

| n | x = n | n − 1 | n − 2 | n − 3 | n − 4 |
|---|---|---|---|---|---|
| 15 | 6.1e-5 | 9.8e-4 | 0.0074 | 0.035 | 0.12 |
| 14 | 1.2e-4 | 0.0018 | 0.013 | 0.057 | 0.18 |
| 12 | 4.9e-4 | 0.0063 | 0.039 | 0.15 | 0.39 |
| 8 | 0.0078 | 0.070 | 0.29 | | |
| 6 | 0.031 | 0.22 | | | |
| 5 | 0.062 | | | | |

- With Holm over four hypotheses, the first step (α/4 = 0.0125) needs at least **13 of 15** families in one direction.
- 12 of 15 (p = 0.035) can be rejected only at the last Holm step.
- Below n = 6, p < 0.05 is impossible; below n = 8, p < 0.0125 is impossible.

**[D6b] Minimum number of families for a test.**
- **Recommended:** a family-level test is reported only when **≥ 6 families** are eligible. Otherwise the result is descriptive, with status `untestable: n_families < 6`. A test that cannot reject is not presented as evidence of no association.
- **Alternative:** always report the p-value, with the minimum attainable p-value alongside.

**Exact sign-flip test** (complementary sensitivity analysis; not a substitute for the sign test):
- **Statistic:** the mean family effect, compared with its distribution over all 2¹⁵ sign assignments.
- **Assumption:** the family effects are independent and each is symmetric about 0 under H0, so the joint distribution is invariant to sign flips.
- **Differences from the sign test:**
  - it uses magnitudes and tests the mean;
  - it can be more powerful when the effects are consistent in size;
  - it is more sensitive to one large family;
  - it needs the symmetry assumption, which the sign test does not.

### 14. Multiple-testing correction [A] + [D]

**Primary family: Holm over H1, H2, H3a and H3b, family-wise α = 0.05.**
- **Interim results** (before E4): the Holm adjustment is computed with p_H2 := 1.
  - Holm-adjusted p-values are non-decreasing in every raw p-value.
  - So the interim adjusted p-values of H1, H3a and H3b are **upper bounds** on their final values, and an interim rejection remains a rejection at the final analysis.
  - Interim reports state that H2 is pending.
- **Final results:** recomputed with H2's p-value once E4 is evaluated. Both are reported.
- **If E4 is never run:** H2 is reported as "not evaluated", and the family keeps m = 4. This is conservative.

**[D6] Secondary hypothesis families.** Each uses the exact sign test across families; FDR is controlled at q = 0.05 within each family.

| Family | Tests | Count |
|---|---|---|
| **S1** within-model (E1, MLP) | H1 with SA@3, RA@3, SRA@3; H1 in the early regime; H1 in the late regime; H1 as the partial Spearman controlling for step | 6 |
| **S2** between-model (E4) | H2 with SA@3, RA@3, SRA@3 | 3 |
| **S3** instance level (E9, primary checkpoint) | H3a and H3b with SA@3, RA@3, SRA@3 (6); positive-class logit, unadjusted (1); class-stratified correct − incorrect mean difference (1) | 8 |

- **Procedure.** **Benjamini–Hochberg** is recommended. The tests in each family share the same families and data, and the metrics are nested (SA, RA and SRA are each ≤ FA). Positive dependence (PRDS) is therefore plausible, though not provable for two-sided tests. **Benjamini–Yekutieli** (valid under any dependence; a factor of 1.83, 2.45 and 2.72 for 3, 6 and 8 tests) is reported alongside as a robustness check.
  - **Alternative:** BY as the primary procedure. It is fully assumption-free but more conservative. With 15 families and the sign test, it would require ≥ 14 of 15 families for the smallest p-value in S3.
- **Not tested** (descriptive heterogeneity summaries: effect sizes and sign counts):
  - individual pairs, the family combinations, the family-balanced aggregate and leave-one-method-out;
  - the complementary metrics (Spearman, Kendall, cosine as agreement);
  - FA_adj.

  This avoids 45 + 10 + … redundant tests.
- **Sensitivity analyses** are assessed by the changes in effect size, direction, consistency and coverage, not by new significance claims.
- **Units.** Instances, checkpoints, seeds and method pairs are never treated as independent dataset-level replications.

### 15. Engineering, architecture and validation

**Two layers.** Agreement computation (data products) is separated from statistical analysis (estimands and inference).

**`farel.agreement` (new):**
- `pairs.py`: the 45 pair indices, family cells and effective weights.
- `topk.py`: tie groups, P and π, and the expected FA, SA, RA and SRA as matrix operations for all 45 pairs. An exhaustive-enumeration reference is kept in the tests only.
- `metrics.py`: mid-rank Spearman, pairwise-sign Kendall τ-b and cosine, with statuses. Vectorised over the 10 methods of each (model state, instance).
- `vectors.py`: the vector status and the diagnostics of §5.
- **Stage `vector_diagnostics`** (version 1; parent: one attribution artifact): one row per (step, instance). It is independent of the agreement configuration and cached per method.
- **Stage `agreements`** (version 1; parents: the ten attribution artifacts of one run × target; configuration: the k values, metrics and tie-protocol version):
  - long Parquet with one row per (step, instance, pair);
  - metrics as float32 (the expected top-k values are rationals with small denominators);
  - a uint8 status per metric group.

**`farel.analysis` (extended).** Reused from M4:
- `rank_association`, adding Kendall, Pearson and partial variants;
- `aggregate_levels`, adding the arithmetic/Fisher option per D1, and medians;
- `family_summary`, adding the median, SD, IQR, positive/negative/zero counts, the sign test, the median bootstrap, empirical-only results and eligibility lists.

New modules:
- `aggregation.py`: pair → instance → model state, under each policy (complete case; available pairs; flag exclusion; matched instances; family cells; family-balanced; leave-one-method-out).
- `estimands.py`: the H1 trajectory estimates (r_S, partial, first differences, Pearson, Kendall); the RQ3 estimates (class-adjusted, unadjusted, per-class; correctness differences, Cliff's δ, confidence-conditioned); condition interfaces for E2–E5.
- `inference.py`: the exact sign test (`scipy.stats.binomtest`); the exact sign-flip test; Holm with interim and final results; BH and BY (`scipy.stats.false_discovery_control`, SciPy 1.18).
- **Stage `analyses`** (parents: agreements, evaluations and selections; configuration: the SAP version and its SHA-256). It stores the model-state, run, dataset and family estimates, eligibility and coverage tables, and the test results, so every intermediate estimate is reproducible.

**Reused M4 and M5 products, not duplicated:**
- M4: `evaluations` (`instances.parquet`: z, |z|, (2y − 1)·z, correctness at each threshold, temperature-scaled quantities; `global_metrics.parquet`: test and subset ROC-AUC per step; `checkpoints.parquet`: validation-defined regimes); `farel.models.probability`.
- M5: `load_attributions`, `load_attribution_meta`, `FAMILIES`, the diagnostics flags, `labelled_steps`.

**Commands:** `farel agreement run|report`; `farel analysis run|report`.

**Execution:**
- deterministic: there is no randomness in agreement computation, and bootstrap seeds come from `derive_seed`;
- each (run, target) is an independent task, ready for the M7 Slurm executor.

**Automated tests:**
- the original definitions (Krishna et al.) on hand-computed cases;
- symmetry, ranges and invariances (§1);
- identical vectors (agreement 1 when there are no ties) and opposed vectors (cosine −1; SA = 0);
- exact ties and ties at the top-k boundary, against exhaustive enumeration;
- zero, constant, constant-magnitude and non-finite vectors;
- missingness and the aggregation policies; chance adjustment; numerical precision (float32 storage against float64 reference values);
- hierarchical aggregation;
- the sign test, sign-flip test, Holm and BH/BY against reference values;
- **synthetic hierarchies with known positive, negative and null relationships:**
  - estimate recovery;
  - the null rejection rate ≤ α;
  - the coverage of the bootstrap;
- the stage digests, caching, integrity and bitwise reproducibility.

**Development sequence.** Each step is committed when validated, and each step needs the project lead's authorisation to start.
1. The metric library, with enumeration, range and invariance tests (synthetic data only).
2. `vector_diagnostics` and the degenerate-vector reports. These are within-method; they run on the pilot only when authorised.
3. The `agreements` stage, validated on synthetic data only.
4. Aggregation and inference, validated on synthetic hierarchies and reference values.
5. **SAP v2.0 frozen** in `analysis-protocol.md` and committed.
6. The pilot agreement run, only when authorised: integrity, caching, reproducibility and cost. **Pilot association estimates are not used to change the SAP;** any change is a dated, justified amendment.

**Computational and storage estimates** (before execution; agreement and diagnostics are measured on the pilot before the benchmark):

| Item | Volume | Compute | Storage |
|---|---|---|---|
| Benchmark, logit target | 7,549 instances × 30 checkpoints × 10 runs = 2.26 M instance-states; 22.6 M vectors; 102 M pair rows | agreements ≈ 1–4 CPU-hours (dominated by Kendall at d = 500); diagnostics < 1 CPU-hour (mostly reading about 13 GB of attributions) | agreements ≈ 6 GB raw, **≈ 2–4 GB** compressed; diagnostics ≈ 0.6–1.2 GB |
| Benchmark, probability target (labelled checkpoints, about 2.7 per run) | about 9% of the logit volume | attributions ≈ 6 CPU-hours (range 4–8); agreements minutes | attributions ≈ 1.5 GB; agreements ≈ 0.2–0.4 GB |
| Statistical analyses | 15 families; 10,000 bootstrap resamples; 2¹⁵ sign patterns | minutes | < 100 MB |
| Pilot (3 datasets, 18 runs) | 218 k instance-states; 9.8 M pair rows | minutes | ≈ 0.3 GB |

**Benchmark attribution total** (ADR-013 amendment 2): ≈ 78 CPU-hours (range 44–98) and 14–16 GB.

### 16. Research scope [A]

- Preserved: benchmark-v6 and every approved M3, M4 and M5 configuration.
- Within scope: numerical validation and attribution-vector diagnostics.
- Not introduced: feature-level research analyses, dataset meta-features, model complexity, faithfulness or robustness experiments.
- **Agreement is not interpreted as explanation quality.**

### 17. Open decisions for the project lead

| # | Decision | Recommendation |
|---|---|---|
| D1 | Averaging scale for correlations across the hierarchy (changes protocol v1.1) | Arithmetic mean; Fisher z as a sensitivity analysis |
| D2 | Sign of an exact zero in SA and SRA | Three-valued sign; 0 matches only 0 |
| D3 | Class-adjusted estimator (H3a, H3b) | Within-class r_S weighted by class size; ≥ 10 per class |
| D4 | Confidence-conditioned correctness | Stratification on \|z\| quintiles within class; weighted by incorrect counts; ≥ 30/30 in the support |
| D5 | Minimum sizes | ≥ 30 eligible instances per model state; ≥ 10 checkpoints per trajectory (≥ 5 per regime, decided) |
| D6 | Secondary families and FDR procedure | S1–S3 as listed; BH, with BY alongside |
| D6b | Minimum families for a test | ≥ 6; otherwise descriptive (`untestable`) |
| D7 | Exclusion unit for the flag sensitivity analysis | The flagged vector |
| D8 | Matched-instance sensitivity | Instances complete-case at all 29 post-initialisation checkpoints |
| D9 | Mixed-effects model and shift-share decomposition (protocol v1.1 §5) | Exploratory; deferred, not implemented in M6 |
| D10 | Positive-class probability analysis | Unadjusted (pooled within the model state); per-class values descriptive |
| D11 | Probability target for logistic regression as well | Yes (the separate linear reference), as in the pilot |

### References

- Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS B* 57(1).
- Benjamini, Y. & Yekutieli, D. (2001). The control of the false discovery rate in multiple testing under dependency. *Annals of Statistics* 29(4).
- Cliff, N. (1993). Dominance statistics: ordinal analyses to answer ordinal questions. *Psychological Bulletin* 114(3).
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2).
- Krishna, S., Han, T., et al. (2024). The disagreement problem in explainable machine learning: a practitioner's perspective. *TMLR*. arXiv:2202.01602. FA, RA, SA and SRA are defined in §3.2 and Appendix A.1, with top-k by magnitude; no tie rule is given.
- Kuncheva, L. I. (2007). A stability index for feature selection. *Proc. IASTED Artificial Intelligence and Applications*, 390–395.
- Rajbahadur, G. K., Wang, S., Oliva, G. A., Kamei, Y. & Hassan, A. E. (2022). The impact of feature importance methods on the interpretation of defect classifiers. *IEEE TSE*. doi:10.1109/TSE.2021.3056941.
- Slack, D., et al. (2020). Fooling LIME and SHAP: adversarial attacks on post hoc explanation methods. *AIES 2020*. arXiv:1911.02508.

## Part II: statistical analysis plan v2.0 (draft)

**Status: draft for approval.** On approval it replaces [analysis-protocol.md](../analysis-protocol.md) v1.1 as v2.0. It is frozen with a dated commit and a SHA-256 recorded in every `analyses` artifact, **before any between-method agreement is computed**. Later changes are dated deviations with reasons. Items marked "D#" follow the project lead's decision in Part I §17.

**Unchanged from protocol v1.1 unless stated:**
- units and dependence;
- performance metrics;
- instance-level quantities;
- regimes;
- NaN-with-status;
- logistic regression analysed separately;
- no naive pooling.

### II.1 Data and units

- **Benchmark:** benchmark-v6, 19 datasets in 15 families.
- **Models:** the MLP is confirmatory; logistic regression is the separate reference.
- **Runs:** 5 seeds per dataset and model.
- **Instances:** the explanation subsets, 114–500 instances each.
- **Agreement observations:**
  - logit target: 30 checkpoints;
  - probability target: the labelled checkpoints;
  - one value per (model state, instance, pair, metric, k).
- **Hierarchy:** instance → model state → run → dataset → family (the independent unit).

### II.2 Variables

| Role | Variable |
|---|---|
| Agreement (primary) | FA@3, 45-pair mean, complete case |
| Agreement (secondary) | SA@3, RA@3, SRA@3 |
| Agreement (complementary) | ρ^attr and τ_b^attr on \|a\|; signed cos^attr; FA_adj (descriptive) |
| Global performance | ROC-AUC on the full test set (primary); on the explanation subset (matched sensitivity) |
| Local quantities | \|z\| (confidence); (2y − 1)·z (true class); z (positive class); correctness at 0.5 (sensitivity thresholds per protocol v1.1); true class |

### II.3 Classification of analyses

| Class | Analyses | Inference |
|---|---|---|
| **Confirmatory** | H1 (E1), H2 (E4, when available), H3a, H3b (E9; primary checkpoint) | exact two-sided sign test across families; Holm, m = 4, α = 0.05 (interim p_H2 := 1) |
| **Secondary** | S1 (6), S2 (3), S3 (8) (Part I §14) | exact sign test; BH q = 0.05 per family; BY reported |
| **Complementary** | agreement measured by Spearman, Kendall and cosine; Pearson and Kendall associations (H1); FA_adj levels and the chance level k/d; unadjusted and per-class RQ3 estimates; median difference and Cliff's δ; the sign-flip test; bootstrap intervals for the mean and median | effect sizes and intervals; no additional tests |
| **Sensitivity** | k = 5 and k = 10 (matched datasets); available pairs; exclusion of flagged vectors; matched instances; initialisation included; explanation-subset ROC-AUC; first differences; Fisher-z averaging (D1); the minimum-validation-loss checkpoint and the other labelled checkpoints for RQ3; the **probability target** (H3a and H3b at the primary checkpoint; global agreement at matched labelled checkpoints; **not H1**); temperature scaling (binned summaries only); empirical-only; leave-one-family-out; by origin | changes in effect size, direction, consistency and coverage |
| **Descriptive and heterogeneity** | per pair (45); the 4 within- and 6 between-family combinations; family-balanced; leave-one-method-out; degenerate-vector and coverage reports; flag counts; LIME R² | no tests |
| **Exploratory** (labelled; uncorrected) | logistic regression (all estimands); the mixed-effects model and shift-share decomposition (D9; deferred); any analysis not listed above | none confirmatory |

### II.4 Estimation rules

- **Instance agreement:** the mean over the 45 pairs. Complete case is primary.
- **Model-state agreement:** the mean over eligible instances, with ≥ 30 instances (D5).
- **H1:** per run, r_S over the 29 post-initialisation checkpoints, with ≥ 10 eligible checkpoints (D5). Each regime needs ≥ 5.
- **H3a and H3b:** per primary-checkpoint model state, the class-adjusted r_S (D3).
- **Aggregation:** run → dataset (mean over seeds) → family (mean over datasets). The scale follows D1.
- **Family-level summaries** (Part I §13): mean, median, SD, IQR; positive, negative and zero counts; the sign test; 10,000-resample family bootstrap; leave-one-family-out; by origin; empirical-only.
- **Minimum for a test:** families required per D6b.

### II.5 Status codes (never imputed)

| Level | Codes |
|---|---|
| Vector | `valid`, `non_finite`, `all_zero`, `constant_nonzero`, `constant_magnitude` |
| Pair | `ok`, `undefined: degenerate_a / degenerate_b / degenerate_both`, `undefined: zero_norm`, `k_ineligible` |
| Instance | `complete`, `incomplete` (with the number of valid pairs) |
| Model state | `ok`, `undefined: n_instances < 30` |
| Association | `ok`, `undefined: n < min`, `undefined: constant input`, `undefined: control collinear` |
| Family test | `ok`, `untestable: n_families < 6` |

### II.6 Interpretation rules

- Two-sided tests throughout; positive, negative and null findings are reported alike.
- Associations along training or across instances are not causal.
- Agreement is not explanation quality, and confidence is not correctness.
- Probability-target results are not extrapolated to the trajectory.
- Pilot results are engineering checks only.
