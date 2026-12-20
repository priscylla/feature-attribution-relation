# M6 proposal: attribution agreement and the statistical analysis plan (revision 3)

**Status: APPROVED (2026-12-20) with the final decisions R1–R5 and one revision: Benjamini–Yekutieli (not BH) is the primary correction within every secondary family, with BH as a complementary sensitivity analysis, because the relations among FA, SA, RA and SRA do not establish BH's dependence conditions (SA and RA are not nested). The binding specification is the frozen [analysis protocol v2.0](../analysis-protocol.md) ([ADR-014](../decisions/014-agreement-and-analysis-plan.md)); where this proposal differs (§14 secondary procedures, §18.3 recommendations), the protocol prevails.**

**Revision 3 (2026-12-20): the final methodological review before M6 implementation.**
- It incorporates two sets of the project lead's decisions:
  - those of 2026-12-19, which superseded revision 1 (commit `c233ca3`);
  - those of 2026-12-20 on the open items D1–D11 of revision 2 (commit `093a4e7`).
- **Nothing here is implemented, and no between-method agreement has been computed** on pilot or benchmark artifacts.
- M6 implementation, M7, M8 and the benchmark experiments each require the project lead's authorisation.

**Structure:**
- **Part I** documents each decision. Items are marked:
  - **[A]**: decided by the project lead; the text adds implementation detail only;
  - **[C]**: a review note, giving a weakness, implication or evidence. It does not change an [A] item;
  - **[R]**: a remaining point for the project lead's confirmation before the SAP is frozen (§18).
- **Part II** is the consolidated **statistical analysis plan (SAP) v2.0, draft**. Once the remaining points are confirmed, it becomes version 2.0 of [analysis-protocol.md](../analysis-protocol.md). It is then frozen, with its SHA-256 recorded in every analysis artifact, **before the first between-method agreement result is examined**.

**Fixed constraints:**
- RQ1–RQ3 only (ADR-006).
- benchmark-v6, M3, M4 and M5 (ADR-011, ADR-012, ADR-013 with amendments 1–2) are unchanged.
- No feature-level, meta-feature, model-complexity, faithfulness or robustness analyses.
- No causal, confidence-as-correctness or agreement-as-quality claims.
- No assumption that performance and agreement are positively associated.

## Decision history

| Item | Revision 1 recommendation | Decision |
|---|---|---|
| Primary metric | Spearman of \|a\| | **FA at k = 3** (2026-12-19) |
| Other metrics | signed Spearman, sign share, FA/RA/SA/SRA, cosine | **SA, RA, SRA** secondary; **Spearman, Kendall τ-b, signed cosine** complementary |
| k | proportional | **fixed: 3** primary; **5, 10** sensitivity; only when k < d |
| Degenerate vectors | NaN with pair status | **five vector categories**; per-vector diagnostics |
| Missing agreement | mean over defined pairs | **complete case** primary; available pairs as sensitivity |
| Chance adjustment | none | **FA_adj (Kuncheva)**, descriptive |
| Confirmatory hypotheses | three | **H1, H2, H3a, H3b** |
| Family-level test | sign-flip | **exact two-sided sign test**; sign-flip as complementary sensitivity |

| Open item of revision 2 | Decision (2026-12-20) |
|---|---|
| D1 averaging | **Arithmetic mean primary**; median complementary; Fisher z sensitivity; clipping documented; counts of perfect and undefined correlations kept |
| D2 zero sign | **Three-valued sign** (0 matches only 0); sensitivity: zero–zero matches get no credit in SA and SRA |
| D3 class adjustment | **Class-size-weighted mean of within-class r_S** (both classes required); unadjusted pooled and equal-weighted within-class as complementary |
| D4 confidence-conditioned correctness | **Supplementary descriptive** confidence-band comparisons; existing eligibility rules; overlap, sizes and coverage reported; no larger subset and no relaxed criteria |
| D5–D8 | the approved sample sizes are kept; **≥ 6 non-zero eligible family effects** for sign tests; the minimum attainable p is reported; descriptive estimates are always kept; Holm m = 4 with p_H2 = 1 at interim; BH or BY justified per secondary family; flagged **instance-checkpoints** excluded in the complete-case numerical-exclusion sensitivity analysis; matched-instance sensitivity over the **intersection** of eligible instances |
| D9 | the mixed-effects model (and, as proposed, the shift-share decomposition) is **exploratory and deferred** |
| D10 | **unadjusted** positive-class probability as a secondary analysis, with the stated relation to H3b |
| D11 | probability-target sensitivity analysis **also for logistic regression**, reported separately |

## Part I: decisions and review notes

### 1. Agreement metrics [A]

**Notation.** These are two different kinds of correlation:
- **agreement metrics** compare two attribution vectors of one instance: ρ^attr (Spearman), τ_b^attr (Kendall), cos^attr;
- **association estimates** relate performance or prediction quantities to agreement: r_S (Spearman), r_P (Pearson), τ_b^assoc.

Code, tables and figures use the prefixes `agree_` and `assoc_` respectively.

**Definitions.** For one model state s, instance i and attribution target, let a, b ∈ ℝ^d be the stored signed attribution vectors of two methods. d is the number of effective (prepared) features. Features are **ranked by magnitude** m_j = |a_j|, and **signs come from the signed values**.

- **FA** (primary; Krishna et al., 2024): |TF(a, k) ∩ TF(b, k)| / k, where TF(a, k) is the set of the k features of largest magnitude.
- **RA** (secondary): |{j ∈ TF(a, k) ∩ TF(b, k) : R(a, j) = R(b, j)}| / k, where R is the position in the magnitude ordering.
- **SA** (secondary): |{j ∈ TF(a, k) ∩ TF(b, k) : sgn a_j = sgn b_j}| / k.
- **SRA** (secondary): both conditions, sign and rank.
- **Spearman ρ^attr** (complementary): the Pearson correlation of the mid-ranks of |a| and |b|, over all d features.
- **Kendall τ_b^attr** (complementary): on |a| and |b|. It is computed exactly as Σ_{i<j} s^a_ij s^b_ij / √(Σ (s^a_ij)² · Σ (s^b_ij)²), with s_ij = sgn(m_i − m_j). This is the standard τ-b (ties add 0 to the numerator and are removed from the denominators), tested against `scipy.stats.kendalltau`.
- **Signed cosine** (complementary): a·b / (‖a‖ ‖b‖).

**Properties**, each with an automated test:
- FA, SA, RA, SRA ∈ [0, 1], with SRA ≤ RA ≤ FA and SRA ≤ SA ≤ FA;
- ρ^attr, τ_b^attr, cos^attr ∈ [−1, 1];
- every metric is symmetric in (a, b);
- every metric is invariant to a positive rescaling of either vector;
- every metric is invariant to a common sign flip of both vectors. This makes the true-class orientation (2y − 1)·a irrelevant.

### 2. Top-k selection [A]

**Decision:**
- fixed explanation lengths: **k = 3** (primary), **k = 5** and **k = 10** (sensitivity);
- no proportional k;
- a top-k metric is computed only when **k < d** (status `k_ineligible` otherwise; at k = d, FA = 1 trivially).
- The eligibility and the reasons for ineligibility are stored.

**Eligibility in benchmark-v6** (d ranges from 5 to 500):

| k | Eligible datasets | Families | Ineligible |
|---|---|---|---|
| 3 | 19 | 15 | none |
| 5 | 18 | 14 | phoneme (d = 5) |
| 10 | 14 | 12 | phoneme (5), Rice (7), Raisin (7), HTRU2 (8), MagicTelescope (10); the Koklu family stays through Pumpkin Seeds (12) |

Comparisons between k values also use a **matched-dataset analysis** on the 14 datasets (12 families) eligible for all three values.

**Rationale:**
- **k = 3 (primary)** is the only one of the three lengths that gives a **non-trivial evaluation (k < d) on all 19 datasets and 15 families**. It also corresponds to the short explanations users typically inspect.
- **k = 5 and k = 10 (sensitivity)** cover the range reported by practitioners. In Krishna et al.'s (2024) interviews, practitioners said they "typically look at the top 5 to 10 features" of an explanation, and called the set of top features the most critical information they rely on.
- **Previous use of fixed explanation lengths:**
  - Krishna et al. report k = 5 of 7 features for COMPAS and k ∈ {3, 7, 11} for text. They also vary k, including as a percentage of the features.
  - Slack et al. (2020) report how often a feature appears in the top 3.
  - Rajbahadur et al. (2022) measure top-k overlap with k ∈ {1, 3}.
- **No claim is made about how often these values are used across the literature;** no systematic review supports such a claim.

**[C] Coarseness at small d.**
- At d = 5, two top-3 sets must share at least one feature, so FA@3 ∈ {1/3, 2/3, 1}, and the chance level is 0.6. At d = 500, the chance level is 0.006.
- FA **levels** are therefore compared across datasets only on the chance-adjusted scale (§8). The within-dataset association estimates are unaffected.
- The coarse instance values create ties among instances, which mid-ranks handle.

### 3. Pairwise agreement, families and aggregation [A]

**Stored:** all **45 unique pairs** for every (model state, instance, target, metric, k). Individual scores are never overwritten or dropped; exclusions act only at aggregation.

**Primary aggregation:**
1. the arithmetic mean over the 45 pairs, per instance;
2. the arithmetic mean over eligible instances, per model state (the global agreement).

**Additional analyses:**
- individual pairs;
- the 8 within-family pairs and the 37 between-family pairs;
- the 4 within-family and 6 between-family combinations;
- **family-balanced** aggregation (equal weight for each of the 10 unordered family combinations);
- leave-one-method-out (10 means, each over 36 pairs).

**Families** (ADR-013, unchanged):

| Family | Methods | Within-family pairs |
|---|---|---|
| Gradient sensitivity | Saliency, SmoothGrad | 1 |
| Reference-based contribution | Input × Gradient, Integrated Gradients, DeepLIFT | 3 |
| Shapley estimators | GradientSHAP, DeepSHAP, KernelSHAP | 3 |
| Other model-agnostic methods | Feature Ablation, LIME | 1 |

Between-family combinations: 6 + 6 + 4 + 9 + 6 + 6 = 37 pairs.

**[C] Effective weights.**
- Under the 45-pair mean, each method appears in 9 pairs and has weight 0.10.
- Under the family-balanced mean:
  - Saliency, SmoothGrad, Feature Ablation and LIME (the two-member families) have weight **0.125**; the methods of the three-member families have **0.083**;
  - the single within-family pairs, Saliency–SmoothGrad and Feature Ablation–LIME, each carry **10%** of the weight, against 2.2% under the 45-pair mean.

**[C] The taxonomy is operational.** It groups methods by mechanism, not by the quantity estimated. The mathematical relations (M5 proposal §A13) are reported with the results:
- **Slopes:** Saliency, SmoothGrad and LIME's local coefficients all estimate a local slope.
- **Contributions relative to a reference point** (reference 0 = the training mean): Input × Gradient, IG, DeepLIFT and Feature Ablation. For a linear logit all four equal w_j·x_j.
- **Contributions relative to the background distribution:** GradientSHAP, DeepSHAP, KernelSHAP. For a linear logit all three equal w_j·(x_j − mean of the background), which is close to the reference-point values, because the background mean is ≈ 0.
- **Consequence:** some between-family pairs are mathematically closer than the within-family pair Feature Ablation–LIME, so within- versus between-family contrasts are not contrasts of mathematical similarity.
- No additional grouping is introduced.

### 4. Tie handling [A]: exact formulas (confirmed)

**Detection:** exact equality of |a_j| (primary). Ties are never resolved by feature index.

**Model.** Each vector's tied groups are ordered by independent, uniform random permutations, independently for a and b. Sort the magnitudes in descending order. A tie group G occupies positions s_G, …, e_G (1-based, e_G = s_G + |G| − 1). For a feature j in G:
- **rank probability:** π(j, r) = 1/|G| for r ∈ {s_G, …, e_G}, and 0 otherwise;
- **inclusion probability:** P(j) = Σ_{r=1}^{k} π(j, r) = min(|G|, max(0, k − s_G + 1)) / |G|.

**Sign function:** σ(v) ∈ {−1, 0, +1}, three-valued (D2).

**Exact expected agreement:**
- E[FA] = (1/k) Σ_j P_a(j) · P_b(j)
- E[SA] = (1/k) Σ_j P_a(j) · P_b(j) · 1[σ(a_j) = σ(b_j)]
- E[RA] = (1/k) Σ_j Σ_{r=1}^{k} π_a(j, r) · π_b(j, r)
- E[SRA] = (1/k) Σ_j Σ_{r=1}^{k} π_a(j, r) · π_b(j, r) · 1[σ(a_j) = σ(b_j)]

**Sensitivity versions (D2): no credit for zero–zero matches.** Replace 1[σ(a_j) = σ(b_j)] by 1[σ(a_j) = σ(b_j) ≠ 0] in E[SA] and E[SRA], giving SA⁰ and SRA⁰. They satisfy SA⁰ ≤ SA and SRA⁰ ≤ SRA, with equality whenever no zero-valued feature enters both top-k sets.

**Derivation.**
- Each metric is (1/k) times a sum, over features, of indicator events: j is in both top-k sets (FA), or has the same rank r ≤ k in both (RA). SA and SRA add a sign condition, which is fixed by the values and not random.
- By linearity of expectation, the expected metric is the sum of the event probabilities.
- Because the tie-breaks of a and b are independent, each probability is the product of the marginals: P_a(j)·P_b(j), or Σ_r π_a(j, r)·π_b(j, r).
- Dependence between features *within* one vector does not enter, because only marginals are needed.
- Without ties, P and π are 0/1, and the formulas reduce **exactly** to Krishna et al.'s definitions.

**Computation:** analytic, with no random sampling. For the 10 methods of an instance, the arrays P (10 × d) and π (10 × d × k) give all 45 pairs by matrix products. The rank-correlation metrics use the standard tie-aware definitions: mid-rank Spearman and Kendall τ-b.

**Validation:** on small synthetic vectors, each formula is compared with exhaustive enumeration of all ∏_G |G|! tie orderings of each vector (both vectors), and must agree to floating-point precision.

**Consequence (documented).** Identical explanations with ambiguous rankings receive expected agreement below 1. For example, a = b = (3, 2, 2, 1) with k = 2 gives E[FA] = (1 + ¼ + ¼)/2 = **0.75**, and E[RA] = 0.75.

**Tie diagnostics, stored per vector and per k:**
- the size of the tie group containing position k;
- whether that group crosses the top-k boundary;
- the relative gap (m_(k) − m_(k+1)) / max|a|.

**Pilot evidence** (M5 logit target, per-vector checks only; no comparison between methods): no vector has an exact tie at the k = 3 or k = 5 boundary.

### 5. Degenerate attribution vectors [A]

**Categories.** These are mutually exclusive, assigned in this order:

| Status | Definition |
|---|---|
| `non_finite` | at least one NaN or ±∞ |
| `all_zero` | every a_j = 0 |
| `constant_nonzero` | every a_j equal and non-zero |
| `constant_magnitude` | every \|a_j\| equal and non-zero, with differing signs |
| `valid` | every other finite vector, including vectors with some zeros |

**Consequences:**
- **Ranking-based metrics** (FA, SA, RA, SRA and their sensitivity versions, Spearman, Kendall) are **undefined** whenever either vector is not `valid`.
- **Signed cosine** is undefined only for a zero norm or a `non_finite` vector.
- **Undefined values** are NaN with a pair status, and are **never** replaced by 0, 1 or −1.
- **`non_finite` vectors** are flagged and investigated.
- **Valid vectors with some zeros** are retained under the tie protocol.

**[C] A boundary effect.**
- A `constant_magnitude` vector is undefined.
- A valid vector in which all but one feature are tied gets an expected FA close to the chance level k/d.

The stored diagnostics allow alternative thresholds in future research without recomputing attributions.

**[C] Exact zeros in the M5 logit pilot are explained, not failures** (verified per method on 2026-12-20; no comparison between methods):
- **Background-constant features.**
  - `word_freq_3d` (spambase) and `V19` (qsar-biodeg) are constant in the 100-instance background.
  - Being constant in the background is **not sufficient** for a zero attribution. GradientSHAP, DeepSHAP and KernelSHAP give exactly zero **if and only if the explained instance also takes that constant value**: every term w·(x_j − b_j), or the coalition value, then vanishes. KernelSHAP also treats such a feature as non-varying.
  - **Verified:**
    - spambase: 493 of the 500 subset instances match the background value. The 7 that do not get non-zero attributions for this feature, at every checkpoint (1,260 instance-checkpoints per method across both models and three seeds).
    - qsar: all 211 instances match.
- **One near-exact cancellation.**
  - 112 KernelSHAP vectors (qsar, logistic regression, seed 1, steps 45 and 1,083) have a second exact zero, at feature 34.
  - There, the instance value is within 1.6e-8 of the background mean, so the exact Shapley value w_j·(x_j − mean) is of order 1e-11 and is returned as 0.
  - These are the 112 vectors with tied magnitudes noted in M5.

Sparse benchmark datasets (for example Santander) may contain several such features. The diagnostics will quantify this, and these zeros enter Spearman and Kendall as ties.

**Per-vector diagnostics, stored for every (run, checkpoint, instance, method, target):**
- `vector_status`;
- `n_features`, `n_zero`, `zero_fraction`;
- `n_unique_values`, `n_unique_magnitudes`;
- `l1_norm`, `l2_norm`, `max_abs`, `magnitude_range`;
- `numerical_flags`, a bitmask: IG residual completeness; DeepLIFT, DeepSHAP and KernelSHAP completeness; state-level float64-check failure;
- `attribution_target`;
- the tie diagnostics of §4.

Dataset, split, model, seed and run come from the run metadata through the parent attribution artifact, so M4 and M5 data are not duplicated. The diagnostics are kept whether or not a vector is eligible for agreement, and the LIME R² stays in the M5 diagnostics.

**Degenerate-vector reports (confirmed as requested).**
- **What:** counts **and** percentages, always with their denominators, of every category.
- **Grouped by:**
  - attribution method, dataset, model architecture, training seed, training checkpoint, training regime and attribution target;
  - prediction confidence: |z| bins with fixed edges 0, 1, 2, 5, 10, 36.74, 745 and ∞;
  - prediction correctness (0.5), true class and predicted class.
- **Three separate views:**
  1. instance-checkpoint observations affected;
  2. unique instances affected at least once during training;
  3. the frequency with which each method produces degenerate vectors.
- These are produced independently of agreement eligibility. Degenerate vectors are not interpreted as method failures, and the reports are not a feature-level analysis.

### 6. Missing agreement and coverage [A]

**Policies:**
- **primary: complete case.** An instance contributes to a metric (at a given k) only if all 45 pairs are defined.
- **sensitivity: available pairs.** The mean over the defined pairs, storing the number and identities of the valid and invalid pairs.

**Quantified:**
- eligible instance counts and percentages;
- missingness by method and by pair;
- coverage by checkpoint, |z| bin and target;
- the difference in mean agreement between the policies;
- the difference in the association estimates between the policies.

All observations, exclusion reasons and eligibility flags are kept.

**Matched-instance sensitivity (D8, exact definition).**
- **Per run and analysis:**
  - let C be the set of checkpoints the analysis compares;
  - let E_c be the complete-case eligible instances at checkpoint c, for the metric and k concerned;
  - the matched set is M = ∩_{c ∈ C} E_c, and every checkpoint's global agreement is recomputed over M.
- **The analyses and their C:**

| Analysis | C |
|---|---|
| H1 overall | the 29 post-initialisation checkpoints |
| Early regime | its checkpoints |
| Late regime | its checkpoints |
| Initialisation-included sensitivity | the 30 checkpoints |
| Target comparison | the same labelled checkpoint under both targets |

- |M| and the excluded instances are reported. If |M| is below the model-state minimum (§18, R1), the run is `undefined: matched set too small` for this sensitivity analysis.

**Selection bias.**
- **Mechanism.** When degenerate vectors concentrate in particular regimes, complete-case aggregation removes those instances selectively. The regimes concerned are:
  - high |z| under the probability target (underflow at |z| > 745);
  - possibly initialisation;
  - particular datasets.
- **Consequence.** The global agreement then describes a filtered population, and associations with confidence or performance can be biased.
- **Mitigation.** Coverage by |z| bin and checkpoint, the available-pair policy and the matched-instance analysis are reported for this reason.
- **Pilot.** In the M5 logit pilot no vector was degenerate.

### 7. Numerical validation flags [A]

- Otherwise valid flagged vectors are **retained** in the primary analysis.
- **Numerical-exclusion sensitivity (D7, exact definition).**
  - **Policy:** complete case.
  - **Exclusion unit:** an **instance-checkpoint** (model state × instance) is excluded if any of its ten vectors has a non-zero `numerical_flags` bitmask. In practice these are mainly the residual IG completeness failures, 0.29% of MLP instance-checkpoints in the pilot.
  - **State-level failures:** a float64-check failure excludes the whole model state.
  - **What is kept:** the same instance's unaffected checkpoints, and every stored pairwise score. The exclusion acts only at aggregation.
  - **Report:** the number of excluded instance-checkpoints per model state and per method, and the resulting change in coverage.
- **Not flags:**
  - the GradientSHAP completeness gap, which holds only in expectation;
  - LIME's R². There is **no R² eligibility threshold**; the R² is preserved for future investigation.
- No numerical configuration is chosen for its effect on the performance–agreement relationship.

### 8. Chance-adjusted agreement [A]

**Definition:** FA_adj = (FA − k/d) / (1 − k/d), equivalent to Kuncheva's (2007) consistency index. It is reported with the chance level k/d.

**Properties:**
- it is affine in FA, and therefore in the tie-aware E[FA];
- it ranges from −k/(d − k) (when 2k ≤ d) to 1, with 0 at chance;
- it is undefined for k ≥ d.

**Use: descriptive only.** Within a dataset, d and k are fixed, so every association estimate and test is identical for FA and FA_adj; no separate test is run.

**Limitation.** The uniform null ignores real structure, such as dominant features that any method would pick, so above-chance agreement is not evidence of explanation quality.

No chance correction is introduced for SA, RA or SRA.

### 9. Global analysis: within-model relationships (E1, H1) [A]

**Estimate.** For each independent training run, r_S across checkpoints between full-test ROC-AUC and global agreement.

**Checkpoints and regimes:**
- **primary:** the 29 post-initialisation checkpoints;
- **initialisation:** a separate reference, and included only in a sensitivity analysis;
- **regimes:** early and late, using the existing validation-based definitions, analysed separately.

**Also computed:**
- partial Spearman controlling for training step;
- first-difference correlations (sensitivity);
- Pearson and Kendall τ-b (complementary);
- explanation-subset ROC-AUC (matched-sample sensitivity).

**H1 is a within-training association.**
- ROC-AUC and agreement both change with training, so **co-trending alone can produce a correlation across checkpoints**. H1 estimates association along training, not coupling beyond the shared trend, and not an effect of performance.
- **The partial correlation** removes only a linear trend in ranks. It is undefined when ROC-AUC (or agreement) is strictly monotone in step, i.e. when the control correlation is ±1. Such cases are **kept**, with status `undefined: control collinear`.
- **First differences and spacing.** With the log-spaced checkpoints, the first differences span 1-step intervals early and over 2,000 steps late.
- **Serial dependence.** Consecutive checkpoints are dependent. Checkpoint-level p-values are never used as inferential evidence.

**Averaging across the hierarchy (D1):**
- **primary:** the **arithmetic mean** of correlations at each level (run → dataset → family), and across families;
- **complementary:** the **median**;
- **sensitivity:** **Fisher z** averaging, z = artanh(r) with |r| clipped at 1 − 10⁻⁶. The clip bounds z at ±7.25; for comparison, r = 0.95 gives 1.83.
- **Recorded at every level:** the number of perfect correlations (|r| = 1, before clipping) and of undefined correlations, with their reasons.

### 10. Global analysis: between-model relationships (E2–E5) [A]

M6 provides the statistical infrastructure only. **E2–E5 are neither implemented nor executed in M6**; their configurations are approved separately.
- **E4 (H2):**
  - **primary:** within each dataset, the association across nonlinear configurations between configuration-level mean performance and agreement (means across seeds);
  - **complementary:** the variation across seeds within a configuration; the variation across all independently trained nonlinear models within the dataset.
- **E2 and E3:** condition-level estimates across seeds, preserving the pairing of seeds.
- **E5:** matching on validation performance, and the agreement differences between matched models.
- **Logistic regression:** a separate analytical reference.

The estimand functions take generic unit keys (dataset, condition, configuration, seed, step), so these experiments need no restructuring.

**[C]** A between-configuration rank association needs at least 10 configurations per dataset (the approved minimum, §18.2). E4's design must provide them; otherwise H2 is undefined for that dataset.

### 11. Instance-level analysis, RQ3 (E9, H3a, H3b) [A]

**Model states:**
- **primary:** the primary validation-selected checkpoint of each run;
- **sensitivity and training-dynamics analyses:** the other checkpoints.

**Outcome:** instance-level agreement (FA@3, mean over the 45 pairs, complete case).

**Primary relationships, on the logit scale** (stable at saturation):
- confidence: |z|;
- true-class probability: the signed true-class logit (2y − 1)·z, which has the same ranking as p_true.

**Class adjustment (D3):**
- **primary:** the **class-size-weighted mean of the within-class r_S**, (n₀ r₀ + n₁ r₁)/(n₀ + n₁). It requires **both** within-class correlations to be defined; otherwise the model state is undefined, with each class's reason recorded.
- **complementary:**
  - the unadjusted pooled r_S;
  - the equal-weighted mean (r₀ + r₁)/2, which also requires both classes;
  - the individual class results.

**Secondary relationships:**
- **Positive-class probability (D10), via z, unadjusted** (pooled within the model state).
  - **Relation to H3b, stated:**
    - within class 1, ranking by z equals ranking by (2y − 1)·z, so the class-1 correlation **equals** H3b's class-1 correlation;
    - within class 0, (2y − 1)·z = −z, so the class-0 correlation is **the negative** of H3b's.
  - The class-specific results are therefore equivalent to H3b up to sign. The unadjusted pooled correlation, and any weighted aggregate of the class results, can differ from H3b in size and sign, because it also contains the between-class difference in z and in agreement.
- **Correct versus incorrect:**
  - **estimates:** mean difference (correct − incorrect), median difference and Cliff's δ;
  - **eligibility:** within a class only when both subgroups have ≥ 30 instances (approved rule; §18, R2).

**Confidence-band comparisons (D4): supplementary, descriptive, no test.**
- **Eligibility:** within each model state and class eligible under the existing rule (≥ 30 correct and ≥ 30 incorrect).
- **Bands:** |z| is divided into quintile bands of that class's |z| at that state.
- **Per band:** n_correct, n_incorrect, and the mean and median agreement of each group, with their difference.
- **Overlap:**
  - the |z| range shared by the two groups;
  - the share of incorrect instances, and of correct instances, lying in bands that contain both groups.
- **Descriptive summary:** the mean of the within-band differences over bands containing both groups, weighted by the number of incorrect instances.
- **Coverage:** the number and share of eligible model states and classes.
- The explanation subset is not enlarged, and eligibility criteria are not relaxed.

**Complementary:**
- class-stratified results;
- descriptive summaries by probability bin;
- the approved calibration sensitivity analysis. It is relevant only to summaries binned or pooled on probability values across model states, because temperature scaling leaves within-state ranks unchanged.

**Dependence** (protocol §3):
- correctness is the sign of (2y − 1)·z;
- (2y − 1)·z = |z| for correct predictions and −|z| for incorrect ones.

Consequently:
- H3a and H3b are strongly dependent when accuracy is high;
- p_true and correctness are never entered together as independent predictors;
- repeated observations are never pooled across checkpoints, seeds or datasets.

### 12. Confirmatory hypotheses [A]

| | Hypothesis (directional research expectation) | Estimand | Unit, then aggregation |
|---|---|---|---|
| **H1** | Higher predictive performance during training is associated with greater attribution agreement. | r_S(full-test ROC-AUC, global agreement), across the 29 post-initialisation checkpoints | run → dataset (mean over seeds) → family |
| **H2** | Independently trained nonlinear configurations with higher predictive performance exhibit greater agreement. | the between-configuration association within each dataset (E4) | dataset → family |
| **H3a** | Predictions with greater confidence exhibit greater agreement. | class-size-weighted within-class r_S(agreement, \|z\|) at the primary checkpoint | run → dataset → family |
| **H3b** | Predictions with greater true-class probability exhibit greater agreement. | class-size-weighted within-class r_S(agreement, (2y − 1)·z) at the primary checkpoint | run → dataset → family |

**Settings common to all four:**
- FA at k = 3;
- the positive-class logit target;
- the mean over the 45 pairs;
- complete case;
- nonlinear models (MLP);
- arithmetic averaging;
- **two-sided** exact sign test across families.

**Reporting.**
- Positive, negative and inconclusive findings are reported alike.
- H2 stays in the confirmatory family and is evaluated when E4 is implemented.
- Agreement results are not examined in order to revise configurations or hypotheses.

### 13. Statistical inference [A]

**Hierarchy:** instances and checkpoints → independent training runs → seeds and configurations → datasets → **dataset families** (15 independent units; a design assumption) → the overall benchmark. Families are weighted equally.

**Reported for each applicable analysis:**
- the mean and median family-level effects;
- the SD and IQR;
- the number and percentage of positive, negative and exactly-zero effects;
- the eligible and ineligible datasets and families, with reasons;
- 95% family-level bootstrap intervals (10,000 resamples of whole families) for the mean and the median;
- the **exact two-sided sign test**, excluding exact zeros, whose count is reported separately;
- leave-one-family-out estimates;
- results by origin;
- an empirical-only sensitivity analysis (8 families).

**Minimum for inference (D5).**
- A sign test is run only with **≥ 6 non-zero eligible family effects**.
- The **minimum attainable two-sided p-value**, 2·(½)ⁿ, is always reported. It is 0.031 for n = 6, 0.0078 for n = 8, and 6.1·10⁻⁵ for n = 15.
- With fewer than 6, the result is `untestable: n_families < 6`, and the **descriptive estimates are still reported**.

**Discreteness** (two-sided p for x of n non-zero effects in one direction):

| n | x = n | n − 1 | n − 2 | n − 3 | n − 4 |
|---|---|---|---|---|---|
| 15 | 6.1e-5 | 9.8e-4 | 0.0074 | 0.035 | 0.12 |
| 14 | 1.2e-4 | 0.0018 | 0.013 | 0.057 | 0.18 |
| 12 | 4.9e-4 | 0.0063 | 0.039 | 0.15 | 0.39 |
| 8 | 0.0078 | 0.070 | 0.29 | | |
| 6 | 0.031 | 0.22 | | | |

With Holm over four hypotheses, the first step (α/4 = 0.0125) needs at least 13 of 15 families in one direction.

**Estimands and assumptions:**
- **Exact sign test:** H0: P(family effect > 0) = ½, i.e. directional consistency, the median direction. It assumes independent families, and no symmetry or distributional form.
- **Bootstrap interval:** uncertainty in the mean (and median) effect. Percentile intervals from 15 clusters can under-cover.
- These are different estimands; a disagreement between them is reported as such.

**Sign-flip test: included (confirmed) as a complementary sensitivity analysis** for the four confirmatory hypotheses. It does not replace the sign test.
- **Statistic:** the mean of the n non-zero family effects, compared exactly with its distribution over all 2ⁿ sign assignments.
- **Assumption (sign-flip invariance under H0):** the family effects are independent, and each is distributed symmetrically about 0. Under H0 the joint distribution is then unchanged by flipping any subset of signs, which makes the enumeration exact.
- **Differences from the sign test:**
  - it tests the mean (a location of the magnitudes), not just the direction;
  - it can be more powerful when the effects are of similar size;
  - it is more sensitive to one large family;
  - it needs the symmetry assumption, which the sign test does not.
- **Justification:** symmetry is plausible for correlation-scale effects under a null of no association, but it is not guaranteed, for example when the estimates are bounded and skewed near ±1. That is why this test is a complementary analysis.
- **Minimum:** the same ≥ 6 non-zero effects; the minimum attainable p is 2/2ⁿ.

### 14. Multiple-testing correction [A]

**Primary family: Holm over H1, H2, H3a and H3b, α = 0.05.**
- **Interim** (before E4): Holm with **p_H2 := 1**.
  - Holm-adjusted p-values are non-decreasing in every raw p-value, so the interim adjusted p-values of H1, H3a and H3b are upper bounds on their final values.
  - An interim rejection therefore remains a rejection.
- **Final:** recomputed with H2's p-value; both are reported.
- **If E4 is never run:** H2 is reported as "not evaluated", and m stays 4.
- **An untestable hypothesis** (fewer than 6 families) enters Holm with p := 1 (§18, R3).

**Secondary hypothesis families** (complete list; exact two-sided sign test across families; FDR q = 0.05 within each family):

| Family | Tests | m | Procedure | Dependence and justification |
|---|---|---|---|---|
| **S1a** H1, other top-k metrics | H1 with SA@3, RA@3, SRA@3 | 3 | **BH** | Same runs, checkpoints, performance variable and estimator. The metrics are nested functions of the same top-k sets (SRA ≤ RA ≤ FA; SRA ≤ SA ≤ FA), so the family effects are expected to be positively dependent (PRDS plausible). |
| **S1b** H1 by regime and trend | early regime; late regime; partial Spearman controlling for step (FA@3) | 3 | **BY** | Early and late use disjoint checkpoint sets of the same runs. The partial estimand removes the shared trend and can move against the raw association. The sign of the dependence cannot be determined, so no PRDS argument; BY is valid under any dependence. |
| **S2** H2, other top-k metrics | H2 with SA@3, RA@3, SRA@3 | 3 | **BH** | As S1a (evaluated with E4). |
| **S3a** H3a, other top-k metrics | H3a with SA@3, RA@3, SRA@3 | 3 | **BH** | As S1a: the same model states, predictor and estimator; nested metrics. |
| **S3b** H3b, other top-k metrics | H3b with SA@3, RA@3, SRA@3 | 3 | **BH** | As S3a. |
| **S4** other local relationships | positive-class logit, unadjusted; correct − incorrect mean difference (class-stratified, ≥ 30/≥ 30) | 2 | **BY** | Different estimands. The first mixes between- and within-class components (§11); the second is tied to H3b through the correctness–true-class-logit identity. The sign of the dependence cannot be determined, so BY. |

- **Additionally reported:** BY results for the BH families, as a robustness check (the PRDS argument is plausible but not provable for two-sided sign tests).
- **BY factors:** c(m) = Σ_{i ≤ m} 1/i = 1.83 for m = 3 and 1.5 for m = 2.

**Not tested** (descriptive or sensitivity):
- k = 5 and 10;
- SA⁰ and SRA⁰;
- available pairs; numerical exclusion; matched instances;
- the probability target; Fisher z; initialisation included; first differences; subset ROC-AUC;
- the complementary agreement metrics and associations; FA_adj;
- per pair, family cells, family-balanced and leave-one-method-out results;
- confidence bands; logistic regression.

Sensitivity analyses are assessed by the changes in effect size, direction, consistency and coverage. **E2, E3 and E5** define their own families with their designs.

Instances, checkpoints, seeds and method pairs are never treated as independent dataset-level replications.

### 15. Engineering, architecture and validation

**Two layers.** Agreement computation (data products) is separated from statistical analysis (estimands and inference).

**`farel.agreement` (new):**
- `pairs.py`: the 45 pair indices, family cells and effective weights.
- `topk.py`: P and π; the expected FA, SA, RA and SRA, plus SA⁰ and SRA⁰, as matrix operations. An exhaustive-enumeration reference is kept in the tests only.
- `metrics.py`: mid-rank Spearman, pairwise-sign Kendall τ-b and cosine, with statuses; vectorised over the 10 methods of each (model state, instance).
- `vectors.py`: the vector status and the diagnostics of §5.
- **Stage `vector_diagnostics`** (version 1; parent: one attribution artifact): one row per (step, instance). It is independent of the agreement configuration.
- **Stage `agreements`** (version 1; parents: the ten attribution artifacts of one run × target; configuration: the k values, the metrics and the tie-protocol version):
  - long Parquet, one row per (step, instance, pair);
  - metrics as float32;
  - a uint8 status per metric group.

**`farel.analysis` (extended).** Reused from M4:
- `rank_association`, adding Kendall, Pearson and partial variants, and the perfect-correlation flag;
- `aggregate_levels`, adding arithmetic (default), median and Fisher options, and counts of perfect and undefined correlations;
- `family_summary`, adding the median, SD, IQR, positive/negative/zero counts, the sign test with minimum attainable p, the sign-flip test, the median bootstrap, empirical-only results and eligibility lists.

New modules:
- `aggregation.py`: pair → instance → model state, under each policy;
- `estimands.py`: the H1 trajectory estimates; the RQ3 estimates (class-adjusted, pooled, equal-weighted, per class; correctness differences; Cliff's δ; confidence bands); generic interfaces for E2–E5;
- `inference.py`: the exact sign test (`scipy.stats.binomtest`); the exact sign-flip test; Holm with interim and final results; BH and BY (`scipy.stats.false_discovery_control`, SciPy 1.18);
- **stage `analyses`** (parents: agreements, evaluations and selections; configuration: the SAP version and its SHA-256). It stores every intermediate estimate, eligibility table and test result.

**Reused, not duplicated:**
- M4 `evaluations`: z, |z|, (2y − 1)·z, correctness, temperature-scaled values, ROC-AUC per step and set, regimes;
- `farel.models.probability`;
- M5 attribution loaders, `FAMILIES`, diagnostics flags, `labelled_steps`.

**Commands:** `farel agreement run|report`; `farel analysis run|report`.

**Execution:**
- deterministic (no randomness in agreement; bootstrap seeds from `derive_seed`);
- each (run, target) is an independent task, ready for the M7 Slurm executor.

**Automated tests:**
- the original definitions (Krishna et al.) on hand-computed cases;
- symmetry, ranges, invariances and the orderings SRA ≤ RA ≤ FA and SRA ≤ SA ≤ FA;
- identical vectors (agreement 1 without ties; 0.75 in the tie example) and opposed vectors (cosine −1; SA = 0);
- exact ties and ties at the top-k boundary, against exhaustive enumeration;
- the zero-sign convention and SA⁰/SRA⁰;
- zero, constant, constant-magnitude and non-finite vectors;
- missingness, the aggregation policies, matched-instance intersections and numerical exclusion;
- chance adjustment;
- numerical precision (float32 storage against float64 reference values);
- hierarchical aggregation, with counts of perfect and undefined correlations;
- the class-adjusted estimators;
- the sign test, sign-flip test, Holm (interim and final), and BH and BY, against reference values;
- **synthetic hierarchies with known positive, negative and null relationships:**
  - estimate recovery;
  - the null rejection rate ≤ α;
  - the coverage of the bootstrap;
- the stage digests, caching, integrity and bitwise reproducibility.

**Development sequence.** Each step is committed when validated; implementation starts only when authorised.
1. The metric library (synthetic data only).
2. `vector_diagnostics` and the degenerate-vector reports (within-method; run on the pilot only when authorised).
3. The `agreements` stage, validated on synthetic data only.
4. Aggregation and inference, on synthetic hierarchies and reference values.
5. **SAP v2.0 frozen** in `analysis-protocol.md` and committed.
6. The pilot agreement run, only when authorised: integrity, caching, reproducibility and cost. **Pilot association estimates do not change the SAP;** any change is a dated, justified amendment.

**Estimates** (before execution; measured on the pilot before the benchmark):

| Item | Volume | Compute | Storage |
|---|---|---|---|
| Benchmark, logit target | 7,549 instances × 30 checkpoints × 10 runs = 2.26 M instance-states; 22.6 M vectors; 102 M pair rows | agreements ≈ 1–4 CPU-hours (dominated by Kendall at d = 500); diagnostics < 1 CPU-hour | agreements ≈ 2–4 GB compressed (≈ 6 GB raw); diagnostics ≈ 0.6–1.2 GB |
| Benchmark, probability target (labelled checkpoints, about 2.7 per run; both models) | about 9% of the logit volume | attributions ≈ 6 CPU-hours (range 4–8); agreements minutes | attributions ≈ 1.5 GB; agreements ≈ 0.2–0.4 GB |
| Statistical analyses | 15 families; 10,000 bootstrap resamples; 2¹⁵ sign patterns | minutes | < 100 MB |
| Pilot (3 datasets, 18 runs) | 218 k instance-states; 9.8 M pair rows | minutes | ≈ 0.3 GB |

### 16. Research scope [A]

- Preserved: benchmark-v6 and every approved M3, M4 and M5 configuration.
- Within scope: numerical validation and attribution-vector diagnostics.
- Not introduced: feature-level research analyses, dataset meta-features, model complexity, faithfulness or robustness experiments.
- Agreement is not interpreted as explanation quality.

### 17. Probability-target sensitivity analysis [A]

ADR-013 amendment 2 applies:
- 19 datasets, the four labelled checkpoints, ten methods;
- the MLP, and logistic regression reported separately (D11);
- the same instances, model states, configurations, background and random numbers as the logit target;
- comparisons on matched checkpoints and instances.

**Analyses covered:**
- H3a and H3b at the primary checkpoint;
- global agreement levels at the matched labelled checkpoints.

**Not covered:** H1. There are at most four checkpoints, and the results are not extrapolated to the trajectory.

**Interpretation of saturation:**
- For Saliency and Input × Gradient, the probability-target vector is a positive multiple of the logit-target vector, so their pair agrees identically under both targets.
- The other methods change in ways that depend on the reference and background (ADR-013 clarification and refinement).

### 18. Final review items before the SAP is frozen

#### 18.1 D5–D8: exact definitions and thresholds

| Item | Definition and threshold |
|---|---|
| **D5a** Approved sample sizes kept | Rank associations need ≥ 10 observations (protocol §6). Regime-specific trajectory estimates need ≥ 5 checkpoints. Correct-versus-incorrect comparisons need ≥ 30 per subgroup. |
| **D5b** Inferential sign test | Only with ≥ 6 non-zero eligible family effects; exact zeros are excluded and counted. Otherwise `untestable`, with the descriptive estimates kept. |
| **D5c** Minimum attainable p | 2·(½)ⁿ, reported with every sign test (and 2/2ⁿ for the sign-flip test). |
| **D6a** Primary multiplicity | Holm, m = 4, α = 0.05. Interim: p_H2 := 1. Final: recomputed with H2's p-value. |
| **D6b** Secondary multiplicity | Families S1a, S1b, S2, S3a, S3b, S4; BH or BY as justified in §14. |
| **D7** Numerical exclusion | Complete case. Exclude each (model state, instance) whose ten vectors carry any numerical flag (float64-check failure: the whole state). Keep its unaffected checkpoints and all pairwise scores. |
| **D8** Matched instances | M = ∩_{c ∈ C} E_c per run and per compared checkpoint set C (§6). |

#### 18.2 Minimum sample requirements for each estimator

| Estimator | Requirement | Otherwise |
|---|---|---|
| Top-k metric (pair) | k < d; both vectors `valid` | `k_ineligible` or `undefined: degenerate_*` |
| Spearman, Kendall (pair) | both vectors `valid` (non-constant \|a\|) | `undefined: degenerate_*` |
| Cosine (pair) | both norms > 0 and finite | `undefined: zero_norm` |
| Instance agreement, complete case | all 45 pairs defined | `incomplete` |
| Instance agreement, available pairs | ≥ 1 defined pair (count stored) | `undefined: no pair` |
| **Model-state global agreement** | **≥ 30 eligible instances (R1)** | `undefined: n_instances < 30` |
| H1 r_S, r_P, τ_b (29 checkpoints) | ≥ 10 eligible checkpoints; neither series constant | `undefined: n < 10` / `constant input` |
| H1 per regime | ≥ 5 eligible checkpoints in the regime | `undefined: n < 5` |
| Partial r_S on step | as above, and the control correlation ≠ ±1 | `undefined: control collinear` |
| First-difference r_S | ≥ 10 differences between consecutive eligible checkpoints | `undefined: n < 10` |
| H3a, H3b (class-adjusted, equal-weighted) | each class ≥ 10 instances, with neither variable constant within the class; **both classes defined** | `undefined: class c (reason)` |
| Unadjusted pooled r_S (H3a, H3b, positive-class) | ≥ 10 instances, non-constant | `undefined` |
| Correct − incorrect (difference, median, Cliff's δ) | within a class: ≥ 30 correct and ≥ 30 incorrect (R2 for combining classes) | `insufficient` |
| Confidence bands (descriptive) | class eligible as above; band values reported with their n | not reported for that class |
| Between-configuration association (H2) | ≥ 10 configurations per dataset (E4 design) | `undefined: n < 10` |
| Dataset estimate | ≥ 1 defined run (mean of defined runs; counts reported) (R5) | `undefined` |
| Family estimate | ≥ 1 defined dataset (counts reported) | `undefined` |
| Sign test; sign-flip test | ≥ 6 non-zero family effects | `untestable` (descriptive kept) |
| Family bootstrap interval | ≥ 6 defined family effects (R4) | not reported |
| Leave-one-family-out | reported for each family when the full estimate is defined | – |

#### 18.3 Remaining methodological inconsistencies, and recommendations ([R], for confirmation)

- **R1. A minimum for the model-state global agreement.** No previously approved rule covers the mean over instances. **Recommended:** ≥ 30 eligible instances, applying the approved 30-observation minimum. It binds only under heavy degeneracy; no logit pilot vector was degenerate. **Alternative:** the generic minimum of 10.
- **R2. Combining classes for correct versus incorrect.** D3 requires both classes for H3. The ≥ 30/≥ 30 rule per class would leave almost no model state with both classes eligible (pilot: none). **Recommended:** the model-state estimate is the class-size-weighted mean over the **eligible** classes (one or two), recording which. Requiring both classes is a sensitivity analysis. The asymmetry with D3 is stated explicitly.
- **R3. Untestable tests inside a correction family.** **Recommended:** a pre-specified test that is `untestable` enters Holm, BH or BY with p := 1, so m stays as pre-specified. This mirrors the interim H2 rule and never makes a correction less conservative. **Alternative:** drop it from m, which is less conservative and makes m depend on the data.
- **R4. Minimum families for intervals.** **Recommended:** the same ≥ 6 rule for the family-bootstrap intervals as for the tests. The current M4 code computes an interval from 2 families, and a percentile interval from fewer than 6 resampled values is degenerate.
- **R5. Partially defined units.** **Recommended:** keep the existing M4 behaviour. A dataset (family) estimate is the mean of its defined runs (datasets), with the defined and undefined counts reported. **Alternative:** require all 5 seeds per dataset, which would discard information.
- **Noted, no decision needed:**
  - the matched-instance set can fall below R1 for some runs (handled by status);
  - under the probability target, complete case removes the |z| > 745 instances from H3a, so that sensitivity analysis is truncated at the most confident end (coverage reported);
  - the Fisher-z clip value is arbitrary, so perfect-correlation counts are reported;
  - Holm is valid under the strong dependence between H3a and H3b;
  - the empirical-only analysis has 8 families, so its sign test remains possible (minimum p 0.0078);
  - the k = 10 analysis has 12 families.

#### 18.4 Diagnostic reports

Confirmed as specified in §5: counts **and** percentages with denominators, for every vector category, by every requested grouping, in three separate views (observations, unique instances, per-method frequency), produced independently of agreement eligibility.

### References

- Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS B* 57(1).
- Benjamini, Y. & Yekutieli, D. (2001). The control of the false discovery rate in multiple testing under dependency. *Annals of Statistics* 29(4).
- Cliff, N. (1993). Dominance statistics: ordinal analyses to answer ordinal questions. *Psychological Bulletin* 114(3).
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2).
- Krishna, S., Han, T., et al. (2024). The disagreement problem in explainable machine learning: a practitioner's perspective. *TMLR*. arXiv:2202.01602. FA, RA, SA and SRA are defined in §3.2 and Appendix A.1, with top-k by magnitude; no tie rule is given. The practitioner interviews are in §3.1.
- Kuncheva, L. I. (2007). A stability index for feature selection. *Proc. IASTED Artificial Intelligence and Applications*, 390–395.
- Rajbahadur, G. K., Wang, S., Oliva, G. A., Kamei, Y. & Hassan, A. E. (2022). The impact of feature importance methods on the interpretation of defect classifiers. *IEEE TSE*. doi:10.1109/TSE.2021.3056941.
- Slack, D., et al. (2020). Fooling LIME and SHAP: adversarial attacks on post hoc explanation methods. *AIES 2020*. arXiv:1911.02508.

## Part II: statistical analysis plan v2.0 (draft)

**Status: draft.** After the project lead confirms R1–R5, it is written to [analysis-protocol.md](../analysis-protocol.md) as v2.0. It is frozen by a dated commit, with its SHA-256 recorded in every `analyses` artifact, **before any between-method agreement is computed**. Later changes are dated deviations with reasons.

**Unchanged from protocol v1.1 unless stated:**
- units and dependence;
- performance metrics;
- instance-level quantities;
- regimes;
- NaN-with-status;
- logistic regression analysed separately;
- no naive pooling.

**Changed from v1.1:** arithmetic instead of Fisher-z averaging (D1).

### II.1 Data and units

- **Benchmark:** benchmark-v6, 19 datasets in 15 families.
- **Models:** the MLP is confirmatory; logistic regression is the separate reference.
- **Runs:** 5 seeds per dataset and model.
- **Instances:** the explanation subsets, 114–500 instances each.
- **Agreement observations:**
  - logit target: all 30 checkpoints;
  - probability target: the labelled checkpoints;
  - one value per (model state, instance, pair, metric, k).
- **Hierarchy:** instance → model state → run → dataset → family (the independent unit).

### II.2 Variables

| Role | Variable |
|---|---|
| Agreement (primary) | FA@3, 45-pair mean, complete case |
| Agreement (secondary) | SA@3, RA@3, SRA@3 (three-valued sign) |
| Agreement (complementary) | ρ^attr and τ_b^attr on \|a\|; signed cos^attr; FA_adj and k/d (descriptive) |
| Agreement (sensitivity) | k = 5, 10; SA⁰, SRA⁰ |
| Global performance | ROC-AUC on the full test set (primary); on the explanation subset (matched sensitivity) |
| Local quantities | \|z\|; (2y − 1)·z; z; correctness at 0.5 (sensitivity thresholds per v1.1); true class |

### II.3 Classification of analyses

| Class | Analyses | Inference |
|---|---|---|
| **Confirmatory** | H1 (E1); H2 (E4, when available); H3a, H3b (E9, primary checkpoint) | exact two-sided sign test across families (≥ 6 non-zero); Holm m = 4, α = 0.05; interim p_H2 := 1 |
| **Secondary** | S1a, S1b, S2, S3a, S3b, S4 (§14) | exact sign test; BH (S1a, S2, S3a, S3b) or BY (S1b, S4), q = 0.05; BY also reported for the BH families |
| **Complementary** | agreement by Spearman, Kendall and cosine; Pearson and Kendall associations (H1); medians; FA_adj levels; unadjusted pooled, equal-weighted and per-class RQ3 estimates; median difference and Cliff's δ; the sign-flip test; bootstrap intervals | effect sizes and intervals; no additional tests |
| **Sensitivity** | k = 5, 10 (matched datasets); SA⁰, SRA⁰; available pairs; numerical exclusion; matched instances; initialisation included; subset ROC-AUC; first differences; Fisher-z averaging; the minimum-validation-loss and other labelled checkpoints for RQ3; the probability target (H3a and H3b at the primary checkpoint; matched-checkpoint global levels; **not H1**); temperature scaling (binned summaries only); empirical-only; leave-one-family-out; by origin; both classes required for correctness (R2) | changes in effect size, direction, consistency and coverage |
| **Supplementary, descriptive** | confidence-band comparisons (D4) | none |
| **Descriptive and heterogeneity** | per pair; family cells; family-balanced; leave-one-method-out; degenerate-vector, coverage and flag reports; LIME R² | none |
| **Exploratory** (labelled) | logistic regression (all estimands, including the probability target); the mixed-effects model and shift-share decomposition (deferred); anything not listed | none confirmatory |

### II.4 Estimation rules

- **Instance agreement:** the mean over the 45 pairs (complete case primary).
- **Model-state agreement:** the mean over eligible instances (≥ 30; R1).
- **H1:** per run, r_S over the 29 post-initialisation checkpoints (≥ 10); regimes ≥ 5.
- **H3a and H3b:** per primary-checkpoint state, the class-size-weighted within-class r_S, with both classes defined (each ≥ 10).
- **Aggregation:** run → dataset (mean over seeds) → family (mean over datasets) → across families. The arithmetic mean is primary, the median complementary and Fisher z a sensitivity analysis. Counts of perfect and undefined correlations are kept at every level.
- **Family-level summaries and tests:** §13; minimum sizes in §18.2.

### II.5 Status codes (never imputed)

| Level | Codes |
|---|---|
| Vector | `valid`, `non_finite`, `all_zero`, `constant_nonzero`, `constant_magnitude` |
| Pair | `ok`, `undefined: degenerate_a / degenerate_b / degenerate_both`, `undefined: zero_norm`, `k_ineligible` |
| Instance | `complete`, `incomplete` (with the number of valid pairs), `excluded: numerical flag` (sensitivity only) |
| Model state | `ok`, `undefined: n_instances < 30`, `undefined: matched set too small`, `excluded: float64 check` |
| Association | `ok`, `undefined: n < min`, `undefined: constant input`, `undefined: control collinear`, `undefined: class c (reason)`, `insufficient: subgroup < 30` |
| Family test | `ok`, `untestable: n_families < 6` (p := 1 inside a correction family, R3) |

### II.6 Interpretation rules

- Two-sided tests; positive, negative and null findings are reported alike.
- H1 is a within-training association; co-trending is acknowledged.
- Associations are not causal. Agreement is not explanation quality, and confidence is not correctness.
- Probability-target results are not extrapolated to the trajectory.
- Pilot results are engineering checks only.
