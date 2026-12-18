# M6 proposal: attribution agreement and the confirmatory analysis protocol

**Status: proposal for approval (2026-12-18). Nothing in this document is implemented, and no between-method agreement has been computed.** M6 implementation and the full benchmark experiments require the project lead's authorisation.

**Purpose.** This proposal fixes, before any agreement value is observed:
- how agreement between two attribution vectors is measured;
- how the 45 method pairs and four families are summarised;
- how ties, zero or constant vectors and numerical failure flags are handled;
- the primary hypotheses;
- the statistical inference and the multiple-testing procedure.

Once approved, these complete version 2 of the [analysis protocol](../analysis-protocol.md).

**Fixed constraints:**
- RQ1–RQ3 only (ADR-006). Benchmark-v6, the training protocol and the selection rules are unchanged.
- [ADR-013](../decisions/013-attribution-generation.md) with amendment 1: ten methods; positive-class logit primary; all 30 checkpoints; frozen budgets; numerical flags retained.
- [Analysis protocol v1.1](../analysis-protocol.md):
  - dependence hierarchy: family ⊃ dataset ⊃ run ⊃ checkpoint ⊃ instance;
  - 15 dataset-family units for research-level inference;
  - logistic regression analysed separately;
  - confidence and true-class probability primary in RQ3;
  - correct-versus-incorrect comparisons secondary, with the ≥ 30 rule;
  - no naive pooling across checkpoints or seeds;
  - NaN-with-status, never zero.
- No causal, confidence-as-correctness or agreement-as-faithfulness claims. No feature-level analysis.
- **Choices are made a priori**, from the definitions of the metrics and the structure of the design. None is chosen for whether it produces an expected performance–agreement relationship.

**Relevant facts from the M5 pilot** (per-method diagnostics only, no agreement):
- No logit-target attribution vector was zero or constant (all ten methods, both models; 2,179,800 vectors).
- Ties in |attribution| occurred in 112 of those vectors, all KernelSHAP on logistic regression.
- Under the probability target, zero vectors now arise only at |z| ≳ 745, for either class.
- Residual numerical flags: IG completeness 0.29% of MLP instance-checkpoints (after the 1,000-step level). LIME's surrogate R² is lower on MLPs (median per run 0.86–0.93 for the logit).

## Summary of decisions for approval

| # | Decision | Recommendation |
|---|---|---|
| G1 | Unit of agreement | Instance level: one value per (model state, instance, method pair). Global agreement of a model state = mean over its explanation subset. |
| G2 | **Primary agreement metric** | **Spearman rank correlation of absolute attributions** (feature-importance ranking, all features; average ranks for ties) |
| G3 | Secondary metrics | Signed Spearman; sign agreement; top-k feature agreement (FA), rank agreement (RA), sign agreement (SA) and signed rank agreement (SRA) with k_d = min(d − 1, max(3, ⌈0.1·d⌉)) and tie-aware top-k sets; cosine similarity of signed vectors |
| G4 | Ties, zero and constant vectors | Average ranks. Undefined values (a constant vector) are NaN with a status, excluded from that pair's mean and counted; never set to 0, 1 or −1. Two sensitivity analyses. |
| G5 | Aggregation over the 45 pairs | **Primary: unweighted mean over all 45 pairs** (each method appears in 9 pairs). Secondary: the 10 family cells (4 within-family, 6 between-family), the 45 individual pairs, leave-one-method-out. |
| G6 | Logistic regression | Reported separately and descriptively; excluded from the confirmatory tests. Several pairs agree by construction for a linear logit. |
| G7 | Numerical flags | No exclusion in the primary analysis. A pre-specified sensitivity analysis drops instance-checkpoints with any residual completeness flag in the pair. No LIME R² threshold. Flag counts reported per model state. |
| G8 | Primary hypotheses | Three two-sided confirmatory hypotheses on MLPs (E1 global trajectory; E9 local confidence; E9 local true-class logit). Details below. |
| G9 | Model states for local hypotheses | Primary checkpoint of each run (one state per run); all checkpoints secondary |
| G10 | Statistical inference | Family-level estimates. Primary test: two-sided exact sign-flip randomisation test across the 15 families. Family-cluster bootstrap 95% CIs (10,000 resamples). Leave-one-family-out, by-origin results, and counts of positive and negative family estimates. |
| G11 | Multiple testing | Primary: Holm, family-wise α = 0.05 over H1–H3. Secondary: Benjamini–Hochberg q = 0.05 within each pre-declared secondary family. Exploratory analyses labelled, uncorrected. |
| G12 | Probability target | Sensitivity analysis only. Recommended: extend to the benchmark's labelled checkpoints (≈ 10 CPU-hours). |
| G13 | Minimum sizes | Rank association needs ≥ 10 observations (trajectories have 29). Class strata ≥ 30 (protocol v1.1). |
| G14 | Implementation and pilot | New stage `agreements` (parents: a run's ten attribution artifacts). Validated on synthetic cases with known agreement, then on the pilot. Pilot association results are not used to change the protocol. |

## G1 Unit of agreement

For model state s (run × checkpoint), instance i and method pair (m, m′), let a_m, a_m′ ∈ ℝ^d be the stored signed attribution vectors for the positive-class logit.
- **Local agreement:** A(s, i, m, m′) = metric(a_m, a_m′).
- **Instance summary:** Ā(s, i) = the mean over pairs (G5).
- **Global agreement:** Ā(s) = the mean of Ā(s, i) over the explanation subset (114–500 instances).

This matches the research plan: global agreement is the average of local agreement, which keeps the global–local decomposition (protocol §5) exact.

**True-class orientation does not matter.** The true-class attributions are (2y − 1)·a. That flips the sign of both vectors together, and every metric below is invariant to a common sign flip.

## G2 Primary agreement metric

**Recommendation:** Spearman's ρ between |a_m| and |a_m′|, over all d features, with average ranks for ties.

| Candidate | For | Against |
|---|---|---|
| **Spearman on \|a\|** (recommended) | Uses all features, so no arbitrary k. Invariant to each method's scale and units (slopes, contributions, surrogate coefficients). Bounded, null expectation 0 for every d. Standard measure of importance-ranking agreement. | Ignores sign (covered by G3). Small d gives a coarse statistic: d = 5 has few attainable values, which averaging over instances mitigates. |
| Signed Spearman | Sensitive to sign and magnitude | Mixes two things: strongly negative features rank at the bottom, so a sign difference reads as maximal rank disagreement. Slope methods (Saliency, SmoothGrad, LIME) and contribution methods legitimately differ in sign when x_j is below the reference. |
| Kendall τ-b | Better small-sample behaviour, clearer interpretation | O(d²) per pair: 45 pairs × ~3 × 10⁶ instance-states. Nearly monotone in Spearman for these d. |
| Top-k overlap (FA; Krishna et al.) | Focuses on the most important features | Needs k, and d ranges from 5 to 500, so any fixed k means different things across datasets |
| Cosine similarity | Sign-aware, uses magnitudes | Not invariant to per-method monotone rescaling; dominated by the largest components |

## G3 Secondary metrics

Each is computed per (model state, instance, pair):
- **signed Spearman ρ**;
- **sign agreement:** the share of features with the same sign, among features where at least one method is non-zero;
- **Krishna-style top-k metrics:** feature agreement (FA), rank agreement (RA), sign agreement (SA) and signed rank agreement (SRA);
- **cosine similarity** of the signed vectors.

**Choice of k** for the top-k metrics:
- **Default:** k_d = min(d − 1, max(3, ⌈0.1·d⌉)). This gives 3 for d ≤ 30, 6 for spambase (d = 57), 20 for Santander (d = 200) and 50 for madelon (d = 500).
- **Sensitivity:** k = 5 for d ≥ 6.

**Tie-aware top-k:** when tied |a| values straddle the k-th position, the top-k metrics take their expected value under uniform random tie-breaking, computed exactly. They are not broken by feature index.

## G4 Ties, zero and constant vectors

- **Ties:** average ranks (Spearman = Pearson on mid-ranks).
- **Undefined values:** if either vector is constant (including all-zero), Spearman, signed Spearman and cosine are undefined. They are recorded as **NaN with a status**:
  - `constant_a`, `constant_b`, `both_constant`;
  - `identical`, when the vectors are bitwise equal.

  They are excluded from that pair's mean, and the count is reported per model state and pair. They are **never imputed as 0, 1 or −1**, because any imputed value would move the association estimates.
- **Instance summary:** the mean over defined pairs, with the number of defined pairs recorded.
- **Sensitivity analyses:**
  - complete-case: only instances with all 45 pairs defined;
  - boundary imputation: `identical` = 1 and other undefined values = 0.

  Both are reported only if any undefined value occurs.
- **Near-constant vectors** (for example probability-target vectors for |z| > 36.74, now accurate but tiny) are computed as they are. No magnitude threshold is applied, because the metrics are scale-free.

## G5 Aggregation over the 45 pairs and four families

- **Primary:** the unweighted mean over all 45 pairs. Each method appears in exactly 9 pairs, so every method carries equal weight.
- **Alternative (not recommended as primary):** the family-balanced mean over the 10 family cells. It gives the families equal weight, but with families of size 2, 3, 3 and 2 it weights methods unequally: a method in a 2-member family gets more weight.
- **Secondary results, reported in full:**
  - the four within-family cells (1 + 3 + 3 + 1 = 8 pairs) and the six between-family cells (37 pairs);
  - all 45 pairs individually;
  - leave-one-method-out means (10).

  These show whether an association is carried by particular methods or families. They are interpreted descriptively, with BH control within the per-pair family (G11).

## G6 Logistic regression

For a linear logit, Saliency and SmoothGrad are identical, and Input × Gradient, IG, DeepLIFT and Feature Ablation coincide (M5 closed forms). Several pairs therefore agree perfectly by construction, independent of performance.

Logistic regression is reported **separately and descriptively**, as the linear reference, and is **excluded from the confirmatory tests** H1–H3. This is consistent with protocol §1.

## G7 Numerical failure flags

Flags are recorded per (instance, checkpoint, method).

| Flag | Primary analysis | Sensitivity analysis |
|---|---|---|
| IG completeness, residual after 1,000 steps (0.29% of MLP instance-checkpoints in the pilot) | Included | Exclude instance-checkpoints where either method of the pair is flagged |
| DeepLIFT, DeepSHAP, KernelSHAP completeness (no flags in the pilot) | Included | Same rule |
| Float64 conversion check (no failures) | Included | A model state that fails is reported and excluded from a dedicated sensitivity analysis |
| LIME surrogate R² | Included; **no threshold**. A cut-off would select instances on surrogate fit, which depends on local model nonlinearity, and through it on |z|. | Descriptive: agreement of LIME pairs reported by R² tertile |
| GradientSHAP expected completeness gap | Descriptive only (completeness holds only in expectation) | – |
| Stochastic-method stability (lower tail; pilot) | Reported alongside | – |

## G8 Primary hypotheses

All three are confirmatory and two-sided. They concern **MLPs**, with the primary metric (G2) and the primary aggregation (G5). The direction of any association is not assumed.

**H1 (RQ1, E1): global trajectory association.**
- **Estimate:** within each run, Spearman's ρ across the 29 post-initialisation checkpoints (steps 1–10,000) between full-test ROC-AUC and global agreement Ā(s). This is aggregated with Fisher z: run → dataset → family.
- **H0:** the mean family-level estimate is 0.
- **Secondary analyses:**
  - the same association per regime (early: steps 1 to the primary checkpoint; late: after it, protocol §4);
  - explanation-subset ROC-AUC instead of full-test ROC-AUC;
  - the minimum-validation-loss selection.
- **Note:** the log-spaced checkpoints weight early training heavily, and checkpoint order is confounded with training time. This estimate describes co-variation along training, not an effect of performance. RQ2's experiments (E2, E3, E5, E6) address mechanism.

**H2 (RQ3, E9): local association with confidence.**
- **Estimate:** within each model state, the association between instance-level agreement Ā(s, i) and confidence |z|, adjusted for the true class. Spearman ρ is computed within each class, combined by Fisher z weighted by n − 3, then aggregated run → dataset → family.
- **Model states:** primary checkpoints only (G9).
- **H0:** the family-level mean is 0.

**H3 (RQ3, E9): local association with the true-class logit.**
- **Estimate:** as H2, with (2y − 1)·z, the true-class logit (equivalent in rank to p_true), instead of |z|.
- **H0:** the family-level mean is 0.

**Pre-declared secondary families** (BH within each):
- **Global:** H1's variants; E4 between-model association, once E4 is approved; regimes; secondary metrics.
- **Local:**
  - associations within correctness strata, where both cells have ≥ 30 instances (protocol v1.1);
  - correct-versus-incorrect differences within class;
  - positive-class probability;
  - the sensitivity thresholds;
  - all checkpoints (G9).
- **Robustness:** leave-one-method-out; within- versus between-family cells; the numerical-flag sensitivity analysis; the probability target (G12).

RQ2 hypotheses for E2, E3, E5 and E6 are pre-registered with each experiment's design. They are outside this proposal.

## G9 Model states for the local hypotheses

- **Primary:** one model state per run, the primary selected checkpoint. This avoids weighting runs by their number of checkpoints, and avoids pooling the dependent checkpoints of one run.
- **Secondary:** all 30 checkpoints, with estimates computed per checkpoint and summarised per regime.

## G10 Statistical inference

- **Primary test:** a two-sided **sign-flip randomisation test** on the 15 family-level estimates. It is exact: all 2¹⁵ = 32,768 sign patterns are enumerated. It assumes only that the family estimates are symmetric about 0 under H0, and it stays valid with 15 clusters, where bootstrap coverage is doubtful.
- **Effect sizes:**
  - the family-level mean on the ρ scale (back-transformed from Fisher z);
  - a family-cluster bootstrap 95% CI (10,000 resamples), plus a Holm-adjusted CI for H1–H3;
  - the number of families with positive and with negative estimates;
  - leave-one-family-out ranges;
  - estimates by origin (empirical, artificial, simulated).
- **Secondary:** a mixed-effects model with random effects for family, dataset, run and instance (protocol §5).
- **Global–local link:** the shift-share decomposition (protocol §5), descriptive.

## G11 Multiple testing

| Level | Procedure |
|---|---|
| Primary H1–H3 (MLP) | Holm, family-wise α = 0.05 |
| Each pre-declared secondary family (G8) | Benjamini–Hochberg, q = 0.05 |
| Per-pair (45) and family-cell (10) results | BH within that family; descriptive interpretation |
| Logistic regression; anything not pre-declared | Exploratory, labelled as such, no correction |

## G12 Probability-target sensitivity analysis

The positive-class logit remains primary. Probability-target attributions use the translated representation of ADR-013 amendment 1. Agreement and H1–H3 are recomputed as a sensitivity analysis.

**Recommendation:** generate probability-target attributions for the benchmark's labelled checkpoints. That is ≈ 4 of 30 checkpoints, about 10 CPU-hours, and makes the sensitivity analysis cover all datasets rather than just the three pilot datasets.

**Alternative:** pilot only. That is cheaper, but covers only 3 of the 15 families.

## G13 Minimum sizes

- A rank association needs ≥ 10 observations (protocol §6 default, confirmed). Trajectories have 29 points, and explanation subsets have 114–500 instances.
- Class strata for local associations need ≥ 10 instances. Otherwise that class's within-state estimate is NaN with a status.
- Correct-versus-incorrect comparisons keep the ≥ 30-per-cell rule.

## G14 Implementation and validation plan (after approval)

- **Stage `agreements`**, version 1. Parents: the ten attribution artifacts of one run for one target. Contents:
  - per (step, instance, pair): primary and secondary metrics with status;
  - per (step, instance): pair-mean summaries;
  - per step: global agreement.
- **Storage estimate:** about 4 GB (float32) for the benchmark at the logit target.
- **Package `farel.agreement`:** the metric functions; an exact expected-overlap function for tie-aware top-k; the summaries.
- **The confirmatory analysis** extends `farel.analysis` (Fisher-z hierarchy, sign-flip test, cluster bootstrap, Holm and BH).
- **Validation before any real agreement is computed:**
  - synthetic vectors with known Spearman, ties, zero and constant cases, top-k tie expectations, and sign-flip invariance;
  - the logistic closed forms (pairs equal by construction must give exactly 1);
  - a sign-flip test on synthetic family estimates with known size;
  - Holm and BH against reference implementations.
- **Pilot:** agreements for the three pilot datasets, to check integrity, caching, reproducibility and cost. **The pilot association estimates are not used to modify this protocol.** Any deviation is recorded as a dated amendment with its reason.

## What is not decided here

- RQ2 experiment designs (E2, E3, E5, E6), the E4 model grid, and the full benchmark runs: each needs separate approval.
- HPC execution planning: KernelSHAP memory, and about 72 CPU-hours for benchmark attributions.
