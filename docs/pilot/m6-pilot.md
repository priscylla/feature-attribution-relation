# M6 pilot: agreement computation and the SAP v2.0 pipeline (2026-12-20)

**Purpose.** This pilot validates the implementation of M6 ([ADR-014](../decisions/014-agreement-and-analysis-plan.md)) on the **three approved pilot datasets**: MagicTelescope (openml-1120, d = 10), qsar-biodeg (openml-1494, d = 41) and spambase (openml-44, d = 57). It uses the existing M5 attribution artifacts: 18 runs (logistic regression and the MLP × seeds 0–2); the logit target at all 30 checkpoints; the probability target at the labelled checkpoints.

**Status of the results.** Everything below is **implementation validation and preliminary description**. It is not a confirmatory finding.
- With 3 dataset families, every family-level test is untestable by design (fewer than 6 families).
- Pilot results were not used to change the frozen protocol ([SAP v2.0](../analysis-protocol.md), commit `b89611b`). No methodological change was made.
- No benchmark dataset other than the pilot was processed.

**Provenance:**
- The SAP v2.0 freeze (`b89611b`) and its provenance record (`c60a831`) precede all M6 code.
- The agreement artifacts were computed at `a1de125` (clean tree).
- The analysis artifact used here was computed at `d4bdf03` (clean tree), after the fix in §6.
- The CSV outputs are in `reports/generated/m6-pilot/` (not versioned).
- **Corrected after review (§11):** the vector-diagnostics and agreement stages (version 2) and the analysis (version 3, `analysis-07b3693d57de`) were recomputed at `95419eb` (clean tree). Their outputs are in `reports/generated/m6-pilot-corrected/` (not versioned). Figures marked *(corrected)* below come from these artifacts; every other figure is unchanged by the corrections.

## 1. What was computed

| Stage | Artifacts | Rows | Compute (marker durations) | Storage |
|---|---|---|---|---|
| `vector_diagnostics` (one per attribution artifact) | 360 | 2,179,800 logit vectors + 197,980 probability vectors | 7 s | 131 MB |
| `agreements` (one per run × target) | 36 | 9.81 M logit + 0.89 M probability pair rows | 61 s | 92 MB |
| `analyses` (SAP v2.0) | 1 | 15 tables (16 after §11) | 54 s (56 s after §11) | 27 MB (26 MB) |

**Wall clock and memory** (one process, laptop):
- agreement run, logit: 69 s, peak RSS 1.27 GB;
- agreement run, probability: 15 s, 0.85 GB;
- analysis: 56 s, 1.54 GB.

## 2. Mathematical validation on the pilot artifacts

**Closed forms on logistic regression** (pairs that agree by construction for a linear logit):
- **FA@3 = 1 at every model state**, all checkpoints and all three datasets:
  - Input × Gradient, IG, DeepLIFT and Feature Ablation (all six pairs);
  - Saliency, SmoothGrad and LIME (all three pairs: all estimate the slope w);
  - DeepSHAP–KernelSHAP.
- **Spearman ρ^attr = 1 at every state** for Saliency–SmoothGrad and for the six pairs among Input × Gradient, IG, DeepLIFT and Feature Ablation. KernelSHAP is sampled for d = 41 and 57, so its low-ranked features differ slightly from DeepSHAP's; FA@3 is still 1.

**Stored against direct values.**
- The stored float32 metrics equal a direct float64 recomputation from the attribution vectors to ≤ 1e-6 (integration test).
- The metric library agrees with:
  - Krishna et al.'s definitions;
  - exhaustive enumeration of tie orderings;
  - `scipy` Spearman and Kendall τ-b (automated tests).

**Independent recomputation of the statistical pipeline.** For one MLP run, H1 and H3a were recomputed with separate code: raw pairs → complete-case instance means → state means → Spearman with the M4 ROC-AUC, and the class-weighted within-class Spearman at the primary checkpoint.
- **Result:** identical to 12 decimals (H1 −0.209852216749; H3a 0.169950664907).
- The dataset and family means equal the means of their run estimates.

**Ties** (exact equality of |a|):

| Target | Vectors with any tie | Tie group crossing the k = 3 / 5 / 10 boundary |
|---|---|---|
| Logit | 112 (KernelSHAP, logistic, qsar; the near-exact cancellation explained in ADR-014 §5 of the proposal) | 0 / 0 / 0 |
| Probability | 127 (MLP: Feature Ablation 41, GradientSHAP 81, Saliency 2, Input × Gradient 2, SmoothGrad 1) | 5 / 7 / 7 (the underflow zero vectors, plus 2 Feature Ablation vectors at k ≥ 5) |

**Zero-sign convention.** SA⁰ and SRA⁰ (no zero–zero credit) equal SA and SRA in every pilot instance, for both targets. No zero-valued feature entered a top-3 set of two methods at once.

## 3. Degenerate attribution vectors

Counts, percentages and denominators are in `reports/generated/m6-pilot/agreement/degenerate_*.csv`. They are reported by method, dataset, model, seed, checkpoint, regime, target, |z| bin, correctness, true class and predicted class, in three views.

| Target | Vectors | Non-valid | Detail |
|---|---|---|---|
| Logit | 2,179,800 (217,980 per method) | **0 (0%)** | every vector `valid` |
| Probability | 197,980 (19,798 per method: MLP 10,188 + logistic 9,610) | **5 (0.0025%)** | `all_zero`: Saliency 2, Input × Gradient 2, SmoothGrad 1 |

- **Probability zero vectors:** one qsar MLP instance in each of two runs (seeds 0 and 1) at step 10,000 (z = −757 and −802; float64 underflow at |z| ≥ 745). This is exactly the M5 finding.
- **Unique instances affected at least once:** one instance of 211 in each of two qsar MLP runs (seeds 0 and 1), and 0 elsewhere.
- **Not a failure.** These vectors are not interpreted as method failures: the exact probability-target attributions there are below float64 range.

## 4. Eligibility, coverage and missingness

| Target | Policy | State coverage (min / mean) | States below 30 eligible instances |
|---|---|---|---|
| Logit | complete case | 100% / 100% | 0 |
| Logit | available pairs | 100% / 100% | 0 |
| Logit | numerical-flag exclusion | 96.8% / 99.85% | 0 |
| Probability | complete case | 99.53% / 99.98% *(corrected; previously 97.6% / 99.97%, see §11)* | 0 |
| Probability | available pairs | 100% / 100% | 0 |
| Probability | numerical-flag exclusion | 92.9% / 99.72% *(corrected; previously 91.5%)* | 0 |

- **Missingness by pair** (logit): 0 undefined ranking metrics in all 45 pairs.
- **Probability** *(corrected)*: the 5 zero vectors fall on two instance-checkpoints (qsar MLP, step 10,000), with different numbers of degenerate methods. With q degenerate methods, 9q − q(q − 1)/2 pairs are undefined:
  - seed 0: Saliency and Input × Gradient (q = 2), so **17** undefined pairs and 28 valid pairs under the available-pair policy;
  - seed 1: Saliency, SmoothGrad and Input × Gradient (q = 3), so **24** undefined pairs and 21 valid pairs.

  The earlier text gave 24 for both; that figure was correct only for seed 1. Each instance is the only complete-case exclusion of its model state, for every metric including the cosine: 210 of 211, so 99.53% coverage. The exclusion reasons are in the analysis `exclusions` table.
- **Matched-instance sets** (intersection over the compared checkpoints): equal to the full subset in every run (211–500 instances), because no logit vector was degenerate.
- **Correctness eligibility** (≥ 30 correct and ≥ 30 incorrect per class), at the primary checkpoint:
  - logistic regression: MagicTelescope with `both` classes in 3 of 3 runs;
  - MLP: MagicTelescope `negative_only` in 3 of 3 runs;
  - qsar and spambase: `neither`, for both models.

  Across all logit checkpoints (FA@3): MLP `both` 34, `negative_only` 66, `positive_only` 28, `neither` 142 model states; logistic `both` 138, `negative_only` 39, `positive_only` 20, `neither` 73.
- **Confidence bands** (supplementary): produced only for the eligible MagicTelescope classes.

## 5. Sensitivity of aggregation (implementation check, descriptive)

**Complete case versus available pairs:**
- logit: identical, a maximum difference of 0;
- probability: the state means differ by at most 0.0051, from the zero vectors.

**Numerical-flag exclusion:**
- **Excluded instance-checkpoints:**
  - logit MLP: 319 of 108,990, exactly M5's 319 residual IG completeness flags;
  - probability MLP: 38 of 10,188. M5's 39 IG flags fall at 39 distinct instance-checkpoints; one is already excluded by complete case (an underflow instance);
  - logistic regression: 0.
- **Effect on estimates:**
  - state means change by ≤ 0.0031 (logit) and ≤ 0.0071 (probability);
  - H1 run-level estimates change by ≤ 0.011 (largest: spambase MLP seed 2, 0.201 → 0.212);
  - H3 class-weighted estimates by ≤ 0.0067.

**Fisher z versus arithmetic** (family level, descriptive): H1 MLP 0.212 (arithmetic) against 0.225 (Fisher z).

**Perfect correlations:**
- 84 run-level estimates have |r| = 1, all in the regime-specific trajectories (MLP late 64, MLP early 8, logistic late 12), mostly with 5 checkpoints, where Spearman is coarse.
- They are counted at every aggregation level.

**Partial correlation controlling for step** *(corrected reporting; values unchanged)*:
- **1,026 run-level estimates.** These are 18 training runs × 15–21 metrics (by d) × 3 policies, not 1,026 independent runs.
- **189 are undefined** (`control collinear`). All 189 come from **3 training runs**, the logistic spambase seeds 0–2, where full-test ROC-AUC is strictly monotone in step (3 × 21 metrics × 3 policies).
- **Collinear with step:**
  - performance only: 189;
  - agreement only: 0;
  - both: 0.

  Agreement is never perfectly monotone in step: the largest |r_S(agreement, step)| is 0.973.
- **Primary FA@3 specification** (MLP, logit, complete case): defined in **9 of 9 runs** (0 collinear). For logistic regression (exploratory), FA@3 complete case is undefined in 3 of 9 runs, all due to performance.
- These cases are kept with their status, as specified. Each estimate now records which variable is collinear, and its two control correlations.

**Probability versus logit target** (matched labelled checkpoints and instances; descriptive):
- mean FA@3 differences range from −0.005 (logistic, Magic) to −0.080 (logistic, spambase);
- Spearman differences range from +0.001 to −0.123;
- the matched set equals the eligible set except at the underflow instance.

## 6. Defect found and corrected during the pilot

**Problem.** In the first analysis artifact (`analysis-3dc8451caf28`, analyses stage version 1), the numerical-flag exclusion had **no effect at the state level** (0 instance-checkpoints excluded, against M5's 319 flags). The instance flags had been merged twice, so `state_agreement` saw suffixed column names. Local estimands were unaffected.

**Fix** (`d4bdf03`):
- the flags are merged once;
- `state_agreement` now refuses duplicate flag sources;
- a regression test was added;
- the analyses stage version was bumped to 2, so the affected artifact cannot be reused.

**Artifacts.**
- The corrected artifact is `analysis-b2b0e18aeff6`.
- The superseded version-1 artifact stays in the store, unreachable from the current code, and is not deleted.
- The protocol was not changed: this was an implementation defect, not a methodological amendment.

## 7. Preliminary descriptive results (not confirmatory)

**Global agreement at the primary checkpoint** (complete case, mean over seeds):

| Model | Dataset | FA@3 | FA_adj@3 (k/d) | FA@5 | FA@10 | Spearman | Kendall | Cosine |
|---|---|---|---|---|---|---|---|---|
| MLP | Magic | 0.688 | 0.555 (0.300) | 0.771 | – | 0.659 | 0.529 | 0.285 |
| MLP | qsar | 0.593 | 0.561 (0.073) | 0.634 | 0.690 | 0.690 | 0.547 | 0.498 |
| MLP | spambase | 0.547 | 0.522 (0.053) | 0.582 | 0.663 | 0.755 | 0.609 | 0.388 |
| Logistic | Magic | 0.824 | 0.749 (0.300) | 0.871 | – | 0.885 | 0.805 | 0.456 |
| Logistic | qsar | 0.620 | 0.590 (0.073) | 0.688 | 0.771 | 0.836 | 0.741 | 0.497 |
| Logistic | spambase | 0.602 | 0.580 (0.053) | 0.642 | 0.728 | 0.848 | 0.725 | 0.438 |

FA@10 is undefined for Magic because k ≥ d.

**Heterogeneity across method pairs (MLP, FA@3 at the primary checkpoint).**
- Within-family pairs agree more than between-family pairs: 0.80–0.83 against 0.49–0.66.
- The other-model-agnostic cell (Feature Ablation–LIME) is the lowest within-family cell: 0.34–0.62. This is consistent with the documented observation that LIME estimates a slope while Feature Ablation estimates a contribution.
- Lowest pair means over all states: Saliency with the Shapley estimators (0.36–0.37). Highest: IG–DeepLIFT (0.96).
- The family-balanced aggregate is 0.59–0.70.

**Within-run and local associations** (run-level Spearman; 3 seeds per dataset):
- **H1-type** (FA@3, 29 checkpoints):
  - MLP: Magic −0.21, −0.32, −0.30; qsar 0.58, 0.88, 0.78; spambase −0.18, 0.48, 0.20;
  - logistic regression (exploratory): 0.36 to 0.86, except qsar seed 1 (−0.15).
- **H3a-type** (class-weighted, primary checkpoint, MLP): Magic 0.17 to 0.24; qsar 0.07 to 0.31; spambase −0.08 to 0.17.
- **H3b-type:** similar to H3a.
- **Family level** (3 families): every test is untestable (minimum attainable p = 0.25). No inference is drawn.

These pilot values are heterogeneous in sign across datasets and seeds. **They are not evidence for or against any hypothesis.**

## 8. Caching, integrity and reproducibility

| Check | Result |
|---|---|
| Caching | Re-running `farel agreement run` (both targets) creates 0 new artifacts. `farel analysis run` reuses the analysis. |
| Integrity | `farel store verify --stage vector_diagnostics agreements analyses`: 398 artifacts, 0 failures |
| Reproducibility | All M6 stages recomputed in a fresh store (APFS clones of the upstream stages, without M6 artifacts): the same IDs, and **every file's SHA-256 identical**. That covers 360 vector-diagnostics, 36 agreement and both analysis artifacts (v1 and the corrected v2, 15 files). |
| Stage-version guard | `tests/data/agreement_stage_digest.json` covers the outputs of all three stages. |
| Protocol guard | The analysis records SAP 2.0 and its hash. The stage refuses to run if `docs/analysis-protocol.md` differs from the frozen file, and `tests/unit/test_protocol.py` fails on any change. |

## 9. Benchmark estimates (from the pilot and a synthetic timing probe)

**Timing probe** (pairwise agreement plus diagnostics, 10 methods): 0.52 ms per instance-state at d = 57, 4.0 ms at d = 200 and 20 ms at d = 500 (Kendall τ-b is quadratic in d). Peak memory is 2.0 GB at d = 500.

| Item | Estimate |
|---|---|
| Agreements, logit (2.26 M instance-states) | ≈ 1.3 CPU-hours of computation (madelon ≈ 0.85, Santander ≈ 0.17, the other 17 datasets ≈ 0.27), plus reading about 13 GB of attributions: **≈ 1.5–2 CPU-hours** |
| Agreements, probability (labelled checkpoints) | ≈ 0.15 CPU-hours |
| Vector diagnostics | ≈ 0.1 CPU-hours |
| Storage (measured compression: 0.39 kB per instance-state for agreements, 55 B per vector for diagnostics) | agreements ≈ 1 GB; vector diagnostics ≈ 1.4 GB; analysis ≈ 0.3 GB; **≈ 2.7 GB in total** |
| Analysis | ≈ 10–20 minutes. Memory grows with the instance table; see limitation 6. |
| Peak memory per agreement process | ≈ 2 GB at d = 500 (chunked) |

These replace the proposal's earlier estimates (agreements 2–4 GB, diagnostics 0.6–1.2 GB). The benchmark attribution total (ADR-013 amendment 2) is unchanged at about 78 CPU-hours.

## 10. Limitations

1. **Three pilot families.** No family-level inference is possible. The pilot validates the pipeline's handling of untestable hypotheses (p = 1 placeholders, undefined raw p-values, `reject` left empty), not its power.
2. **No degenerate logit vectors.** The complete-case, matched-instance and available-pair machinery is exercised only by the probability target and by the synthetic tests.
3. **SA⁰ and SRA⁰ equal SA and SRA in the pilot.** The zero-sign sensitivity analysis is validated by synthetic tests only.
4. **Correctness analyses have low coverage**, as anticipated (proposal §11): only MagicTelescope has an eligible class at the primary checkpoint.
5. **Regime-specific trajectories** with few checkpoints produce coarse and sometimes perfect correlations. The partial correlation on step is undefined for 3 of 18 training runs (all logistic spambase, performance monotone in step) and for none of the MLP runs (corrected wording; §5).
6. **Analysis memory.** The `analyses` stage holds every run's instance table in memory (1.5 GB peak for the pilot). At about 10× the pilot volume, the benchmark analysis should stream or partition per-run tables. This is routine engineering for M7 (stage runner); the method is unchanged.
7. **Platform.** One platform; timings come from a laptop.
8. **Superseded artifacts.** The version-1 analysis artifact is superseded (§6) and retained, as are the M5 superseded and quarantined artifacts.

## 11. Corrections after review (2026-12-20)

These corrections followed the project lead's review of the pilot report. They are implementation and reporting corrections. **The frozen SAP v2.0 is unchanged.** Code is at `95419eb`, with regression tests for each item.

| Stage | Version change | Corrected artifacts |
|---|---|---|
| `vector_diagnostics` | 1 → 2 | 360 |
| `agreements` | 1 → 2 | 36 |
| `analyses` | 2 → 3 | `analysis-07b3693d57de` |

Every superseded artifact stays in the store, and none is deleted. Comparison outputs are in `reports/generated/m6-pilot-corrected/validation/`.

### 11.1 Numerical stability of norms (defect)

**Problem.** The cosine and the L1/L2 diagnostics used sqrt(Σ x²). For finite non-zero vectors with magnitudes below about 1e-154, the squares underflow to 0. This affects probability-target attributions at large |z| (MLP, step 10,000). Such valid vectors received `zero_norm` and an undefined cosine. Magnitudes above about 1e154 would overflow in the same way.

**Fix.**
- **Exact power-of-two rescaling** (`frexp`/`ldexp`) of each vector before every norm, so that the largest magnitude lies in [0.5, 1). It uses no epsilon and leaves stored attributions untouched.
- **Genuine zeros only.** A zero norm now occurs only for an exactly all-zero vector, so `zero_norm` identifies genuine zero vectors.
- **Unchanged elsewhere.** Wherever the plain computation neither underflows nor overflows, results are bitwise identical.
- **New diagnostic:** `n_subnormal`, the count of entries in the subnormal range. It is 0 in every pilot vector.

The 5 all-zero probability vectors remain `all_zero`: they are exact zeros in the stored attributions (upstream underflow at |z| ≥ 745, M5), not a norm artifact.

**Tests:**
- magnitudes 1e-200, 1e-170, 1e-160, 2⁻¹⁰⁰⁰, 1e30, 2⁹⁰⁰ and 1e200, and subnormal entries;
- cosine self-similarity (+1) and antiparallel vectors (−1);
- scale invariance with a different extreme factor per method;
- bitwise identity under power-of-two scaling;
- ranking metrics bitwise unchanged under extreme scaling;
- genuine zero vectors versus subnormal vectors;
- overflow only when the true norm exceeds the float64 range.

**Effect on the pilot artifacts** (previous against corrected):

| Item | Logit | Probability |
|---|---|---|
| Ranking metrics (FA, SA, RA, SRA, SA⁰, SRA⁰ at every k; Spearman; Kendall) and `rank_status` | bitwise identical (9.81 M rows) | bitwise identical (0.89 M rows) |
| Cosine | bitwise identical | 528 pair values changed from undefined to defined (`zero_norm` 569 → 41; the 41 are the pairs of the two genuine zero-vector instances, 17 + 24). A further 15 previously defined values changed by ≤ 4.8e-6, where partial underflow had made the old norm slightly inaccurate. All other values are bitwise identical. |
| Vector status counts; degenerate-vector, tie and pair-mean reports | identical (byte-identical CSVs) | identical (byte-identical CSVs) |
| `l2_norm` diagnostic | identical | 75 vectors changed: 69 from 0 to the correct positive value, 6 slightly corrected |

**Affected runs** (probability target, step 10,000 only). Cosine pairs corrected:

| Dataset | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| qsar MLP | 93 | 83 | 17 |
| spambase MLP | 65 | 175 | 95 |

### 11.2 Coverage reconciliation (reporting)

**Source of the 97.6% figure.** The reported minimum of 97.6% complete-case coverage under the probability target came **only from the cosine**. In qsar MLP seed 0 at step 10,000, five instances had an undefined cosine: one genuine all-zero instance and four norm underflows (206 of 211). The ranking metrics were already at 99.53% (210 of 211), as the zero-vector count implies.

**After the fix:**
- every metric, k and policy has the minimum implied by the zero vectors alone: 99.53% in the two affected qsar MLP model states, and 100% in every other state;
- the probability numerical-flag minimum moves from 91.5% to 92.9%, also because of the cosine;
- the logit target is unchanged at 100% (complete case) and 96.8% (numerical-flag exclusion).

**Coverage tables:** `coverage_by_state.csv` gives coverage by metric, k, target, dataset, model, seed, checkpoint (step and label) and policy.

**Exclusion reasons:** a new `exclusions` table attributes every complete-case exclusion to its non-valid vectors, with the number of undefined pairs.
- **Pilot, corrected:** exactly 2 instance-checkpoints are excluded, for every metric:
  - `all_zero: saliency+input_x_gradient`, 17 pairs (seed 0);
  - `all_zero: saliency+smoothgrad+input_x_gradient`, 24 pairs (seed 1).
- **Unexplained exclusions:** 0.

**Effect on the analysis**, previous v2 against corrected v3:
- **Changed:** 18 of 33,624 state rows (probability, cosine, the three policies; eligible counts +1 to +7, means by ≤ 0.0037) and 90 of 105,306 run-level estimates (probability cosine levels and local estimates).
- **Target comparison:** matched counts for the cosine at the final checkpoint rise, for example from 206 to 210.
- **No ranking-metric estimate changed:** 0 of 100,140 run-level estimates.
- **No MLP logit FA@3 estimate changed:** 0 of 3,231.
- **Hypotheses table:** identical.

### 11.3 Matched-instance minimum in the target comparison (defect)

**Fix.** `_target_comparison` now requires the SAP minimum of **30 matched instances**. Below it:
- the means and the difference are NaN;
- the status is `undefined: n_matched < 30`;
- the logit-eligible, probability-eligible and matched counts are always kept.

**Tests:** 0, 1, 29, 30 and 31 matched instances, plus logit-ineligible instances.

**Pilot:** every comparison has at least 210 matched instances, so all 1,368 rows are `ok`. No pilot value changed except the cosine rows in §11.2.

### 11.4 Analysis classification (defect)

**Problem.** `family_inference` labelled every MLP estimand "confirmatory": 8,591 rows.

**Fix.** Classes now follow SAP v2.0 §9.4 (`farel.analysis.classes`). Each row carries:
- its class;
- the hypothesis label, if any;
- every applicable tag (for example, `sensitivity: available_pairs | complementary: pearson association`);
- its inferential use. Only confirmatory rows (Holm) and secondary rows (BY, with BH as sensitivity) support inference; every other family-level p-value is descriptive.

**Pilot classes (15,250 specifications):**

| Class | Rows | Content |
|---|---|---|
| Confirmatory | 3 | exactly H1, H3a and H3b (H2 pending) |
| Secondary | 14 | the 14 evaluable tests of S1a, S1b, S3a, S3b and S4 |
| Sensitivity | 8,095 | |
| Complementary | 144 | |
| Descriptive heterogeneity | 296 | |
| Descriptive | 16 | MLP agreement levels at the labelled checkpoints: FA@3, SA@3, RA@3 and SRA@3 under the primary settings |
| Exploratory | 6,682 | all 6,659 logistic-regression specifications, plus 23 MLP specifications not listed in the SAP (see below) |

**Precedence when several components apply:**

> exploratory (logistic regression) > exact hypothesis > descriptive heterogeneity > supplementary > sensitivity > complementary > descriptive (levels) > exploratory (not listed)

**The 23 unlisted MLP specifications** are classified exploratory under the SAP's "anything not listed here" rule:
- SA, RA and SRA crossed with the early, late or partial-step H1 variants;
- the SA, RA and SRA correct − incorrect differences;
- the positive-class logit with class-weighted or equal-weighted estimators, or with SA, RA or SRA.

The hypothesis definitions, the hypothesis table and the correction procedures are unchanged.

### 11.5 Partial-correlation reporting (reporting)

See the corrected text in §5 and limitation 5. Each `partial_step` estimate now records:
- `control_r_performance` and `control_r_agreement` (the rank correlations with step);
- `collinear_with_step`: `performance`, `agreement` or `both`.

### 11.6 Validation of the corrections

| Check | Result |
|---|---|
| Tests | 405 offline tests pass (previously 310), including 95 new regression tests (parametrised cases counted); ruff clean |
| Caching | rerunning all three stages creates 0 new artifacts |
| Integrity | `farel store verify`: 1,574 artifacts (whole store, including every superseded artifact), 0 failures |
| Reproducibility | fresh-store recomputation of the corrected stages (APFS clones of the upstream M3–M5 stages) gives the same IDs and identical SHA-256 for every file: 360 vector-diagnostics (720 files), 36 agreements (72 files), and the analysis (16 files) |
| Cost of the corrected stages (marker durations) | vector diagnostics 7.2 s and 132 MB; agreements 61 s and 92 MB; analysis 56 s and 26 MB |
| Wall clock and memory | agreements, logit 69 s and 1.26 GB; agreements, probability 15 s and 0.86 GB; analysis 58 s and 1.45 GB peak RSS |
| Benchmark estimates (§9) | unchanged |
