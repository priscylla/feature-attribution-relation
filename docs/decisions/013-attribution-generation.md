# ADR-013: Feature-attribution generation (M5)

- Status: Accepted (amended twice; **M5 closed 2026-12-19**, see the closure section at the end). The SmoothGrad noise scale and the frozen budgets are confirmed by the protocols below; outcomes are recorded in [docs/pilot/m5-pilot.md](../pilot/m5-pilot.md).
- Date: 2026-12-17
- Decided by: project lead. The [M5 proposal](../proposals/m5-attribution.md) (A1–A14) was approved with the clarifications below. Implementation choices are routine and documented here.

**This ADR was written and committed before any pilot attribution was generated.** The stability criterion and the escalation protocol are pre-registered.

## Approved configuration

**Target:**
- The **positive-class logit** z, for all ten methods (primary).
- The sensitivity analysis uses the **positive-class probability p1 = σ(z)**, not the maximum predicted-class probability. It covers the three pilot datasets at the four labelled checkpoints.

**Signed attributions** towards the positive class:
- Saliency with `abs=False`.
- SmoothGrad as the mean of **signed** gradients (`nt_type="smoothgrad"`, `abs=False`).
- LIME coefficients from `local_exp[1]` in regression mode (key 0 holds the negation).
- SHAP values of the single output.
- True-class attributions are derived as (2y − 1) × attribution; this is exact for both targets.

**Reference:** IG, DeepLIFT and Feature Ablation use the training mean, which is the zero vector in standardised space.

**Shared background:** 100 training instances per split, drawn uniformly without replacement (seed derived from the split). The same background serves GradientSHAP, DeepSHAP and KernelSHAP for every run, checkpoint and model. Unavoidable differences:
- GradientSHAP samples from the background (Monte Carlo);
- LIME uses training-partition statistics instead of a background;
- the single-reference methods use the training mean.

**Method settings:**

| Method | Setting |
|---|---|
| Integrated Gradients | 50 Gauss–Legendre steps. An instance is recomputed with 200 steps if \|δ\| > max(1e-3, 0.01·\|z(x) − z(0)\|). Remaining failures are flagged. |
| SmoothGrad | Gaussian noise (SD in standardised units, fixed by the noise evaluation below); 50 samples |
| GradientSHAP | 1,000 samples; α ~ U(0, 1); baselines from the background; no added noise |
| DeepLIFT | Rescale rule, reference 0 |
| Feature Ablation | Single-feature replacement by the reference |
| DeepSHAP | `shap.DeepExplainer` with the background; additivity checked by us (not raised) |
| KernelSHAP | 2d + 2,048 coalition samples; **`link="identity"`**; **`l1_reg=False`** (automatic feature selection disabled); interventional filling from the background |
| LIME | See below |

**LIME configuration (documented explicitly):**
- `LimeTabularExplainer(mode="regression")` on the target;
- `discretize_continuous=False` (no discretisation);
- `feature_selection="none"` and `num_features=d` (all features; no automatic selection);
- perturbations: `sample_around_instance=True`, Gaussian around the instance with the training-partition SD per feature;
- kernel: exponential with LIME's square-root form, weight = sqrt(exp(−dist² / w²)), where dist is the Euclidean distance in training-standardised space and w = 0.75·√d;
- surrogate: scikit-learn `Ridge(alpha=1.0, fit_intercept=True)` on the standardised perturbations (LIME's default regularisation, made explicit);
- 5,000 samples; `random_state` set per instance;
- the surrogate R² and intercept are recorded.

**Precision:**
- Checkpoints are cast to float64 for attribution; attributions are stored in float64.
- **Float64 check (no retraining):** for every attributed checkpoint, the float64 model's logits over all prepared instances are compared with the stored float32 logits. The check passes if max |z64 − z32| / max(1, |z32|) ≤ 1e-4. Sign changes at z = 0 are counted.

**Checkpoints:** all 30 stored checkpoints.

## Completeness and additivity diagnostics: only where theoretically applicable

| Method | Property checked | Tolerance |
|---|---|---|
| Integrated Gradients | Σ attr = z(x) − z(0) (exact in the limit; quadrature error) | max(1e-3, 1%·\|Δz\|), with escalation |
| DeepLIFT | Summation-to-delta, Σ attr = z(x) − z(0) (exact) | max(1e-6, 1e-6·\|Δz\|) |
| DeepSHAP | Σ attr = z(x) − mean_b z(b) (exact) | max(1e-6, 1e-6·\|z(x)\|) |
| KernelSHAP | Efficiency, Σ attr = z(x) − mean_b z(b) (enforced by the estimator) | same |
| GradientSHAP | Completeness only in expectation | Gap recorded descriptively, **never flagged** |
| Saliency, SmoothGrad, Input × Gradient, Feature Ablation, LIME | No completeness property | Not applied |

**Failures are recorded and flagged, never excluded or corrected.**

## Pre-registered within-method stability criterion

This applies to the stochastic methods: SmoothGrad, GradientSHAP, KernelSHAP and LIME.

| Element | Definition |
|---|---|
| **Statistic** | For each explanation-subset instance, the signed attribution vector computed with the primary and with an independent "repeat" random stream; Spearman's ρ between the two vectors. |
| **Ties** | Average ranks. |
| **Identical vectors** | Bitwise identical vectors, including two all-zero vectors, score 1 (status `identical`). |
| **Undefined** | A constant but non-identical vector makes ρ undefined. It is scored −1 (status `undefined_constant`): a conservative failure, never 0 and never dropped. |
| **Aggregation** | Median over the explanation subset of one run, at its **primary checkpoint**. The 10th percentile, the minimum and the counts of identical and undefined instances are reported. |
| **Pass** | The median is ≥ **0.95** for **every** pilot run (3 datasets × 2 models × 3 seeds). |
| **Failure policy (deterministic escalation)** | Level 0 is the approved budget. If any pilot run fails, the method's budget is multiplied by **4** and all pilot runs are re-checked, at most **2** escalations (×16): SmoothGrad 50 → 200 → 800; GradientSHAP 1,000 → 4,000 → 16,000; KernelSHAP (2d + 2,048) × {1, 4, 16}; LIME 5,000 → 20,000 → 80,000. The first level at which all runs pass is frozen for the benchmark. If level 2 still fails, the level-2 budget is kept, the failure is recorded and reported to the project lead, and **no result is excluded or corrected**. |
| **Independence from outcomes** | The criterion uses only a method's agreement with itself under different random streams. No between-method agreement or performance relationship is computed. |

## SmoothGrad noise scale (evaluated before the pilot attributions)

The candidate noise SDs are 0.1, 0.25 and 0.5 (standardised units). They are evaluated on training-derived inputs (training-partition instances and the pilot models, at the primary checkpoints) using **methodological and numerical criteria only**:
- σ as a fraction of each feature's training range (Smilkov et al. recommend 10–20% of the input range);
- the share of perturbed points outside the training range of at least one feature;
- within-method stability at 50 samples.

Between-method agreement is not used. The recommendation and the evidence are recorded in [docs/pilot/m5-pilot.md](../pilot/m5-pilot.md). If the recommended value differs from the approved 0.5, it is presented to the project lead before being frozen.

## Reproducibility and seeds

- **Common random numbers:** stochastic methods derive one seed per (root seed, split, method, instance, stream). The seed is independent of the run, model, checkpoint and target, so every model state sees the same perturbations for an instance.
- **Library RNGs:**
  - Captum's stochastic methods run under a forked torch RNG and a saved/restored NumPy global RNG, both seeded per instance (GradientSHAP draws baselines and α from NumPy);
  - SHAP's `KernelExplainer` uses NumPy's global RNG, seeded per instance and restored;
  - LIME gets a per-instance `RandomState`.

  For small d, where all 2^d coalitions fit in the budget, KernelSHAP enumerates them exactly and is deterministic.
- **Execution:** deterministic torch algorithms; one thread; float64.
- **Versions:** captum 0.9.0, shap 0.54.1 and lime 0.2.0.1, exactly pinned (`pyproject.toml`, `uv.lock`) and recorded in every marker. Library warnings are stored in the artifact metadata.

## Method families (for M6)

| Family | Methods |
|---|---|
| Gradient sensitivity | Saliency, SmoothGrad |
| Reference-based contribution | Input × Gradient, Integrated Gradients, DeepLIFT |
| Shapley estimators (shared background) | GradientSHAP, DeepSHAP, KernelSHAP |
| **Other model-agnostic methods** (renamed; KernelSHAP is also model-agnostic) | Feature Ablation, LIME |

The mathematical relations are documented in the M5 proposal, §A13. The primary agreement aggregation is fixed in M6.

## Implementation (routine choices)

**Package `farel.attribution`:**
- `specs` (configurations, families, applicability tables);
- `methods` (ten registered adapters);
- `stage` (stages `backgrounds` and `attributions`, float64 check, seeds, true-class derivation);
- `stability` (criterion and escalation);
- `experiment` (driver, calibration, checks, report).

**Stages:**
- `backgrounds`: version 1, parent prepared data.
- `attributions`: version 1, parents run, eval set and background; one artifact per (run, method, configuration, target, checkpoints). Files: wide Parquet (one row per step × instance, one float64 column per effective feature), per-instance diagnostics, per-checkpoint model checks, and `method.json`.

**Commands:** `farel attribute run | stability | check-float64 | report` (none of them trains).

**Validation tests:**
- closed forms for all ten methods on logistic regression;
- DeepSHAP equal to Captum DeepLiftShap (≤ 1e-10);
- KernelSHAP equal to exact interventional Shapley values for d = 5 (≤ 1e-6);
- the signed Saliency and LIME-key conventions;
- determinism and seed sensitivity;
- common random numbers;
- hooks leave models unchanged;
- the probability target is a positive rescaling of Saliency;
- diagnostics only where applicable;
- IG escalation;
- the stability rules and the escalation protocol;
- stage completeness, caching and bitwise reproducibility.

## Scope guardrails

No between-method agreement is computed in M5, and there is no feature-level analysis and no faithfulness or robustness experiment. Configurations are not chosen for any expected performance–agreement relationship.

## Pilot outcomes (addendum, 2026-12-18)

These outcomes were obtained under the protocols above; no decision in this ADR was changed. The evidence is in [docs/pilot/m5-pilot.md](../pilot/m5-pilot.md).

- **Float64 conversion:** 540 checkpoints; 0 above tolerance; largest relative difference 1.4e-5; no sign changes.
- **SmoothGrad noise:** σ = 0.5 retained. It is the only candidate at 10–20% of the input range, and its stability passes.
- **Stability:** all four stochastic methods pass at level 0. **The approved budgets are frozen for the benchmark.**
- **Stress test (d = 500):** KernelSHAP 0.28 s per instance and 3.5 GB peak per process; every other method ≤ 0.6 GB.
- **Completeness:** DeepLIFT, DeepSHAP and KernelSHAP are within tolerance everywhere. Integrated Gradients keeps 2,235 residual MLP flags (1.1–3.0% of instance-checkpoints) after escalation to 200 steps; they are recorded, not excluded.
- **Probability target:** in float64, attributions collapse to exactly zero for confident *positive* predictions (z > 36.74) for Saliency, Input × Gradient, Feature Ablation and SmoothGrad. How to handle this is an open decision for the project lead.
- **Benchmark estimate:** about 72 CPU-hours (conservative; range 40–90) and 12–14 GB.

## Amendment 1 (2026-12-18): numerical corrections (approved by the project lead)

This amendment was approved after the pilot (see the addendum above). It was written, and the code and its synthetic validation committed, **before** any corrected pilot artifact was generated. The logit target remains primary, and the methods, checkpoints and sampling budgets are unchanged.

### A1.1 Probability target: translated output for confident positive predictions

**Problem (pilot §3).** In float64, p₁ = σ(z) rounds to exactly 1 for z > 36.74, and autograd's σ(1 − σ) loses relative precision well before that. As a result, probability-target attributions of confident **positive** predictions collapsed to exactly zero (Saliency, Input × Gradient, Feature Ablation, SmoothGrad), while confident negatives did not.

**Rule.**
- For each instance and checkpoint, the float64 logit z(x) of the **original instance** chooses the representation:
  - z(x) > 0: the target is **p₁ − 1 = −σ(−z)**;
  - z(x) ≤ 0: the target is p₁ = σ(z).
- The chosen representation is applied to **all of that instance's perturbations, baselines, background samples and interpolation points, and to every one of the ten methods**.
- **Implementation:** the translated head is `net → Linear(−1) → Sigmoid → Linear(−1)`, built from standard modules so that Captum's DeepLIFT rules and SHAP's `DeepExplainer` handle it natively. Instances are split by representation and the results merged in the original order; because seeds are per instance, the split does not change the random draws.
- **Recorded per instance and checkpoint:** `target_logit` (z in float64) and `p1_offset` (0 or −1; the target is p₁ + offset).
- **No instance is excluded,** and every numerical flag is kept.

**Why this is valid.** A constant translation leaves every method's attributions unchanged mathematically:
- gradient methods see the same gradients;
- difference-based methods (Feature Ablation, DeepLIFT, DeepSHAP, IG, KernelSHAP) see the same differences;
- LIME's ridge does not penalise the intercept, so the coefficients and R² are unchanged and only the intercept shifts, by −1.

The completeness gaps and tolerances are unchanged. The translation changes only the floating-point evaluation, which is accurate near p₁ = 1 because σ(−z) is small and representable.

**Synthetic validation, done before application** (`tests/unit/test_probability_representation.py`; exploratory script output in `reports/generated/m5-translation-validation.csv`):

| Check | Result |
|---|---|
| Translation invariance, all ten methods (MLP, logits spanning both signs, same seeds) | Equal to ≤ 2e-15 relative; LIME intercept shift −1 to 2e-16; R² and completeness gaps equal |
| Saturated logistic (z = 10–60), closed forms computed stably | Translated: Saliency, Input × Gradient, Feature Ablation, DeepLIFT and DeepSHAP within ≤ 8e-15 relative. Untranslated p₁: Saliency, Input × Gradient and SmoothGrad give zero vectors at z ≥ 40, and Feature Ablation and LIME at z = 60. |
| Signs | Contributions have the sign of w_j(x_j − reference); slopes (Saliency, SmoothGrad, LIME) the sign of w_j; all agree under the translated output |
| Completeness on the translated target at saturation | IG, DeepLIFT, DeepSHAP and KernelSHAP: 0 flags |
| Saturated MLP, logits from −132 to +132 (both signs), per-instance selection | Saliency and Feature Ablation match stable references to ≤ 5e-14 relative; no zero vectors; offsets and logits recorded exactly |
| Library compatibility | `DeepExplainer`: no warnings. Captum DeepLIFT: the same two notices as for the logit. LIME and KernelSHAP (identity link) accept outputs in [−1, 0]. |
| Logit target | Bitwise unchanged (stage digest identical) |

**Remaining limitations, reported and not corrected:**
- For |z| ≳ 745, σ(−|z|) underflows to 0 in float64. Probability-target attributions are then zero **for either class**; the limit is now symmetric.
- A perturbed or noisy point far on the opposite side of the decision boundary (e.g. z ≪ 0 for an instance with z(x) > 0) is evaluated less precisely. Its exact contribution is ∝ e^{−|z|} and negligible next to the points near the instance.
- Under the probability target, attributions of confidently classified instances are genuinely tiny (∝ e^{−|z|}) *(scope clarified on 2026-12-19: this holds for local gradient methods only; see "Clarification" below)*. They are now represented accurately, but they remain small in absolute terms. Scale-free agreement metrics are unaffected; absolute-scale summaries are not.

**Identity:**
- Probability-target artifact IDs include `probability_representation = "translated_if_positive_logit"`, so they are regenerated.
- **Logit-target IDs and outputs are unchanged**, so their artifacts are reused, except IG (§A1.2).
- The attribution stage version stays 1, because identity changes through the configuration. The stage-digest guard now also covers probability-target attributions and diagnostics.
- The superseded probability artifacts stay in the store, unreachable. Nothing is deleted without the project lead's confirmation.

### A1.2 Integrated Gradients: third escalation level

- **Escalation:** 50 → 200 → **1,000** Gauss–Legendre steps (`escalation_steps = (200, 1000)`). An instance still failing after a level is re-integrated from scratch at the next level, and it stops at the first level that passes. `ig_steps` records the final level, and remaining failures stay flagged.
- **Artifacts:** IG artifacts for both targets are regenerated, because the specification changes.
- **Convergence comparison** on a validation sample fixed in advance (logit target, the primary target):
  - **Runs and checkpoints:** the nine pilot MLP runs at two checkpoints each: the primary checkpoint and the final checkpoint (step 10,000).
  - **Sample A (independent of flags):** 50 explanation-subset instances per run, drawn uniformly without replacement with a seed derived from (0, split, "ig-convergence").
  - **Sample B (targeted):** every instance at those checkpoints that is flagged after 200 steps in the version-1 artifacts.
  - **Computation:** IG at 50, 200 and 1,000 steps, plus a 4,000-step Gauss–Legendre reference, all with the same baseline.
  - **Reported:** relative L2 distance to the reference; Spearman ρ and sign agreement between 200 and 1,000 steps; the completeness gap at each level.

  This comparison is descriptive, and the protocol does not depend on its result. Logistic regression is excluded, because IG is exact for a linear logit.
- **Also reported:** the added computational cost, and the completeness failure rates before and after the change.

### A1.3 Unchanged

All ten methods, all 30 checkpoints, the frozen sampling budgets, the background and reference, the common random numbers, and the stability criterion and its diagnostics (including the lower-tail statistics) are unchanged. No between-method agreement is computed.

### A1.4 Outcomes on the pilot (2026-12-18)

Details are in [m5-pilot.md §9](../pilot/m5-pilot.md).

- **Probability target:** zero vectors at z > 36.74 fell from 254 to **0**. Saliency's common factor is accurate to ≤ 1.1e-10 relative at every z (version 1: up to 0.79, and 1 where the vector was zero). Five zero vectors remain, from two qsar MLP instances at z = −757 and −802, below the float64 underflow limit. LIME R² is unchanged, and DeepLIFT, DeepSHAP and KernelSHAP have no completeness flags.
- **Integrated Gradients:**
  - MLP residual flags: 2.05% → **0.29%** for the logit target, and 429 → 39 for the probability target.
  - The third level costs about +0.3–0.4 CPU-hours on the benchmark.
  - On the pre-registered sample, the attribution vectors at 200 and 1,000 steps agree closely: Spearman ≥ 0.988, and relative L2 distance to the 4,000-step reference ≤ 1.1% at 200 steps and ≤ 0.15% at 1,000 (random sample).
- **Artifacts:** the 18 IG logit artifacts and 180 probability artifacts were regenerated; the 162 other logit artifacts were reused unchanged. The superseded version-1 artifacts (18 IG logit, 180 probability) remain in the store, unreachable from the current configuration, and nothing has been deleted.

## Clarification (2026-12-19): scope of the exponential attenuation under the probability target

The project lead asked that the statement in A1.1 ("attributions of confidently classified instances are genuinely tiny, ∝ e^{−|z|}") not be generalised to every method. Under the probability target p₁ = σ(z), with σ′(z) = σ(z)σ(−z) ≈ e^{−|z|} for large |z|:

| Method | Attenuation for a confidently classified instance |
|---|---|
| Saliency, Input × Gradient | **Exact.** The probability-target vector is the logit-target vector times the common factor σ(z)σ(−z) (verified to ≤ 1.2e-10 on the pilot, m5-pilot §3.1). Within-vector ranks and signs are unchanged; only the scale shrinks. |
| SmoothGrad | **Approximate.** It averages σ′(z) ∇z over noisy points, so it is attenuated only while the noisy points stay in the saturated region. A noisy point closer to the decision boundary contributes a much larger factor and is not attenuated. |
| Feature Ablation | **Approximate and conditional.** p(x) − p(x with feature j at the reference) is tiny only when both points are saturated on the same side. When the ablation moves the logit towards the boundary, the difference is not small. |
| Integrated Gradients, DeepLIFT, DeepSHAP, GradientSHAP, KernelSHAP | **Does not apply.** Their totals equal p(x) − p(reference), or p(x) − the background mean of p, which is of order 1 whenever the reference or background is not saturated on the same side. Their paths and coalitions pass through the non-saturated region. |
| LIME | **Depends on the sampling neighbourhood.** The surrogate is fitted to p₁ at perturbed samples; it is attenuated only when those samples are themselves saturated. |

No decision changes: the translated representation, the diagnostics and the flags are as in A1.1. The pilot report (m5-pilot §3.2 and §9.1) carries the same scoped wording.

**Refinement (2026-12-20), at the project lead's request.** The row above for the reference-, path- and background-based methods ("does not apply") is too strong and is refined as follows; it should not be read as "saturation has no effect on these methods".
- Saturation at the explained instance does **not** make their attributions uniformly small: their totals are p(x) − p(reference) or p(x) − mean p(background), and these remain of order 1 whenever the reference or background is not saturated on the same side. Their contributions can therefore remain substantial despite endpoint saturation.
- Saturation still **shapes** these attributions: along an integration path, or between an instance and a background point, the probability changes mainly where the logit crosses the non-saturated region, so contributions are determined by that region, and segments inside the saturated region contribute little.
- When the reference or background points are themselves saturated on the same side as the instance, the totals are small as well.

The probability target is a sensitivity analysis; none of this changes a decision.

## Amendment 2 (2026-12-19): probability-target sensitivity design for the benchmark (approved by the project lead)

**Decision.** The design is now:
- **Primary attribution target:** the positive-class logit, at all 30 checkpoints.
- **Sensitivity attribution target:** the positive-class probability (translated representation of A1.1), at the **four labelled checkpoints** of every run (primary, minimum validation loss, exact maximum validation ROC-AUC, final). These are 2–4 distinct steps per run, because labels can coincide; the pilot averaged about 2.7.
- **Coverage:** all **19 benchmark datasets**, all ten methods. Both models are recommended (logistic regression as the separate linear reference, as for the logit target); this is listed for confirmation in the M6 proposal (item D11).

**Matching.** The comparison between targets uses the same eligible instances, model states, method configurations, background samples and random perturbations wherever applicable:
- instances and model states: the same explanation subset and the same labelled checkpoints;
- configurations and background: identical specifications, only the target differs;
- random numbers: seeds are derived per (seed, split, method, instance, stream) and do **not** depend on the target (`instance_seeds` in `src/farel/attribution/stage.py`), so the stochastic methods use the same draws under both targets.

Targets are compared on matched checkpoints and matched instances. **Probability-target results are not extrapolated to the training trajectory:** with at most four checkpoints per run, they cannot address within-run trajectory estimands.

**Unchanged:** the numerical corrections and diagnostics of amendment 1 (translated output, IG escalation 50 → 200 → 1,000, recorded `target_logit` and `p1_offset`, retained flags).

**Cost estimate** (extrapolated from the pilot, where the probability target cost 8.4% of the logit target): about **6 CPU-hours** (range 4–8) and about **1.5 GB**. The benchmark attribution total becomes about **78 CPU-hours** (range 44–98) and **14–16 GB**.

**Not executed.** This amendment concerns the experimental design only. The benchmark is not run until the project lead authorises it. The command already exists: `farel attribute run --target probability --labelled-only`.

## Closure (2026-12-19)

The project lead formally closed M5 on 2026-12-19, accepting the numerical corrections, the validation results, the remaining limitations and the attribution configurations. Kept for M6 and the benchmark:
- all ten approved methods;
- the frozen sampling budgets and the stability criterion;
- the Integrated Gradients escalation 50 → 200 → 1,000 steps;
- the translated probability representation;
- all 30 training checkpoints (logit target);
- all numerical diagnostics and residual failure flags.

**Artifacts.** The 198 superseded version-1 artifacts (18 IG logit, 180 probability) and the 12 quarantined legacy smoke-test artifacts are kept. Nothing is deleted without the project lead's authorisation.
