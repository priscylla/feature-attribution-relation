# M5 proposal: feature-attribution generation

**Status: proposal for approval (2026-12-17). Nothing in this document is implemented.** M5 implementation, M6 and the large-scale benchmark experiments require the project lead's authorisation.

**Fixed constraints:**
- [ADR-010](../decisions/010-attribution-libraries-and-target.md) and its amendment: ten methods, all primary, giving 45 pairs; the positive-class logit is the primary target; full signed attribution vectors are stored.
- [ADR-011](../decisions/011-models-training-and-records.md): the models, the 30 stored checkpoints and the selections.
- [ADR-012](../decisions/012-evaluation.md) and the [analysis protocol](../analysis-protocol.md).
- Benchmark-v6 and the training protocol are unchanged.
- No feature-level analysis, no faithfulness and no robustness experiments.
- No attribution configuration is chosen for whether it produces any expected performance–agreement relationship. Every setting below is fixed a priori, from method definitions, library documentation or method-internal convergence diagnostics. **Agreement between methods is not computed in M5.**

| Method | Library | Family (§13) |
|---|---|---|
| Saliency | Captum `Saliency` | gradient sensitivity |
| SmoothGrad | Captum `NoiseTunnel(Saliency)` | gradient sensitivity |
| Input × Gradient | Captum `InputXGradient` | reference-based contribution |
| Integrated Gradients | Captum `IntegratedGradients` | reference-based contribution |
| DeepLIFT | Captum `DeepLift` | reference-based contribution |
| GradientSHAP | Captum `GradientShap` | Shapley estimator (shared background) |
| DeepSHAP | SHAP `DeepExplainer` | Shapley estimator (shared background) |
| KernelSHAP | SHAP `KernelExplainer` | Shapley estimator (shared background) |
| Feature Ablation | Captum `FeatureAblation` | model-agnostic perturbation |
| LIME | LIME `LimeTabularExplainer` | model-agnostic local surrogate |

## 0. Feasibility probe (scratch environment, not part of the project)

To ground the proposal, the candidate library versions were installed in a throwaway environment, **separate from the project's locked environment**, and run on randomly initialised networks with the M3 architectures (logistic regression; MLP 2 × 128 ReLU) on synthetic standardised inputs. The setup was float64, one thread, deterministic algorithms. No benchmark data, checkpoint or agreement was used.

| Finding | Result |
|---|---|
| Versions compatible with torch 2.16.0 and numpy 2.5.5 | captum 0.9.0, shap 0.54.1, lime 0.2.0.1 |
| `shap.DeepExplainer` on both architectures | **Works.** Additivity check passes (error ≤ 4e-16). It matches Captum `DeepLiftShap` with the same background to **≤ 4e-16**. Only numpy deprecation warnings (`__array_wrap__`) are emitted. |
| Logistic-regression closed forms | Exact (≤ 1e-9) for Saliency (= w), SmoothGrad (= w), Input × Gradient, IG (zero baseline), DeepLIFT and Feature Ablation (all = w ⊙ x), and DeepSHAP and KernelSHAP (= w ⊙ (x − mean background)). GradientSHAP matches up to Monte Carlo error (0.05–0.09 at 50 samples). LIME coefficients match w (error < 5e-3) **once the sign convention below is handled**. |
| **LIME sign convention** | In regression mode, LIME stores the coefficients under `local_exp[1]` and their **negation** under `local_exp[0]`. Reading the wrong key silently inverts every sign (observed: Spearman −1.000 against the true weights). **The adapter must read key 1, and a closed-form test must guard this.** |
| Completeness (MLP) | IG: max \|δ\| 4.0e-3 (20 steps), 1.5e-3 (50), 2.7e-4 (200). DeepLIFT: ≤ 1.4e-16. DeepSHAP and KernelSHAP efficiency: ≤ 1.3e-16. |
| Within-method stability (MLP, d = 57; median Spearman between two independent random repeats) | GradientSHAP: 0.886 (50 samples), 0.954 (200), 0.991 (1,000). SmoothGrad: 0.941 (10), 0.989 (50), 0.994 (200). KernelSHAP: 0.957 (500), 0.992 (2d + 2,048), 0.998 (8,000). LIME: 0.970 (1,000), 0.994 (5,000), 0.998 (20,000). |
| Time per instance (MLP, float64, one thread) | KernelSHAP (2d + 2,048 samples, background 100): 0.04 s (d = 10), 0.10 s (d = 57), 0.20 s (d = 200), 0.68 s (d = 500). LIME (5,000): 0.003–0.04 s. DeepSHAP ≈ 1 ms. All Captum methods together: < 5 ms. |

## Summary of decisions for approval

| # | Decision | Recommendation |
|---|---|---|
| A1 | Attribution target | Positive-class logit z for all ten methods (primary). Probability p1 as a sensitivity analysis on the pilot datasets at the labelled checkpoints. |
| A2 | Signed conventions | Store signed attributions towards the positive class for all methods: Saliency `abs=False`, SmoothGrad on the signed gradient, LIME `local_exp[1]`. True-class attributions are derived as (2y − 1) × attribution. |
| A3 | Baseline / reference | Training mean, which is the zero vector in standardised space, for IG, DeepLIFT and Feature Ablation |
| A4 | Background | One shared background per split: 100 training instances, simple random sample without replacement (seeded per split), used by GradientSHAP, DeepSHAP and KernelSHAP; identical across runs, checkpoints and models |
| A5 | Perturbation distributions | SmoothGrad Gaussian σ = 0.5 training SD; GradientSHAP baselines from the background with α ~ U(0, 1) and no added noise; Feature Ablation single-feature replacement by the reference; KernelSHAP interventional filling from the background; LIME Gaussian sampling around the instance, continuous features (no discretisation), default kernel |
| A6 | Sampling budgets and convergence | IG 50 steps (200 if completeness fails); SmoothGrad 50; GradientSHAP 1,000; KernelSHAP 2d + 2,048 with `l1_reg=False`; LIME 5,000. A pre-registered stability criterion (≥ 0.95) is checked on the pilot before agreement is computed. |
| A7 | Attribution checkpoints | **All 30 stored checkpoints** (feasible: about 76 CPU-hours for the benchmark) |
| A8 | Numerical precision | Compute in float64 (checkpoint weights cast); store float64 |
| A9 | Numerical validation and tests | Logistic-regression closed forms for all ten methods; completeness and efficiency deltas recorded and flagged; cross-library DeepSHAP vs Captum DeepLiftShap; KernelSHAP vs exact Shapley values for small d; sign-convention guards; determinism |
| A10 | Reproducibility and seeds | Background seeded per split. **Common random numbers**: stochastic methods draw the same noise and perturbations for an instance in every model state (seed derived from split, method and instance, not run or checkpoint). Deterministic single-thread execution. |
| A11 | Library compatibility and pinning | captum 0.9.0, shap 0.54.1, lime 0.2.0.1 pinned in `uv.lock` and recorded in every marker; Captum `DeepLiftShap` kept as a *validation reference*, not a substitute |
| A12 | Storage, caching and cost | New stages `backgrounds` (per split) and `attributions` (per run × method × configuration); Parquet (instance × checkpoint rows, feature columns); about 12 GB (float64) for the benchmark; about 76 CPU-hours |
| A13 | Method relationships | Four families and documented mathematical relations (§13), recorded with the method registry for M6's within-family, between-family and leave-one-method-out analyses |
| A14 | Pilot validation | The three pilot datasets, all 18 runs and 30 checkpoints: numerical diagnostics, stability, runtime and storage; no between-method agreement |

---

## A1. Attribution target

**Recommendation:**
- **Primary:** the positive-class logit z for all methods, as approved in ADR-010.
  - Captum methods: the model's single output, `target=0`.
  - SHAP: a model or function returning z.
  - LIME: regression mode on z.
- **Sensitivity:** p1 = σ(z), via a model wrapper with a sigmoid, for all methods on the **three pilot datasets at the four labelled checkpoints**. The background and the common random numbers are the same as for the primary target.

**Why limited:**
- For a fixed instance, Saliency and Input × Gradient on p1 are σ'(z) times those on z, a positive scalar. Their ranks and signs are therefore unchanged, and the sensitivity can only affect the path-, reference-, perturbation- and surrogate-based methods.
- The cost is small, but extending it to the benchmark doubles storage.

**Alternatives:**
- The predicted-class logit. This flips signs with the prediction and mixes correctness into the sign; true-class attributions are already derivable (A2).
- Probability as primary. Saturation (M3/M4) makes probability gradients vanish for confident predictions.

*Not recommended.*

## A2. Signed attribution conventions

**Recommendation:** every stored attribution is **signed relative to the positive-class logit**: positive means "increases z" or "towards class 1".

| Method | Convention to enforce |
|---|---|
| Saliency | `abs=False` (Captum's default is `abs=True`, which would discard signs) |
| SmoothGrad | `nt_type="smoothgrad"`: mean of signed gradients (not `smoothgrad_sq`, not absolute) |
| LIME | Coefficients from `local_exp[1]` in regression mode (key 0 holds the negation) |
| DeepSHAP, KernelSHAP | SHAP values of the single output |
| Others | Captum's signed output |

**Derived, not stored:**
- **true-class attributions** = (2y − 1) × attribution. This is exact for the logit target, since z_true = (2y − 1)·z;
- absolute values, ranks and signs, derived in M6.

**Units differ by design:** gradient-type outputs (Saliency, SmoothGrad, LIME coefficients) are slopes, while the others are contributions that sum, at least approximately, to an output difference. M6's agreement metrics must account for this (§13).

## A3. Baseline / reference (IG, DeepLIFT, Feature Ablation)

**Recommendation:** the **training mean**, which is exactly the **zero vector** in our standardised space (preprocessing centres on the training mean after training-median imputation).
- **Interpretation:** "relative to an average training instance".
- **Linear identity:** for logistic regression, IG = DeepLIFT = Feature Ablation = Input × Gradient = w ⊙ x.

| Alternative | Assessment |
|---|---|
| Training median | Not zero after standardisation; differs per feature; less standard for these methods |
| Background mean (sample) | Makes the logistic-regression identities with the Shapley family exact (w ⊙ (x − b̄)), but replaces a population quantity by a sample statistic |
| Class-conditional or opposite-class mean | Introduces label information into the reference; not recommended |
| Multiple baselines | These are the Shapley-family methods (A4) |

**Note:** the Shapley-family methods use the background *distribution*. For logistic regression, the two groups therefore differ by w ⊙ b̄, where b̄ is the background mean (≈ 0, sampling noise only).

## A4. Background (GradientSHAP, DeepSHAP, KernelSHAP)

**Recommendation:**
- **One background per split:** K = **100** instances drawn uniformly **without replacement from the training partition**, with a seed derived from the split.
- It is stored as its own artifact and is **identical for every run, checkpoint, model and method** on that split.
- **How each method uses it:**
  - **DeepSHAP** averages DeepLIFT over all K references (exact average);
  - **KernelSHAP** uses the K rows as the distribution of "missing" feature values (interventional expectation; efficiency relative to E_B[f]);
  - **GradientSHAP** samples baselines from the same K rows with replacement and α ~ U(0, 1) per sample (expected gradients).

**Unavoidable differences (documented):**
- GradientSHAP's Monte Carlo approximation of the expectation versus the exact averages of DeepSHAP and KernelSHAP.
- **LIME** does not take a background. It uses training-partition statistics (mean and SD per feature) for perturbation scaling.
- IG, DeepLIFT and Feature Ablation use a single reference (A3).

| Alternative | Assessment |
|---|---|
| K = 50 or 200 | KernelSHAP and DeepSHAP cost is linear in K. 100 is common practice and keeps KernelSHAP at ≤ 0.7 s per instance. |
| Class-stratified background | Guarantees minority representation (HTRU2 has 9.2% positives, about 9 of 100), but distorts the training distribution that defines the interventional expectation |
| `shap.kmeans` summary (KernelSHAP only) | Weighted centroids, so KernelSHAP's background would differ from the other two; violates the shared-background requirement |
| Background from validation data | Mixes evaluation data into explanations; not recommended |

## A5. Perturbation distributions

| Method | Recommendation | Alternatives and notes |
|---|---|---|
| SmoothGrad | Gaussian noise N(0, σ²) per feature in standardised space, **σ = 0.5 training SD** (≈ 11% of the 1–99% range of a Gaussian feature, within Smilkov et al.'s recommended 10–20% of the input range) | σ = 0.25 or 1.0. Captum takes one scalar σ per input tensor, which is uniform across features in SD units here. |
| GradientSHAP | Baselines from the shared background; α ~ U(0, 1); **`stdevs = 0`** (no extra input noise), close to expected gradients | Added noise (e.g. 0.1) mixes SmoothGrad-like smoothing into GradientSHAP and blurs the family distinction |
| Feature Ablation | Each feature replaced **individually** by its reference value (0); output change z(x) − z(x with x_j = 0) | Group ablation: none (no feature groups; feature-level analyses are out of scope) |
| KernelSHAP | Coalitions sampled from the Shapley kernel (SHAP's default); missing features filled from the background rows (interventional) | An observational/conditional variant: not available in `KernelExplainer`; out of scope |
| LIME | Continuous features (**`discretize_continuous=False`**); **`sample_around_instance=True`** (Gaussian around the instance with training SD); default exponential kernel, width 0.75·√d; ridge surrogate (default); `feature_selection="none"`; all d features | LIME's defaults (quartile discretisation; sampling around the training mean) produce weights on bin indicators, which are not comparable with the other methods' per-feature values |

## A6. Sampling budgets and numerical convergence

| Method | Budget | Diagnostic |
|---|---|---|
| Integrated Gradients | 50 steps (Gauss–Legendre, Captum's default) | Completeness \|δ\| = \|Σ attr − (z(x) − z(0))\|. If \|δ\| > max(1e-3, 0.01·\|z(x) − z(0)\|), recompute that instance with 200 steps; record both and flag if it still fails. |
| SmoothGrad | 50 noise samples | Within-method stability |
| GradientSHAP | **1,000** samples (probe: 0.991 stability; < 5 ms per instance) | Approximate completeness δ recorded (Monte Carlo); within-method stability |
| DeepLIFT, DeepSHAP | Deterministic | Summation-to-delta (DeepLIFT); additivity (DeepSHAP, `check_additivity=True`; failures recorded, not raised) |
| KernelSHAP | **2d + 2,048** coalition samples (SHAP's "auto"); **`l1_reg=False`** (the default "auto" may run AIC feature selection and set attributions to zero) | Efficiency recorded; within-method stability |
| LIME | **5,000** samples | Surrogate R² recorded; within-method stability |
| Saliency, Input × Gradient, Feature Ablation | Deterministic | – |

**Pre-registered convergence criterion** (fixed now, applied on the pilot before any between-method agreement is computed):
- for each stochastic method, at the primary checkpoint of each pilot run, the median over instances of the Spearman correlation between two attributions computed with independent random seeds must be **≥ 0.95**;
- if not, the budget is multiplied by 4 (at most twice) and the change is reported;
- budgets are then frozen for the benchmark.

This criterion concerns each method's own Monte Carlo stability. It does not involve performance, between-method agreement or their relationship.

## A7. Attribution checkpoints

The training and attribution schedules are configured independently (ADR-011). **Recommendation: attribute all 30 stored checkpoints** (`AttributionCheckpointSchedule(kind="all")`).
- E1 (training dynamics) and E9 then use the full trajectories, including the initialisation.
- No subset has to be chosen, and the measured cost is affordable (§A12).

**Alternative:** a log-spaced subset of about 12 checkpoints plus the anchors (initial, primary, minimum validation loss, maximum validation ROC-AUC, final). This cuts cost by about 2.5×, at the price of coarser dynamics.

## A8. Numerical precision

**Recommendation:**
- Attributions are computed in **float64**: checkpoint weights (stored in float32) are cast to a float64 copy, and inputs are float64. The float32 model's logits are reproduced exactly up to float32 rounding, which is verified.
- This keeps IG/DeepLIFT completeness and the closed-form identities at about 1e-9 or better.
- Attributions are **stored in float64**: about 12 GB for the benchmark.

**Alternative:** float32 storage (6 GB). Rounding at about 1e-7 relative could create artificial ties among nearly equal attributions in rank-based metrics.

## A9. Numerical validation and automated tests

**Tests (offline, synthetic models and data):**
1. **Logistic-regression closed forms for all ten methods:**
   - Saliency = SmoothGrad = w;
   - Input × Gradient = IG = DeepLIFT = Feature Ablation = w ⊙ x;
   - DeepSHAP = KernelSHAP = w ⊙ (x − b̄);
   - GradientSHAP → w ⊙ (x − b̄) within Monte Carlo tolerance;
   - LIME coefficient → w within tolerance.

   These also guard the sign conventions (A2), including the LIME key.
2. **Cross-library:** `shap.DeepExplainer` against Captum `DeepLiftShap` with the same background (≤ 1e-10).
3. **Exact Shapley values for small d (≤ 8):** brute force over all coalitions with the same background; KernelSHAP within tolerance.
4. **Completeness and efficiency** (IG, DeepLIFT, DeepSHAP, KernelSHAP): diagnostics stored per (checkpoint, instance), with flags when a tolerance is exceeded. Failures are **recorded, never silently corrected**.
5. **Determinism:** bitwise-identical artifacts across stores; common random numbers give identical noise across model states.
6. **Integrity:**
   - the model is unchanged after DeepLIFT/DeepSHAP hooks (weights and outputs identical before and after);
   - `eval()` mode;
   - no NaN or inf;
   - coverage of every (checkpoint, instance, feature).
7. **True-class derivation:** (2y − 1) × positive-class attribution.

## A10. Reproducibility and random seeds

- **Background:** the seed is derived from (split, "background"), so the background is shared by everything on a split.
- **Common random numbers:**
  - for SmoothGrad noise, GradientSHAP baselines and α, KernelSHAP coalitions and LIME perturbations, the seed derives from (split, method, instance_id), **independent of the run and the checkpoint**;
  - every model state of a split therefore sees the same perturbations for a given instance, which removes Monte Carlo noise from comparisons between checkpoints and models (paired, as in M4);
  - the independent-seed repeats for the convergence criterion (A6) use a second, separate stream.
- **Library RNGs:**
  - Captum's stochastic methods use torch's global RNG, run under `torch.random.fork_rng()` with the derived seed per instance batch (fixed batch composition);
  - SHAP's `KernelExplainer` uses NumPy's global RNG, seeded per instance and restored afterwards;
  - LIME takes `random_state` per instance.
- **Execution:** deterministic algorithms, one thread per process (parallelism across processes, M7), float64.

## A11. Library compatibility and version pinning

- **Pinned:** captum 0.9.0, shap 0.54.1 and lime 0.2.0.1, added to `pyproject.toml` and pinned in `uv.lock`. They are compatible with the pinned torch 2.16.0 and numpy 2.5.5 (probe). Versions are recorded in every artifact marker (already tracked).
- **Known issues:**
  - SHAP emits numpy deprecation warnings from `DeepExplainer`;
  - LIME 0.2.0.1 (2020) is unmaintained but stable;
  - Captum warns that hooks are attached during DeepLIFT.

  Warnings are captured and stored in the artifact metadata.
- **Fallback policy:** Captum `DeepLiftShap` reproduces `DeepExplainer` to 4e-16 and is kept as a **validation reference**. Replacing `DeepExplainer` would need the project lead's approval, as instructed.

## A12. Artifact storage, caching and computational cost

**Stages:**
- **`backgrounds`:** per (split, background configuration); the K training instance IDs and their feature values.
- **`attributions`:** per (run, method, method configuration, attribution configuration: target, checkpoint schedule, precision); parents are the run, the eval set and the background. Files:
  - `attributions.parquet`: one row per (checkpoint, instance), one float64 column per feature;
  - `diagnostics.parquet`: per (checkpoint, instance) deltas, surrogate R², IG step escalations and flags;
  - `method.json`: the resolved configuration, library version and warnings.

**Caching:** one artifact per method, so adding or re-running one method never recomputes the others. Attributions do not depend on the selection rule, because all checkpoints are attributed. Integrity is checked through the store (ADR-009).

**Cost (benchmark, all 30 checkpoints, 7,549 explanation instances × 10 runs per dataset;** probe timings, float64, one thread):

| Item | Estimate |
|---|---|
| KernelSHAP | ≈ 68 CPU-hours (dominant; scales with d) |
| LIME | ≈ 5 CPU-hours |
| The other eight methods together | ≈ 3 CPU-hours |
| **Total** | **≈ 76 CPU-hours** (≈ 30 with 12 checkpoints). Parallel across processes in M7; the pilot measures real times. |
| Storage (float64) | ≈ 12 GB (≈ 6 GB in float32) |
| Probability-target sensitivity (pilot datasets, four labelled checkpoints) | < 1 CPU-hour |

## A13. Method relationships (for M6)

**Families** (proposed for M6's within-family, between-family and leave-one-method-out analyses):

| Family | Methods | Defining property |
|---|---|---|
| F1 Gradient sensitivity | Saliency, SmoothGrad | Local slope ∂z/∂x (SmoothGrad: Gaussian-averaged); not a contribution |
| F2 Reference-based contribution | Input × Gradient, Integrated Gradients, DeepLIFT | Contribution relative to a single reference (zero = training mean; Input × Gradient implicitly 0) |
| F3 Shapley estimators | GradientSHAP, DeepSHAP, KernelSHAP | Estimate interventional SHAP values with respect to the **same** background distribution |
| F4 Model-agnostic perturbation / surrogate | Feature Ablation, LIME | Black-box queries: single-feature removal; local linear surrogate |

**Cross-cutting dimensions:**
- *output type:* slope (Saliency, SmoothGrad, LIME) vs contribution (the rest);
- *reference:* none, single point, background distribution or local Gaussian;
- *model access:* gradients, backpropagation rules (DeepLIFT, DeepSHAP) or black box (Feature Ablation, KernelSHAP, LIME).

KernelSHAP is both a Shapley estimator (F3) and model-agnostic. M6 may analyse this alternative grouping as a sensitivity analysis.

**Mathematical relations:**
- **SmoothGrad → Saliency** as σ → 0.
- **Input × Gradient = IG = DeepLIFT = Feature Ablation** for linear models with reference 0. For ReLU networks they differ: IG integrates along the path, DeepLIFT uses finite-difference multipliers, Input × Gradient uses the local gradient and Feature Ablation removes one feature at a time.
- **IG(x; b) and DeepLIFT(x; b)** both satisfy completeness relative to the reference b.
- **DeepSHAP = mean over background references of DeepLIFT (rescale)**; verified numerically equal to Captum's DeepLiftShap.
- **GradientSHAP ≈ expected gradients** = E over background b and α of (x − b) ⊙ ∇z(b + α(x − b)), the background-averaged analogue of IG.
- **KernelSHAP →** exact interventional SHAP values (same background) as the sample budget grows. GradientSHAP and DeepSHAP approximate the same target for nonlinear models and coincide with it for linear models.
- **LIME's coefficient** is a kernel-weighted local linear slope, close in spirit to a smoothed gradient (F1) for small kernels. Its units are slopes, not contributions.
- **For logistic regression**, Saliency = SmoothGrad = LIME ≈ w (independent of the instance), F2 ∪ {Feature Ablation} = w ⊙ x, and F3 = w ⊙ (x − b̄). Agreement among many pairs is therefore fixed by construction, so logistic regression is analysed separately (ADR-011, ADR-012).

**Pairs:** 45 in total. Within families: F1 1, F2 3, F3 3, F4 1, i.e. 8 within and 37 between. The exact primary aggregation is fixed in M6.

## A14. Pilot validation of M5 (after approval)

- **Scope:** the three pilot datasets; all 18 runs; all 30 checkpoints; all ten methods (primary target); the probability-target sensitivity at the labelled checkpoints.
- **Report:**
  - numerical diagnostics (completeness, efficiency, flags);
  - the convergence criterion (A6), plus any budget changes;
  - closed-form checks on the logistic-regression runs;
  - runtime and storage, extrapolated to the benchmark.
- **No between-method agreement** is computed or examined in M5.

## Questions for approval

1. **A1:** positive-class logit primary; probability sensitivity on the pilot datasets at the labelled checkpoints?
2. **A2:** signed-towards-positive-class storage with the listed conventions; true-class attributions derived?
3. **A3:** training mean (the zero vector) as the single reference?
4. **A4:** one shared background per split, 100 random training instances, without replacement?
5. **A5:** the perturbation settings (SmoothGrad σ = 0.5 SD; GradientSHAP without added noise; single-feature ablation; LIME continuous, sampled around the instance)?
6. **A6:** the budgets, `l1_reg=False`, the IG escalation rule and the pre-registered stability criterion (≥ 0.95)?
7. **A7:** all 30 checkpoints attributed?
8. **A8:** float64 computation and storage?
9. **A9–A11:** the validation tests, common random numbers, and pinned versions with Captum DeepLiftShap as a validation reference?
10. **A12–A14:** the stages and storage, the method families and relations, and the pilot scope?
