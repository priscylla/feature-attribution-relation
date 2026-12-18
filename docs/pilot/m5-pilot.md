# M5 pilot: attribution generation (2026-12-17)

**Scope.** This validates the M5 implementation ([ADR-013](../decisions/013-attribution-generation.md)) on the **three approved pilot datasets**: MagicTelescope (openml-1120, d = 10), qsar-biodeg (openml-1494, d = 41) and spambase (openml-44, d = 57). It covers 18 runs (logistic regression and the MLP × seeds 0–2), ten methods and all 30 checkpoints, with the positive-class logit as the target. The probability-target sensitivity analysis covers the four labelled checkpoints.

**What was not done:**
- **no between-method agreement** was computed (M6);
- no feature-level analysis;
- no faithfulness or robustness experiment;
- no benchmark dataset other than the pilot was attributed;
- no run was retrained.

No configuration was chosen or changed in response to what the attributions look like. The stability criterion, the escalation protocol and the SmoothGrad evaluation plan were committed in ADR-013 (`73cf89b`) **before** any pilot attribution was generated.

Logistic regression is reported separately from the MLP throughout.

## 1. Pre-attribution checks (before the pilot attributions)

### 1.1 Float64 conversion

Each stored float32 checkpoint is evaluated in float64 and compared with its stored float32 logits, on every train, validation and test instance, without retraining.

| Item | Result |
|---|---|
| Checkpoints checked | 540 (18 runs × 30) |
| Above tolerance (1e-4 relative) | **0** |
| Largest relative difference | 1.43e-5 (spambase MLP) |
| Largest absolute difference | 1.15e-4 logits (qsar MLP) |
| Sign changes of the logit | **0** |

The same check is repeated inside every attribution artifact (`model_checks.parquet`); all 180 logit artifacts record `float64_check_all_pass = true`.

### 1.2 SmoothGrad noise scale

The candidate SDs were 0.1, 0.25 and 0.5 standardised units. They were evaluated on 200 training instances per run, at the primary checkpoints, using methodological and numerical criteria only (ADR-013).

| Criterion | σ = 0.1 | σ = 0.25 | σ = 0.5 |
|---|---|---|---|
| σ / (1st–99th percentile range), median over features | 2.1–2.4% | 5.1–5.9% | 10.3–11.8% |
| Perturbed points outside the training range of ≥ 1 feature: Magic | 7% | 17% | 35% |
| Same, spambase and qsar | ≈ 100% | ≈ 100% | ≈ 100% |
| Stability at 50 samples, median ρ (MLP; logistic exactly 1) | ≥ 0.988 | ≥ 0.988 | ≥ 0.970 |
| Stability at 50 samples, 10th percentile (MLP, worst run) | 0.952 | 0.915 | 0.841 |

- Spambase and qsar have zero-inflated features. Any symmetric Gaussian noise moves zero values below the training minimum, so out-of-range rates do not discriminate between the candidates there.
- Only σ = 0.5 reaches the 10–20% of the input range that Smilkov et al. recommend. The smaller values approximate plain Saliency.
- The stability cost of σ = 0.5 is confined to the Magic MLP tail, and it passes the pre-registered criterion (§1.3).

**Decision:** the approved σ = 0.5 is retained, so no change needed approval.

### 1.3 Pre-registered stability criterion and budget calibration

The criterion is the median, over the explanation subset, of the per-instance Spearman ρ between the primary and the repeat random stream, at the primary checkpoint. It must be ≥ 0.95 in every pilot run. **All four stochastic methods passed at level 0**, so the approved budgets are frozen for the benchmark and no escalation was needed. No instance was undefined (constant, non-identical vector).

| Method (budget) | Worst run, median ρ | Worst run, 10th percentile | Lowest single ρ |
|---|---|---|---|
| SmoothGrad (50 samples, σ = 0.5) | 0.9636 (Magic MLP) | 0.8545 | 0.39 |
| GradientSHAP (1,000 samples) | 0.9879 (Magic MLP) | 0.9636 | 0.64 |
| KernelSHAP (2d + 2,048) | 0.9946 (qsar MLP) | 0.9817 | 0.83 |
| LIME (5,000 samples) | 0.9879 (Magic MLP) | 0.9515 | 0.82 |

- For logistic regression, SmoothGrad is exactly deterministic, because the gradient is constant. KernelSHAP is exact up to floating point, because a linear model is recovered exactly by the weighted regression.
- For Magic (d = 10), KernelSHAP enumerates all 2¹⁰ coalitions (budget 2,068 ≥ 1,024 + 2), so it is exact and deterministic.
- **Limitation:** the SmoothGrad Magic MLP tail. A median of 0.96 meets the criterion, but about 10% of instances have ρ < 0.86. This is recorded; the budget was not changed.

### 1.4 Stress test (d = 500, synthetic)

The stress test used 40 instances at one checkpoint, one process and float64, with both models. It was run in a scratch store, not the project store.

| Method | Time per instance (MLP / logistic) | Peak RSS (MLP / logistic) |
|---|---|---|
| KernelSHAP | 0.28 s / 0.14 s | **3.5 GB / 2.9 GB** |
| LIME | 0.044 s / 0.042 s | 0.58 GB |
| All other methods | ≤ 0.015 s (includes fixed overhead) | ≤ 0.49 GB |

KernelSHAP memory (its coalition × background evaluation matrix) is the binding constraint on how many processes can share a node for the d = 200 and d = 500 datasets.

## 2. Pilot attribution generation (logit target)

| Item | Result |
|---|---|
| Artifacts | 180 (18 runs × 10 methods), each with 30 checkpoints × the explanation subset (500, 500, 211 instances) |
| Failures or non-finite values | None (`run_adapter` validates shape and finiteness) |
| Float64 check inside the artifacts | All pass |
| Library warnings stored | DeepLIFT: two Captum notices (input `requires_grad` set automatically; hooks on non-linear modules); no others. A PyTorch notice about non-writable NumPy views is printed to the log; the arrays are only read. |

### 2.1 Completeness diagnostics (only where applicable)

| Method | Largest gap (logit units) | Flags |
|---|---|---|
| DeepLIFT (summation-to-delta) | 3.4e-13 | 0 |
| DeepSHAP | 3.4e-13 | 0 |
| KernelSHAP (efficiency) | 9.7e-11 | 0 |
| Integrated Gradients, logistic | 3.6e-8 | 0 |
| **Integrated Gradients, MLP** | 1.17 | **2,235 residual flags after escalation to 200 steps** |
| GradientSHAP (expectation only; descriptive, never flagged) | median of medians 0.02–0.13; max 10.8 (spambase MLP) | n/a |

**Integrated Gradients residual flags (MLP only).** The tolerance is max(1e-3, 0.01·|Δz|). Every flagged instance was re-integrated with 200 Gauss–Legendre steps, as pre-registered. The remaining flags are **recorded and kept** (no exclusion and no correction):

| Run | Flagged / instance-checkpoints |
|---|---|
| Magic MLP | 1,334 / 45,000 (3.0%) |
| qsar MLP | 411 / 18,990 (2.2%) |
| spambase MLP | 490 / 45,000 (1.1%) |

- The flag rate is 0 up to step 13 and rises steadily with training, to 7.4% at step 10,000. This is consistent with the ReLU network's integrand becoming less smooth along the path as training sharpens its kinks, which Gauss–Legendre quadrature handles poorly.
- Among flagged cases, the gap is a median 1.9× the tolerance (75th percentile 3.2×, max 125×).

The flags are per instance and checkpoint in `diagnostics.parquet`. How M6 treats them (e.g. a sensitivity analysis excluding flagged instance-checkpoints) is an open M6 decision (§7).

### 2.2 LIME surrogate fit

- **Logistic regression:** R² = 1.000; the surrogate is exact.
- **MLP:** median R² per run 0.86–0.93.

The intercept and R² are stored per instance and checkpoint.

### 2.3 Closed-form checks on the stored logistic-regression artifacts

All 18 logistic artifacts were checked at all 30 checkpoints (540 artifact-checkpoints), against z(x) = w·x + b, with reference 0 and background mean b̄.

| Method | Closed form | Largest relative error |
|---|---|---|
| Saliency, SmoothGrad | w | 0 (exact) |
| Input × Gradient, DeepLIFT | w ⊙ x | 0 (exact) |
| Feature Ablation | w ⊙ x | 1.1e-15 |
| Integrated Gradients | w ⊙ x | 7.0e-10 |
| DeepSHAP, KernelSHAP | w ⊙ (x − b̄) | 2.6e-15, 2.4e-11 |
| GradientSHAP | w ⊙ (x − b̄) in expectation | median 1.2%, max 4.6% (Monte Carlo) |
| LIME (key 1) | w | 6.3e-4 (ridge penalty α = 1) |

These confirm the sign conventions on the stored data: signed Saliency, and LIME's key 1 rather than its negation under key 0.

## 3. Probability-target sensitivity (labelled checkpoints)

The target is the positive-class probability p₁ = σ(z), the same model in float64 with a sigmoid output (ADR-013). The run covered 180 artifacts (18 runs × 10 methods) on the labelled checkpoints. These are 2–4 distinct steps per run, because the labels can coincide (e.g. primary = maximum).

| Item | Result |
|---|---|
| Failures, non-finite values | None; float64 check passes in all artifacts |
| Runtime and storage | 0.75 CPU-hours; 62 MB |
| DeepLIFT, DeepSHAP, KernelSHAP completeness | Largest gap 8.3e-15; 0 flags |
| Integrated Gradients | Logistic: 0 flags. MLP: 244 (Magic), 98 (qsar), 87 (spambase) residual flags after escalation; largest gap 0.04 (probability units). Recorded, not corrected. |
| LIME surrogate R² (median per run) | Logistic 0.71–0.89; MLP 0.33–0.55. A local linear surrogate fits p₁ much less well than z. |

### 3.1 Exact rescaling (validation)

- **Expected:** for Saliency, ∂p₁/∂x = σ′(z)·∂z/∂x, so the probability-target vector should be the logit-target vector times one factor per instance.
- **Checked:** on all stored Saliency pairs, the per-feature ratio is constant within each instance to ≤ 1.2e-10 relative.
- **Accuracy of the factor:** it matches the stable value σ(z)σ(−z) to ≤ 1.2e-15 for z ≤ 0. For z > 0 it loses accuracy:

| Logit z | Instances | Relative error of the common factor (median / max) |
|---|---|---|
| ≤ 5 | 17,261 | ≤ 3e-16 / 2e-14 |
| 10–15 | 334 | 6e-12 / 5e-10 |
| 20–25 | 121 | 2e-7 / 6e-6 |
| 30–36.74 | 111 | 1e-2 / 0.79 |
| > 36.74 | 254 | **1 (the vector is exactly zero)** |

Why: autograd differentiates the sigmoid as σ(1 − σ), and 1 − σ cancels catastrophically as σ approaches 1. Above z ≈ 36.74, σ(z) rounds to exactly 1 in float64. For negative z, σ is small and representable, so there is no loss.

### 3.2 Degenerate probability-target vectors (saturation)

Instance-checkpoints whose probability-target vector is exactly zero (counts at the labelled checkpoints):

| Method | Logistic (n = 9,610) | MLP (n = 10,188) |
|---|---|---|
| Saliency, Input × Gradient | 7 | 249 |
| Feature Ablation | 0 | 84 |
| SmoothGrad | 5 | 15 |
| IG, DeepLIFT, DeepSHAP, GradientSHAP, KernelSHAP, LIME | 0 | 0 |

- **Concentration:** zero vectors occur in the spambase and qsar MLP runs (193 and 56 Saliency vectors), mostly at the later labelled checkpoints. The share of instances with |z| > 36.74 there reaches 41% (spambase MLP, step 10,000) and 60% (qsar MLP, step 10,000).
- **Near zero:** 1,756 MLP Saliency vectors have max |attribution| < 1e-8.
- **Feature Ablation:** p₁ is exactly 1 at both the instance and its ablated copy.
- **Reference-based methods:** these compare against reference or background points where p₁ is moderate, so they stay non-zero.

**Implication.** Under the probability target, attributions for confidently classified instances are tiny in exact arithmetic (∝ e^{−|z|}). In float64 they become **exactly zero only for confident positive predictions**, which is a class-asymmetric numerical artifact. Within-instance ranks are unaffected wherever the vector is non-zero, because the error is a common factor. A zero vector is constant, however, and under the pre-registered rule an undefined Spearman ρ is scored as a conservative failure. **No change has been made.** The options are listed in §7.

## 4. Caching, integrity and reproducibility

| Check | Result |
|---|---|
| **Caching** | Re-running `farel attribute report` reused all 180 logit artifacts and all 180 probability artifacts, creating none. |
| **Integrity** | `farel store verify`: all 581 artifacts pass with 0 failures, including 360 attributions and 3 backgrounds (one per pilot split). |
| **Reproducibility, one checkpoint per artifact** | All 360 attribution artifacts were recomputed in a fresh store (APFS clones of the parent stages; no attributions) at commit `4254b1c`. For each artifact, one checkpoint was drawn from a seeded generator, and its attribution and diagnostic rows were compared value by value. **360 of 360 are bitwise identical.** This works because seeds depend on the instance, not on the step. |
| **Reproducibility, whole artifact** | For Saliency, Input × Gradient, DeepLIFT, Feature Ablation and SmoothGrad, each artifact was recomputed with all its checkpoints (90 logit and 90 probability artifacts). **The SHA-256 of every file matches the stored marker manifest.** |
| **ID determinism** | Each artifact ID was recomputed from its stored configuration and parents and matched in all 360 cases. |

The check scripts live outside the repository (in the session scratchpad). Their outputs are in `reports/generated/m5-repro*.csv`.

## 5. Cost

### 5.1 Pilot (measured)

All 180 logit artifacts took **6.4 CPU-hours** in total. They ran as four concurrent single-threaded processes on one laptop (Apple silicon, 4 performance + 6 efficiency cores). Mean runtime per run, in seconds, for 30 checkpoints:

| Dataset, model | KernelSHAP | LIME | GradientSHAP | IG | DeepSHAP | SmoothGrad | Other four |
|---|---|---|---|---|---|---|---|
| Magic, logistic | 127 | 57 | 77 | 29 | 13 | 10 | ≤ 1 |
| Magic, MLP | 1,272 | 105 | 117 | 67 | 25 | 13 | ≤ 2 |
| qsar, logistic | 192 | 54 | 40 | 6 | 5 | 4 | ≤ 1 |
| qsar, MLP | 1,428 | 90 | 58 | 10 | 11 | 6 | ≤ 1 |
| spambase, logistic | 610 | 166 | 98 | 29 | 12 | 10 | ≤ 1 |
| spambase, MLP | 2,326 | 318 | 174 | 45 | 32 | 16 | ≤ 2 |

**Contention matters.** The same configuration (spambase MLP KernelSHAP) took 3,624 s while three other processes were running, and 1,616–1,737 s after they had finished. Most pilot timings were measured under contention, so the figures above, and the extrapolation built on them, are conservative for dedicated cores.

### 5.2 Benchmark extrapolation (19 datasets × 2 models × 5 seeds × 30 checkpoints, logit target)

Method: per method and model, time per instance-checkpoint, interpolated piecewise-linearly in d through the pilot (d = 10, 41, 57) and the stress test (d = 500); multiplied by each dataset's explanation-subset size.

| Method | CPU-hours |
|---|---|
| KernelSHAP | 53.6 (madelon d = 500: 8.7; Santander d = 200: 5.6; spambase: 4.1) |
| LIME | 7.3 |
| GradientSHAP | 4.9 |
| Integrated Gradients | 1.9 |
| DeepSHAP | 1.5 |
| The other five | 2.7 |
| **Total** | **≈ 72 CPU-hours** (the proposal estimated ≈ 76) |

Using the earlier probe's KernelSHAP figure at d = 500 (0.68 s rather than 0.28 s per instance), and correcting for the measured 2× contention, gives a plausible range of about **40–90 CPU-hours** on comparable hardware.

**Storage:** 506 MB for the pilot's logit artifacts. About 9 bytes per stored value for float64; Saliency and SmoothGrad on logistic regression compress to almost nothing. The benchmark extrapolation is **12–14 GB**.

**Memory:** ≤ 0.6 GB per process, except KernelSHAP at large d (3.5 GB at d = 500).

## 6. Provenance

- **Code:** 172 logit artifacts record commit `a13a9ff` (clean). Eight were created before the `--datasets` filter was committed and record `73cf89b` with a dirty tree; the uncommitted change was confined to the command-line driver.
- **Probability artifacts:** most record `a13a9ff` with a dirty tree. The uncommitted change, a bookkeeping fix to the "created" flag in `attribute_experiment`, was committed as `4254b1c`.

Neither change touches the computation. The bitwise reproducibility check (§4), run at the clean commit `4254b1c`, reproduces every artifact in both groups.

## 7. Open decisions (for the project lead; no change made)

1. **Saturated probability-target attributions (§3.2).** The options:
   - **(a)** Keep as is. M6 treats zero and constant vectors under an explicit rule.
   - **(b)** Use a numerically stable sigmoid backward pass, σ′(z) = σ(z)σ(−z), for the gradient-based methods. The target is mathematically unchanged; positive-class vectors become tiny instead of exactly zero for gradient methods. Feature Ablation and LIME would still see p₁ = 1 exactly, because that limit comes from evaluating p₁ in float64. This needs a stage-version bump and regenerates only the probability artifacts.
   - **(c)** Restrict the probability-target sensitivity analysis to non-saturated instances (e.g. |z| < 36.74 at that checkpoint), reported with the number excluded. This is an exclusion, so it needs approval.

   **Recommendation:** (b) plus an explicit M6 rule for constant vectors, reporting the number of saturated instances per analysis. Decide before the benchmark probability-target runs.
2. **Integrated Gradients residual flags (§2.1).** The flags are recorded per instance and checkpoint. The options are to keep all of them (primary), plus an M6 sensitivity analysis excluding flagged instance-checkpoints; or to pre-register a third escalation level (e.g. 1,000 steps) before the benchmark runs. A third level changes the approved protocol; because only the roughly 2% of flagged instance-checkpoints are re-integrated, it adds about 1 CPU-hour or less to the benchmark.
3. **Benchmark execution (M7 or the full run).** This needs about 72 CPU-hours (a conservative figure; the plausible range is 40–90) and 12–14 GB. KernelSHAP on Santander (d = 200) and madelon (d = 500) needs about 3.5 GB per process, which limits parallelism per node. Full benchmark attribution has not been started.
4. **SmoothGrad Magic MLP tail (§1.3).** It passes the pre-registered criterion with median 0.964 and 10th percentile 0.85. This is reported only; changing the budget would need approval.
5. **M6 decisions** (already deferred):
   - primary hypotheses;
   - agreement metrics, including the treatment of ties and of zero or constant vectors;
   - the primary aggregation over the 45 method pairs and the four families;
   - the multiple-testing procedure;
   - the treatment of small subgroups.

## 8. Limitations

- Three pilot datasets only, all small (d ≤ 57). The large-d regime is covered only by a synthetic stress test, and the engineering-probe datasets were not attributed.
- One platform (macOS, Apple silicon). Cross-platform bitwise reproducibility is not established.
- Timings were taken under contention on a laptop; HPC throughput may differ.
- KernelSHAP is exact by enumeration for small d (Magic), so its stochastic behaviour is only exercised for d ≥ 41.
- The IG residual flags (§2.1) and the SmoothGrad Magic MLP tail (§1.3) are recorded and not corrected.
- The SmoothGrad noise evaluation used the three pilot datasets. Out-of-range rates are uninformative for zero-inflated features.

Raw outputs (uncommitted, `reports/generated/`):
- `m5-pilot/` (logit summary and diagnostics);
- `m5-pilot-probability/`;
- `m5-float64-check.csv`;
- `m5-smoothgrad-noise.csv`;
- `m5-stability.json`;
- `m5-closed-form.csv`;
- `m5-repro.csv` and `m5-repro-probability.csv`;
- `m5-prob-degeneracy.csv` and `m5-prob-saliency-factor.csv`;
- the generation logs.
