# M4 pilot evaluation (2026-12-17)

**Scope.** This validates the M4 implementation ([ADR-012](../decisions/012-evaluation.md), [analysis protocol](../analysis-protocol.md)) on the **three approved pilot datasets**: MagicTelescope, spambase and qsar-biodeg. That covers 18 runs: logistic regression and the MLP × seeds 0–2, with the confirmed M3 protocol.

**Test-partition quantities were computed here for the first time, and only for these datasets.** The engineering-probe datasets (Santander, HIGGS, madelon) were **not** evaluated. The results below are descriptive validation of the implementation:
- they were **not used to modify the training protocol**, the selection rules or any configuration;
- no run was retrained (the store still holds 24 runs);
- no agreement has been computed.

Logistic regression is reported separately from the MLP throughout.

## 1. Implementation validation

| Check | Result |
|---|---|
| Automated tests | 180 offline (15 new for M4) and 2 network tests pass. They cover: metrics vs scikit-learn; DeLong SE vs bootstrap; calibration-slope recovery and separation; ECE; temperature recovery and invariances (ROC-AUC, within-state ranks and correctness at 0.5 unchanged); whole-group stratified resampling; exact-zero paired differences; validation-only regimes; undefined values as NaN with status; hierarchical aggregation, family bootstrap, leave-one-family-out and by-origin estimates; stage completeness; isolation from selection; bitwise reproducibility |
| Evaluation artifacts | 18 evaluations; store verification of all 218 artifacts: 0 failures |
| Isolation | Selections depend only on validation metrics (parent: the run); evaluations are leaves; runs unchanged |
| Undefined values | No metric undefined on the pilot (every status `ok`); the mechanism is covered by the tests |

## 2. Test performance at the primary checkpoint (descriptive)

95% intervals come from the duplicate-group stratified bootstrap (B = 2,000). qsar-biodeg's test partition (211 instances) is its explanation subset.

| Dataset | Model | Test n (positives) | Primary step | Test ROC-AUC [95% group-bootstrap CI] per seed | Explanation-subset ROC-AUC (n) |
|---|---|---|---|---|---|
| MagicTelescope | logistic | 3,804 (2466) | 1,083–2,807 | 0.838 [0.824, 0.852]; 0.838 [0.823, 0.851]; 0.837 [0.823, 0.851] | 0.822–0.823 (500) |
| MagicTelescope | mlp | 3,804 (2466) | 1,487–2,043 | 0.929 [0.920, 0.938]; 0.930 [0.921, 0.939]; 0.929 [0.920, 0.938] | 0.930–0.932 (500) |
| spambase | logistic | 920 (363) | 2,043–2,807 | 0.954 [0.937, 0.970]; 0.954 [0.936, 0.970]; 0.950 [0.929, 0.968] | 0.960–0.964 (500) |
| spambase | mlp | 920 (363) | 221 | 0.971 [0.959, 0.982]; 0.970 [0.957, 0.982]; 0.973 [0.962, 0.984] | 0.977–0.981 (500) |
| qsar-biodeg | logistic | 211 (71) | 1,487–2,043 | 0.940 [0.902, 0.972]; 0.941 [0.902, 0.973]; 0.940 [0.902, 0.972] | 0.940–0.941 (211) |
| qsar-biodeg | mlp | 211 (71) | 117–1,487 | 0.940 [0.905, 0.969]; 0.921 [0.879, 0.954]; 0.924 [0.884, 0.955] | 0.921–0.940 (211) |

**Paired between-model differences** (MLP − logistic regression, same seed, same split, identical bootstrap resamples; test ROC-AUC at the primary checkpoints):
- MagicTelescope: +0.091, +0.093, +0.092 (all intervals within [0.081, 0.104]);
- spambase: +0.017, +0.017, +0.023 (intervals exclude 0);
- qsar-biodeg: +0.000, −0.020, −0.017 (intervals include 0).

**Duplicate groups.** spambase's 920 test instances form 854 duplicate groups. Resampling whole groups widens the 95% intervals by about 5% compared with instance-level resampling (ROC-AUC: 0.023 vs 0.022; log-loss: 0.137 vs 0.129).

## 3. Calibration and probability saturation (test partition)

Each cell gives the range over seeds; temperature-scaled values are a sensitivity analysis.

| Dataset | Model | Checkpoint | Log-loss (temperature-scaled) | ECE (temperature-scaled) | Calibration slope | Temperature | Saturated % | \|logit\| > 10 % |
|---|---|---|---|---|---|---|---|---|
| MagicTelescope | logistic | primary | 0.462–0.468 (0.462–0.464) | 0.024–0.034 (0.021–0.025) | 0.99–1.21 | 0.84–0.97 | 0.0 | 0.0 |
| MagicTelescope | logistic | final | 0.460 (0.460) | 0.017–0.018 (0.017–0.018) | 0.96 | 1.00 | 0.0 | 0.1 |
| MagicTelescope | mlp | primary | 0.308–0.312 (0.306–0.309) | 0.015–0.017 (0.013–0.018) | 0.87–0.92 | 1.07–1.14 | 0.0 | 0.9–1.9 |
| MagicTelescope | mlp | final | 0.383–0.409 (0.346–0.358) | 0.064–0.070 (0.067–0.072) | 0.47–0.53 | 1.67–1.81 | 0.1–0.6 | 14.4–16.2 |
| spambase | logistic | primary | 0.299–0.306 (0.296–0.308) | 0.043–0.057 (0.045–0.054) | 0.78–0.83 | 0.96–1.09 | 0.0 | 5.1–7.2 |
| spambase | logistic | final | 0.265–0.267 (0.259–0.260) | 0.027 (0.041) | 0.76 | 1.23 | 0.9 | 15.1–15.2 |
| spambase | mlp | primary | 0.220–0.233 (0.205–0.214) | 0.017–0.034 (0.017–0.030) | 0.64–0.67 | 1.25–1.34 | 1.1 | 20.3–22.6 |
| spambase | mlp | final | 1.168–1.342 (0.270–0.279) | 0.061–0.075 (0.041–0.051) | 0.10–0.11 | 6.87–8.24 | 36.2–41.1 | 82.3–84.6 |
| qsar-biodeg | logistic | primary | 0.316–0.324 (0.311–0.315) | 0.078–0.095 (0.061–0.069) | 1.24–1.36 | 0.76–0.86 | 0.0 | 0.5–1.9 |
| qsar-biodeg | logistic | final | 0.308–0.310 (0.308–0.309) | 0.048–0.065 (0.052–0.068) | 0.89–0.90 | 1.25–1.26 | 0.5 | 7.1 |
| qsar-biodeg | mlp | primary | 0.302–1.328 (0.299–0.352) | 0.054–0.120 (0.049–0.057) | 0.13–0.85 | 1.16–5.98 | 0.0–14.7 | 5.2–72.0 |
| qsar-biodeg | mlp | final | 2.207–4.235 (0.346–0.399) | 0.144–0.159 (0.059–0.077) | 0.04–0.07 | 11.89–17.88 | 36.5–60.2 | 82.0–87.2 |

**Observations:**
- **Logistic regression is reasonably calibrated.** Temperatures are 0.76–1.09; the calibration slope is 0.99–1.21 on MagicTelescope, 0.78–0.83 on spambase and 1.24–1.36 on qsar-biodeg.
- **The MLPs are well calibrated at the primary checkpoint on MagicTelescope and spambase** (temperatures 1.07–1.34).
- **The qsar-biodeg MLP is severely overconfident at the primary checkpoint for seeds 1 and 2:**
  - temperature 4.7–6.0;
  - calibration slope 0.13–0.17;
  - 9–15% of test instances have saturated confidence, and 64–72% have |logit| > 10.

  The same pattern appeared on validation data in M3.
- **At the final checkpoint, every MLP is strongly overconfident:**
  - 36–60% of test instances saturated on spambase and qsar-biodeg;
  - test log-loss up to 4.2.

  Temperature scaling recovers much of the log-loss but, by construction, not the ranking.

## 4. Primary vs final checkpoints (paired, test)

| Dataset | Model | Test ROC-AUC: primary − final [95% CI] per seed | Test log-loss: primary − final per seed |
|---|---|---|---|
| MagicTelescope | logistic | -0.0011 [-0.0023, +0.0000]; -0.0016 [-0.0036, +0.0006]; -0.0019 [-0.0035, -0.0003] | +0.002; +0.007; +0.003 |
| MagicTelescope | mlp | +0.0091 [+0.0039, +0.0142]; +0.0064 [+0.0015, +0.0111]; +0.0127 [+0.0069, +0.0180] | -0.088; -0.075; -0.100 |
| spambase | logistic | -0.0078 [-0.0141, -0.0023]; -0.0081 [-0.0146, -0.0026]; -0.0117 [-0.0244, -0.0023] | +0.033; +0.035; +0.039 |
| spambase | mlp | +0.0092 [+0.0033, +0.0154]; +0.0097 [+0.0036, +0.0163]; +0.0178 [+0.0094, +0.0270] | -0.935; -1.113; -1.090 |
| qsar-biodeg | logistic | +0.0030 [-0.0117, +0.0190]; +0.0031 [-0.0130, +0.0198]; +0.0039 [-0.0097, +0.0175] | +0.014; +0.016; +0.006 |
| qsar-biodeg | mlp | +0.0402 [+0.0105, +0.0757]; +0.0086 [-0.0074, +0.0253]; +0.0070 [-0.0059, +0.0211] | -3.933; -1.177; -1.267 |

- **MLPs:** the final checkpoint has lower test ROC-AUC than the primary selection on MagicTelescope and spambase (all seeds) and on qsar-biodeg seed 0, with intervals excluding 0. On qsar-biodeg seeds 1 and 2 the intervals include 0. Test log-loss is much higher at the final checkpoint in every MLP run.
- **Logistic regression:** the final checkpoint is marginally *better* than the primary one on MagicTelescope and spambase (differences −0.001 to −0.012).
- These are descriptive only and do not alter the approved selection rule.

**Training regimes (validation-defined).** Of the 126 *late* checkpoints (after the primary selection), 48 are within 0.001 of the maximum validation ROC-AUC, and only 5 are more than 0.01 below it. Most late checkpoints do not show a material drop in validation ROC-AUC, which supports **not** labelling late checkpoints as overfitting. Deterioration is measured per checkpoint (gap to the maximum, excess validation loss).

## 5. Subgroup sufficiency (explanation subset, threshold 0.5)

| Dataset | Model | Subset n | Correct, class 0 / class 1 | Incorrect, class 0 / class 1 | States with ≥ 1 flagged cell (all 30 checkpoints × 3 seeds) |
|---|---|---|---|---|---|
| MagicTelescope | logistic | 500 | 102–108 / 286–289 | 68–74 / 35–38 | 28% |
| MagicTelescope | mlp | 500 | 125–132 / 302–310 | 44–51 / 14–22 | 70% |
| spambase | logistic | 500 | 282–284 / 172 | 19–21 / 25 | 34% |
| spambase | mlp | 500 | 290–295 / 175–181 | 8–13 / 16–22 | 93% |
| qsar-biodeg | logistic | 211 | 120–123 / 62–64 | 17–20 / 7–9 | 84% |
| qsar-biodeg | mlp | 211 | 122–126 / 59–60 | 14–18 / 11–12 | 99% |

**Incorrect-prediction cells are usually below 30.**
- At the primary checkpoints, both incorrect cells are below 30 in every spambase and qsar-biodeg run, and the class-1 incorrect cell is below 30 for the MagicTelescope MLP.
- Across all checkpoints, 68% of model states have at least one flagged cell.
- Class-stratified correct-versus-incorrect comparisons will therefore often be undefined or imprecise at the 500-instance subset (see section 7).

## 6. Cost

| Item | Measured / estimated |
|---|---|
| Pilot evaluation (18 runs, 30 checkpoints, B = 2,000) | 210 s CPU, about 12 s per run; dominated by the bootstrap |
| Bootstrap cost per resample (6 metrics) | 0.4 ms (≤ 1,000 instances) to 7 ms (40,000 instances) |
| Full benchmark (190 runs), estimate | About 0.7 CPU-hours for the bootstrap; Santander about 75 s per run; per-checkpoint metrics negligible |
| Storage | About 1.0 MB per evaluation (mostly the explanation-subset instance table); full-test quantities computed on demand; about 0.2 GB for the 190 benchmark runs |

## 7. Decisions for M5/M6 (no change made)

1. **Correct-versus-incorrect comparisons with small incorrect cells.** At 500 instances, incorrect-by-class cells are mostly below 30. Options, to be decided with the primary hypotheses before agreement is examined:
   - pool classes, with class as a stratification variable or covariate;
   - aggregate across checkpoints or seeds within a run or dataset;
   - use larger nested explanation subsets for this analysis (ADR-003 allows them for supplementary analyses; this increases attribution cost);
   - report class-stratified comparisons only where both cells are sufficient.
2. **Final protocol items** (already deferred): the primary hypotheses, agreement metrics, attribution method set, primary method-pair summary, multiple-testing procedure, and the minimum number of observations for a rank association.

## 8. Limitations

- Only three datasets were evaluated, all already used in the pilot. They are not representative of the benchmark (e.g. none of them is strongly imbalanced).
- DeLong standard errors ignore duplicate groups; the bootstrap does not.
- Bootstrap intervals cover test-set sampling only, not seed or dataset variability.
- The paired between-model comparison is computed in the report script with the stage's own resampling functions and seeds; it is not stored as an artifact.
- One platform only.

Raw outputs (uncommitted): `reports/generated/m4-pilot/` (labelled-checkpoint metrics, bootstrap, subgroups, regimes).
