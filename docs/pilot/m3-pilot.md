# M3 pilot validation and engineering probe (2026-12-17)

**Scope.** This report validates the M3 implementation ([ADR-011](../decisions/011-models-training-and-records.md)) with the approved configuration (proposal revision 3, D1–D10):
- **Pilot:** MagicTelescope, spambase and qsar-biodeg × {logistic regression, MLP 2 × 128} × seeds {0, 1, 2}, giving 18 runs.
- **Engineering probe:** Santander, HIGGS and madelon × {logistic regression, MLP} × seed 0, giving 6 runs.

All runs use AdamW (learning rate 1e-3, weight decay 1e-4), batch min(256, n_train), the **provisional 10,000-step budget** and 30 checkpoints (step 0 + 29 log-spaced steps).

**Only training and validation quantities are reported.** M3 computes no test-partition metric, and nothing here was used to change any configuration. Logistic regression is reported separately from the MLP as the linear reference.

**Platform:** Apple M5 (arm64), macOS 26.5, Python 3.12, torch 2.16.0 (CPU, one thread per run, deterministic algorithms).

## 1. Reproducibility

| Check | Result |
|---|---|
| Bitwise reproducibility (`farel runs check-repro`): dataset, split, prepared data and run rebuilt in an empty store | **24 / 24 runs identical**: same run IDs and the same SHA-256 for all 34 files of each run (30 checkpoints, predictions, metrics, minibatch losses, run.json) |
| Artifact integrity (`farel store verify`) | 176 artifacts, 0 failed (24 runs + 152 data artifacts) |
| Checkpoint 0 = initialisation; reload reproduces the stored logits exactly; complete prediction coverage; interrupted run leaves no artifact and reruns identically | Covered by automated tests (`tests/integration/test_training.py`) |
| All training and validation losses finite | 24 / 24 runs |
| Cross-platform agreement (laptop vs HPC) | **Not tested** (no HPC run yet) |

## 2. Convergence and selection (training and validation only)

Ranges over seeds. "Train-loss drop" is the relative decrease of the full-training-set loss between steps 5,298 and 10,000.

| Dataset | Model | Seeds | n_train | Epochs at 10,000 steps | Selected step | Epochs at selection | Val ROC-AUC: step 0 → selected → final | Train-loss drop, step 5,298 → 10,000 | Val loss: min / at selection / final |
|---|---|---|---|---|---|---|---|---|---|
| MagicTelescope | logistic | 3 | 11,412 | 222 | 2,043–7,279 | 45.4–161.8 | 0.218–0.684 → 0.844–0.844 → 0.843–0.844 | 0.0–0.0% | 0.45–0.45 / 0.46–0.46 / 0.45–0.45 |
| MagicTelescope | mlp | 3 | 11,412 | 222 | 2,043–2,807 | 45.4–62.4 | 0.594–0.629 → 0.931–0.934 → 0.919–0.923 | 20.5–22.3% | 0.30–0.30 / 0.30–0.30 / 0.37–0.39 |
| spambase | logistic | 3 | 2,760 | 909 | 3,857–10,000 | 350.6–909.1 | 0.368–0.611 → 0.967–0.967 → 0.967–0.967 | 2.8–2.9% | 0.27–0.27 / 0.27–0.28 / 0.27–0.27 |
| spambase | mlp | 3 | 2,760 | 909 | 221–418 | 20.1–38.0 | 0.446–0.620 → 0.978–0.979 → 0.968–0.974 | 1.0–48.6% | 0.18–0.19 / 0.18–0.22 / 0.72–0.95 |
| qsar-biodeg | logistic | 3 | 634 | 3,333 | 2,807–3,857 | 935.8–1285.8 | 0.193–0.655 → 0.930–0.932 → 0.924–0.925 | 2.4–2.9% | 0.32–0.32 / 0.32–0.32 / 0.34–0.34 |
| qsar-biodeg | mlp | 3 | 634 | 3,333 | 117–1,487 | 39.0–495.8 | 0.396–0.630 → 0.941–0.946 → 0.933–0.938 | 10.0–97.2% | 0.29–0.30 / 0.29–0.89 / 1.79–2.66 |
| Santander | logistic | 1 | 100,000 | 26 | 3,857 | 9.9 | 0.520 → 0.859 → 0.858 | 1.1% | 0.23 / 0.24 / 0.23 |
| Santander | mlp | 1 | 100,000 | 26 | 788 | 2.0 | 0.501 → 0.847 → 0.720 | 81.7% | 0.24 / 0.24 / 0.90 |
| HIGGS | logistic | 1 | 58,829 | 43 | 10,000 | 43.5 | 0.523 → 0.684 → 0.684 | 0.0% | 0.64 / 0.64 / 0.64 |
| HIGGS | mlp | 1 | 58,829 | 43 | 3,857 | 16.8 | 0.499 → 0.788 → 0.774 | 11.5% | 0.56 / 0.56 / 0.60 |
| madelon | logistic | 1 | 1,560 | 1,429 | 2,043 | 292.0 | 0.473 → 0.588 → 0.585 | 0.4% | 0.71 / 0.93 / 0.99 |
| madelon | mlp | 1 | 1,560 | 1,429 | 10,000 | 1428.7 | 0.475 → 0.627 → 0.627 | 93.4% | 0.68 / 3.85 / 3.85 |

**Observations:**
1. **The budget covers the validation peak.** Every MLP reaches its highest validation ROC-AUC well before step 10,000 and then overfits:
   - Santander: step 788 (2 epochs);
   - HIGGS: step 3,857 (17 epochs);
   - MagicTelescope: steps 2,043–2,807;
   - spambase: steps 221–418;
   - qsar-biodeg: steps 117–1,487.

   The trajectories therefore cover underfitting, the best validation ROC-AUC, and overfitting, as D3 intended.
2. **Logistic regression levels off.** Its training loss falls by at most 2.9% over the second half of the budget (0.0% on HIGGS and MagicTelescope), and its validation ROC-AUC varies by at most 0.005 over the same steps (≤ 0.0007 on MagicTelescope, spambase and Santander).
3. **The MLP training loss does not level off, because the MLPs memorise the data.**
   - Training ROC-AUC reaches 1.0 on spambase, qsar-biodeg and madelon, and 0.9999 on Santander. Santander reaches a training loss of 0.012 after 26 epochs while its validation loss rises from 0.24 to 0.90.
   - The continued fall reflects interpolation of the training set, not an insufficient budget. A longer budget would only extend the overfitting phase.
4. **Selection on validation-ROC-AUC plateaus is arbitrary.** When the validation ROC-AUC is flat, the maximum is decided by fluctuations in the third or fourth decimal:
   - madelon MLP: ROC-AUC 0.625–0.628 from step 304 to 10,000, so step 10,000 is selected, where validation loss is 3.85 against a minimum of 0.68 at step 24;
   - logistic regression on spambase and HIGGS: step 10,000 is selected.

   The selected step also varies strongly across seeds for the qsar-biodeg MLP (117 to 1,487).
5. **The MLPs are severely overconfident at the selected checkpoints, and more so at late checkpoints.** Validation logits:

| Dataset | Model | Seeds | Median \|logit\| (validation) at selection | Max \|logit\| at selection | Max \|logit\| at step 10,000 |
|---|---|---|---|---|---|
| MagicTelescope | logistic | 3 | 1.5–1.6 | 10–11 | 10–10 |
| MagicTelescope | mlp | 3 | 2.7–2.8 | 17–23 | 45–60 |
| spambase | logistic | 3 | 3.1–3.8 | 34–49 | 48–49 |
| spambase | mlp | 3 | 5.3–7.6 | 82–113 | 344–607 |
| qsar-biodeg | logistic | 3 | 2.1–2.4 | 13–19 | 33–33 |
| qsar-biodeg | mlp | 3 | 3.0–15.1 | 28–324 | 322–833 |
| Santander | logistic | 1 | 2.4 | 7 | 9 |
| Santander | mlp | 1 | 3.2 | 13 | 56 |
| HIGGS | logistic | 1 | 0.4 | 9 | 9 |
| HIGGS | mlp | 1 | 1.0 | 14 | 15 |
| madelon | logistic | 1 | 1.3 | 7 | 7 |
| madelon | mlp | 1 | 9.3 | 38 | 38 |

   At a median |logit| of 15 (qsar-biodeg MLP, seed 1), p1 differs from 0 or 1 by about 3 × 10⁻⁷ for half of the instances. Confidence and p_true are then nearly constant within a checkpoint; validation loss at that checkpoint is 0.89, against a minimum of 0.30. This is a consequence of the approved design: no regularisation beyond weight decay 1e-4, a long budget, and selection on a calibration-blind metric. It bears directly on RQ3, which relates attribution agreement to probabilities, confidence and p_true. Section 4 lists the options; nothing has been changed.

## 3. Computational cost

| Dataset | Model | Runs | Runtime per run (s) | Training steps/s | Checkpoint evaluation (s) | Artifact (MB) | of which checkpoints (MB) |
|---|---|---|---|---|---|---|---|
| MagicTelescope | logistic | 3 | 0.8–1.2 | 16,210–17,152 | 0.12–0.12 | 4.0–4.0 | 0.01 |
| MagicTelescope | mlp | 3 | 2.1–2.2 | 5,172–5,215 | 0.17–0.17 | 6.2–6.2 | 2.18 |
| spambase | logistic | 3 | 0.8–0.8 | 13,220–13,488 | 0.06 | 1.2–1.2 | 0.01 |
| spambase | mlp | 3 | 2.1–2.1 | 4,877–4,931 | 0.07–0.08 | 4.1–4.1 | 2.90 |
| qsar-biodeg | logistic | 3 | 0.8–0.8 | 13,887–14,252 | 0.04–0.05 | 0.4–0.4 | 0.01 |
| qsar-biodeg | mlp | 3 | 2.0–2.0 | 5,213–5,254 | 0.05–0.05 | 3.0–3.0 | 2.66 |
| Santander | logistic | 1 | 3.0 | 9,102 | 0.95 | 31.2 | 0.03 |
| Santander | mlp | 1 | 4.7 | 3,818 | 1.59 | 35.5 | 5.10 |
| HIGGS | logistic | 1 | 1.4 | 13,656 | 0.50 | 19.5 | 0.01 |
| HIGGS | mlp | 1 | 3.0 | 5,106 | 0.80 | 22.0 | 2.46 |
| madelon | logistic | 1 | 1.0 | 10,571 | 0.05 | 0.7 | 0.06 |
| madelon | mlp | 1 | 3.0 | 3,493 | 0.07 | 10.3 | 9.71 |

- **Total:** the 24 runs took 42 s of single-thread CPU time and 176 MB of artifacts. The process peak resident memory was 1.5 GB, measured over the whole process and dominated by loading Santander.
- **Extrapolation to the primary benchmark** (19 datasets × 2 models × 5 seeds = 190 runs):
  - about **6 CPU-minutes** of training (mean 1.1 s per logistic-regression run, 2.5 s per MLP run);
  - prediction records: about **0.67 GB** (184 bytes per instance for 30 checkpoints × 366,439 instances × 10 model-seed sweeps);
  - MLP checkpoints: about 0.28 GB (logistic-regression checkpoints are negligible);
  - in total about **1 GB**.

  Training is not a bottleneck. Interrupted runs are cheap to restart, so mid-run resumption is not needed. **Attribution (M5) remains the dominant cost.**

## 4. Decisions for the project lead

1. **Training budget (provisional 10,000 steps).** *Recommendation: confirm 10,000 steps.* The budget captures the validation peak and the subsequent overfitting on every dataset tested. For logistic regression, the training loss levels off. For the MLPs, it does not level off because they memorise the data, and more steps would only lengthen overfitting. The hybrid budget (max(10,000 steps, 50 epochs)) is not needed: the largest datasets peak at 2–17 epochs.
2. **Selection and overconfidence (RQ3).** The approved rule (maximum validation ROC-AUC among steps ≥ 1) can select checkpoints on flat plateaus where the MLPs are severely overconfident. Options:
   - **(a)** keep the rule and report the saturation as a property of the trained models;
   - **(b)** add a pre-registered tolerance: select the *earliest* step within δ (e.g. 0.001) of the maximum validation ROC-AUC. This removes plateau arbitrariness, but would still pick step 7,279 for the madelon MLP;
   - **(c)** select on minimum validation log-loss (the proposal's alternative). This gives better-calibrated checkpoints but is less aligned with ROC-AUC as the primary metric;
   - **(d)** keep (a) or (b) as primary and pre-register the minimum-validation-loss checkpoint (already recorded in every run) as a sensitivity analysis for RQ3.

   *Recommendation: (b) together with (d).* Each option changes the approved protocol (D5) and needs your approval.
3. **Regularisation** (for example, stronger weight decay) would reduce the overconfidence but changes D3. It is not recommended without a separate decision.

## 5. Limitations

- One platform (Apple M5 laptop); cross-platform agreement with an x86 HPC is untested.
- Pilot and probe validation sets are small for some datasets (qsar-biodeg 210, spambase 921), so selected steps vary across seeds.
- The probe used a single seed.
- Peak memory is measured per process, not per run.
- No test-partition quantities were computed. Correctness, calibration and test performance belong to M4.

Raw outputs (uncommitted): `reports/generated/m3-pilot/` and `reports/generated/m3-probe/` (run summaries, learning curves, reproducibility tables) and `reports/generated/m3-logit-magnitudes.csv`.
