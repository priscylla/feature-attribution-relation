# ADR-011: Models, training, checkpoints and prediction records (M3)

- Status: Accepted; amended 2026-12-17 (final protocol after the pilot: budget confirmed, tolerance-based selection)
- Date: 2026-12-17
- Decided by: project lead, who approved decisions D1–D10 of [the M3 proposal, revision 3](../proposals/m3-models-and-training.md) and the additional requirements below. The engineering choices are routine and reversible, and are documented here.

## Approved decisions (D1–D10)

| # | Decision |
|---|---|
| D1 | **Logistic regression** (`Linear(d, 1)`) and a **ReLU MLP** (2 × 128). Each ReLU is a separate, non-in-place module. No dropout or normalisation; PyTorch default initialisation; float32. ResNet-MLP is deferred to E4. |
| D2 | Single output logit; unweighted `BCEWithLogitsLoss`. |
| D3 | AdamW (learning rate 1e-3, weight decay 1e-4, betas 0.9/0.999, eps 1e-8); constant learning rate; batch min(256, n_train), reshuffled every epoch with the last partial batch kept; **10,000 optimisation steps** (provisional); no early stopping, no gradient clipping. |
| D4 | Training checkpoints: step 0 + `unique(round(geomspace(1, 10000, 30)))`, giving 30 checkpoints (0, 1, 2, 3, 4, 5, 7, …, 5298, 7279, 10000). |
| D5 | Selection: highest validation ROC-AUC **among post-initialisation checkpoints (step ≥ 1)**, ties to the earliest step. The minimum-validation-log-loss step is recorded. |
| D6 | Threshold 0.5 on p1 is primary. The validation threshold maximising balanced accuracy is stored per checkpoint, and the training class prior per run, as pre-registered sensitivities. |
| D7 | Split fixed by the frozen manifest; 5 training seeds (3 in the pilot); deterministic single-threaded CPU execution; one platform for the benchmark. |
| D8 | No per-dataset tuning. Defaults may be adjusted once, on pilot training and validation data only, and are then frozen. The E4 grid is approved separately. |
| D9 | Logits for every instance of every partition at every checkpoint; safetensors checkpoints; a new `runs` stage. |
| D10 | Pilot (MagicTelescope, spambase, qsar-biodeg; 3 seeds) and engineering probe (Santander, HIGGS, madelon; 1 seed). |

## Additional requirements (project lead)

| Requirement | Implementation |
|---|---|
| No winsorisation | The preprocessing is unchanged (ADR-002/005). |
| Logistic regression analysed separately as the linear reference | Recorded as `model: logistic`. M4/M6 analyses report it separately and never pool it with the MLPs. |
| 10,000-step budget provisional until pilot validation | `TrainingConfig.max_steps` (part of the run ID); reviewed in [docs/pilot/m3-pilot.md](../pilot/m3-pilot.md). |
| Record steps, fractional epochs and cumulative training examples | `metrics.parquet` (per checkpoint) and `minibatch_loss.parquet` (every step): `step`, `examples_seen`, `epochs = examples_seen / n_train`. |
| Retain the initialisation checkpoint | `checkpoints/step_000000.safetensors` and its predictions are always stored. |
| Select on validation ROC-AUC among post-initialisation checkpoints | `farel.models.metrics.select_checkpoint`; step 0 is never selected. |
| Independent training and attribution checkpoint schedules | `TrainingCheckpointSchedule` (run identity) and `AttributionCheckpointSchedule` (experiment configuration, consumed in M5; validated as a subset of the stored steps). |
| Preserve logits; stable probabilities | Only float32 logits are stored. `farel.models.probability` derives p1, p0, log-probabilities, p_true, confidence and BCE in float64 from the logits (e.g. p0 = σ(−z), not 1 − p1). |
| Deterministic restart or consistent resumption | **Deterministic restart** (see below). |
| No test performance or attribution agreement for configuration selection | M3 computes **no metric on the test partition**; test logits are stored for M4 only. Defaults are calibrated on training and validation data only. |

## Engineering choices (routine, reversible)

- **Run identity.** `runs/<run_id>`. The ID hashes {stage version, model, training configuration, seed} with the **prepared-data artifact as the only parent**. The explanation subset is not a parent (it is joined through the split in M4/M5), so changing explanation-subset settings does not force retraining. This deviates from D9's wording, which listed "prepared + eval set" as parents. `RUN_STAGE_VERSION = 1` is guarded by `tests/integration/test_run_stage_version.py`.
- **Seeds.** Purpose-specific seeds derive from the run seed and the prepared-data ID (`farel.seeding.derive_seed`):
  - initialisation: also depends on the model kind;
  - batch order: does not, so logistic regression and the MLP with the same seed see the same minibatch sequence (a paired comparison).

  Model construction uses a forked global RNG, so global state is untouched.
- **Determinism.** `torch.use_deterministic_algorithms(True)` and `torch.set_num_threads(1)` during a run; global settings are restored afterwards. Data files hold no wall-clock values, so they are bitwise reproducible on the same platform and library versions. Timing and memory are stored only in the artifact marker.
- **Deterministic restart instead of mid-run resumption.** A run is written atomically by the artifact store: an interrupted run leaves no artifact, and rerunning it reproduces it bit for bit (tested). Runs take seconds to minutes. Mid-run resumption can be added in M7 if the probe shows long runs.
- **Files:**
  - `checkpoints/step_XXXXXX.safetensors`;
  - `predictions.parquet` (instance_id, partition, step, logit);
  - `metrics.parquet` (training and validation loss and ROC-AUC; the validation balanced-accuracy threshold in logit and p1 space);
  - `minibatch_loss.parquet`;
  - `run.json` (specification, layer list, parameter count, sizes, steps per epoch, checkpoint steps, seeds, training-prior threshold, selection).
- **Non-finite losses or logits abort the run** (no artifact is written).
- **Commands:**
  - `farel train --config` (sequential; complete runs are reused);
  - `farel runs report --config --out` (never trains);
  - `farel runs check-repro --config [--sample K]` (rebuilds the data chain and the runs in a scratch store and compares the SHA-256 of every run file).
- **Dependencies:** torch 2.16.0 (CPU) and safetensors 0.8.0, pinned in `uv.lock`.

## Consequences

- Prediction records and checkpoints for the full benchmark are estimated at about 2 GB (proposal, D9).
- The cross-platform agreement of results (laptop vs HPC) is untested until an HPC run exists. Results are recorded with their platform.

## Amendment (2026-12-17): final M3 protocol, decided after the pilot

The project lead approved the M3 implementation and the following decisions (evidence: [docs/pilot/m3-pilot.md](../pilot/m3-pilot.md)).

**Training budget.** **10,000 optimisation steps confirmed**; all 30 checkpoints, including the initialisation, are retained. No stronger regularisation, and no change to the architectures.

**Model selection (replaces D5's tie rule as the primary rule):**

| Role | Rule |
|---|---|
| **Primary** | The *earliest* post-initialisation checkpoint whose validation ROC-AUC is within an **absolute tolerance of 0.001** of the maximum validation ROC-AUC (over steps ≥ 1). The tolerance is a practical rule that removes arbitrary choices on flat plateaus; **it does not assert statistical equivalence** of the checkpoints. |
| Sensitivity analysis | The checkpoint with minimum validation log-loss (steps ≥ 1). |
| Reference | The exact maximum-validation-ROC-AUC checkpoint (ties: earliest). |

**Implementation:**
- `CheckpointSelectionRule` (metric `val_roc_auc`, tolerance 0.001, min_step 1) is part of the experiment configuration.
- The new stage **`selections`** (version 1, parent: the run) derives all three checkpoints from the run's stored validation metrics and writes `selection.json`.
- Changing the rule therefore never retrains. The 24 pilot and probe runs were reselected without retraining.
- **Commands:** `farel runs select` (never trains); `farel train` also writes the selections.
- **Run metadata.** The `selection` block in each run's `run.json` and the `selected_step` in its marker are the **exact-maximum reference** and the minimum-loss step, written at training time. Run artifacts are unchanged, and `RUN_STAGE_VERSION` stays 1. **The primary selection is read from the `selections` stage.**

**Prediction-level analysis preparation (for M4):**
- The original float32 logits are preserved.
- `farel.models.probability` derives, in float64:
  - the positive-class logit;
  - the absolute logit |z|;
  - the signed true-class logit (2y − 1)·z, which is monotone in p_true and positive exactly when p_true > 0.5;
  - log p_true;
  - stable probabilities;
  - a saturation flag: float64 confidence is exactly 1.0 for |z| ≥ 36.7368.
- Rank-based analyses must account for probability saturation, for example by ranking on logit-scale quantities, where probabilities tie at 0 or 1.
- **Deferred to M4:** probability calibration and the final statistical analysis protocol.

**Quarantined artifacts:** the 12 legacy smoke-test artifacts stay in `artifacts/.quarantine/` until the project lead confirms their deletion.

**Status:** M3 is closed. M4 requires the project lead's approval of its methodological decisions.
