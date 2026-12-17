# M3 proposal: models, training, checkpoints and prediction records

**Status: proposal for approval (revision 2, 2026-12-17). Nothing in this document is implemented.**
- **Revision 2** revises revision 1 in light of the final, frozen benchmark-v5 (22 datasets, 18 units). The main changes are listed at the end.
- **Fixed constraints:**
  - ADR-010: the positive-class logit is the primary attribution target; models must stay compatible with Captum, `lime` and `shap`;
  - ADR-006: RQ1–RQ3 only, basic architecture and training metadata only, no complexity analysis;
  - the frozen data layer of M0–M2.

M3 produces, for every training run, the model states (checkpoints) and the per-instance prediction records. E1 (training dynamics) and E9 (local analysis) need them, and E2–E6 reuse them. Attribution configuration is decided before M5; this proposal only ensures M3 stores what M5 needs.

## 0. What benchmark-v5 implies for M3

| Property (realised partitions) | Range | Consequence for M3 |
|---|---|---|
| Training rows | 341 (wdbc) to 100,000 (Santander, capped) | A fixed epoch count would give wdbc 2 updates per epoch and Santander 391. The training budget must be defined in steps (D3). |
| Predictors | 5 (phoneme) to 500 (madelon) | A 2×128 MLP has 17k to 81k parameters. Checkpoints are small; the cost of perturbation-based attribution grows with d (M5). |
| Minority share | 1.8% (APSFailure) to 50% | A threshold of 0.5 rarely predicts the minority class on the 5 datasets with a minority share of about 10% or less. Correctness then becomes entangled with class membership (D6). |
| Validation set size | 114 (wdbc; about 43 minority) to 40,000 | Selecting the checkpoint on validation data is noisy for small datasets (D5). |
| **Extreme standardised values** | max \|z\| of 4.2 × 10¹⁰ (Taiwanese bankruptcy, one validation row), 8,750 (Polish bankruptcy, test), 423 (APSFailure) | **These need a preprocessing decision before training (P0).** |
| Explanation subsets | 9,049 instances in total | The dominant M5 cost (section D11). |

## Summary of decisions for approval

| # | Decision | Recommendation |
|---|---|---|
| **P0** | Extreme feature values (prepared stage) | **Winsorise each feature at its training 0.1% / 99.9% quantiles, then standardise.** Applied to all datasets; new prepared-stage version. |
| D1 | Architectures and default hyperparameters | Logistic regression + ReLU MLP (2 × 128, no dropout or normalisation, PyTorch default initialisation, float32). ResNet-MLP deferred to E4; no FT-Transformer or trees. |
| D2 | Output and loss | Single logit, unweighted `BCEWithLogitsLoss` |
| D3 | Training and optimisation budget | AdamW (learning rate 1e-3, weight decay 1e-4), constant learning rate, batch min(256, n_train), **10,000 steps** for every dataset, no early stopping |
| D4 | Checkpoint schedule | Step 0 + 29 log-spaced steps from 1 to 10,000 (30 checkpoints), identical for every run |
| D5 | Model selection | Highest validation ROC-AUC (ties: earlier step); validation log-loss recorded; test data never used |
| D6 | Classification threshold | 0.5 primary; validation threshold maximising balanced accuracy as a pre-registered sensitivity analysis |
| D7 | Seeds and reproducibility | Split fixed by the manifest (seed 0); 5 training seeds (pilot: 3); CPU, deterministic, one thread per run, pinned versions |
| D8 | Hyperparameter policy | No per-dataset tuning; defaults frozen after the pilot; E4 grid pre-registered separately |
| D9 | Prediction and checkpoint storage | Logits for every instance of every partition at every checkpoint (Parquet); weights in safetensors; per-checkpoint metrics; new `runs` stage |
| D10 | Compute and pilot validation | Pilot on the three approved pilot datasets, plus an engineering stress probe on 5 benchmark datasets that looks at training and validation quantities only |

---

## P0. Extreme feature values (prerequisite, affects the prepared stage)

**Finding.** Median imputation and standardisation (ADR-002/005) fitted on the training partition leave a few extreme values in three datasets:

| Dataset | Feature | max \|z\| (partition) | Training max \|z\| |
|---|---|---|---|
| Taiwanese bankruptcy | Fixed_Assets_to_Assets | 4.2 × 10¹⁰ (validation, 1 row) | 3.8 |
| Polish bankruptcy | inventory_turnover_ratio, net_profit_to_inventory, sales_growth_ratio, … | 8,750 (test), 3,040 (validation) | ≤ 55 |
| APSFailure | cs_007; ad_000, cf_000, co_000 (single training outliers) | 423 (test and validation), 214 (training) | 214 |

The other 19 datasets stay below |z| = 70.

**Why it matters scientifically:**
- *Predictions.* A ReLU network is piecewise linear: far from the training data, the logit grows linearly with the input. A row at |z| = 10¹⁰ produces a saturated p1 of 0 or 1 whatever the model learned, so its confidence and correctness carry no information about the model state.
- *Attributions.* Input × Gradient, Integrated Gradients, DeepLIFT and GradientSHAP scale with the input. A single extreme instance in the explanation subset would dominate magnitude-based summaries and create extreme scores that have nothing to do with the performance–agreement relationship.
- *Training.* Outliers in the training data (APSFailure z = 214, Polish z ≈ 55) inflate the mean and standard deviation used for scaling. They also produce large gradients early in training.

| Option | Effect | Assessment |
|---|---|---|
| A. Keep as is | No change | Saturated predictions and attribution outliers on 3 datasets. Not recommended. |
| **B. Winsorise at training quantiles (0.1% / 99.9%), then standardise** | Bounds every partition. Scaling statistics become robust. Changes about 0.2% of training cells per continuous feature. | Standard, train-only, monotone within the range, and minimal. **Recommended.** |
| C. Clip validation and test values to the training [min, max] | Fixes only out-of-range validation and test rows | Leaves training outliers and their effect on the scaling statistics in place. Acceptable minimal alternative. |
| D. Quantile-normal transform | Removes all heavy tails | Changes the geometry of every feature on every dataset, which also changes how attributions read in the original units. Not recommended. |

- **Implications of B:**
  - It is applied uniformly to all 22 datasets; the thresholds come from the training partition only.
  - The prepared stage moves to version 3, and its artifacts are rebuilt. The benchmark's datasets, splits and explanation subsets are unchanged, so the freeze is unaffected.
  - The number of clipped cells per dataset and feature is recorded in the transformer metadata.
  - Requires an amendment to ADR-002/005.

## D1. Architectures and default hyperparameters

| Family | Default specification | Attribution compatibility | Role |
|---|---|---|---|
| **Logistic regression** | `Linear(d, 1)` | All methods; closed-form checks | Linear reference and numerical validation (M5) |
| **MLP** | `Linear(d,128) → ReLU → Linear(128,128) → ReLU → Linear(128,1)`; each ReLU a separate, non-in-place module; no dropout, no normalisation | All methods, including DeepLIFT (rescale) and Guided Backpropagation | Main nonlinear family |
| ResNet-MLP | Residual blocks with BatchNorm | Works in `eval()`; DeepLIFT needs numerical checks | Optional E4 extension, approved separately |
| FT-Transformer, tree ensembles | – | Guided Backpropagation and DeepLIFT are undefined for attention and GELU; gradients are unavailable for trees | Out of scope |

**Defaults:**
- PyTorch default initialisation (Kaiming-uniform), recorded in the run metadata;
- float32 for training and storage (M5 may cast models to float64 for numerical validation);
- 17k–81k MLP parameters, depending on d.

**Alternatives:**
- *Add a small MLP* (1 × 64) as a second nonlinear default. It gives more architectural diversity for RQ1 at little cost, but adds 50% more runs and attributions. Recommendation: cover depth and width in E4 instead.
- *Dropout or BatchNorm in the default.* Each adds a train/eval behaviour difference and further attribution-compatibility checks, with no benefit for the research questions. Not recommended.

**Scientific implications:**
- **For logistic regression, the agreement among gradient-based methods is fixed by construction.**
  - Saliency gives the same |w| for every instance;
  - Input × Gradient, Integrated Gradients and DeepLIFT with a zero baseline all equal w ⊙ x exactly;
  - their feature rankings are therefore determined by w and x, whatever the model's performance.

  Its agreement–performance relationship is partly mechanical. **Logistic regression must be analysed as a separate reference, not pooled with the MLPs.** Recommendation: state this in the analysis plan (M4/M6).
- **Architectural diversity is limited** (one linear and one ReLU family). RQ1 claims about generality across architectures must be scoped to this set unless E4 extends it.
- **Gradient-based agreement on MLPs is not mechanical, but it is partly structural.** Near-linear regimes (step 0, small weights) push gradient methods towards agreement. Step 0 is therefore recorded (D4) as the reference for the linearity confound (ADR-006).

## D2. Output and loss

- **Recommendation:** single output logit z, p1 = σ(z), unweighted `BCEWithLogitsLoss`.
- **Alternatives:**
  - *Class weighting* (`pos_weight`) or *focal loss*. Both distort p1 as an estimate of P(y = 1 | x). The 5 datasets with about 10% minority or less are exactly where weighting would act, and RQ3 relies on probabilities, confidence and p_true.
  - *Two-logit softmax.* It is over-parameterised, and "the positive-class logit" (ADR-010) becomes ambiguous.
- **Implication:** imbalance is not corrected in training; its effects appear in calibration and in the threshold (D6), and are reported. ROC-AUC, the primary metric, does not depend on the threshold.

## D3. Training configuration and optimisation budget

- **Recommendation:**
  - optimiser: AdamW, learning rate 1e-3, weight decay 1e-4 (also for logistic regression);
  - constant learning rate;
  - batch size min(256, n_train), reshuffled every epoch with a seeded generator; the last partial batch is kept;
  - **budget: 10,000 optimisation steps for every dataset and model;**
  - no early stopping and no gradient clipping (once P0 is in place).
- **What a fixed 10,000-step budget means on benchmark-v5:**

  | Dataset | Training rows | Steps per epoch | Epochs at 10,000 steps |
  |---|---|---|---|
  | wdbc | 341 | 2 | 5,000 |
  | qsar-biodeg | 634 | 3 | 3,333 |
  | MagicTelescope | 11,412 | 45 | 222 |
  | APSFailure | 45,600 | 179 | 56 |
  | HIGGS | 58,829 | 230 | 43 |
  | Santander | 100,000 | 391 | 26 |

- **Why steps:**
  - every dataset gets the same number of parameter updates, so training dynamics (E1) are sampled at the same steps for every dataset;
  - small datasets reach the overfitting regime, where validation performance can fall during training (relevant to RQ2).
- **Why a constant learning rate and no early stopping:**
  - a schedule ties the dynamics to the schedule's shape;
  - early stopping truncates the trajectory E1 studies.

  Model selection is handled separately (D5).
- **Alternatives:**
  - *Fixed epochs.* Small datasets get too few updates (wdbc: 100 epochs = 200 steps) and large ones dominate the cost.
  - *Hybrid budget*, max(10,000 steps, 50 epochs). It guarantees at least 50 passes over the large datasets (Santander 19,550 steps, HIGGS 11,500), but step budgets then differ across datasets, and so do the checkpoint positions.
  - *Budget tuned to convergence per dataset.* This is outcome-dependent. Not recommended.
- **Recommendation detail:** use the fixed 10,000 steps. The stress probe (D10) checks whether the training loss has levelled off on Santander, HIGGS and APSFailure by step 10,000. If it has not, the hybrid budget comes back to you for approval. The check uses training loss only.

## D4. Checkpoint schedule

- **Recommendation:** step 0 (the initialised model) plus `unique(round(geomspace(1, 10000, 30)))`, i.e. 29 distinct steps (1, 2, 3, 4, 5, 7, 9, 13, 17, 24, 33, 45, …, 10,000). That makes **30 checkpoints per run**, identical for every run.
  - Step 0 is the reference for the linearity confound.
  - Log spacing captures the fast early changes, and the final step is always included.
- **Alternatives:**
  - per-epoch checkpoints: the count varies from 26 to 5,000;
  - linear spacing: the early phase is barely covered;
  - adaptive spacing (outcome-dependent, not recommended);
  - a denser log grid (~40 checkpoints).
- **Attribution cost.** Predictions are cheap at every checkpoint, but attributions are not (D10). Recommendation: store all 30 checkpoints, and decide in M5 whether attributions run on all of them or on a pre-registered subset (e.g. 10–15 log-spaced steps, including step 0, the selected checkpoint and the final step).

## D5. Model selection

- **Recommendation:**
  - for analyses that need one model per run (E2–E5), use the checkpoint with the **highest validation ROC-AUC**, breaking ties by the earlier step;
  - validation log-loss and the step with minimum validation log-loss are recorded;
  - E1 uses all checkpoints;
  - the test partition is never used for selection, thresholds or defaults.
- **Alternatives:**
  - *Minimum validation log-loss.* Closer to the probabilistic quantities of RQ3, but sensitive to calibration and less aligned with the primary metric.
  - *Final checkpoint (no selection).* No selection noise, but small datasets are heavily overfitted at step 10,000.
- **Implications for benchmark-v5:**
  - Validation sets are small for wdbc (114 rows, about 43 minority), Raisin (180), autoUniv (200), qsar-biodeg (210) and pc3/pc4 (about 300 rows, about 30–36 minority). Selection there is noisy and optimistic on validation data; test estimates stay unbiased.
  - Selection is restricted to the 30-checkpoint grid.
  - E5's matching on validation performance uses the same quantity.

## D6. Classification thresholds

- **Recommendation:**
  - **0.5 on p1** is the primary definition of predicted class and correctness. With an unweighted log-loss, it is the Bayes decision for equal misclassification costs *if* p1 is calibrated, which is checked in M4 and not assumed.
  - A **validation threshold maximising balanced accuracy** is computed per checkpoint and stored as a pre-registered sensitivity analysis.
  - Logits are stored, so any other threshold can be evaluated later without retraining.
- **Alternatives:**
  - *Training class prior* (predict positive when p1 > π). This is the balanced decision under calibration; it could be recorded as a further sensitivity at no cost.
  - *F1-optimal* threshold: less interpretable for correctness.
- **Implications for RQ3:**
  - On APSFailure (1.8%), Taiwanese (3.2%), Polish (6.9%), HTRU2 (9.2%) and Santander (10%), a 0.5 rule rarely predicts the minority class, so *incorrect* largely means *minority-class instance*. Correctness then confounds class membership.
  - Confidence and p_true are threshold-free.
  - Recommendation for M4/RQ3 (to be approved then): treat p1, confidence and p_true as the primary local quantities, and report correctness under both thresholds, stratified by class.

## D7. Random seeds and reproducibility

| Element | Recommendation | Alternative and implication |
|---|---|---|
| Data split and explanation subset | Fixed by the frozen manifest (seed 0) | *Multiple split seeds* capture partition variance, but change the test set and explanation subset, so instances could only be paired within a split. Could be a later robustness experiment (E3), approved separately. |
| Training seeds | **5 per (dataset, model)**; 3 in the pilot | 10 seeds give better estimates of the seed variance; they double the training cost and roughly double the M5 cost. |
| Seed streams | Separate deterministic streams for initialisation and batch order, derived from the run seed with the existing seeding module | – |
| Determinism | CPU only; `torch.use_deterministic_algorithms(True)`; `torch.set_num_threads(1)` per run, with runs parallelised across processes | GPUs bring non-deterministic kernels and no benefit for models of this size |
| Platform | Bitwise-identical results on the same platform and library versions, verified by a test. Across platforms (Apple M5 laptop vs x86 HPC), equal only within floating-point tolerance. | Run the full benchmark on one platform and record it in every run. Cross-platform agreement is checked to a tolerance on the pilot. |
| Versions | PyTorch (CPU) and safetensors pinned in `uv.lock` (new dependencies) | – |

**Implication:** seeds give the within-configuration variability needed to separate seed effects from architecture effects (RQ1, E4). Runs within a dataset are not independent replications, so analyses must model the nesting seed ⊂ dataset ⊂ family unit (18 units).

## D8. Hyperparameter policy

- **Recommendation:**
  - The defaults of D1–D3 are applied to every dataset, with no per-dataset tuning. Performance differences then come from training progression and the dataset, not from tuning effort.
  - Defaults may be adjusted once, during the pilot, using only training and validation data of the three pilot datasets, for convergence and stability. They are then frozen before any benchmark run.
  - The E4 grid is pre-registered separately, e.g. depth {1, 2, 3} × width {64, 256} × weight decay {0, 1e-3}, all with the same seeds.
- **Alternative: per-dataset tuning on validation data.** It gives better models, but adds a selection step correlated with performance. It also makes "performance" partly a property of the tuning procedure.

## D9. Prediction and checkpoint storage

A new **`runs` stage** (implementation version 1, ADR-009). Its parents are the prepared and eval-set artifacts. Its ID is the content hash of the model, optimiser, budget, checkpoint schedule and seed configuration.

| Content | Format | Notes |
|---|---|---|
| Checkpoint weights | safetensors, one file per step (weights only, float32) | MLP: up to 0.32 MB per checkpoint; ≈ 70 MB per seed for all 22 datasets |
| Prediction records | One Parquet file per run: `instance_id`, `partition`, `step`, `logit` (float32) | Labels and explanation-subset membership are joined from the existing split and eval-set artifacts, not duplicated |
| Per-checkpoint metrics | JSON or Parquet | Training and validation loss, ROC-AUC, the validation balanced-accuracy threshold and wall time |
| Run metadata | JSON | Architecture specification, parameter count, initialisation, optimiser and hyperparameters, batch size, budget, seeds, checkpoint steps, platform, library versions |

**Storing logits only (not p1).** Probabilities are derived in float64 as σ(z). This avoids two problems:
- confident predictions lose precision when p1 is stored in float32 (1 − p1 would round to 0);
- separately stored probabilities could disagree with the logits.

**Volume:**
- every partition at every checkpoint: 455,168 rows × 30 ≈ 13.7M rows per (model, seed) across the benchmark, about 190 MB uncompressed;
- total for 2 models × 5 seeds: about 1.9 GB uncompressed (less in Parquet);
- checkpoints for the same runs: about 0.4 GB.

**Alternatives:**
- *Validation and test predictions only, with training metrics aggregated.* 60% less storage, but per-instance memorisation analyses would no longer be possible without recomputation.
- *Recompute predictions from checkpoints on demand.* Cheap, but it adds a dependency on bitwise reproducibility across platforms.

Recommendation: store all partitions.

## D10. Computational cost and pilot validation

**Cost estimates** (analytic; PyTorch is not yet installed, so the pilot measures the real figures):

| Item | Estimate |
|---|---|
| Training, one run (10,000 steps, ≤ 81k parameters, batch 256, one CPU thread) | Seconds to about a minute; per-step overhead dominates |
| Checkpoint evaluation (30 × all partitions; largest 180,000 rows) | Negligible next to training |
| Primary benchmark: 22 datasets × 2 models × 5 seeds = 220 runs | A few CPU-hours |
| E4 grid (12 configurations × 5 seeds × 22) | About 1,320 runs, tens of CPU-hours |
| Storage (D9) | About 2–3 GB |
| **M5 (the real cost driver)** | 9,049 explanation instances × 30 checkpoints × 10 runs ≈ 2.7M explanations per method. At 0.1–1 s per explanation (KernelSHAP, LIME; Occlusion at d = 500), that is about 75–750 CPU-hours *per method*. Hence the checkpoint subset question in D4. Gradient methods are orders of magnitude cheaper. |

**Pilot validation (after approval):**
- **Pilot runs:**
  - datasets: MagicTelescope, spambase, qsar-biodeg (approved);
  - logistic regression and MLP, 3 seeds each.
- **Automated tests:**
  - bitwise reproducibility of a run;
  - checkpoint 0 equals the initialised weights;
  - identical logits after reloading from safetensors;
  - prediction records cover every instance of every partition at every checkpoint;
  - no test data enters selection, thresholds or defaults;
  - the run ID changes with every configuration field;
  - integrity checks and resumption of the `runs` stage.
- **Engineering stress probe** (1 seed, MLP and logistic regression) on Santander (largest), HIGGS, APSFailure (imbalance, outliers), madelon (d = 500) and Taiwanese bankruptcy (outliers). It measures runtime, memory, storage, finite losses and whether the training loss levels off.
  - Only training and validation quantities are inspected; test metrics are not.
  - The benchmark is frozen, so the probe cannot influence dataset selection.
- **Report:**
  - training and validation learning curves for the pilot;
  - steps to the best validation ROC-AUC;
  - runtime and storage per run, extrapolated to the full benchmark;
  - cross-platform tolerance check (if the HPC is available).

## Questions for approval

1. **P0:** winsorise at training 0.1% / 99.9% quantiles before standardisation (prepared stage version 3; ADR-002/005 amendment)?
2. **D1:** logistic regression + MLP (2 × 128, ReLU, no dropout or normalisation, default initialisation, float32); ResNet-MLP deferred to E4; logistic regression analysed as a separate reference?
3. **D2:** single logit with unweighted BCE?
4. **D3:** AdamW (1e-3, 1e-4), constant learning rate, batch min(256, n), fixed 10,000 steps, with the hybrid budget as fallback if the stress probe shows unconverged training loss?
5. **D4:** 30 checkpoints (step 0 + 29 log-spaced); the attribution checkpoint subset decided in M5?
6. **D5:** selection by validation ROC-AUC (ties: earlier step), validation log-loss recorded?
7. **D6:** threshold 0.5 primary; validation balanced-accuracy threshold as a pre-registered sensitivity (and the class prior as a further one)?
8. **D7:** fixed split; 5 training seeds (3 in the pilot); deterministic single-threaded CPU; one platform for the benchmark?
9. **D8:** no per-dataset tuning; defaults frozen after the pilot; E4 grid approved separately?
10. **D9:** logits for every partition at every checkpoint, safetensors checkpoints, new `runs` stage?
11. **D10:** pilot on the three pilot datasets plus the five-dataset engineering stress probe?

## Changes from revision 1

- **New P0:** extreme standardised values found in three benchmark-v5 datasets.
- **D1:** the default hyperparameters are made explicit. The linear model is analysed as a separate reference, because its gradient-based agreement is fixed by construction.
- **D3:** the implications of the step budget are quantified on the realised training sizes (26 to 5,000 epochs), with a convergence check and a fallback.
- **D4:** the grid is fixed exactly (30 checkpoints); attribution cost is separated from checkpoint storage.
- **D5:** the noise in small validation sets is quantified.
- **D6:** the five datasets with about 10% minority or less are named; threshold-free local quantities are recommended as primary.
- **D7:** split variation, thread count and cross-platform reproducibility are addressed.
- **D9:** logits only, probabilities derived in float64; the storage volume is estimated on benchmark-v5.
- **D10:** cost estimates added, with M5 identified as the cost driver; an engineering stress probe is added to the pilot.
