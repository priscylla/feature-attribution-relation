# M3 proposal: models, training, checkpoints and prediction records

**Status: proposal for approval. Nothing in this document is implemented.**
Fixed constraints: ADR-010 (positive-class logit as the primary attribution target; Captum, `lime` and `shap` compatibility) and the data layer of M0–M2.

M3 produces, for every training run, the model states (checkpoints) and the per-instance prediction records needed by E1 (training dynamics) and E9 (local analysis). The same records later serve E2–E6. Attribution configuration is decided before M5.

## Summary of recommendations

| # | Decision | Recommendation |
|---|---|---|
| D1 | Architectures | Logistic regression (linear) and ReLU MLPs; ResNet-MLP as an optional third family for E4; no FT-Transformer, no trees |
| D2 | Output and loss | Single logit, `BCEWithLogitsLoss`, **no class weighting** |
| D3 | Optimisation | AdamW, constant learning rate, fixed **step** budget, mini-batches, no early stopping |
| D4 | Checkpoint schedule | Step 0 plus about 30 log-spaced steps up to the budget, identical relative positions across datasets |
| D5 | Model selection | Validation ROC-AUC (ties: earlier step); all checkpoints kept; test data never used |
| D6 | Classification threshold | 0.5 primary (defines correctness); validation-optimised threshold recorded for sensitivity |
| D7 | Seeds and determinism | 5 training seeds per configuration (pilot: 3); deterministic CPU execution |
| D8 | Hyperparameters | One default configuration per family for E1/E9; small, pre-registered grid for E4 |
| D9 | Records | Prediction records for all partitions at every checkpoint; basic architecture and training metadata |
| D10 | Linear baseline | Include, trained with the same loop (so it has checkpoints and identical attribution handling) |

---

## D1. Architectures

The architecture set serves RQ1 (generalisation across architectures) and must keep the full attribution-method set usable (ADR-010).

| Family | Description | Attribution compatibility | Role |
|---|---|---|---|
| **Logistic regression** | One `nn.Linear(d, 1)` | All methods; closed-form checks (Input × Gradient = w ⊙ x; IG with a zero baseline = w ⊙ x) | Linear baseline and numerical validation |
| **MLP** | `Linear → ReLU (→ Dropout)` × L, then `Linear(·, 1)`; each ReLU a distinct module, never in-place | All methods, including DeepLIFT rescale and Guided Backpropagation | Main nonlinear family |
| ResNet-MLP (Gorishniy et al., 2021) | Residual blocks with `BatchNorm → Linear → ReLU → Dropout → Linear`, plus a skip connection | Compatible in `eval()` (BatchNorm becomes affine; additions are linear); DeepLIFT's summation-to-delta should be verified numerically | Optional, for architectural diversity in E4 |
| FT-Transformer | Attention, softmax, GELU, LayerNorm | Not supported by Guided Backpropagation; DeepLIFT rules not defined for attention/GELU | **Not recommended** |
| Tree ensembles | – | Gradient methods inapplicable | **Out of scope** |

- **Recommendation:** implement logistic regression and the MLP family in M3, with the default MLP being 2 hidden layers of width 128 and no dropout. Treat ResNet-MLP as an E4 extension, approved separately.
- **Implication:** with only near-linear and ReLU networks, architectural diversity is moderate, which limits RQ1's claims about generality across architectures. This should be stated in the paper.

## D2. Output and training loss

- **Recommendation:**
  - Single output unit: the logit z; p1 = σ(z).
  - Loss: `BCEWithLogitsLoss`, unweighted.
- **Alternatives:**
  - *Class weighting* (`pos_weight`) or *focal loss*. Both distort p1 as an estimate of P(y = 1 | x). RQ3 relies on probabilities, confidence and probability of the true class, so this distortion confounds exactly the quantities being analysed.
  - *Two-logit softmax*. The model is over-parameterised (only the difference of the two logits matters), and "the positive-class logit" becomes ambiguous for attribution.
- **Implication:** class imbalance is not corrected in training. Its effects remain visible in calibration and in the threshold, and are reported (D6), not hidden.

## D3. Optimisation and training budget

- **Recommendation:** AdamW (learning rate 1e-3, weight decay 1e-4), constant learning rate, batch size min(256, n_train), reshuffled every epoch with a seeded generator. Training uses a **fixed budget of optimisation steps** (e.g. 10,000) for every dataset, with no early stopping.
- **Why steps rather than epochs:** the training-set sizes range from about 600 (qsar-biodeg) to about 59,000 (HIGGS) rows. A fixed number of epochs would give small datasets only a few hundred updates and very coarse training dynamics (E1). A fixed step budget gives every dataset comparable optimisation progress, and lets small datasets reach the overfitting regime. That regime is relevant to RQ2, because performance can then decrease during training.
- **Why a constant learning rate:** a decaying schedule couples training progression to the schedule, which complicates the interpretation of E1. The constant rate can be revisited if it fails to converge in the pilot.
- **Why no early stopping:** stopping would truncate the dynamics E1 studies. Model selection is handled separately (D5).
- **Alternatives:** a fixed number of epochs; a step budget scaled with n; cosine decay.

## D4. Checkpoint schedule

- **Recommendation:** step 0 (the initialised model) plus about 30 steps spaced logarithmically between 1 and the budget (rounded and de-duplicated), with the final step always included.
  - Step 0 matters because initialised networks are close to linear. Agreement at initialisation is the reference point for RQ2 (the linearity confound, ADR-006).
  - Log spacing captures the rapid early changes.
  - The relative positions are the same for every dataset, which aligns E1 across datasets.
- **Alternatives:** per-epoch checkpoints (counts and spacing vary with n); linear spacing (sparse early on); adaptive spacing triggered by validation changes (outcome-dependent, so not recommended).
- **Cost:** about 31 checkpoints × runs × attribution methods (M5). The schedule is configurable, and the pilot will check cost.

## D5. Model selection

- **Recommendation:** for analyses that need one model per run (E2–E5), select the checkpoint with the highest **validation ROC-AUC**, breaking ties by the earlier step. Validation log-loss is recorded as a secondary criterion. All checkpoints are stored, and E1 uses all of them.
  - This matches the primary metric (ROC-AUC) and E5's matching on validation performance (research plan).
  - The test partition is never used for any selection.
- **Alternative:** minimum validation log-loss. It is sensitive to calibration and closer to the probabilistic quantities of RQ3, but less aligned with the primary metric.

## D6. Classification threshold

- **Recommendation:** threshold **0.5 on p1** as the primary definition of predicted class and correctness. With an unweighted log-loss, 0.5 corresponds to the Bayes decision for equal misclassification costs, provided p1 is calibrated (which is checked, not assumed). In addition, a **validation-optimised threshold** (maximising balanced accuracy) is recorded per checkpoint for a sensitivity analysis of correctness-based results. Logits are stored, so any other threshold can be computed later without recomputation.
- **Implications for RQ3:** correctness depends on the threshold, while confidence max(p1, 1 − p1) and the probability of the true class do not. On imbalanced datasets the 0.5 rule may predict the minority class rarely. Correct and incorrect subgroups can then become small, which will be assessed together with the subgroup-sufficiency flags (M4; your instruction to assess correct/incorrect as well as class subgroups).

## D7. Seeds and determinism

- **Recommendation:** each run has a training seed. Separate streams derived from it (as in the data layer) control initialisation, batch order and dropout. Plan 5 seeds per (dataset, configuration), and 3 in the pilot. Execution is on CPU with `torch.use_deterministic_algorithms(True)` and a fixed thread count, verified by a bitwise-reproducibility test (same configuration, identical checkpoints).
- **Implication:** seeds give the within-configuration variability needed to separate seed effects from architecture effects (RQ1, E4). Runs within a dataset are not independent replications of datasets; the analyses must model this nesting.

## D8. Hyperparameters

- **Recommendation:**
  - For E1/E9: one fixed default configuration per family (D1–D3), applied to every dataset. There is no per-dataset tuning, so performance differences come from training progression, not from tuning effort.
  - For E4: a small grid fixed in advance (e.g. depth {1, 2, 3} × width {64, 256} × weight decay {0, 1e-3}), each with the same seeds.
- **Alternative:** per-dataset tuning against validation performance. It gives better models but adds a selection step correlated with performance. If used, it must rely on validation data only.

## D9. Records

All records are tied to the full ID chain: dataset, split, eval set, run, checkpoint, instance.

**Prediction records.** For every checkpoint and every partition (train, validation, test):
- instance_id, partition, y_true;
- logit, p1;
- threshold and predicted label at 0.5, plus the validation-optimised threshold;
- flags for membership of the explanation subset.

Confidence, probability of the true class and correctness are derived in M4.

**Run metadata (basic architecture and training metadata, ADR-006):**
- architecture specification and parameter count;
- optimiser and its hyperparameters, batch size, step budget;
- seeds and checkpoint steps;
- train and validation loss and ROC-AUC at every checkpoint;
- wall time;
- PyTorch and library versions.

No complexity analyses are included.

**Storage:**
- checkpoints in safetensors, one file per step, inside a run artifact;
- prediction records as one Parquet shard per run;
- the run stage gets its own implementation version (ADR-009).

Size estimate for HIGGS: about 98,000 rows × 31 checkpoints per run, stored as float32/int, on the order of tens of MB per run in Parquet.

## D10. Logistic regression as the linear baseline

- **Recommendation:** include it, implemented as the D1 linear model and trained with the same loop, budget, checkpoints and records. It then has training dynamics, the same prediction records and the same attribution pipeline. Its closed-form attributions support M5 numerical validation.
- **Alternative:** scikit-learn `LogisticRegression` (converged solution only). It has no checkpoints and would need a separate attribution path.

## Pilot validation of M3 (after approval)

- **Datasets:** MagicTelescope, spambase and qsar-biodeg.
- **Models:** logistic regression and the default MLP, 3 seeds each.
- **Tests:**
  - bitwise reproducibility;
  - checkpoint 0 equals the initialised weights;
  - identical predictions after a reload from safetensors;
  - prediction records cover every instance of every partition at every checkpoint;
  - no test data used in selection;
  - p1 = σ(logit) exactly.
- **Report:** learning curves, the number of steps to the best validation ROC-AUC, and storage and runtime costs.

## Questions for approval

1. Architectures: logistic regression and MLP in M3; ResNet-MLP deferred to E4? Exclude FT-Transformer?
2. Unweighted BCE with a single logit?
3. Fixed step budget (value to calibrate in the pilot, about 10,000), constant learning rate, no early stopping?
4. Checkpoints at step 0 plus about 30 log-spaced steps?
5. Model selection by validation ROC-AUC (with validation log-loss recorded)?
6. Threshold 0.5 primary, with a validation-optimised threshold recorded for sensitivity?
7. Seeds: 5 per configuration (3 in the pilot)?
8. No per-dataset tuning for E1/E9; a small pre-registered grid for E4?
