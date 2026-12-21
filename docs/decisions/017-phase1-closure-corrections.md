# ADR-017: Phase 1 closure corrections: labelled-checkpoint coverage, correctness thresholds, probability-bin summaries, reporting

- Status: Accepted (2026-12-21)
- Decided by: the project lead, approving the SAP implementation audit findings F1, F2, F3, F4 and F7 ([sap-audit.md](../sap-audit.md)); F5 is deferred to the start of Phase 2 and F6 to the corresponding experimental designs
- Scope: implementation of analyses already specified by the frozen SAP v2.0. SAP v2.0, benchmark-v6, the hypotheses, the primary estimands, the statistical thresholds and the experimental configurations are unchanged.

## Context

The audit at the end of Phase 1 found these gaps between SAP v2.0 and the code:

- **F1:** some sensitivity estimates at labelled checkpoints exist only when the checkpoint coincides with the primary one.
- **F2:** the correctness threshold sensitivity is not analysed.
- **F3:** the probability-bin and temperature-scaling summaries are missing.
- **F4:** the degenerate-vector report is untested.
- **F7:** there are no family-level reasons.

The lead approved implementing all of them before Phase 1 closes, and fixed the probability bins below.

## Decision

### F1: uniform coverage at the four labelled checkpoints

**What is computed.** At every distinct labelled step (primary, minimum validation loss, exact maximum validation ROC-AUC, final), the analysis computes, for every applicable metric and k:
- the local estimands under complete case, available pairs and numerical-flag exclusion;
- the correct-vs-incorrect contrasts.

This no longer depends on whether a labelled step coincides with the primary one.

**Scope.**
- These sensitivities are **not** extended to all 30 checkpoints.
- The complete-case local estimands remain at every checkpoint (dynamics), as before.
- FA@3 correctness also remains at every checkpoint, at threshold 0.5.

**Coinciding labels.**
- Each distinct step is computed once.
- Each label is reported separately, so coinciding labels share identical values.
- Each label's family-level summary uses each run once, so nothing is replicated within an aggregate.

**Coverage categories.** For each run, label, metric and policy, a coverage table classifies every expected labelled-checkpoint estimand as one of:
- **defined;**
- **undefined:** the estimate is undefined under the SAP's minimum sizes, with its status;
- **ineligible:** `k_ineligible`, k ≥ d;
- **not applicable:** outside the design;
- **uncomputed:** expected but absent, which must not occur.

### F2: alternative correctness thresholds

**Thresholds.**
- 0.5 is primary; its estimates are unchanged, with `variant` "".
- The sensitivities are the **validation balanced-accuracy threshold** (`variant` `threshold:val_balacc`, fitted per checkpoint on validation) and the **training positive-class prevalence** (`threshold:train_prior`).
- The analysis reuses the correctness indicators recorded by the evaluation stage (`correct_val_balacc`, `correct_train_prior`).

**Computation.**
- Correctness and subgroup eligibility are recomputed independently for each threshold.
- The ≥ 30 correct / ≥ 30 incorrect minimum per class, the class-coverage rules, the class-size-weighted combination, the both-classes sensitivity and the aggregation hierarchy are unchanged.

**Scope and class.**
- Computed at the four labelled checkpoints, for every applicable metric and k.
- Class: sensitivity.
- Reported: effect sizes, direction and coverage. No additional tests.

### F3: probability-bin summaries (descriptive)

**Fixed bins** (approved by the lead, 2026-12-21):

| Quantity | Range | Width | Bins |
|---|---|---|---|
| Prediction confidence max(p₁, 1 − p₁) | [0.5, 1.0] | 0.1 | 5 |
| True-class probability p_true | [0, 1.0] | 0.1 | 10 |
| Positive-class probability p₁ | [0, 1.0] | 0.1 | 10 |

**Bin boundaries.**
- Intervals are left-closed and right-open, and **the final interval includes 1.0**.
- Edges are constructed deterministically as exact decimal ratios (j/10), so 0.3 is the double nearest 0.3, not an accumulated sum.
- Membership uses a binary search on those edges: exactly 0 and exactly 0.5 open their bins, and exactly 1.0 falls in the last bin.
- A value outside the range, or not finite, is an error.

**Scales.**
- **Primary:** the raw probabilities of the evaluation stage.
- **Descriptive sensitivity:** the validation-fitted temperature-scaled probabilities (`*_ts`), as specified in SAP §6.3 for summaries binned on probability values across model states.
- Between the two scales, the attribution vectors, the instance agreements and the eligible instances are identical. Only the probability values, and hence bin memberships, change.

**Outcome and model states.**
- **Outcome:** instance agreement, FA@3, complete case (SAP §6.3).
- **Model states:** the distinct labelled steps; each label is reported.

**Per model state and bin:**
- instance count and percentage;
- defined, missing and empty counts;
- class composition;
- mean, median, first and third quartile, and IQR of agreement.

**No minimum bin size.** Sparse bins keep their counts, and empty bins are identified explicitly.

**Aggregation.**
- Per-state bin means are aggregated run → dataset → family → across families (arithmetic, equal family weights), with dataset and family coverage.
- Repeated observations are never pooled across seeds, checkpoints or datasets.
- No tests.
- The quantile-based M4 visualisation is unchanged.

### F4: degenerate-vector report

**Decision.** The report stays a CLI report (`farel agreement report`), now with comprehensive automated tests. Persisting it as a content-addressed artifact is **not straightforward** in the current architecture.

**Why.**
- It joins every vector-diagnostics table of the experiment with the evaluation instances.
- At benchmark scale that is about 22 million vector rows.
- A content-addressed stage would need per-run partial counts and a combining stage: a new pipeline stage.

### F7: family-level eligibility and exclusion reasons

**Family estimates** gain:
- `eligibility`: eligible, or ineligible with no defined dataset;
- `exclusion_reasons`: each undefined dataset with its reasons.

**Family inference** gains `ineligible_family_reasons`. It also lists the experiment's families **without any estimate** for the specification, with the reason. For example: `k_ineligible: k >= d for every dataset`.

**Dataset level.** Dataset-level reasons and counts are unchanged.

## Alternatives considered

- **F1:**
  - extending every sensitivity to all 30 checkpoints (rejected by the lead as unnecessary);
  - restricting non-primary labelled checkpoints to FA@3 complete case.
- **F3:**
  - equal-mass (quantile) probability bins, which would depend on the outcome distribution of each state;
  - a minimum bin size, not approved: sparse bins are reported instead.
- **F4:** a new content-addressed report stage, deferred; see above.

## Consequences

**Versions.** `analysis_runs` and `analyses` gain versions, and a new figures artifact follows. Upstream artifacts are reused.

**Primary estimates.** Every confirmatory and primary estimate is unchanged, and is checked against analyses v7.

**What changes.** Sensitivity specifications at non-primary labelled checkpoints gain the runs whose labelled step does not coincide with the primary one. Their family-level summaries therefore change; this is quantified at implementation.
