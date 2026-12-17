# ADR-003: Fixed explanation subset of the test set

- Status: Accepted (N provisional)
- Date: 2026-12-16
- Decided by: project lead

## Context
Model-agnostic attribution methods (KernelSHAP, LIME, Occlusion) are expensive. Instance-level analyses (E9) require the same instances to be tracked across checkpoints, seeds, architectures, attribution methods and comparable conditions.

## Decision
1. **Selection:** for each dataset split, select the explanation subset **once**, as a stratified, **class-proportional** sample of the test partition, using an independent and reproducible sampling seed. The sampling seed is part of the eval-set configuration and therefore of its ID.
2. **Size:** `min(n_test, N)`, with **N = 500 provisional**. If `n_test <= N`, the full test partition is used.
3. **Reuse:** the selected `instance_id`s are persisted and reused unchanged across all checkpoints, training seeds, architectures, attribution methods and comparable experimental conditions. Training-side conditions (label noise, subsampling) never alter the test partition or the subset.
4. **No selection bias:** the primary subset is never balanced and never selected on prediction confidence, correctness or agreement.
5. **Minority-class check:** per-class counts in the subset are recorded. A `minority_insufficient` flag is raised when the minority-class count falls below a configurable minimum (provisional 30, to be reviewed in the pilot). The flag is documented, never silently corrected.
6. **Performance** is computed on the full test partition (the **primary** model-level estimate) and on the explanation subset (complementary, measured on exactly the instances where agreement is measured).
7. **Local records:** individual predictions, logits, probabilities, true and predicted labels, and agreement scores are kept for the local analysis.
8. **Pilot:** a sample-size sensitivity analysis on N will be run before N is finalised.

## Alternatives considered
- Class-balanced subset: more power for minority-class local analyses, but subset performance would no longer reflect the real class distribution.
- Full test set: the most faithful option, but its cost scales with test size.

## Consequences
- Global agreement is estimated on at most N instances, so its sampling variance depends on N (hence the sensitivity analysis).
- With heavily imbalanced datasets the minority class may be thinly represented. This will be visible through the flag and per-class counts.
