# ADR-003: Fixed explanation subset of the test set

- Status: Accepted (N provisional); amended 2026-12-17 (nested subsets)
- Date: 2026-12-16
- Decided by: project lead

## Context
Model-agnostic attribution methods (KernelSHAP, LIME, Occlusion) are expensive. Instance-level analyses (E9) require the same instances to be tracked across checkpoints, seeds, architectures, attribution methods and comparable conditions.

## Decision
1. **Selection:** for each dataset split, the whole test partition is put **once** into a seeded **stratified order**, using an independent and reproducible sampling seed (part of the eval-set configuration and therefore of its ID). Within each class c (n_c instances), instances are shuffled and the j-th gets the key (j + 0.5)/n_c; all test instances are sorted by key, with random tie-breaking. The order depends only on the test partition, its labels and the seed.
2. **Size:** the explanation subset is the first `min(n_test, N)` instances of the order, with **N = 500 provisional and configurable**. If `n_test <= N`, the full test partition is used.
2a. **Nesting (amendment, 2026-12-17):** because every subset is a prefix of the same order, subsets of different sizes are nested (100 ⊂ 250 ⊂ 500). Every prefix is class-proportional to within one instance (verified by property tests). The full order is stored with the eval set (`eval_order.parquet`), so nested sample sizes can be evaluated in the pilot without resampling.
3. **Reuse:** the selected `instance_id`s are persisted and reused unchanged across all checkpoints, training seeds, architectures, attribution methods and comparable experimental conditions. Training-side conditions (label noise, subsampling) never alter the test partition or the subset.
4. **No selection bias:** the primary subset is never balanced and never selected on prediction confidence, correctness or agreement.
5. **Minority-class check:** per-class counts in the subset are recorded. A `minority_insufficient` flag is raised when the minority-class count falls below a configurable minimum (provisional 30, to be reviewed in the pilot). The flag is documented, never silently corrected.
6. **Performance** is computed on the full test partition (the **primary** model-level estimate) and on the explanation subset (complementary, measured on exactly the instances where agreement is measured).
7. **Local records:** individual predictions, logits, probabilities, true and predicted labels, and agreement scores are kept for the local analysis.
8. **Pilot:** nested sample sizes will be evaluated before N is finalised.

## Alternatives considered
- Class-balanced subset: more power for minority-class local analyses, but subset performance would no longer reflect the real class distribution.
- Full test set: the most faithful option, but its cost scales with test size.

## Consequences
- Global agreement is estimated on at most N instances, so its sampling variance depends on N (hence the sensitivity analysis).
- With heavily imbalanced datasets the minority class may be thinly represented. This will be visible through the flag and per-class counts.
