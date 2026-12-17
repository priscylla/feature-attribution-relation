# ADR-002: Numeric-only primary benchmark and preprocessing

- Status: Accepted
- Date: 2026-12-16
- Decided by: project lead

## Context
Categorical encoding (one-hot, ordinal, target encoding) and the aggregation of encoded-column attributions back to original features affect attribution methods differently. This would add representation-related variability to the performance–agreement relationship. The primary investigation should minimise such effects.

## Decision
1. **Exclude datasets that contain categorical predictors.** Individual categorical features are never dropped to make a dataset eligible.
2. **Categorical detection**, applied in order:
   1. OpenML feature data type `nominal` (or pandas `category`/`object` dtype) means the feature is categorical.
   2. **Heuristic flags** for integer-coded categoricals: the feature is integer-valued with few unique values (configurable threshold), or its name matches code-like tokens (e.g. *code, type, id, zip, region, category*). Flags never exclude a dataset automatically; they are placed on a **manual review list**.
   3. **Human overrides** in `configs/datasets/feature_overrides.yaml` record, for each reviewed feature, the decision (`numeric` or `categorical`) and the reason.
   A dataset stays *pending review* while it has unresolved heuristic flags.
3. **Allowed features:** continuous numeric features and genuinely discrete numeric features (counts, ordinal measurements).
4. **Binary indicators (policy confirmed in plan review):**
   - A numeric feature with exactly two distinct values is allowed and treated as numeric.
   - It is standardised like every other feature, so gradient×input-type methods see a common scale.
   - It is tagged `binary` in the feature metadata, and each dataset's share of binary features is recorded descriptively (it is no longer an explanatory covariate since RQ4 was removed, see ADR-006).
   - A two-valued feature typed *nominal* by OpenML is categorical and excludes the dataset.
   - Rationale: a 0/1 indicator is mathematically identical to its one-hot drop-first encoding, so it introduces no encoding or aggregation ambiguity.
5. **Non-predictors:** OpenML `row_id_attribute` and `ignore_attribute` columns are removed before typing and are not treated as predictors.
6. **Preprocessing**, fitted on the training partition only:
   - median imputation, with **no missing-value indicator features**;
   - standardisation (z-score);
   - features that are constant in the training partition are dropped, and this is recorded in the preprocessing metadata. (They carry no information and make standardisation undefined.)
7. **Extensibility:** preprocessing implements a `FeatureTransformer` interface, and feature metadata carries a per-feature type. A mixed-type pipeline can therefore be added later for robustness analyses. **Categorical encoding is not implemented** in the primary pipeline.
8. Every dataset exclusion is recorded with its reason (see ADR-004).

## Alternatives considered
- One-hot encoding plus a feature-group map with attribution aggregation (rejected for the primary analysis: adds encoding and aggregation variability).
- One-hot encoding without aggregation (rejected: inflates the weight of categorical features in top-k metrics).

## Consequences
- The benchmark is restricted to numeric tabular data. Claims of generalizability (RQ1) are scoped accordingly and must be stated as such.
- Standardisation makes 0 equal to the training mean. For binary and discrete features, 0 is not a realisable value. This matters for attribution baselines and will be decided in M5.
- Median imputation fitted on train only may create artificial point masses. Missingness rates per dataset are recorded so that their influence can be examined.
