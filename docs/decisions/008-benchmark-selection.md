# ADR-008: Benchmark selection (criteria C1–C10) and benchmark-v1

- Status: Accepted
- Date: 2026-12-17
- Decided by: project lead (criteria, policies, pilot datasets, HIGGS preference, training cap); dataset-level applications documented in `configs/datasets/benchmark_review.yaml` and [docs/datasets/benchmark-v1.md](../datasets/benchmark-v1.md)

## Decision

**Criteria (approved):**

| # | Criterion |
|---|---|
| C1 | Native binary target. No binarisation by us; versions binarised upstream (OpenML "binarized version" notes, Grinsztajn binarisations, regression targets) are excluded. |
| C2 | Numeric predictors only (ADR-002). Versions whose categorical predictors were removed or encoded upstream are excluded. |
| C3 | Dataset status `active` on OpenML. |
| C4 | No unresolved data convention (ADR-007). |
| C5 | n ≥ 1,000. Very large datasets are kept; training rows are capped instead (below). |
| C6 | Minority class ≥ 150 instances (expected test minority ≥ 30 with a 20% test partition). |
| C7 | 5 ≤ d ≤ 500 predictors. |
| C8 | Predictor missing rate ≤ 20%, evaluated **after** documented missing-value conventions. |
| C9 | One version per related group, preferring original, unbalanced, native binary data. Provenance must be verifiable (concealed-source datasets excluded). |
| C10 | Data checks passed: typing flags resolved by documented overrides; temporal dependence, grouped observations, duplicate/conflicting records and upstream transformations checked and resolved by a recorded decision. |

**Settings:**
- Stratified 60/20/20 split.
- Fixed class-proportional explanation subset of at most 500 test instances (ADR-003).
- Actual minority-class counts and insufficiency flags recorded for both the full test set and the subset.
- **Provisional cap of 100,000 training instances** per dataset (stratified subsample of the training partition; validation and test unchanged).

**Policies:**
- **Families:** related but distinct datasets keep a family identifier for clustered analyses (`nasa-mdp`).
- **HIGGS:** openml-23512 is preferred, subject to provenance verification. It was verified (all complete rows occur among the first 98,060 rows of the UCI file).
- **Duplicates (provisional, applied):** exclude when > 10% of rows duplicate an earlier row or > 1% of rows share features with a differently labelled row. Thresholds are pending confirmation (see benchmark-v1.md, open questions).

**Pilot:**
- MagicTelescope (positive class gamma) and spambase.
- ozone-level-8hr replaced (temporal structure).
- ada evaluated and **not eligible**; replacement pending approval.

**Result:** `configs/benchmark/benchmark-v1.yaml` (status final), 11 datasets.

## Consequences
- The benchmark is small: 11 datasets, of which 2 belong to one family. Claims about generalisability (RQ1) must be scoped accordingly. Expanding the candidate pool is an open question.
- Experiments read the manifest, not discovery output, so the benchmark is fixed even if OpenML collections change. Changing it requires a new manifest id and approval.

## Amendment (2026-12-17, project-lead decisions after benchmark-v1)

**benchmark-v1 is provisional.** The candidate pool is expanded to all active OpenML datasets with a binary default target (`openml_query`: `number_classes=2`, `status=active`). The approved criteria are applied unchanged, never relaxed to increase the count. The funnel, exclusion reasons, provenance and family identifiers are preserved, and selection never uses model performance or attribution agreement.

**Provenance evidence.** Exclusions for artificial balancing, upstream binarisation, upstream categorical encoding or derivation must cite documentation (dataset descriptions, source papers, data dictionaries) or record a documented unresolved ambiguity (e.g. a concealed source, a label encoding that could not be inverted). Class proportions or binary-predictor patterns alone are never the basis for exclusion; at most they are supporting observations. Accordingly:
- The Grinsztajn exclusions cite the documented preprocessing (Grinsztajn et al., 2022, sec. 3.2: binarisation, class balancing, removal of rows with missing data, of categorical features and of low-cardinality numerical features, truncation).
- ada is excluded for its documented concealed provenance.

**Automatic documented exclusions (tier 2):**
- OpenML binarisation notes (C1);
- documented subsamples of other datasets (C9);
- OpenML BNG generated datasets (C9);
- descriptions too short to establish provenance (C9; fewer than 100 characters after removing markup and links).

**Flag-level decisions.** A single documented decision may apply to all datasets carrying a review flag, such as the Grinsztajn transformation flag. Individual decisions take precedence.

**Duplicate handling (thresholds approved provisionally):**
- *Duplicate rate* = share of rows whose feature vector **and** label equal those of an earlier row.
- *Conflicting rate* = share of rows whose feature vector also occurs with a different label.
- **Exclusion:** a dataset is excluded when the duplicate rate exceeds 10% or the conflicting rate exceeds 1%. Rationale:
  - heavy duplication makes instance-level observations far from independent and inflates evaluation through leakage;
  - conflicting labels on identical inputs make correctness ill-defined for those inputs and indicate label or recording problems (e.g. the NASA defect data, Shepperd et al., 2013).
- **Splitting (implemented, splits stage v3):** identical feature vectors, including those with conflicting labels, always fall in the same partition. Partitions are built from 10 approximately stratified group folds (scikit-learn `StratifiedGroupKFold`) allocated 6/2/2. Automated unit, property-based and pipeline tests verify that no feature vector occurs in two partitions.

**Explanation subsets:**
- The primary protocol remains the proportional subset of at most 500 instances.
- Imbalanced datasets are retained, with insufficient subgroup sizes flagged.
- Larger nested subsets remain available for supplementary analyses.
- Subgroup sufficiency for correct and incorrect predictions, and for class membership, is assessed in M4.

**Dataset-specific decisions:**
- HIGGS: the positive class is signal ("1") (approved).
- HIGGS: the truncated record is **removed** (dataset rule `exclude_instances`, datasets stage v4). Verified recovery from the UCI file was possible but not used, which keeps the dataset a subset of its OpenML source.
- wilt: **excluded** (C10). Train and test samples drawn with different sampling designs were merged, and all segments come from one image (spatial dependence). Principle: a merged predefined split is acceptable only when both parts follow the same sampling design.
- Pilot: MagicTelescope, spambase and qsar-biodeg (approved).
