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

## Second amendment (2026-12-17): C5 lowered to n ≥ 500

- **C5** becomes n ≥ 500 (previously 1,000). All other criteria are unchanged, including the feature-count range 5 ≤ d ≤ 500.
- **External candidates.** UCI and PMLB are screened with the same provenance, data-quality and duplicate requirements, and their overlap with OpenML is detected by a content fingerprint that is independent of row order, column order and names, float precision and label coding (`farel.data.external`). This screening (step 2) needs the project lead's explicit authorisation; it has been prepared but **not reviewed or included**.

## Third amendment (2026-12-17): size-banded C6

| Dataset size | Minority class in full dataset | Expected minority in test partition (20%) |
|---|---|---|
| 500–999 rows | ≥ 75 | ≥ 15 |
| ≥ 1,000 rows | ≥ 150 | ≥ 30 |

- The minimum subgroup size for class-specific local analyses stays at **30** (explanation-subset flags).
- Implemented as `EligibilityCriteria.minority_requirements`. The legacy single threshold remains readable for benchmark-v1/v2.

**Data origin.** Every benchmark dataset is classified, with evidence, as:
- **empirical:** real-world measurements or records;
- **artificial:** a mathematical or statistical generator;
- **simulated:** a domain simulator.

The classification lives in `configs/datasets/dataset_origin.yaml`, is recorded in the manifest, and results are reported by origin.

**Outcome of the OpenML re-screening** (draft benchmark-v3; see [benchmark-v3-draft.md](../datasets/benchmark-v3-draft.md)):
- **C5 change:** adds wdbc.
- **Banded C6:** admits 8 more candidates past C6, but none becomes eligible.
  - seven fail other approved criteria with documented reasons (binarised multi-class targets, categorical predictors, multi-label target);
  - kc2 fails the duplicate rule (28.2% duplicate and 22.6% conflicting rows).

## Fourth amendment (2026-12-17): external repositories (step 2) and consolidated benchmark

- **Approved:** benchmark-v3 (OpenML; 20 datasets, 18 independent units) by the project lead. Phishing_Legitimate_full is excluded (C2; ternary rule outcomes are categorical).
- **Unit counts:** independent units are counted per family. For v3, the 12 empirical datasets form 11 units, the 5 artificial form 4, and the 3 simulated form 3.

**External repositories** are screened with the same criteria (C1–C10, C5 = 500, banded C6) and the same provenance, data-quality and duplicate requirements (`farel.data.external`):

| Repository | Snapshot |
|---|---|
| **UCI** | List API (210 datasets with downloadable data); dataset pages cached and parsed. The full variable list comes from the page's embedded metadata, because the HTML table shows only 10 rows. |
| **PMLB** | Pinned commit `7c1f4bd`: summary table, per-dataset metadata and Git LFS data files. |

Screening rules for external candidates:
- **Placeholder metadata:** PMLB descriptions such as "None yet…" fail C9 (undocumented provenance).
- **No declared target:** a UCI dataset that declares no target goes to review only if the target-independent criteria pass.
- **Same requirements as OpenML:** typing overrides, dataset rules (positive classes, unresolved conventions) and review decisions apply to external keys (`uci-<id>`, `pmlb-<name>`) exactly as to OpenML keys.

**Cross-repository duplicate detection:**
- **Fingerprints:** content fingerprints that ignore row order, column order and names, label coding and constant columns, computed at two resolutions (6 significant digits / 6 decimals, and 4 / 4). A match at either resolution marks a copy.
- **Coverage:** fingerprints cover every eligible OpenML dataset and every OpenML candidate whose data was downloaded at tier 3. Candidates excluded on documentation before tier 3 (e.g. Grinsztajn-transformed versions) are matched by name only (documented limitation).
- **Outcomes:**
  - a copy of an eligible OpenML dataset is excluded (C9, the OpenML version is kept);
  - a copy of an excluded OpenML dataset inherits the review;
  - different versions of included datasets (e.g. all five Polish bankruptcy years, the UCI Taiwanese file with an extra constant column) are excluded under C9 (one version per related group).

**Pipeline:**
- UCI datasets enter the benchmark through `UCIDatasetSpec` (cached `data.csv` and page, with SHA-256 recorded).
- Manifest entries carry their source repository.
- Manifests are `draft` until the project lead approves them (`farel data manifest --final`).

**Families.** `koklu-cvs-morphology` covers Pumpkin Seeds (OpenML), Rice and Raisin (UCI): the same research group, image-processing pipeline and morphological features, so the three are analysed as one cluster.

**Result:** draft consolidated benchmark-v4, see [benchmark-v4-draft.md](../datasets/benchmark-v4-draft.md).

## Fifth amendment (2026-12-17): final benchmark-v5

**Decisions by the project lead:**
- **Creator-defined binary targets.** A binary target defined by the dataset's creators is accepted when it is the original, documented prediction task, not a later benchmark transformation (C1). Example: electrical-grid stability "stable/unstable", provided its continuous source value `stab` is not a predictor; verified, it is not.
- **Family units.** Pumpkin Seeds, Rice and Raisin (`koklu-cvs-morphology`) count as one dataset family for statistical analysis; all three stay in the experiments.
- **Diabetic Retinopathy Debrecen (UCI 329) is excluded** (review v13, C10). Its unresolved patient-level dependence violates the splitting and eligibility requirements:
  - most Messidor images are left/right-eye pairs of one examination;
  - no patient or image identifiers exist, so the data cannot be split by patient.

  The other checks on this dataset passed: its binary predictors are allowed by ADR-002, and the classifier-derived predictor showed no leakage evidence.
- **APSFailure** is retained. Its original train/test files come from the same population and may be merged and repartitioned, with the documented caveat that their class quotas differ.
- **Electrical-grid stability** is retained, with the documented exact collinearity of p1–p4.
- **No further expansion.** The candidate pool is not expanded, no replacements are sought, and the eligibility criteria are not relaxed.

**Principle (C10):** a dataset whose observations are known to be dependent (same patient, subject, unit or time series) is eligible only if the dependence can be respected by a grouped split. Otherwise it is excluded.

**Result:** `configs/benchmark/benchmark-v5.yaml` (status `final`): **22 datasets, 18 independent dataset-family units**.
- empirical: 14 datasets = 11 units;
- artificial: 5 datasets = 4 units;
- simulated: 3 datasets = 3 units.

benchmark-v1 to v4 are marked `superseded` and kept for the selection history. See [benchmark-v5.md](../datasets/benchmark-v5.md).

**Reproducibility:**
- The UCI/PMLB screening, the committed screening snapshots and the benchmark verification are package commands: `farel data external`, `farel data snapshot`, `farel data verify`.
- Both v5 screening runs were made at a clean commit.

## Sixth amendment (2026-12-17): benchmark freeze

The project lead approved the completion of M2 and **froze benchmark-v5 and the eligibility criteria**. No further dataset expansion is necessary.
- The manifest `configs/benchmark/benchmark-v5.yaml` is pinned by its SHA-256 in `tests/unit/test_benchmark_manifest.py`. The criteria in `configs/datasets/discovery.yaml` must equal the manifest's criteria.
- Any change to datasets, versions, positive classes, criteria, split or explanation-subset settings requires a new decision by the project lead and a new manifest id.
- Pipeline changes that do not alter the benchmark's composition or settings are not covered by the freeze. Changes to preprocessing (the prepared stage) still need approval under ADR-002/005.

## Seventh amendment (2026-12-17): numerical data-quality criterion C11 and final benchmark-v6

**Decision by the project lead.** Taiwanese bankruptcy (openml-46962), Polish bankruptcy (openml-46950) and APSFailure (openml-41138) are excluded because of their extreme numerical values and the preprocessing instability found during the M3 review (proposal revision 2, P0):
- winsorisation is **not** implemented;
- the original preprocessing protocol is kept (training-derived median imputation and standardisation, ADR-002/005);
- no replacement datasets are sought.

The exclusions are recorded in review v14.

**Criterion C11 (numerical range under the approved preprocessing).**
- *Definition:* after training-derived median imputation and standardisation on the benchmark split (seed 0), every value in every partition (training, validation, test) must satisfy |z| ≤ 100, i.e. lie within 100 training standard deviations of the training mean.
- *Where it is evaluated:* at the prepared stage, for every dataset that satisfies C1–C10, because it depends on the split and on the fitted preprocessing.
- *Implementation:*
  - `EligibilityCriteria.max_abs_standardized_value` (= 100 in `configs/datasets/discovery.yaml`);
  - `farel data verify` reports the statistics and fails on a violation;
  - the committed evidence for all 22 benchmark-v5 datasets is in `docs/datasets/benchmark-v6-numerical-check.csv`, which a test checks against the manifest.

**Rationale.** Under the approved preprocessing, values far outside the training distribution have the following effects. They are stated as potential mechanisms, not measured outcomes:
- *Training.* Training rows with very large |z| contribute disproportionately large gradients and dominate the scaling statistics of their feature. APSFailure has 43 training rows above 100; one training row holds 8.58 × 10⁹ in three features.
- *Predicted probabilities.* Logistic regression is linear in the input, and ReLU networks are piecewise linear (linear along any ray far from the data). At |z| of 10³–10¹⁰ the logit is dominated by that single value, so p1 saturates at 0 or 1, and confidence, p_true and log-loss become functions of the outlier rather than of the model state. Validation log-loss and log-loss-based selection can be dominated by single rows.
- *Attribution agreement.*
  - Input-scaled methods (Input × Gradient, Integrated Gradients, DeepLIFT, GradientSHAP) grow with x − baseline, so for affected instances the extreme feature dominates their attributions.
  - Gradient-only methods (Saliency, Guided Backpropagation) do not scale with the input.
  - Perturbation methods (Occlusion, LIME, KernelSHAP) replace the value with a baseline or background value, which produces very large output changes.

  Agreement between these method groups would then reflect input scale rather than model performance. Large input ranges also strain numerical integration (Integrated Gradients) and float32 precision.

**Threshold choice (stated transparently).** The value 100 was set *after* the project lead's decision and after the values had been inspected. Any threshold between 68 and 422 gives the same result on the 22 benchmark-v5 datasets:

| Threshold | Datasets failing |
|---|---|
| 25 | 7 (adds spambase, pc3, pc4, HIGGS) |
| 50 | 4 (adds spambase: 67.8, one test cell) |
| 68–422 | the 3 excluded datasets |
| 500 | 2 (APSFailure, maximum 423, would pass) |

A threshold of 100 is a round value inside the stable interval. Spambase (67.8) is the closest remaining dataset.

**No claim of data errors.** The extreme values are recorded values of the source data. No claim is made that they are erroneous, corrupted or undocumented sentinel codes. The evidence in review v14 reports only measured values, and C11 concerns their numerical effect under the approved preprocessing.

**Consequences.**
- The benchmark has no remaining dataset with missing values, so median imputation is not exercised on it (it remains part of the protocol and is covered by tests).
- The minimum minority share rises to 9.2% (HTRU2), and no explanation subset falls below 30 minority instances.
- The exclusion removes the three most imbalanced and most heavy-tailed empirical datasets (all financial or industrial). RQ1 claims must not be extended to such data.

**Result:** `configs/benchmark/benchmark-v6.yaml` (status `final`): **19 datasets, 15 independent dataset-family units**.
- empirical: 11 datasets = 8 units;
- artificial: 5 datasets = 4 units;
- simulated: 3 datasets = 3 units.

benchmark-v5 is marked `superseded`. The freeze of the sixth amendment now applies to benchmark-v6 and to the criteria including C11. See [benchmark-v6.md](../datasets/benchmark-v6.md).

**Addendum (approval of benchmark-v6, 2026-12-17): timing of C11 and generalisability.**
- *Timing.* C11 and its threshold were established **after inspecting feature distributions** (the standardised values found in the M3 proposal review) but **before observing any model performance or attribution agreement**. No model had been trained and no attribution computed when the criterion was set, so neither could influence it.
- *Generalisability.* C11 is a data-dependent filter applied after inspection. Findings hold for numeric binary tabular datasets that satisfy C1–C11, i.e. without extreme values relative to the training distribution under the approved preprocessing. They cannot be generalised to heavy-tailed or strongly imbalanced data such as the excluded financial and industrial records, and publications must state this restriction.
