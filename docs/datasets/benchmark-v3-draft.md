# Benchmark v3 (APPROVED 2026-12-17): OpenML screening

> **Superseded** by the final [benchmark-v5](benchmark-v5.md) (2026-12-17). Kept unchanged for the selection history.

**Status: approved by the project lead as the OpenML benchmark** (manifest status `final`). It supersedes the unapproved draft benchmark-v2. Phishing_Legitimate_full is excluded (C2: ternary rule outcomes are categorical; review v9).
- **Scope:** OpenML candidates only. UCI and PMLB screening (step 2) awaits authorisation.
- **Criteria:** ADR-008 with its second amendment (C5: n ≥ 500) and third amendment (size-banded C6).
- **Independence from outcomes:** selection used no model performance or attribution agreement.

| Artifact | Path |
|---|---|
| Draft manifest (20 datasets, with data origin) | `configs/benchmark/benchmark-v3.yaml` |
| Screening snapshot (1,760 candidates) | `docs/datasets/benchmark-v3-screening.csv` |
| Related pairs | `docs/datasets/benchmark-v3-related-pairs.csv` |
| Provenance (2026-12-17T16:49:27Z; code and configuration at `7aa9db6`; rules v7; review v8) | `docs/datasets/benchmark-v3-screening.provenance.json` |
| Data origin with evidence | `configs/datasets/dataset_origin.yaml` |

## 1. Effect of the revised criteria

| Change | Candidates newly passing the criterion | Newly eligible |
|---|---|---|
| C5: n ≥ 1,000 → n ≥ 500 | wdbc; breast-w and its TabClustPFN copy; two Pima diabetes re-uploads | **1** (wdbc) |
| C6 banded (75 / 15 for 500–999 rows) | collins, kc2, water-treatment, arsenic-female-bladder, synthetic_control, genbase, soybean, vowel | **0** |

Why the new candidates are excluded:
- **breast-w (and its copy):** 33.8% duplicate rows (C10).
- **Pima re-uploads:** identical content, or identical zero pattern, to openml-37, which has an unresolved missing-value convention (C4, C9).
- **kc2:** 28.2% duplicate and 22.6% conflicting rows (C10).
- **The other seven:** documented binarised multi-class targets, categorical predictors, or a multi-label target (C1, C2).

## 2. Screening funnel (OpenML)

| Stage | Excluded | Remaining |
|---|---|---|
| Candidates (CC18, Grinsztajn, AMLB, TabZilla, all active binary OpenML datasets) | – | 1,760 |
| Tier 1: listing metadata (status, n ≥ 500, banded minority) | 542 | 1,218 |
| Tier 2: feature metadata and documented provenance | 1,072 | 146 |
| Dataset rules (unresolved conventions) | 3 | 143 |
| Tier 3: data checks | 4 | 139 |
| Reviewed decisions (review v8: 95 individual decisions, 1 flag rule) | 118 | **21** |
| → eligible | | **20** |
| → pending review | | 1 (Phishing_Legitimate_full) |

**Exclusion reasons** (a dataset may have several):

| Reason | Count |
|---|---|
| categorical predictors | 663 |
| too few instances | 450 |
| upstream-binarised target | 320 |
| documented subsample | 311 |
| unsupported predictors | 308 |
| too few features | 164 |
| insufficient provenance documentation | 156 |
| reviewed exclusions | 118 |
| too many features | 112 |
| not a binary target | 97 |
| too few minority instances (banded) | 87 |
| too few expected test-minority instances (banded) | 86 |
| BNG-generated data | 47 |
| missing rate above 20% | 39 |
| multi-label* | 10 |
| deactivated | 8 |
| unresolved conventions | 3 |

\*Recorded as `metadata_error:target_not_found`.

## 3. Draft benchmark: 20 datasets, 18 independent units

Two families: `nasa-mdp` (pc3, pc4) and `delve-breiman` (ringnorm, twonorm). Independent units by origin: **11 empirical** (pc3/pc4 count once), **4 artificial** (ringnorm/twonorm count once), **3 simulated**.

| Origin | Count | Datasets |
|---|---|---|
| **Empirical** | **12 datasets, 11 independent units** | spambase, pc3, pc4, phoneme, qsar-biodeg, APSFailure, Pulsar HTRU2, Santander 2019, polish bankruptcy, Pumpkin Seeds, Taiwanese bankruptcy, wdbc |
| **Artificial** | **5 datasets, 4 independent units** | hill-valley, madelon, ringnorm, twonorm, autoUniv-au1-1000 |
| **Simulated** | **3 datasets, 3 independent units** | MagicTelescope (Monte Carlo), HIGGS (Monte Carlo), electrical-grid stability |

Partition sizes are actual pipeline results: grouped splits, the 100,000-row training cap and the explanation subset of at most 500. ⚑ = explanation-subset minority count below 30, the subgroup threshold for class-specific local analyses. Every dataset meets its banded test-minority requirement in the actual grouped split; the smallest test minority is 31 (pc3).

| data_id | name | origin | n | d | min % | positive class (rule) | family | train / unused / val / test | subset | minority test / subset |
|---|---|---|---|---|---|---|---|---|---|---|
| 1479 | hill-valley | artificial | 1,212 | 100 | 50.0 | `1` (tie_lexicographic_max) |  | 727 / 0 / 243 / 242 | 242 | 121 / 121 |
| 1485 | madelon | artificial | 2,600 | 500 | 50.0 | `2` (tie_lexicographic_max) |  | 1,560 / 0 / 520 / 520 | 500 | 260 / 250 |
| 1496 | ringnorm | artificial | 7,400 | 20 | 49.5 | `1` (minority) | delve-breiman | 4,440 / 0 / 1,480 / 1,480 | 500 | 734 / 248 |
| 1507 | twonorm | artificial | 7,400 | 20 | 50.0 | `2` (minority) | delve-breiman | 4,440 / 0 / 1,480 / 1,480 | 500 | 740 / 250 |
| 1547 | autoUniv-au1-1000 | artificial | 1,000 | 20 | 25.9 | `class1` (minority) |  | 600 / 0 / 200 / 200 | 200 | 52 / 52 |
| 44 | spambase | empirical | 4,601 | 57 | 39.4 | `1` (minority) |  | 2,760 / 0 / 921 / 920 | 500 | 363 / 197 |
| 1049 | pc4 | empirical | 1,458 | 37 | 12.2 | `True` (minority) | nasa-mdp | 876 / 0 / 291 / 291 | 291 | 35 / 35 |
| 1050 | pc3 | empirical | 1,563 | 37 | 10.2 | `True` (minority) | nasa-mdp | 940 / 0 / 312 / 311 | 311 | 31 / 31 |
| 1489 | phoneme | empirical | 5,404 | 5 | 29.3 | `2` (minority) |  | 3,243 / 0 / 1,081 / 1,080 | 500 | 317 / 147 |
| 1494 | qsar-biodeg | empirical | 1,055 | 41 | 33.7 | `2` (minority) |  | 634 / 0 / 210 / 211 | 211 | 71 / 71 |
| 1510 | wdbc | empirical | 569 | 30 | 37.3 | `2` (minority) |  | 341 / 0 / 114 / 114 | 114 | 43 / 43 |
| 41138 | APSFailure | empirical | 76,000 | 170 | 1.8 | `pos` (minority) |  | 45,600 / 0 / 15,200 / 15,200 | 500 | 276 / 9 ⚑ |
| 45558 | Pulsar-Dataset-HTRU2 | empirical | 17,898 | 8 | 9.2 | `1` (minority) |  | 10,738 / 0 / 3,580 / 3,580 | 500 | 328 / 46 |
| 45566 | SantanderCustomerSatisfaction | empirical | 200,000 | 200 | 10.0 | `True` (minority) |  | 100,000 / 20,000 / 40,000 / 40,000 | 500 | 4,019 / 50 |
| 46950 | polish_companies_bankruptcy | empirical | 5,910 | 64 | 6.9 | `Yes` (minority) |  | 3,546 / 0 / 1,182 / 1,182 | 500 | 82 / 35 |
| 46951 | Pumpkin_Seeds | empirical | 2,500 | 12 | 48.0 | `URGUP_SIVRISI` (minority) |  | 1,500 / 0 / 500 / 500 | 500 | 240 / 240 |
| 46962 | taiwanese_bankruptcy_prediction | empirical | 6,819 | 94 | 3.2 | `Yes` (minority) |  | 4,091 / 0 / 1,364 / 1,364 | 500 | 44 / 16 ⚑ |
| 1120 | MagicTelescope | simulated | 19,020 | 10 | 35.2 | `g` (documented) |  | 11,412 / 0 / 3,804 / 3,804 | 500 | 1,338 / 176 |
| 23512 | higgs | simulated | 98,050 | 28 | 47.1 | `1` (documented) |  | 58,829 / 0 / 19,610 / 19,610 | 500 | 9,244 / 236 |
| 46298 | electrical_grid_stability_simulated_classification | simulated | 10,000 | 12 | 36.2 | `stable` (minority) |  | 6,000 / 0 / 2,000 / 2,000 | 500 | 724 / 181 |

**Newly included: wdbc** (openml-1510, UCI Breast Cancer Wisconsin Diagnostic).
- **Data:** 569 instances, 30 continuous features (mean, standard error and worst value of 10 nucleus measurements from fine-needle-aspirate images), 37.3% minority (212 malignant).
- **Quality:** no duplicates, no missing values.
- **Partitions:** 341 / 114 / 114 under the grouped split; the test partition and explanation subset are identical, with 43 minority instances.

## 4. Methodological concerns and limitations

1. **The criterion changes yield little:** 19 → 20 datasets. The binding constraints are numeric-only predictors (C2), documented provenance (C9) and data quality (C10), not size or minority count. Further relaxation of C5/C6 would not change this.
2. **Small, heterogeneous benchmark:**
   - 18 independent units, of which 11 are empirical (12 empirical datasets);
   - RQ1 generalisability claims must be scoped to numeric tabular binary classification on this set;
   - results should be reported by origin.
3. **Small-sample datasets** (wdbc with a 114-instance test set; pc3, pc4, qsar-biodeg, autoUniv and hill-valley with 200–311) give noisy ROC-AUC and agreement estimates. Their estimates need uncertainty quantification, and dataset-level heterogeneity should be modelled.
4. **Class-specific local analyses:**
   - APSFailure (9) and Taiwanese bankruptcy (16) fall below 30 minority instances in the explanation subset;
   - the correct/incorrect subgroups will be assessed in M4 and may be smaller still for other datasets.
5. **The NASA family** (pc3, pc4) still contains about 8% duplicate rows. They are kept in one partition, but duplicates weight the explanation subsets.
6. **Phishing_Legitimate_full** is excluded by the project lead's decision (ternary rule outcomes are categorical codes; C2).
7. **Positive classes chosen by the minority rule** for datasets without a documented convention, e.g. electrical grid `stable`. These affect only the sign convention of positive-class attributions.
8. **Snapshot provenance:** the run's working tree differed from the commit only in an ADR text file (recorded in the provenance file).

## 5. Next step (requires authorisation)

Step 2 screens UCI (210 catalogue entries) and PMLB (102 binary entries) with the same requirements. A preliminary automatic pass, run before your instruction to pause and not yet reviewed, found mostly overlaps with OpenML and metadata gaps: 122 UCI pages do not declare a target variable.
