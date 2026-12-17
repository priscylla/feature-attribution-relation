# Benchmark v4: consolidated (DRAFT for approval, 2026-12-17)

> **Superseded** by the final [benchmark-v5](benchmark-v5.md) (2026-12-17). The project lead approved v4 in principle; after the final checks (section 6), Diabetic Retinopathy Debrecen was excluded. Kept unchanged otherwise for the selection history.

**Status: draft, not approved.** It consolidates the approved OpenML benchmark (benchmark-v3) with the UCI and PMLB screening (step 2).
- **Criteria:** C1–C10 with C5 = n ≥ 500 and size-banded C6, unchanged across repositories.
- **Independence from outcomes:** selection used no model performance or attribution agreement.

| Artifact | Path |
|---|---|
| Draft manifest (23 datasets; repository, version/checksum, origin, family) | `configs/benchmark/benchmark-v4.yaml` |
| OpenML screening snapshot (1,760 candidates) | `docs/datasets/benchmark-v4-screening-openml.csv` |
| External screening snapshot (210 UCI + 102 PMLB) | `docs/datasets/benchmark-v4-screening-external.csv` |
| Related pairs (OpenML) | `docs/datasets/benchmark-v4-related-pairs.csv` |
| Provenance (code and configuration at `c657118`; rules v8; review v11; UCI pages and PMLB commit `7c1f4bd`) | `docs/datasets/benchmark-v4-screening.provenance.json` |

## 1. Results by repository

| Repository | Candidates | Newly eligible | Eligible total |
|---|---|---|---|
| OpenML (approved v3 scope) | 1,760 | 0 (unchanged from v3) | 20 |
| UCI | 210 | **3** | 3 |
| PMLB | 102 | **0** | 0 |
| **Total** | | **3** | **23** |

**Independent dataset-family units: 19.** Three families: `nasa-mdp` (pc3, pc4), `delve-breiman` (ringnorm, twonorm), `koklu-cvs-morphology` (Pumpkin Seeds, Rice, Raisin).

| Origin | Datasets | Independent units |
|---|---|---|
| Empirical | 15 | 12 |
| Artificial | 5 | 4 |
| Simulated | 3 | 3 |
| **Total** | **23** | **19** |

## 2. Newly included datasets (all UCI, all empirical)

| UCI id | Dataset | n | d | Class balance | Notes |
|---|---|---|---|---|---|
| 329 | Diabetic Retinopathy Debrecen (Antal and Hajdu 2014) | 1,151 | 19 | 611 signs of DR / 540 none | Features extracted from Messidor fundus images. Documented positive class `1` = signs of DR, which merges Messidor grades 1–3, as defined by the dataset's creators. No missing values; 0.4% duplicate rows. Test 230, minority 108. Not related to any OpenML candidate. |
| 545 | Rice (Cammeo and Osmancik) (Cinar and Koklu 2019) | 3,810 | 7 | 1,630 Cammeo / 2,180 Osmancik | Morphological features from rice-grain images. Positive class `Cammeo` (minority). The file is sorted by class; two pixel-area values of 9999 are genuine. Test 762, minority 326. Family `koklu-cvs-morphology`. |
| 850 | Raisin (Cinar, Koklu and Tasdemir 2020) | 900 | 7 | 450 / 450, by design | Morphological features from raisin images. Exact tie, so positive class `Kecimen` (lexicographic rule). "Area" is a measured pixel count (documented override). Test 180, minority 90. Family `koklu-cvs-morphology`. |

## 3. Screening funnels and exclusion reasons

**OpenML** (unchanged from the approved v3, rerun under review v11):

| Stage | Excluded | Remaining |
|---|---|---|
| Candidates | – | 1,760 |
| Tier 1 | 542 | 1,218 |
| Tier 2 | 1,072 | 146 |
| Dataset rules | 3 | 143 |
| Tier 3 | 4 | 139 |
| Review | 119 | **20** |

**UCI** (210 datasets with downloadable data):

| Stage | Excluded | Remaining |
|---|---|---|
| Catalogue metadata (task, target, size, feature types, documentation) | 157 | 53 |
| Data checks (binary target, banded minority, missingness, typing, quality; copies of eligible OpenML datasets) | 25, incl. 5 copies | 28 |
| Reviewed decisions | 25 | **3** |

UCI exclusion reasons:

| Reason | Count |
|---|---|
| categorical predictors | 96 |
| too few instances | 70 |
| not a classification task | 35 |
| not a binary target | 33 |
| reviewed exclusions | 26 |
| too few features | 16 |
| several targets | 15 |
| too few minority instances | 10 |
| too few expected test-minority instances | 10 |
| unsupported (text/date) predictors | 9 |
| copy of an eligible OpenML dataset | 5 |
| too many features | 2 |

- **Copies of eligible OpenML datasets:** Breast Cancer Wisconsin (Diagnostic) = wdbc, Spambase, MAGIC, HTRU2, Taiwanese Bankruptcy.
- **Copies or versions of excluded OpenML datasets, excluded on review:** Breast Cancer Wisconsin (Original), EEG Eye State, Default of Credit Card Clients, the five-year Polish bankruptcy file.

**PMLB** (102 binary datasets at commit `7c1f4bd`):

| Stage | Excluded | Remaining |
|---|---|---|
| Catalogue | 98 | 4 |
| Data: copies of eligible OpenML datasets | 2 (magic, breast_cancer_wisconsin_diagnostic) | 2 |
| Review | 2 (breast_cancer_wisconsin_original: copy of breast-w, 33.8% duplicates; irish: categorical) | **0** |

PMLB exclusion reasons:

| Reason | Count |
|---|---|
| placeholder metadata, i.e. undocumented provenance | 81 |
| categorical predictors | 62 |
| too few instances | 49 |
| deprecated versions | 22 |
| too few features | 9 |
| copy of an eligible OpenML dataset | 2 |
| reviewed exclusions | 2 |
| too many features | 1 |

Every PMLB dataset with documented provenance is a copy of a UCI or OpenML dataset.

**Main reviewed exclusions for UCI candidates** (evidence in `configs/datasets/benchmark_review.yaml`, review v11):
- **Duplicates or conflicting labels (C10):** Mammographic Mass, NATICUSdroid, Iranian Churn, CDC Diabetes Health Indicators.
- **Temporal or sequential data (C10):** Ozone (daily), Istanbul Stock Exchange, pedestrian tracks, elder home monitoring, Online Retail.
- **Categorical codes (C2):** ILPD, Student Performance, Phishing Websites (rule outcomes), Dota2, Obesity.
- **Target problems (C1):** derived target (NHANES), multiple targets (Cervical Cancer), no class label (the travel-review datasets).
- **Text data (C2):** the Drug Reviews datasets.
- **Inaccessible provenance (C9):** two pages returned HTTP 403.

## 4. Consolidated draft benchmark

Partitions are actual pipeline results: grouped splits, the 100,000-row training cap and the explanation subset of at most 500. ⚑ = explanation-subset minority below 30. Every test partition meets its banded minority requirement; the smallest is 31.

| repository | id | name | origin | n | d | min % | positive class (rule) | family | train / unused / val / test | subset | minority test / subset |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OpenML | 44 | spambase | empirical | 4,601 | 57 | 39.4 | `1` (minority) |  | 2,760 / 0 / 921 / 920 | 500 | 363 / 197 |
| OpenML | 1049 | pc4 | empirical | 1,458 | 37 | 12.2 | `True` (minority) | nasa-mdp | 876 / 0 / 291 / 291 | 291 | 35 / 35 |
| OpenML | 1050 | pc3 | empirical | 1,563 | 37 | 10.2 | `True` (minority) | nasa-mdp | 940 / 0 / 312 / 311 | 311 | 31 / 31 |
| OpenML | 1489 | phoneme | empirical | 5,404 | 5 | 29.3 | `2` (minority) |  | 3,243 / 0 / 1,081 / 1,080 | 500 | 317 / 147 |
| OpenML | 1494 | qsar-biodeg | empirical | 1,055 | 41 | 33.7 | `2` (minority) |  | 634 / 0 / 210 / 211 | 211 | 71 / 71 |
| OpenML | 1510 | wdbc | empirical | 569 | 30 | 37.3 | `2` (minority) |  | 341 / 0 / 114 / 114 | 114 | 43 / 43 |
| OpenML | 41138 | APSFailure | empirical | 76,000 | 170 | 1.8 | `pos` (minority) |  | 45,600 / 0 / 15,200 / 15,200 | 500 | 276 / 9 ⚑ |
| OpenML | 45558 | Pulsar-Dataset-HTRU2 | empirical | 17,898 | 8 | 9.2 | `1` (minority) |  | 10,738 / 0 / 3,580 / 3,580 | 500 | 328 / 46 |
| OpenML | 45566 | SantanderCustomerSatisfaction | empirical | 200,000 | 200 | 10.0 | `True` (minority) |  | 100,000 / 20,000 / 40,000 / 40,000 | 500 | 4,019 / 50 |
| OpenML | 46950 | polish_companies_bankruptcy | empirical | 5,910 | 64 | 6.9 | `Yes` (minority) |  | 3,546 / 0 / 1,182 / 1,182 | 500 | 82 / 35 |
| OpenML | 46951 | Pumpkin_Seeds | empirical | 2,500 | 12 | 48.0 | `URGUP_SIVRISI` (minority) | koklu-cvs-morphology | 1,500 / 0 / 500 / 500 | 500 | 240 / 240 |
| OpenML | 46962 | taiwanese_bankruptcy_prediction | empirical | 6,819 | 94 | 3.2 | `Yes` (minority) |  | 4,091 / 0 / 1,364 / 1,364 | 500 | 44 / 16 ⚑ |
| UCI | 329 | Diabetic Retinopathy Debrecen | empirical | 1,151 | 19 | 46.9 | `1` (documented) |  | 690 / 0 / 231 / 230 | 230 | 108 / 108 |
| UCI | 545 | Rice (Cammeo and Osmancik) | empirical | 3,810 | 7 | 42.8 | `Cammeo` (minority) | koklu-cvs-morphology | 2,286 / 0 / 762 / 762 | 500 | 326 / 214 |
| UCI | 850 | Raisin | empirical | 900 | 7 | 50.0 | `Kecimen` (tie_lexicographic_max) | koklu-cvs-morphology | 540 / 0 / 180 / 180 | 180 | 90 / 90 |
| OpenML | 1479 | hill-valley | artificial | 1,212 | 100 | 50.0 | `1` (tie_lexicographic_max) |  | 727 / 0 / 243 / 242 | 242 | 121 / 121 |
| OpenML | 1485 | madelon | artificial | 2,600 | 500 | 50.0 | `2` (tie_lexicographic_max) |  | 1,560 / 0 / 520 / 520 | 500 | 260 / 250 |
| OpenML | 1496 | ringnorm | artificial | 7,400 | 20 | 49.5 | `1` (minority) | delve-breiman | 4,440 / 0 / 1,480 / 1,480 | 500 | 734 / 248 |
| OpenML | 1507 | twonorm | artificial | 7,400 | 20 | 50.0 | `2` (minority) | delve-breiman | 4,440 / 0 / 1,480 / 1,480 | 500 | 740 / 250 |
| OpenML | 1547 | autoUniv-au1-1000 | artificial | 1,000 | 20 | 25.9 | `class1` (minority) |  | 600 / 0 / 200 / 200 | 200 | 52 / 52 |
| OpenML | 1120 | MagicTelescope | simulated | 19,020 | 10 | 35.2 | `g` (documented) |  | 11,412 / 0 / 3,804 / 3,804 | 500 | 1,338 / 176 |
| OpenML | 23512 | higgs | simulated | 98,050 | 28 | 47.1 | `1` (documented) |  | 58,829 / 0 / 19,610 / 19,610 | 500 | 9,244 / 236 |
| OpenML | 46298 | electrical_grid_stability_simulated_classification | simulated | 10,000 | 12 | 36.2 | `stable` (minority) |  | 6,000 / 0 / 2,000 / 2,000 | 500 | 724 / 181 |

## 5. Remaining methodological concerns and limitations

1. **Small benchmark:** 23 datasets, 19 independent units, of which 12 are empirical units. RQ1 claims must be scoped to numeric binary tabular data, and results reported by origin and by family-clustered units.
2. **Labels defined by the original creators from an ordinal or continuous quantity.** These pass C1 because no upstream version was binarised, but they differ in kind from natively categorical outcomes:
   - Diabetic Retinopathy: signs of DR = Messidor grades 1–3;
   - electrical-grid stability: "stable" is defined from a continuous stability value.

   Please confirm they belong in the benchmark.
3. **The `koklu-cvs-morphology` family is a judgement.** The three datasets come from the same group and pipeline but describe different species. Clustering them lowers the effective sample size; treating them as independent would give 21 units.
4. **Small test sets:** wdbc (114), Raisin (180), autoUniv (200), qsar-biodeg (211), Diabetic Retinopathy (230), hill-valley (242), pc3/pc4 (311/291). Expect noisy estimates; uncertainty must be quantified.
5. **Class-specific local analyses:** APSFailure (9) and Taiwanese bankruptcy (16) fall below 30 minority instances in the explanation subset; the correct/incorrect subgroups are assessed in M4.
6. **Cross-repository detection limits:**
   - fingerprints cover eligible and tier-3-downloaded OpenML datasets, while others are matched by name;
   - near-copies with modified values (beyond 4-significant-digit rounding) or different row subsets are detected only through name and shape;
   - 41 UCI datasets without a declared target were decided from documentation or target-independent criteria.
7. **UCI catalogue scope:** only the 210 UCI datasets exposed by the list API with downloadable `data.csv` were screened, not the full UCI archive; older datasets without Python access are not covered. Most of those are present on OpenML.
8. **Snapshot provenance:** the final run's working tree differed from the commit only in the ADR text.

## 6. Final verification checks (2026-12-17, requested by the project lead)

| Check | Result |
|---|---|
| **Diabetic Retinopathy Debrecen: binary predictors** | **Pass.** `quality`, `pre_screening` and `am_fm_classification` are declared *Binary* (not categorical) by UCI and take values 0/1. ADR-002 allows two-valued numeric indicators. |
| **Diabetic Retinopathy Debrecen: classifier-derived predictor (AM/FM)** | **Pass (no leakage evidence).** The DR rate is 50.1% when `am_fm_classification` = 1 and 54.6% when it is 0, i.e. almost independent of the label, and no feature exceeds a univariate AUC of 0.66. These are univariate leakage diagnostics only, not used for selection. |
| **Diabetic Retinopathy Debrecen: patient-level dependence** | **Fail (documented).** See below. |
| **Electrical-grid stability: `stab` not a predictor** | **Pass.** Predictors are tau1–4, p1–4 and g1–4; `stab` is absent. Note that p1 = −(p2 + p3 + p4) exactly (power balance), an exact linear dependency among predictors (see limitations). |
| **APSFailure: merging original train/test** | **Pass, with a caveat.** No feature differs between the original parts (169 KS tests, none significant after Bonferroni; max D = 0.023; missingness 8.3% vs 8.4%), so both parts are samples of the same truck population. The parts used different class quotas (1.67% vs 2.34% positives, z = 5.7), which only shifts the class prior of the merged data. |
| **HIGGS review entry** | **Corrected** (review v12): the truncated record is removed by dataset rule, not imputed. The benchmark-v1 document carries a correction note. |

**Why the patient-level check fails.** The Messidor documentation (ADCIS, Messidor-2 page) states: "In the original Messidor dataset, some fundus images came in pairs, some others were single. Messidor-Original consists of all image pairs from the original Messidor dataset, that is 529 examinations (1058 images)."
- About 1,058 of the 1,200 source images are therefore the two eyes of one patient examination.
- Patient identifiers were discarded, and the UCI feature table has no image names, so the pairs cannot be reconstructed for a patient-grouped split. A random split places both eyes of many patients in different partitions, which creates correlated observations across training and evaluation.
- The Messidor errata also list 13 duplicate image pairs, two with inconsistent grades.

**This dataset is not excluded without the project lead's decision.** If excluded, the benchmark has **22 datasets and 18 independent units** (14 empirical datasets = 11 units, 5 artificial = 4, 3 simulated = 3).
