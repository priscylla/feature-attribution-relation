# Benchmark v5: final benchmark (approved 2026-12-17)

> **Superseded** on 2026-12-17 by the final [benchmark-v6](benchmark-v6.md): Taiwanese bankruptcy, Polish bankruptcy and APSFailure excluded under the numerical criterion C11 (ADR-008, seventh amendment). Kept unchanged otherwise for the selection history.

**Status (until superseded): final and frozen.** The project lead approved it on 2026-12-17 (manifest status `final`) and froze the benchmark and its eligibility criteria; no further dataset expansion (ADR-008, sixth amendment). A test pins the manifest's SHA-256 and the criteria. It supersedes benchmark-v1 to v4; the full selection history is listed in section 6.
- **Scope:** numeric-only, natively binary tabular classification datasets from OpenML and UCI. PMLB was screened, but none of its datasets is eligible.
- **Criteria:** C1–C10 of [ADR-008](../decisions/008-benchmark-selection.md), with C5 = n ≥ 500 and size-banded C6. They are applied unchanged to every repository, together with the same provenance, data-quality, duplicate and dependence requirements.
- **Independence from outcomes:** selection used no model performance or attribution agreement.
- **Change from the approved-in-principle benchmark-v4:** Diabetic Retinopathy Debrecen (UCI 329) is excluded (review v13, C10: unresolved patient-level dependence). Every other entry is identical to v4.

| Artifact | Path |
|---|---|
| Final manifest (22 datasets; repository, version and checksum, positive class, origin, family, split and subset settings) | `configs/benchmark/benchmark-v5.yaml` |
| OpenML screening snapshot (1,760 candidates, every check and decision) | `docs/datasets/benchmark-v5-screening-openml.csv` |
| External screening snapshot (210 UCI + 102 PMLB) | `docs/datasets/benchmark-v5-screening-external.csv` |
| Related pairs (OpenML) | `docs/datasets/benchmark-v5-related-pairs.csv` |
| Realised partitions from the pipeline (seed 0) and artifact checks | `docs/datasets/benchmark-v5-partitions.csv` |
| Provenance: both screening runs at clean commit `75575df` (rules v8, review v13), UCI pages, PMLB commit `7c1f4bd`, environment | `docs/datasets/benchmark-v5-screening.provenance.json` |
| Reviewed decisions (v13), families, flag rules | `configs/datasets/benchmark_review.yaml` |
| Dataset rules (v8): positive classes, sentinels, removed instances, unresolved conventions | `configs/datasets/dataset_rules.yaml` |
| Data origin with evidence | `configs/datasets/dataset_origin.yaml` |
| Feature-typing overrides with sources | `configs/datasets/feature_overrides.yaml` |

## 1. Composition

| Repository | Candidates | Eligible |
|---|---|---|
| OpenML | 1,760 | 20 |
| UCI | 210 | 2 |
| PMLB | 102 | 0 |
| **Total** | | **22** |

**Independent dataset-family units: 18.** Datasets in one family count as a single unit in statistical analyses. All of them stay in the experiments.
- `nasa-mdp`: pc3, pc4;
- `delve-breiman`: ringnorm, twonorm;
- `koklu-cvs-morphology`: Pumpkin Seeds, Rice, Raisin.

| Origin | Datasets | Independent units |
|---|---|---|
| Empirical | 14 | 11 |
| Artificial | 5 | 4 |
| Simulated | 3 | 3 |
| **Total** | **22** | **18** |

## 2. Benchmark characteristics

| Property | Minimum | Median | Maximum |
|---|---|---|---|
| Instances n (after dataset rules) | 569 (wdbc) | 5,003 | 200,000 (Santander) |
| Predictors d | 5 (phoneme) | 29 | 500 (madelon) |
| Minority-class share | 1.8% (APSFailure) | 35.7% | 50.0% (exact ties) |
| Test partition | 114 (wdbc) | 1,000 | 40,000 (Santander) |
| Explanation subset | 114 | 500 | 500 |

- **Size:** 2 datasets have n < 1,000 and 6 have n ≥ 10,000. Only Santander reaches the 100,000-row training cap (20,000 rows unused).
- **Dimensionality:** 4 datasets have d ≥ 100.
- **Class balance:** 4 datasets have a minority share below 10%, and 7 are balanced (minority share ≥ 45%).
- **Missing values:** only APSFailure (8.3%) and Polish bankruptcy (1.2%) have missing values; they are imputed with medians computed on the training partition.
- **Positive class:**
  - minority class: 17 datasets;
  - documented convention: 2 (MagicTelescope gamma, HIGGS signal);
  - lexicographic rule for exact ties: 3 (hill-valley, madelon, Raisin).
- **Explanation subset:** for 8 datasets the subset is the whole test partition (test ≤ 500). Two subsets have fewer than 30 minority instances (⚑).

## 3. Datasets

Partitions are actual pipeline results: grouped stratified 60/20/20 splits (identical feature vectors kept in one partition), the 100,000-row training cap and the nested explanation subset of at most 500. ⚑ marks an explanation-subset minority below 30. Every test partition meets its banded minority requirement; the smallest has 31.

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
| UCI | 545 | Rice (Cammeo and Osmancik) | empirical | 3,810 | 7 | 42.8 | `Cammeo` (minority) | koklu-cvs-morphology | 2,286 / 0 / 762 / 762 | 500 | 326 / 214 |
| UCI | 850 | Raisin | empirical | 900 | 7 | 50.0 | `Kecimen` (tie_lexicographic_max) | koklu-cvs-morphology | 540 / 0 / 180 / 180 | 180 | 90 / 90 |
| OpenML | 1479 | hill-valley | artificial | 1,212 | 100 | 50.0 | `1` (tie_lexicographic_max) |  | 727 / 0 / 243 / 242 | 242 | 121 / 121 |
| OpenML | 1485 | madelon | artificial | 2,600 | 500 | 50.0 | `2` (tie_lexicographic_max) |  | 1,560 / 0 / 520 / 520 | 500 | 260 / 250 |
| OpenML | 1496 | ringnorm | artificial | 7,400 | 20 | 49.5 | `1` (minority) | delve-breiman | 4,440 / 0 / 1,480 / 1,480 | 500 | 734 / 248 |
| OpenML | 1507 | twonorm | artificial | 7,400 | 20 | 50.0 | `2` (minority) | delve-breiman | 4,440 / 0 / 1,480 / 1,480 | 500 | 740 / 250 |
| OpenML | 1547 | autoUniv-au1-1000 | artificial | 1,000 | 20 | 25.9 | `class1` (minority) |  | 600 / 0 / 200 / 200 | 200 | 52 / 52 |
| OpenML | 1120 | MagicTelescope | simulated | 19,020 | 10 | 35.2 | `g` (documented) |  | 11,412 / 0 / 3,804 / 3,804 | 500 | 1,338 / 176 |
| OpenML | 23512 | higgs | simulated | 98,049 | 28 | 47.1 | `1` (documented) |  | 58,829 / 0 / 19,610 / 19,610 | 500 | 9,244 / 236 |
| OpenML | 46298 | electrical_grid_stability_simulated_classification | simulated | 10,000 | 12 | 36.2 | `stable` (minority) |  | 6,000 / 0 / 2,000 / 2,000 | 500 | 724 / 181 |

HIGGS: the source has 98,050 rows. One truncated record (instance 98049) is removed by a dataset rule.

## 4. Final verification checks (2026-12-17)

| Check | Result |
|---|---|
| Diabetic Retinopathy Debrecen: binary predictors | Pass: declared Binary (0/1), allowed by ADR-002. |
| Diabetic Retinopathy Debrecen: classifier-derived AM/FM predictor | Pass: no leakage evidence (DR rate 50.1% vs 54.6%; maximum univariate AUC 0.66). |
| Diabetic Retinopathy Debrecen: patient-level dependence | **Fail:** about 1,058 of the 1,200 Messidor images are left/right-eye pairs, and no patient or image identifiers exist, so a patient-grouped split is impossible. **Excluded by the project lead (review v13, C10).** Evidence: `benchmark-v4-draft.md` §6 and the review file. |
| Electrical-grid stability: the continuous target `stab` is not a predictor | Pass. |
| APSFailure: original train/test parts merged and repartitioned | Pass: identical feature distributions and missingness across the original parts; the class quotas differ (see limitations). |
| HIGGS review entry | Corrected (review v12): the truncated record is removed, not imputed. |
| Consistency of the v5 run with v4 | The OpenML and UCI/PMLB screenings were rerun at clean commit `75575df` under review v13. Every candidate's eligibility, reasons and fingerprints match the v4 run, except Diabetic Retinopathy Debrecen. |
| Pipeline and artifact integrity | `farel data verify`: all 22 datasets build. Every dataset, split, prepared and explanation-subset artifact passes the SHA-256 integrity check, and each positive class matches the manifest. |

## 5. Limitations

1. **Small benchmark:** 22 datasets and 18 independent units, of which 11 are empirical. RQ1 claims must be scoped to numeric binary tabular data, and results reported by origin and by family-clustered units.
2. **Labels defined by the creators from a continuous quantity (approved).** Electrical-grid stability is "stable" when the continuous stability value is negative. That value (`stab`) is not a predictor.
3. **Electrical-grid stability:** p1 + p2 + p3 + p4 = 0 exactly (power balance). The exact linear dependency is not leakage, but the attributions to the four power features are not uniquely identifiable: a model can trade weight between them without changing its output. This is relevant to attribution agreement.
4. **APSFailure:** the original training and test files used different class quotas (1.67% vs 2.34% positives). The merged data therefore has a blended class prior, while the feature distributions are the same. The minority class has only 9 instances in the explanation subset.
5. **`koklu-cvs-morphology` family (approved):** treated as one unit for statistical analysis. All three datasets are retained.
6. **Small test sets:** wdbc (114), Raisin (180), autoUniv (200), qsar-biodeg (211), hill-valley (242), pc4/pc3 (291/311). Estimates will be noisy, so uncertainty must be quantified.
7. **Class-specific local analyses:** APSFailure (9) and Taiwanese bankruptcy (16) have fewer than 30 minority instances in the explanation subset. The correct/incorrect subgroups are assessed in M4.
8. **Cross-repository detection limits:**
   - fingerprints cover eligible and tier-3-downloaded OpenML datasets; the others are matched by name only;
   - the cached files of two excluded OpenML datasets (Klaverjas2018, CreditCardFraudDetection) are truncated, so they have no fingerprint, as in v4;
   - near-copies with modified values or different row subsets are detected only through name and shape.
9. **UCI catalogue scope:** only the 210 UCI datasets with Python access (`data.csv`) were screened.

## 6. Selection history

Every version is kept unchanged except for its status and a supersession note.

| Version | Status | Scope | Datasets / units | Document |
|---|---|---|---|---|
| Inventory proposal | superseded | OpenML suites (CC18, Grinsztajn, AMLB, TabZilla), metadata tiers | – | [inventory-review.md](inventory-review.md) |
| benchmark-v1 | superseded (was final, then provisional) | OpenML suites; C5 n ≥ 1,000 | 11 | [benchmark-v1.md](benchmark-v1.md) |
| benchmark-v2 | superseded (never approved) | all active binary OpenML datasets | 19 | [benchmark-v2-draft.md](benchmark-v2-draft.md) |
| benchmark-v3 | superseded (approved as the OpenML benchmark) | OpenML; C5 n ≥ 500, banded C6 | 20 / 18 | [benchmark-v3-draft.md](benchmark-v3-draft.md) |
| benchmark-v4 | superseded (approved in principle) | OpenML + UCI + PMLB | 23 / 19 | [benchmark-v4-draft.md](benchmark-v4-draft.md) |
| **benchmark-v5** | **final** | OpenML + UCI + PMLB; Diabetic Retinopathy Debrecen excluded | **22 / 18** | this document |

The funnels and exclusion reasons by repository are unchanged from v4 ([benchmark-v4-draft.md](benchmark-v4-draft.md) §3). The only difference is one more reviewed UCI exclusion (UCI: 53 candidates after catalogue metadata, 28 after data checks, **2** after review).

## 7. Reproduction

```bash
uv run farel data inventory --config configs/datasets/discovery.yaml --tier3 --out reports/generated/inventory-v5
# UCI/PMLB screening; catalogue snapshots (uci_catalogue.csv, pmlb_catalogue.csv) found in --out are reused
uv run farel data external --inventory reports/generated/inventory-v5 --out reports/generated/external-v5
uv run farel data manifest --inventory reports/generated/inventory-v5 \
  --external reports/generated/external-v5/external_screening.csv \
  --out configs/benchmark/benchmark-v5.yaml --id benchmark-v5 --max-train 100000 --final
uv run farel data snapshot --inventory reports/generated/inventory-v5 \
  --external reports/generated/external-v5/external_screening.csv \
  --prefix docs/datasets/benchmark-v5 --manifest configs/benchmark/benchmark-v5.yaml
uv run farel data verify --manifest configs/benchmark/benchmark-v5.yaml --out docs/datasets/benchmark-v5-partitions.csv
```

The UCI pages and PMLB files are read from the data cache (`data/cache/external`); without a cache they are downloaded again. The v5 run reused the UCI catalogue snapshot retrieved on 2026-12-17T16:01:19Z and the PMLB commit `7c1f4bd`.
