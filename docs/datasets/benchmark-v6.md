# Benchmark v6: final benchmark (2026-12-17)

**Status: final and frozen; approved by the project lead (M2 complete).** The project lead decided this benchmark on 2026-12-17 (manifest status `final`). It supersedes benchmark-v1 to v5; the selection history is in section 7.
- **Scope:** numeric-only, natively binary tabular classification datasets from OpenML and UCI. PMLB was screened, but none of its datasets is eligible.
- **Criteria:** C1–C10 of [ADR-008](../decisions/008-benchmark-selection.md), with C5 = n ≥ 500 and size-banded C6, plus **C11**: numerical range under the approved preprocessing (seventh amendment). They are frozen together with this manifest; a test pins the manifest's SHA-256 and the criteria.
- **Preprocessing (unchanged, ADR-002/005):** training-derived median imputation and standardisation. Winsorisation was considered (M3 proposal revision 2, P0) and **not adopted**.
- **Independence from outcomes:** selection used no model performance or attribution agreement.
- **Change from benchmark-v5:** Taiwanese bankruptcy, Polish bankruptcy and APSFailure are excluded under C11 (review v14). Every other entry is identical to v5, including its realised partitions.

| Artifact | Path |
|---|---|
| Final manifest (19 datasets) | `configs/benchmark/benchmark-v6.yaml` |
| C11 evidence for all 22 benchmark-v5 datasets | `docs/datasets/benchmark-v6-numerical-check.csv` |
| OpenML screening snapshot (1,760 candidates) | `docs/datasets/benchmark-v6-screening-openml.csv` |
| External screening snapshot (210 UCI + 102 PMLB) | `docs/datasets/benchmark-v6-screening-external.csv` |
| Related pairs (OpenML) | `docs/datasets/benchmark-v6-related-pairs.csv` |
| Realised partitions, artifact checks and C11 statistics (seed 0) | `docs/datasets/benchmark-v6-partitions.csv` |
| Provenance (code at `4ab386d`; review v14 and C11 configuration recorded by SHA-256; rules v8; UCI pages, PMLB commit `7c1f4bd`) | `docs/datasets/benchmark-v6-screening.provenance.json` |
| Reviewed decisions (v14), dataset rules (v8), origins, typing overrides | `configs/datasets/` |

## 1. Composition

| Repository | Candidates | Eligible |
|---|---|---|
| OpenML | 1,760 | 17 |
| UCI | 210 | 2 |
| PMLB | 102 | 0 |
| **Total** | | **19** |

**Independent dataset-family units: 15.**
- `nasa-mdp`: pc3, pc4;
- `delve-breiman`: ringnorm, twonorm;
- `koklu-cvs-morphology`: Pumpkin Seeds, Rice, Raisin.

| Origin | Datasets | Independent units |
|---|---|---|
| Empirical | 11 | 8 |
| Artificial | 5 | 4 |
| Simulated | 3 | 3 |
| **Total** | **19** | **15** |

## 2. Numerical data-quality criterion C11

- **Definition.** After training-derived median imputation and standardisation on the benchmark split (seed 0), every value in every partition must satisfy |z| ≤ 100, i.e. lie within 100 training standard deviations of the training mean.
- **Where it is evaluated.** At the prepared stage, for every dataset that satisfies C1–C10: the 22 benchmark-v5 datasets.
- **Enforcement.** `farel data verify` computes the statistics and fails on a violation.

| Dataset | max \|z\| (partition, feature) | Training max \|z\| | Cells / rows above 100 (training / validation / test) | Affected rows in explanation subset | C11 |
|---|---|---|---|---|---|
| Taiwanese bankruptcy | 4.16 × 10¹⁰ (validation, Fixed_Assets_to_Assets) | 64.0 | 4 / 4 (0 / 3 / 1) | 1 | **fails** |
| Polish bankruptcy | 8,747 (test, inventory_turnover_ratio) | 59.3 | 53 / 19 (0 / 9 / 10) | 2 | **fails** |
| APSFailure | 423 (test, cs_007) | 213.5 | 85 / 71 (43 / 13 / 15) | 2 | **fails** |
| spambase (largest remaining) | 67.8 (test, char_freq_%23) | 43.1 | 0 | 0 | passes |
| all other 18 datasets | ≤ 28.5 | ≤ 28.5 | 0 | 0 | pass |

**The recorded values behind the failures** (measured facts only):
- *Taiwanese bankruptcy:*
  - one validation row has Fixed_Assets_to_Assets = 8.32 × 10⁹, while the training values of this feature lie in [0, 1];
  - several features combine values in [0, 1] with values of order 10⁹–10¹⁰ (e.g. Total_Debt_to_Net_Worth: training maximum 5.93 × 10⁹, median 0.0056).
- *Polish bankruptcy:* heavy-tailed ratio features, e.g. inventory_turnover_ratio = 4.82 × 10⁶ in a test row, against a training 99th percentile of 670 and a training maximum of 24,742.
- *APSFailure:*
  - cs_007 = 1.29 × 10⁷ in a test row, against a training maximum of 2.95 × 10⁶;
  - one training row holds 8.5843 × 10⁹ in three features (ad_000, cf_000, co_000; training 99th percentiles 4,176, 378 and 5,420).

**No claim of data errors.** These are recorded values of the source data. No claim is made that they are erroneous, corrupted or undocumented sentinel codes. C11 concerns only their numerical effect under the approved preprocessing.

**Potential impact.** These are mechanisms, not measured outcomes; no model has been trained:
- *Training:* rows with very large |z| produce disproportionately large gradients and dominate their feature's scaling statistics. APSFailure has 43 such training rows.
- *Predicted probabilities:* logistic regression is linear in the input, and ReLU networks are linear along any ray far from the data. At |z| of 10³–10¹⁰ the logit is dominated by one value, so p1 saturates at 0 or 1. Confidence, p_true and per-instance log-loss then reflect the value rather than the model state, and validation log-loss can be dominated by single rows.
- *Attribution agreement:*
  - input-scaled methods (Input × Gradient, Integrated Gradients, DeepLIFT, GradientSHAP) are dominated by the extreme feature;
  - gradient-only methods (Saliency, Guided Backpropagation) are not;
  - perturbation methods (Occlusion, LIME, KernelSHAP) see very large output changes.

  Agreement would therefore partly reflect input scale. Integrated Gradients' numerical integration and float32 precision are also strained.

**Threshold.** The value 100 was set after the project lead's decision and after the values were inspected. Any threshold from 68 to 422 gives the same result; the full sensitivity table is in ADR-008, seventh amendment.

**Timing.** C11 was established after inspecting feature distributions, but **before any model performance or attribution agreement was observed**: no model had been trained when it was set.

## 3. Benchmark characteristics

| Property | Minimum | Median | Maximum |
|---|---|---|---|
| Instances n | 569 (wdbc) | 3,810 | 200,000 (Santander) |
| Predictors d | 5 (phoneme) | 20 | 500 (madelon) |
| Minority-class share | 9.2% (HTRU2) | 37.3% | 50.0% (exact ties) |
| Test partition | 114 (wdbc) | 762 | 40,000 (Santander) |
| Explanation subset | 114 | 500 | 500 |
| Explanation-subset minority | 31 (pc3) | 147 | 250 |
| max \|z\| (all partitions) | 1.9 (autoUniv) | 8.0 | 67.8 (spambase) |

- **Size:** 2 datasets have n < 1,000 and 5 have n ≥ 10,000. Only Santander reaches the 100,000-row training cap.
- **Dimensionality:** 3 datasets have d ≥ 100.
- **Class balance:** 1 dataset has a minority share below 10% (HTRU2), and 7 are balanced (≥ 45%).
- **Missing values: none** in any of the 19 datasets. Median imputation stays part of the protocol and is covered by tests, but is not exercised on the benchmark.
- **Positive class:** the minority class in 14 datasets, a documented convention in 2 (MagicTelescope, HIGGS), and the lexicographic rule for exact ties in 3 (hill-valley, madelon, Raisin).
- **Explanation subsets:** 7,549 instances in total. For 8 datasets the subset is the whole test partition. **Every subset has at least 30 minority instances**, so no ⚑ flags remain.

## 4. Datasets

Partitions are actual pipeline results: grouped stratified 60/20/20 splits, the 100,000-row training cap, and the nested explanation subset of at most 500. They are identical to benchmark-v5.

| repository | id | name | origin | n | d | min % | positive class (rule) | family | train / unused / val / test | subset | minority test / subset | max \|z\| |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OpenML | 44 | spambase | empirical | 4,601 | 57 | 39.4 | `1` (minority) |  | 2,760 / 0 / 921 / 920 | 500 | 363 / 197 | 67.8 |
| OpenML | 1049 | pc4 | empirical | 1,458 | 37 | 12.2 | `True` (minority) | nasa-mdp | 876 / 0 / 291 / 291 | 291 | 35 / 35 | 25.7 |
| OpenML | 1050 | pc3 | empirical | 1,563 | 37 | 10.2 | `True` (minority) | nasa-mdp | 940 / 0 / 312 / 311 | 311 | 31 / 31 | 28.5 |
| OpenML | 1489 | phoneme | empirical | 5,404 | 5 | 29.3 | `2` (minority) |  | 3,243 / 0 / 1,081 / 1,080 | 500 | 317 / 147 | 4.6 |
| OpenML | 1494 | qsar-biodeg | empirical | 1,055 | 41 | 33.7 | `2` (minority) |  | 634 / 0 / 210 / 211 | 211 | 71 / 71 | 24.1 |
| OpenML | 1510 | wdbc | empirical | 569 | 30 | 37.3 | `2` (minority) |  | 341 / 0 / 114 / 114 | 114 | 43 / 43 | 11.6 |
| OpenML | 45558 | Pulsar-Dataset-HTRU2 | empirical | 17,898 | 8 | 9.2 | `1` (minority) |  | 10,738 / 0 / 3,580 / 3,580 | 500 | 328 / 46 | 10.7 |
| OpenML | 45566 | SantanderCustomerSatisfaction | empirical | 200,000 | 200 | 10.0 | `True` (minority) |  | 100,000 / 20,000 / 40,000 / 40,000 | 500 | 4,019 / 50 | 4.5 |
| OpenML | 46951 | Pumpkin_Seeds | empirical | 2,500 | 12 | 48.0 | `URGUP_SIVRISI` (minority) | koklu-cvs-morphology | 1,500 / 0 / 500 / 500 | 500 | 240 / 240 | 19.5 |
| UCI | 545 | Rice (Cammeo and Osmancik) | empirical | 3,810 | 7 | 42.8 | `Cammeo` (minority) | koklu-cvs-morphology | 2,286 / 0 / 762 / 762 | 500 | 326 / 214 | 5.2 |
| UCI | 850 | Raisin | empirical | 900 | 7 | 50.0 | `Kecimen` (tie_lexicographic_max) | koklu-cvs-morphology | 540 / 0 / 180 / 180 | 180 | 90 / 90 | 5.6 |
| OpenML | 1479 | hill-valley | artificial | 1,212 | 100 | 50.0 | `1` (tie_lexicographic_max) |  | 727 / 0 / 243 / 242 | 242 | 121 / 121 | 8.0 |
| OpenML | 1485 | madelon | artificial | 2,600 | 500 | 50.0 | `2` (tie_lexicographic_max) |  | 1,560 / 0 / 520 / 520 | 500 | 260 / 250 | 6.0 |
| OpenML | 1496 | ringnorm | artificial | 7,400 | 20 | 49.5 | `1` (minority) | delve-breiman | 4,440 / 0 / 1,480 / 1,480 | 500 | 734 / 248 | 5.8 |
| OpenML | 1507 | twonorm | artificial | 7,400 | 20 | 50.0 | `2` (minority) | delve-breiman | 4,440 / 0 / 1,480 / 1,480 | 500 | 740 / 250 | 5.1 |
| OpenML | 1547 | autoUniv-au1-1000 | artificial | 1,000 | 20 | 25.9 | `class1` (minority) |  | 600 / 0 / 200 / 200 | 200 | 52 / 52 | 1.9 |
| OpenML | 1120 | MagicTelescope | simulated | 19,020 | 10 | 35.2 | `g` (documented) |  | 11,412 / 0 / 3,804 / 3,804 | 500 | 1,338 / 176 | 13.0 |
| OpenML | 23512 | higgs | simulated | 98,049 | 28 | 47.1 | `1` (documented) |  | 58,829 / 0 / 19,610 / 19,610 | 500 | 9,244 / 236 | 26.5 |
| OpenML | 46298 | electrical_grid_stability_simulated_classification | simulated | 10,000 | 12 | 36.2 | `stable` (minority) |  | 6,000 / 0 / 2,000 / 2,000 | 500 | 724 / 181 | 2.9 |

HIGGS: the source has 98,050 rows; one truncated record is removed by a dataset rule.

## 5. Verification

| Check | Result |
|---|---|
| Screening rerun (OpenML and UCI/PMLB) under review v14 and C11 | Every candidate's outcome equals the v5 run, except the three C11 exclusions. The reason texts of three related versions (TabArena APSFailure, UCI Polish five-year file, UCI Taiwanese) were corrected; they remain excluded under C9. |
| Manifest | The 19 entries are identical to v5 in every field; split and explanation-subset settings unchanged; criteria add only C11. |
| `farel data verify` | 19 datasets built; every dataset, split, prepared and explanation-subset artifact passes the SHA-256 integrity check; positive classes match the manifest; 0 C11 violations. |
| Realised partitions | Identical to benchmark-v5 for all 19 datasets. |
| Automated tests | The manifest SHA-256 is pinned. The criteria in the discovery configuration equal those of the manifest. A dedicated test checks the C11 evidence table against the final manifest and the review. |

## 6. Limitations

1. **Small benchmark:** 19 datasets and 15 independent units, of which 8 are empirical. RQ1 claims must be scoped to numeric binary tabular data, and results reported by origin and by family-clustered units.
2. **C11 narrows the scope.** The three excluded datasets were the most imbalanced and most heavy-tailed empirical datasets (financial and industrial records). C11 is a data-dependent filter set after inspecting feature distributions (though before any model performance or attribution agreement was observed). Findings are therefore conditional on it: they cannot be extended to heavy-tailed data or to strong class imbalance, and the minimum minority share is now 9.2%. Publications must state this restriction.
3. **C11's threshold was set after inspection** (see section 2). It is a fixed absolute bound on |z|. For a training partition of size n, the largest attainable |z| grows roughly like √n, so the criterion is stricter in relative terms for small datasets.
4. **No missing values remain**, so the benchmark does not exercise the missing-value protocol.
5. **Labels defined by the creators from a continuous quantity:** electrical-grid stability ("stable" when the continuous stability value is negative; `stab` is not a predictor).
6. **Electrical-grid stability:** p1 + p2 + p3 + p4 = 0 exactly, so attributions among the four power features are not uniquely identifiable.
7. **`koklu-cvs-morphology` family:** counted as one unit; all three datasets retained.
8. **Small test sets:** wdbc (114), Raisin (180), autoUniv (200), qsar-biodeg (211), hill-valley (242), pc4/pc3 (291/311).
9. **Cross-repository detection limits** as in v5. Fingerprints cover eligible and tier-3-downloaded OpenML datasets (reused from the v5 run, with rules v8 unchanged); two excluded OpenML datasets have truncated cached files.
10. **Snapshot provenance:** code was at commit `4ab386d`. The working tree differed only in the review and C11 configuration files; their SHA-256 values are recorded in the provenance and match the committed files.

## 7. Selection history

Every version is kept unchanged except for its status and a supersession note.

| Version | Status | Scope | Datasets / units | Document |
|---|---|---|---|---|
| Inventory proposal | superseded | OpenML suites, metadata tiers | – | [inventory-review.md](inventory-review.md) |
| benchmark-v1 | superseded | OpenML suites; C5 n ≥ 1,000 | 11 | [benchmark-v1.md](benchmark-v1.md) |
| benchmark-v2 | superseded (never approved) | all active binary OpenML datasets | 19 | [benchmark-v2-draft.md](benchmark-v2-draft.md) |
| benchmark-v3 | superseded (approved as the OpenML benchmark) | OpenML; C5 n ≥ 500, banded C6 | 20 / 18 | [benchmark-v3-draft.md](benchmark-v3-draft.md) |
| benchmark-v4 | superseded (approved in principle) | OpenML + UCI + PMLB | 23 / 19 | [benchmark-v4-draft.md](benchmark-v4-draft.md) |
| benchmark-v5 | superseded (was final and frozen) | Diabetic Retinopathy Debrecen excluded (C10) | 22 / 18 | [benchmark-v5.md](benchmark-v5.md) |
| **benchmark-v6** | **final, frozen** | Taiwanese bankruptcy, Polish bankruptcy, APSFailure excluded (C11) | **19 / 15** | this document |

**OpenML funnel (v6):**

| Stage | Excluded | Remaining |
|---|---|---|
| Candidates | – | 1,760 |
| Tier 1 | 542 | 1,218 |
| Tier 2 | 1,072 | 146 |
| Dataset rules | 3 | 143 |
| Tier 3 | 4 | 139 |
| Review | 122 | **17** |

The UCI and PMLB funnels are unchanged from v5: UCI ends with 2 eligible datasets, PMLB with 0.

## 8. Reproduction

```bash
uv run farel data inventory --config configs/datasets/discovery.yaml --tier3 --out reports/generated/inventory-v6
uv run farel data external --inventory reports/generated/inventory-v6 --out reports/generated/external-v6
uv run farel data manifest --inventory reports/generated/inventory-v6 \
  --external reports/generated/external-v6/external_screening.csv \
  --out configs/benchmark/benchmark-v6.yaml --id benchmark-v6 --max-train 100000 --final
uv run farel data snapshot --inventory reports/generated/inventory-v6 \
  --external reports/generated/external-v6/external_screening.csv \
  --prefix docs/datasets/benchmark-v6 --manifest configs/benchmark/benchmark-v6.yaml
uv run farel data verify --manifest configs/benchmark/benchmark-v6.yaml --out docs/datasets/benchmark-v6-partitions.csv
# C11 evidence over the 22 benchmark-v5 datasets (threshold 100):
uv run farel data verify --manifest configs/benchmark/benchmark-v5.yaml --max-abs-z 100
```

The catalogue snapshots (`uci_catalogue.csv`, `pmlb_catalogue.csv`, retrieved 2026-12-17T16:01:19Z; PMLB commit `7c1f4bd`) and the OpenML content fingerprints were copied from the v5 run into `--out` and reused.
