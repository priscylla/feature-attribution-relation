# Benchmark v2 (DRAFT for approval, 2026-12-17)

> **Superseded** by the final [benchmark-v5](benchmark-v5.md) (2026-12-17). Kept unchanged for the selection history.

**Status: draft, not approved.** Successor to the provisional benchmark-v1. Selection policy: ADR-008 and its amendment. Selection used no model performance or attribution agreement.

| Artifact | Path |
|---|---|
| Draft manifest (19 datasets) | `configs/benchmark/benchmark-v2.yaml` (status `draft`) |
| Screening snapshot (all 1,760 candidates, every check and decision) | `docs/datasets/benchmark-v2-screening.csv` |
| Related-dataset pairs | `docs/datasets/benchmark-v2-related-pairs.csv` |
| Provenance (2026-12-17T14:17:49Z; clean commit `f36316d`; rules v7; review v6) | `docs/datasets/benchmark-v2-screening.provenance.json` |
| Reviewed decisions (v6: 89 individual decisions, 1 flag rule, 2 families) | `configs/datasets/benchmark_review.yaml` |

## 1. Candidate pool and funnel

The candidates are OpenML-CC18, Grinsztajn numerical classification, AMLB, TabZilla and **all 1,666 active OpenML datasets with a binary default target**: 2,002 references to 1,760 unique datasets.

| Stage | Excluded | Remaining |
|---|---|---|
| Candidates | – | 1,760 |
| Tier 1: listing metadata (status, n ≥ 1,000, minority ≥ 150) | 674 | 1,086 |
| Tier 2: feature metadata and documented provenance (binary target, numeric predictors, 5 ≤ d ≤ 500, missingness; binarisation notes, documented subsamples, BNG-generated data, undocumented uploads) | 948 | 138 |
| Dataset rules (unresolved conventions: MiniBooNE −999 rows, Give-Me-Some-Credit 96/98 codes) | 2 | 136 |
| Tier 3: data checks (actual minority counts) | 3 | 133 |
| Reviewed decisions (individual and flag rule) | 113 | **20** |
| → eligible | | **19** |
| → pending review | | **1** (Phishing_Legitimate_full) |

**Exclusion reasons** (a dataset may have several):

| Reason | Count |
|---|---|
| categorical predictors | 663 |
| too few instances | 605 |
| too few minority instances | 483 |
| upstream-binarised target (OpenML note) | 320 |
| documented subsample of another dataset | 311 |
| unsupported (string/date) predictors | 308 |
| too few features | 164 |
| insufficient provenance documentation | 156 |
| too many features | 112 |
| not a binary target | 97 |
| BNG-generated data | 47 |
| missing rate above 20% after conventions | 39 |
| multi-label datasets* | 10 |
| deactivated | 8 |
| unresolved conventions | 3 |
| reviewed exclusions | 113 |

\*Recorded in the snapshot as `metadata_error:target_not_found` because the target field lists several labels; the label will be corrected in the next run.

**Reviewed exclusions by criterion:**
- C9: 61, including the Grinsztajn flag rule;
- C10: 17;
- C1: 8;
- C2 + C9: 7;
- C9 + C10: 7;
- C1 + C9: 4;
- C1 + C2: 3;
- C2: 3;
- C1 + C2 + C9: 3.

## 2. Draft benchmark (19 datasets, 17 independent units)

Partition sizes are the actual results of the data pipeline: grouped splits keeping identical feature vectors together, the 100,000-row training cap, and the explanation subset of at most 500. ⚑ = explanation-subset minority count below 30 (subgroup analyses insufficient).

| data_id | name | v | n | d (eff.) | min % | positive class (rule) | family | train / unused / val / test | subset | minority test / subset | in v1 | dup % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 44 | spambase | 1 | 4,601 | 57 (57) | 39.4 | `1` (minority) |  | 2,760 / 0 / 921 / 920 | 500 | 363 / 197 | yes | 8.5 |
| 1049 | pc4 | 1 | 1,458 | 37 (37) | 12.2 | `True` (minority) | nasa-mdp | 876 / 0 / 291 / 291 | 291 | 35 / 35 | yes | 7.8 |
| 1050 | pc3 | 1 | 1,563 | 37 (37) | 10.2 | `True` (minority) | nasa-mdp | 940 / 0 / 312 / 311 | 311 | 31 / 31 | yes | 7.9 |
| 1120 | MagicTelescope | 1 | 19,020 | 10 (10) | 35.2 | `g` (documented) |  | 11,412 / 0 / 3,804 / 3,804 | 500 | 1,338 / 176 | yes | 0.6 |
| 1479 | hill-valley | 1 | 1,212 | 100 (100) | 50.0 | `1` (tie_lexicographic_max) |  | 727 / 0 / 243 / 242 | 242 | 121 / 121 | yes | 0.0 |
| 1485 | madelon | 1 | 2,600 | 500 (500) | 50.0 | `2` (tie_lexicographic_max) |  | 1,560 / 0 / 520 / 520 | 500 | 260 / 250 | yes | 0.0 |
| 1489 | phoneme | 1 | 5,404 | 5 (5) | 29.3 | `2` (minority) |  | 3,243 / 0 / 1,081 / 1,080 | 500 | 317 / 147 | yes | 0.2 |
| 1494 | qsar-biodeg | 1 | 1,055 | 41 (41) | 33.7 | `2` (minority) |  | 634 / 0 / 210 / 211 | 211 | 71 / 71 | yes | 0.3 |
| 1496 | ringnorm | 1 | 7,400 | 20 (20) | 49.5 | `1` (minority) | delve-breiman | 4,440 / 0 / 1,480 / 1,480 | 500 | 734 / 248 |  | 0.0 |
| 1507 | twonorm | 1 | 7,400 | 20 (20) | 50.0 | `2` (minority) | delve-breiman | 4,440 / 0 / 1,480 / 1,480 | 500 | 740 / 250 |  | 0.0 |
| 1547 | autoUniv-au1-1000 | 1 | 1,000 | 20 (20) | 25.9 | `class1` (minority) |  | 600 / 0 / 200 / 200 | 200 | 52 / 52 |  | 0.3 |
| 23512 | higgs | 2 | 98,050 | 28 (28) | 47.1 | `1` (documented) |  | 58,829 / 0 / 19,610 / 19,610 | 500 | 9,244 / 236 | yes | 0.0 |
| 41138 | APSFailure | 1 | 76,000 | 170 (169) | 1.8 | `pos` (minority) |  | 45,600 / 0 / 15,200 / 15,200 | 500 | 276 / 9 ⚑ | yes | 0.0 |
| 45558 | Pulsar-Dataset-HTRU2 | 2 | 17,898 | 8 (8) | 9.2 | `1` (minority) |  | 10,738 / 0 / 3,580 / 3,580 | 500 | 328 / 46 |  | 0.0 |
| 45566 | SantanderCustomerSatisfaction | 3 | 200,000 | 200 (200) | 10.0 | `True` (minority) |  | 100,000 / 20,000 / 40,000 / 40,000 | 500 | 4,019 / 50 |  | 0.0 |
| 46298 | electrical_grid_stability_simulated_classification | 1 | 10,000 | 12 (12) | 36.2 | `stable` (minority) |  | 6,000 / 0 / 2,000 / 2,000 | 500 | 724 / 181 |  | 0.0 |
| 46950 | polish_companies_bankruptcy | 1 | 5,910 | 64 (64) | 6.9 | `Yes` (minority) |  | 3,546 / 0 / 1,182 / 1,182 | 500 | 82 / 35 |  | 1.0 |
| 46951 | Pumpkin_Seeds | 1 | 2,500 | 12 (12) | 48.0 | `URGUP_SIVRISI` (minority) |  | 1,500 / 0 / 500 / 500 | 500 | 240 / 240 |  | 0.0 |
| 46962 | taiwanese_bankruptcy_prediction | 1 | 6,819 | 94 (94) | 3.2 | `Yes` (minority) |  | 4,091 / 0 / 1,364 / 1,364 | 500 | 44 / 16 ⚑ |  | 0.0 |

Notes:
- **Previously in v1 (10):** all of v1 except wilt (now excluded).
- **New (9):** ringnorm, twonorm (artificial, Breiman/DELVE; family `delve-breiman`), autoUniv-au1-1000 (artificial, AutoUniv generator), Pulsar HTRU2, SantanderCustomerSatisfaction (Santander 2019 transaction prediction; anonymised but documented source), electrical-grid stability (simulated), polish companies bankruptcy (one year), Pumpkin Seeds and Taiwanese bankruptcy.
- **Training cap:** binding only for Santander (100,000 training rows, 20,000 unused).
- **Other dataset rules applied:** HIGGS has 1 documented row removed; Give-Me-Some-Credit is excluded by rule.
- **Artificial datasets:** 6 of 19 (madelon, hill-valley, ringnorm, twonorm, autoUniv, electrical grid), plus 2 Monte Carlo physics simulations (MagicTelescope, HIGGS). Results should be reported separately for real and artificial data.

## 3. Main reviewed decisions (all recorded with evidence in the review file)

- **Upstream binarisation (C1):**
  - covertype (LibSVM binary version);
  - poker, vehicle SensIT (LibSVM relabelling);
  - sylva_prior ("Ponderosa pine vs. everything else");
  - steel-plates-fault;
  - USPS 6-vs-9;
  - California housing;
  - US-stocks (class from price variation);
  - ACSIncome (income > $50,000);
  - Klaverjas2018 (game score difference).
- **Derived or synthetic copies (C9):**
  - all Grinsztajn-transformed versions (flag rule; documented preprocessing);
  - KDD Cup click subsamples (documented majority downsampling);
  - SMOTENC-generated loan-approval data;
  - simulated employee turnover;
  - normalised copies (codrnaNorm, vehicleNorm);
  - re-uploads (spam, spambase_reproduced, TabArena copies of APSFailure, jm1 and GiveMeSomeCredit; HIGGS 11M; hill-valley v2; CreditCardFraudDetection).
- **Undocumented origin or preprocessing (C9):** Customer_Churn (×3), Credit_Approval (×2), HMEQ_Data_Preprocessed, depression_2020, hazelnut contaminant (TabArena could not invert the label encoding).
- **Categorical codes (C2):** default-of-credit-card-clients (gender/education/marital status), ACSPublicCoverage and ACSIncome (PUMS codes), cdc_diabetes (bucketed categories), Klaverjas (player indices).
- **Temporal, spatial or grouped structure (C10):** creditcard fraud (2 days, Time feature), Run_or_walk (sensor time series), mozilla4 (time-to-event), SOAK time/space subsets (CanadaFires, aztrees3/4), NovAsia (synthetic, grouped protocol), Employee turnover (panel).
- **Duplicate and conflicting records (C10):** mammography (29.8% / 29.8%), codrna (29.7% duplicates), webdata_wXa (9.2% conflicting), heloc (5.6% conflicting), Santander 2016 (3.3% conflicting), jm1 and kc1 (as in v1).
- **Missingness after documented conventions (C8):** ATLAS Higgs challenge, 21.1% after the documented −999 "undefined" code, above the 20% limit.
- **Tooling issues handled:**
  - sparse-ARFF datasets are now parsed (webdata_wXa, codrna);
  - a Klaverjas download was truncated at 16 MiB twice; its exclusion rests on its documentation;
  - load failures are review items, never exclusions.

## 4. Questions for approval

1. **Phishing_Legitimate_full (46868), pending.** Its `…RT` features are ternary rule outcomes (−1 / 0 / 1: legitimate / suspicious / phishing, per the source dataset's documentation (Tan, 2018), to be verified). Should they count as ordinal measurements (allowed under ADR-002, so include) or as categorical codes (exclude)?
2. **Give-Me-Some-Credit.** 269 rows carry the codes 96/98 in all three delinquency counts, undocumented, so the dataset is excluded under ADR-007. Accept, or approve treating 96/98 as missing on community evidence? That would need a documented rule, so a source would have to be found.
3. **Artificial datasets** (6 artificial plus 2 Monte Carlo): keep in the primary benchmark with stratified reporting (real vs artificial), or restrict the primary analysis to real data?
4. **Positive classes without a documented convention** use the minority rule, e.g. electrical grid `stable` (36%) rather than `unstable`, and Pumpkin Seeds `URGUP_SIVRISI`. Accept, or designate documented conventions?
5. **Imbalanced subsets:** APSFailure (9) and Taiwanese bankruptcy (16) minority instances in the explanation subset are flagged (primary protocol retained, as decided). Confirm.
6. **Approve benchmark-v2** (then status `final`, and benchmark-v1 becomes `superseded`).
