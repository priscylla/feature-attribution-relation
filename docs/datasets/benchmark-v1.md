# Benchmark v1 (final, 2026-12-17)

> **Superseded** by the final [benchmark-v5](benchmark-v5.md) (2026-12-17). Kept unchanged for the selection history.

The primary benchmark of the project. Decisions: [ADR-008](../decisions/008-benchmark-selection.md). This supersedes the proposal in [inventory-review.md](inventory-review.md).

| Artifact | Path |
|---|---|
| Manifest (datasets, versions, checksums, split and subset settings) | `configs/benchmark/benchmark-v1.yaml` |
| Screening snapshot (all 210 candidates, every check and decision) | `docs/datasets/benchmark-v1-screening.csv` |
| Related-dataset pairs | `docs/datasets/benchmark-v1-related-pairs.csv` |
| Provenance (generation time, clean code commit `ab7984f`, inputs, suite versions, environment) | `docs/datasets/benchmark-v1-screening.provenance.json` |
| Reviewed decisions (v2) and families | `configs/datasets/benchmark_review.yaml` |
| Dataset rules (v4): positive classes, unresolved conventions | `configs/datasets/dataset_rules.yaml` |
| Feature-typing overrides with sources | `configs/datasets/feature_overrides.yaml` |

Regenerate with:

```bash
uv run farel data inventory --config configs/datasets/discovery.yaml --tier3 --out <dir>
uv run farel data manifest --inventory <dir> --out <file> --id <id> --max-train 100000
```

## 1. Screening funnel

| Stage | Excluded | Remaining |
|---|---|---|
| Candidates (unique datasets from CC18, Grinsztajn, AMLB, TabZilla) | – | 210 |
| Tier 1: listing metadata (status, n ≥ 1,000, minority ≥ 150) | 69 | 141 |
| Tier 2: feature metadata (binary target, numeric predictors, 5 ≤ d ≤ 500, missingness, upstream-binarisation notes) | 103 | 38 |
| Dataset rules (unresolved conventions) | 1 (MiniBooNE) | 37 |
| Tier 3: data checks (actual minority size) | 2 (pc1, Satellite) | 35 |
| Reviewed decisions | 24 | **11** |

Exclusion reasons over all candidates (a dataset may have several):
- not a binary target: 92
- categorical predictors: 85
- too few instances: 63
- too many features: 21
- too few features: 15
- upstream-binarised target: 13
- deactivated: 8
- missing rate above 20%: 6
- minority too small (at tier 3): 2
- unresolved missing-value convention: 2 (diabetes, MiniBooNE)
- reviewed exclusions: 24 datasets

## 2. The benchmark

Columns:
- **d:** number of predictors in the source data. APSFailure has 169 effective features, because one is constant in training.
- **min %:** minority-class share.
- **test / subset:** actual partition sizes from the pipeline (seed 0).
- **min (test/subset):** actual minority-class counts in the full test set and in the explanation subset.

| data_id | name | v | n | d | min % | positive class (rule) | family | test | subset | min (test/subset) |
|---|---|---|---|---|---|---|---|---|---|---|
| 44 | spambase | 1 | 4,601 | 57 | 39.4 | `1` spam (minority) | | 921 | 500 | 363 / 197 |
| 1049 | pc4 | 1 | 1,458 | 37 | 12.2 | `True` defective (minority) | nasa-mdp | 292 | 292 | 36 / 36 |
| 1050 | pc3 | 1 | 1,563 | 37 | 10.2 | `True` defective (minority) | nasa-mdp | 313 | 313 | 32 / 32 |
| 1120 | MagicTelescope | 1 | 19,020 | 10 | 35.2 | `g` gamma (documented) | | 3,804 | 500 | 1,338 / 176 |
| 1479 | hill-valley | 1 | 1,212 | 100 | 50.0 | `1` (exact tie: lexicographic) | | 243 | 243 | 121 / 121 |
| 1485 | madelon | 1 | 2,600 | 500 | 50.0 | `2` (exact tie: lexicographic) | | 520 | 500 | 260 / 250 |
| 1489 | phoneme | 1 | 5,404 | 5 | 29.3 | `2` (minority) | | 1,081 | 500 | 317 / 147 |
| 1494 | qsar-biodeg | 1 | 1,055 | 41 | 33.7 | `2` (minority) | | 211 | 211 | 71 / 71 |
| 23512 | higgs | 2 | 98,050 | 28 | 47.1 | `1` signal (documented) | | 19,610 | 500 | 9,244 / 236 |
| 40983 | wilt | 2 | 4,839 | 5 | 5.4 | `2` (minority) | | 968 | 500 | 52 / **27** |
| 41138 | APSFailure | 1 | 76,000 | 170 | 1.8 | `pos` (minority) | | 15,200 | 500 | 275 / **9** |

- **Subgroup flags:** raised for the explanation subsets of wilt (27) and APSFailure (9), which are below 30 minority instances. No full test set is flagged.
- **Training cap:** the 100,000-instance cap is not binding for any dataset (the largest training partition is HIGGS, 58,830 rows).
- **Missingness after conventions:** 0% everywhere except APSFailure (8.35%) and HIGGS (9 cells in one row).

## 3. Reviewed decisions after the metadata tiers

**Upstream transformations (C1, C2, C9).**
- **OpenML binarised regression datasets:** house_16H (821 and Grinsztajn 44123), elevators 846, pollen 871 and pol 44122, plus smaller ones already failing other criteria. Excluded automatically from their OpenML note: "Binarized version of the original data set … computing the mean".
- **All 16 Grinsztajn versions are excluded.** Every one is exactly class-balanced (minority 0.500), unlike its original. Specifically:
  - bank-marketing, electricity, covertype, Diabetes130US, jannis and eye_movements derive from excluded originals (categorical predictors removed and/or multi-class targets binarised);
  - MagicTelescope, MiniBooNE, Higgs and Bioresponse are balanced (and partly feature-reduced) copies of originals;
  - california is a binarised regression target;
  - credit is artificially balanced (the original is ≈7% positive);
  - default-of-credit-card-clients lacks x2–x4 (gender, education, marital status);
  - heloc lacks MaxDelqEver and is truncated and balanced.

**Temporal dependence (C10).**
- ozone-level-8hr: daily observations; excluded by the project lead.
- eeg-eye-state: "one continuous EEG measurement … in chronological order".
- numerai28.6: encrypted stock-market data with hidden time periods.

**Concealed provenance (C9).** ChaLearn/4Paradigm AutoML datasets sylvine, madeline, philippine and **ada**. Ada's 48 predictors are 40 binary indicators, 6 discrete and 2 constant (the pattern of upstream categorical encoding), and 92 cells hold an undocumented value 999. **Ada is therefore not eligible as the pilot replacement.**

**Data quality (C10, provisional thresholds: > 10% duplicate rows or > 1% conflicting-label rows).**
- **Excluded:** jm1 (18.1% duplicates, 8.2% conflicting) and kc1 (42.5%, 12.0%); NASA data-quality issues are documented by Shepperd et al. (2013).
- **Kept:** pc3 (7.9%, 0.58%), pc4 (7.8%, 0.21%) and spambase (8.5%, 0.13%).

**Unresolved convention (C4).** MiniBooNE: 468 rows have −999 in all 50 features (457 background, 11 signal), undocumented; dataset rule `unresolved`.

**Versions (C9).** HIGGS 23512 is kept and verified: all 98,049 complete rows occur, permuted, among the first 98,060 rows of the UCI HIGGS file. One row has 9 trailing values missing, consistent with a truncated record; it was initially kept and median-imputed. *(Corrected 2026-12-17: the row is removed by a documented dataset rule instead, as preferred by the project lead; see ADR-008 amendment.)* HIGGS 42769 (1M rows) is excluded.

**Flags resolved with evidence (C10):**
- **Class-sorted files:** MagicTelescope, spambase, qsar-biodeg and wilt are stored sorted by class (runs-test z ≪ 0). Rows are independent, and the random stratified split removes the ordering. wilt consists of segments of one remote-sensing image, so residual spatial dependence cannot be excluded (a limitation).
- **APSFailure:** the challenge's predefined split is not used, and the three large values 999/9999/99999 are single cells.
- **madelon:** the value 999 is the maximum of its documented range.
- **Typing overrides:** qsar-biodeg count descriptors (from the UCI attribute list; the column mapping was verified by the three binary attributes), NASA static-code metrics and madelon integer features.

**Pending verification, now resolved:** the five Grinsztajn-only datasets (california, credit, default-of-credit-card-clients, heloc, pol) all fail the approved provenance criteria and are excluded.

## 4. Data-quality measurements (included datasets)

| data_id | name | duplicate rows % | conflicting-label rows % | runs-test z (target, file order) | median feature lag-1 autocorrelation |
|---|---|---|---|---|---|
| 44 | spambase | 8.50 | 0.13 | −67.8 | 0.10 |
| 1049 | pc4 | 7.82 | 0.21 | 0.9 | 0.02 |
| 1050 | pc3 | 7.93 | 0.58 | 0.4 | 0.01 |
| 1120 | MagicTelescope | 0.60 | 0.00 | −137.9 | 0.02 |
| 1479 | hill-valley | 0.00 | 0.00 | −0.7 | 0.01 |
| 1485 | madelon | 0.00 | 0.00 | −1.1 | 0.01 |
| 1489 | phoneme | 0.17 | 0.00 | −1.2 | 0.01 |
| 1494 | qsar-biodeg | 0.28 | 0.00 | −32.3 | 0.29 |
| 23512 | higgs | 0.03 | 0.00 | 0.3 | 0.00 |
| 40983 | wilt | 0.41 | 0.00 | −46.1 | 0.38 |
| 41138 | APSFailure | 0.00 | 0.00 | −0.6 | 0.00 |

## 5. Pilot

- **Approved:** MagicTelescope (1120, gamma positive) and spambase (44). Configured in `configs/pilot/data.yaml`.
- **Replaced:** ozone-level-8hr, because of its temporal structure.
- **Ada (41156), evaluated as the replacement:** not eligible (section 3).
- **Proposed replacement (awaiting approval): qsar-biodeg (1494).** n = 1,055, d = 41, 33.7% minority, no duplicates or temporal structure, all typing flags resolved from documentation. It complements the two approved datasets: small n (test 211, subset = full test) against MagicTelescope's large n and low d and spambase's medium n and d. Only metadata was used for this choice; no models were trained.
- **Alternative: APSFailure (41138).** Large n, high d (170) and 8% missingness exercise imputation and scale, but only 9 minority instances fall in the explanation subset.

## 6. Limitations and open questions

1. **Benchmark size.** 11 datasets (10 independent units, given the nasa-mdp family) is small for RQ1 generalisability claims. Options: accept and scope claims; widen the candidate pool (e.g. all active binary numeric OpenML datasets, or PMLB), with the same criteria; or relax a criterion (each needs approval).
2. **Duplicate handling.** The 10% / 1% exclusion thresholds were applied provisionally. For the retained datasets with duplicates (spambase, pc3, pc4), identical instances can fall in both training and test partitions, which inflates test performance. Options for the split stage: (a) keep as is and report; (b) group-aware splitting, keeping identical feature vectors in one partition; (c) de-duplicate before splitting. Recommended: (b). To be decided before M3.
3. **Very imbalanced subsets.** APSFailure (9 minority instances in the subset) and wilt (27) cannot support class-specific local analyses within a proportional subset of 500. Options: accept with flags; per-dataset larger N; or exclude from subgroup analyses only.
4. **HIGGS positive class.** HIGGS uses the documented signal class `1` as positive, for consistency with the MagicTelescope decision (signal positive). This deviates from the minority default (`0`); please confirm.
5. **Exact ties** (hill-valley, madelon) use the lexicographic rule; the label meanings (hill-valley `1` = hill; madelon `2` = +1) are arbitrary but fixed.
6. **Residual risks:** spatial dependence in wilt; undetectable undocumented sentinels in other datasets; the NASA family's shared schema.
