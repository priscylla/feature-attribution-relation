# Dataset inventory review (2026-12-17)

> **Superseded** by [benchmark-v1.md](benchmark-v1.md) and ADR-008; the final benchmark is [benchmark-v5](benchmark-v5.md). This is the pre-approval proposal; it is kept unchanged for the record.

**Status: proposal for review. The benchmark is *not* final.** Once the criteria and the selection are approved, a separate benchmark manifest will list the exact datasets and versions.

Snapshot files (in this folder):

- `inventory-2026-12-17.csv`: one row per candidate dataset. Columns:
  - identifiers, version, OpenML status, target;
  - source collections and task IDs (with task status);
  - size, class counts, minority fraction;
  - predictor counts by type, missingness;
  - eligibility, the tier where the candidate was first excluded, all exclusion reasons, dataset-rule flags, related-dataset group.
- `inventory-2026-12-17.related-pairs.csv`: every detected related pair with the rule(s) that matched.
- `inventory-2026-12-17.provenance.json`: generation time (2026-12-17T04:09:14Z), code commit `7112bae` (clean tree), discovery config, dataset-rules version, suite metadata, TabZilla commit and file hash, package versions.

Regenerate with `uv run farel data inventory --config configs/datasets/discovery.yaml`.

## 1. Sources

| Collection | Version information | References | Candidates passing tiers 1–2 |
|---|---|---|---|
| OpenML-CC18 (suite 99) | active, created 2019-02-21, 72 tasks | 72 | 19 |
| Grinsztajn numerical classification (suite 337) | **in_preparation**, created 2023-01-16, 16 tasks | 16 | 16 |
| AMLB all classification (suite 271) | **in_preparation**, created 2020-11-19, 71 tasks | 71 | 21 |
| TabZilla | GitHub `naszilla/tabzilla` @ `dd2f32c`, 177 task IDs | 177 | 43 |

- Suites 337 and 271 are still *in_preparation* on OpenML, so their contents can change. This snapshot pins the task membership observed today.
- The four collections give 336 references to **210 unique datasets**; 94 datasets appear in more than one collection.

**TabZilla, 177 entries vs 176 datasets: resolved.**
- All 177 task IDs resolve on OpenML. Eight of them point to tasks that are deactivated or still in preparation: 2068, 2867, 3567, 3889, 3896, 3952, 145793 and 146206.
- Tasks **10101 and 145836 both use dataset 1464** (blood-transfusion-service-center).
- So the 177 task entries correspond to exactly **176 unique datasets**, matching the paper. All 177 entries are kept.
- The eight datasets behind the deactivated tasks are themselves deactivated on OpenML; they are excluded by the dataset-status rule, not removed by hand.

## 2. Screening funnel (metadata only: tiers 1–2 plus dataset rules)

| Stage | Excluded | Remaining |
|---|---|---|
| Candidates (unique datasets) | – | 210 |
| Tier 1: dataset status, task type | 8 (`status_not_allowed`: deactivated) | 202 |
| Tier 2: feature metadata, i.e. binary target and predictor types | 137 | 65 |
| Dataset rules (ADR-007) | 1 (diabetes, `unresolved_missing_value_convention`) | 64 |
| Tier 3: downloaded data | not yet run on the full pool | 64 |

Exclusion reasons (a dataset can have several): not a binary target 92; categorical predictors 85; deactivated 8; unresolved missing-value convention 1.

## 3. The 64 candidates passing metadata checks

`n` = instances, `d` = predictors, `min` = minority-class fraction, `group` = related-dataset group (see section 4).

| data_id | name | v | collections | n | d | min | group |
|---|---|---|---|---|---|---|---|
| 782 | rabe_266 | 2 | TZ | 120 | 2 | 0.48 | |
| 736 | visualizing_environmental | 2 | TZ | 111 | 3 | 0.48 | |
| 885 | transplant | 2 | TZ | 131 | 3 | 0.37 | |
| 1502 | skin-segmentation | 1 | TZ | 245,057 | 3 | 0.21 | |
| 1464 | blood-transfusion-service-center | 1 | AMLB, CC18, TZ | 748 | 4 | 0.24 | |
| 1462 | banknote-authentication | 1 | CC18, TZ | 1,372 | 4 | 0.44 | |
| 754 | fri_c0_100_5 | 2 | TZ | 100 | 5 | 0.46 | dup-020 |
| 916 | fri_c3_100_5 | 2 | TZ | 100 | 5 | 0.44 | dup-020 |
| 871 | pollen | 2 | TZ | 3,848 | 5 | 0.50 | |
| 40983 | wilt | 2 | AMLB, CC18, TZ | 4,839 | 5 | 0.05 | |
| 1489 | phoneme | 1 | AMLB, CC18, TZ | 5,404 | 5 | 0.29 | |
| 44126 | bank-marketing | 8 | GR | 10,578 | 7 | 0.50 | dup-006 |
| 44120 | electricity | 12 | GR | 38,474 | 7 | 0.50 | dup-007 |
| 45022 | Diabetes130US | 2 | GR | 71,090 | 7 | 0.50 | dup-018 |
| 45028 | california | 7 | GR | 20,634 | 8 | 0.50 | |
| 1473 | fertility | 1 | TZ | 100 | 9 | 0.12 | |
| 15 | breast-w | 1 | CC18, TZ | 699 | 9 | 0.34 | |
| 44125 | MagicTelescope | 7 | GR | 13,376 | 10 | 0.50 | dup-005 |
| 44089 | credit | 2 | GR | 16,714 | 10 | 0.50 | |
| 1120 | MagicTelescope | 1 | TZ | 19,020 | 10 | 0.35 | dup-005 |
| 44121 | covertype | 12 | GR | 566,602 | 10 | 0.50 | dup-008 |
| 1471 | eeg-eye-state | 1 | TZ | 14,980 | 14 | 0.45 | |
| 44123 | house_16H | 10 | GR | 13,488 | 16 | 0.50 | dup-017 |
| 821 | house_16H | 2 | TZ | 22,784 | 16 | 0.30 | dup-017 |
| 40994 | climate-model-simulation-crashes | 4 | CC18, TZ | 540 | 18 | 0.09 | |
| 846 | elevators | 2 | TZ | 16,599 | 18 | 0.31 | |
| 41146 | sylvine | 1 | AMLB, TZ | 5,124 | 20 | 0.50 | |
| 44130 | eye_movements | 7 | GR | 7,608 | 20 | 0.50 | dup-001 |
| 45020 | default-of-credit-card-clients | 3 | GR | 13,272 | 20 | 0.50 | |
| 1063 | kc2 | 1 | CC18, TZ | 522 | 21 | 0.20 | dup-002 |
| 1068 | pc1 | 1 | CC18, TZ | 1,109 | 21 | 0.07 | dup-002 |
| 1067 | kc1 | 1 | AMLB, CC18, TZ | 2,109 | 21 | 0.15 | dup-002 |
| 1053 | jm1 | 1 | CC18, TZ | 10,885 | 21 | 0.19 | dup-002 |
| 23517 | numerai28.6 | 2 | AMLB, CC18, TZ | 96,320 | 21 | 0.49 | |
| 45026 | heloc | 2 | GR | 10,000 | 22 | 0.50 | |
| 44129 | Higgs | 7 | GR | 940,160 | 24 | 0.50 | dup-010 |
| 44122 | pol | 10 | GR | 10,082 | 26 | 0.50 | |
| 23512 | higgs | 2 | TZ | 98,050 | 28 | 0.47 | dup-010 |
| 42769 | Higgs | 3 | AMLB | 1,000,000 | 28 | 0.47 | dup-010 |
| 1510 | wdbc | 1 | CC18, TZ | 569 | 30 | 0.37 | |
| 59 | ionosphere | 1 | TZ | 351 | 34 | 0.36 | |
| 40900 | Satellite | 1 | AMLB, TZ | 5,100 | 36 | 0.01 | |
| 1049 | pc4 | 1 | AMLB, CC18, TZ | 1,458 | 37 | 0.12 | dup-002 |
| 1050 | pc3 | 1 | CC18, TZ | 1,563 | 37 | 0.10 | dup-002 |
| 1494 | qsar-biodeg | 1 | AMLB, CC18, TZ | 1,055 | 41 | 0.34 | |
| 41156 | ada | 1 | AMLB | 4,147 | 48 | 0.25 | |
| 44128 | MiniBooNE | 6 | GR | 72,998 | 50 | 0.50 | dup-013 |
| 41150 | MiniBooNE | 1 | AMLB, TZ | 130,064 | 50 | 0.28 | dup-013 |
| 45021 | jannis | 9 | GR | 57,580 | 54 | 0.50 | dup-014 |
| 44 | spambase | 1 | CC18, TZ | 4,601 | 57 | 0.39 | |
| 40 | sonar | 1 | TZ | 208 | 60 | 0.47 | |
| 1487 | ozone-level-8hr | 1 | AMLB, CC18, TZ | 2,534 | 72 | 0.06 | |
| 1479 | hill-valley | 1 | TZ | 1,212 | 100 | 0.50 | |
| 41138 | APSFailure | 1 | AMLB, TZ | 76,000 | 170 | 0.02 | |
| 41144 | madeline | 1 | AMLB | 3,140 | 259 | 0.50 | |
| 41145 | philippine | 1 | AMLB, TZ | 5,832 | 308 | 0.50 | |
| 45019 | Bioresponse | 3 | GR | 3,434 | 419 | 0.50 | dup-015 |
| 1485 | madelon | 1 | CC18, TZ | 2,600 | 500 | 0.50 | |
| 41158 | gina | 1 | AMLB | 3,153 | 970 | 0.49 | |
| 1038 | gina_agnostic | 1 | TZ | 3,468 | 970 | 0.49 | |
| 4134 | Bioresponse | 1 | AMLB, CC18, TZ | 3,751 | 1,776 | 0.46 | dup-015 |
| 41159 | guillermo | 1 | AMLB, TZ | 20,000 | 4,296 | 0.40 | |
| 41161 | riccardo | 1 | AMLB, TZ | 20,000 | 4,296 | 0.25 | |
| 41157 | arcene | 2 | AMLB | 100 | 10,000 | 0.44 | |

Collections: CC18 = OpenML-CC18, AMLB = AutoML Benchmark, TZ = TabZilla, GR = Grinsztajn.

## 4. Related datasets: findings and proposed policy

Detected groups are reported, not resolved automatically (ADR-004).

**A. Grinsztajn versions derived from datasets we exclude.** Each original fails our criteria, and the Grinsztajn version became eligible only after upstream changes: categorical predictors removed and/or a multi-class target binarised.

| Grinsztajn version | Original and why it is excluded |
|---|---|
| bank-marketing 44126 (7 of 16 predictors) | 1461: 9 categorical predictors |
| electricity 44120 | 151: 1 categorical predictor |
| covertype 44121 (10 of 54) | 1596: 7 classes, 44 categorical |
| Diabetes130US 45022 (7 of 49) | 4541: 3 classes, 36 categorical |
| jannis 45021 | 41168: 4 classes, so the Grinsztajn version is binarised |
| eye_movements 44130 (20 of 27) | 1044: 3 classes, 3 categorical |

**Proposal: exclude all six.** Including them would contradict ADR-002 (no dropping of categorical features) and the decision not to binarise multi-class targets, merely because the change happened upstream.

**B. Grinsztajn class-balanced and truncated copies of eligible originals.**

| Group | Grinsztajn copy | Original |
|---|---|---|
| MagicTelescope (dup-005) | 44125 | 1120 |
| house_16H (dup-017) | 44123 | 821 |
| MiniBooNE (dup-013) | 44128 | 41150 |
| Higgs (dup-010) | 44129 | 23512, 42769 |
| Bioresponse (dup-015) | 45019 (419 predictors, features removed) | 4134 (1,776 predictors) |

**Proposal: use the unmodified original,** because artificial class balancing changes the class distributions that our local analyses (confidence, correctness) depend on.

**C. Grinsztajn-only datasets: provenance to verify before inclusion.** california 45028, credit 44089, default-of-credit-card-clients 45020, heloc 45026, pol 44122. All are exactly balanced (minority 0.50), which suggests subsampling. Some may come from regression targets binarised at a threshold (e.g. california housing), or from originals with categorical variables (e.g. default-of-credit-card-clients). **Proposal:** verify each against the Grinsztajn et al. preprocessing description and apply rules A and B. Until then, treat them as *pending verification*.

**D. Several versions of the same data.** Higgs has three versions: 23512 (98,050 rows), 42769 (1,000,000 rows) and 44129 (the Grinsztajn copy). **Proposal:** keep one version per group. The choice interacts with the still-open policy on very large datasets; see criterion C5.

**E. Related families (not duplicates): the NASA software-defect data** kc1, kc2, pc1, pc3, pc4, jm1 (dup-002). These are different software projects sharing one metric schema, partly overlapping in features. **Proposal:** keep them as separate datasets, but record a `family` identifier so that statistical analyses can treat them as clustered (e.g. a random effect), and report a sensitivity analysis that keeps one per family.

**F. Detection limits.** Name-based rules are skipped for placeholder feature names (V1, V2, …), which otherwise produced false groups (banknote, blood-transfusion and phoneme were grouped together). As a result, some probable relations are not detected automatically:
- gina 41158 vs gina_agnostic 1038 (both 970 predictors);
- sylvine 41146 vs sylva_agnostic 1036 (deactivated).

**Proposal:** before the benchmark is finalised, run tier 3 (data fingerprints and typing) on every remaining candidate, and review such pairs manually.

## 5. Proposed inclusion and exclusion criteria (for approval)

| # | Criterion | Rationale |
|---|---|---|
| C1 | Native binary target. No binarisation by us, and no use of versions binarised upstream (rule 4A). | Binarised tasks are derived tasks; class meaning becomes arbitrary. |
| C2 | Numeric predictors only (ADR-002), including excluding versions whose categorical features were removed upstream (rule 4A). | Avoid encoding effects on attributions. |
| C3 | Dataset status `active` on OpenML. | Deactivated datasets were usually superseded or found faulty. |
| C4 | No unresolved data convention (ADR-007). | Undocumented sentinels distort models and attributions. |
| C5 | n ≥ 1,000. **Large datasets are kept;** a cap on training rows is a design decision to be taken with the training protocol (M3). | Test partition ≥ 200 gives stable AUC; very large n raises compute, not validity, concerns. |
| C6 | Expected test-set minority count ≥ 30 (minority class ≥ 150 instances). | Matches the minority-insufficient flag of the explanation subset (ADR-003). |
| C7 | 5 ≤ d ≤ 500 predictors. | With d < 5, top-k agreement metrics are nearly degenerate; the cost of perturbation methods (KernelSHAP, LIME, Occlusion) grows with d, and d in the thousands is a different explanation regime. |
| C8 | Predictor missing rate ≤ 20%. | Heavy imputation would dominate attributions. (Not binding today: the maximum is 8.3%, APSFailure.) |
| C9 | One version per related group, preferring the unmodified original (rules 4B, 4D); families kept and clustered (rule 4E). | Avoid inflating the number of independent tasks. |
| C10 | Tier 3 passed: data typing with flags resolved by documented overrides, and fingerprints checked. | Confirms metadata on the actual data. |

**Sensitivity: number of datasets retained.** Counts are after metadata checks; rule 4A is applied in the last two rows.

| Scenario | Datasets | Independent groups |
|---|---|---|
| Metadata checks only | 64 | 52 |
| n ≥ 500, d ≥ 5, d ≤ 500, test minority ≥ 30 | 43 | 35 |
| n ≥ 1,000, d ≥ 5, d ≤ 500, test minority ≥ 30 | 41 | 33 |
| n ≥ 500, d ≥ 10, d ≤ 500, test minority ≥ 30 | 35 | 27 |
| n ≥ 1,000, 10 ≤ d ≤ 100, missing ≤ 5%, test minority ≥ 30 | 29 | 21 |
| Recommended (C1–C9: n ≥ 1,000, 5 ≤ d ≤ 500, test minority ≥ 30, rule 4A) | 35 | 27 |
| Recommended, and the five 4C datasets left out until verified | 30 | 22 |

Under the recommended criteria, keeping one version per group but the NASA family members separately gives **30 datasets (25 if the 4C datasets are left out)**, before tier-3 checks.

**Not proposed as criteria:** thresholds based on model performance or attribution agreement. Selection must not depend on the outcome being studied.

## 6. Pilot proposal (metadata-only selection)

The pilot needs three eligible numeric binary datasets with at least 10 features, complementary in size, dimensionality, class balance and (proxy) difficulty, with at least one test set above 500 instances.

- **Not used for selection:** no model was trained, and no performance or agreement results were used.
- **Difficulty** is described only through proxies (n/d ratio, imbalance, dimensionality).
- **Confirmation:** each candidate was confirmed with tier-3 typing on downloaded data.

| | MagicTelescope (1120) | spambase (44) | ozone-level-8hr (1487) |
|---|---|---|---|
| Collections | TabZilla (group with Grinsztajn copy 44125; original used) | CC18, TabZilla | CC18, AMLB, TabZilla |
| n | 19,020 | 4,601 | 2,534 |
| d (types) | 10 (continuous) | 57 (55 continuous, 2 discrete) | 72 (continuous) |
| Positive class (minority rule) | `h`, hadron (35.2%) | `1`, spam (39.4%) | `2`, presumably the ozone day (6.3%) |
| Expected test size, minority | ≈ 3,804, ≈ 1,338 | ≈ 920, ≈ 363 | ≈ 507, ≈ 32 |
| n/d (difficulty proxy) | 1,902 | 81 | 35 |
| Missing | 0% | 0% | 0% |
| Tier 3 | eligible | eligible | eligible |

- **Complementarity:** large-n/low-d, medium-n/medium-d, and small-n/high-d with strong imbalance.
- **Test sets:** all three test sets exceed 500 instances, so the nested explanation-sampling strategy can be evaluated on each. Only MagicTelescope and spambase leave much more than 500 instances to subsample from.
- **ozone-level-8hr:** its expected test minority (≈ 32) is barely above the flag threshold of 30. It therefore also exercises the minority diagnostics, but it will give a thin minority class for local analyses.
- **Alternative:** qsar-biodeg (1494; n = 1,055, d = 41, 34% minority) is *pending review*. Nine integer-valued features with placeholder names (V4, V19, V20, V21, V26, V32, V35, V38, V40) are flagged as possible integer-coded categoricals. They are probably molecular atom counts, but this needs a documented override before it can replace one of the above.
- **Point to confirm:** MagicTelescope has no documented positive-class convention in its description. The default minority rule makes `h` (hadron, background) the positive class, while the physics convention treats `g` (gamma, signal) as signal. This changes only the sign convention of positive-class attributions, not AUC or agreement magnitudes.

## 7. Decisions requested

1. Approve, modify or reject criteria C1–C10, in particular the thresholds in C5–C7.
2. Approve the related-dataset policies 4A–4E, and the verification step for the five Grinsztajn-only datasets (4C).
3. Choose the Higgs version and the policy for very large datasets (with M3).
4. Approve the pilot datasets (or swap one for qsar-biodeg after a documented override), and confirm the positive class for MagicTelescope.
5. After approval: run tier 3 on all remaining candidates, then commit the benchmark manifest.
