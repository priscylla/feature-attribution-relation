# M8 pilot: subset-size stability and scientific figures (2026-12-20)

**Purpose.** This report validates the M8 implementation ([ADR-016](../decisions/016-visualization-and-subset-size.md)) on the three pilot datasets.

**Status: pilot description and implementation validation only. These are not inferential findings.**
- With 3 dataset families, every family-level test remains untestable (SAP: at least 6).
- Nothing here changes N = 500, the SAP, the hypotheses or the estimands.
- No attribution, agreement, training or evaluation was recomputed.

**Provenance:**
- code `6ff6f83` (clean tree), with the analysis `analysis-ccdff822765f` (v5);
- 18 `subset_size` artifacts and `figures-666124d455c1`;
- outputs and previews in `reports/generated/m8-pilot/` (not versioned).

## 1. Subset-size evaluation: what it measures

It measures **conditional subsampling stability relative to the existing evaluation subset**: how estimates move when computed from n of the n_eval instances already attributed.
- MagicTelescope and spambase have n_eval = 500; qsar-biodeg has 211 (its full test set).
- It is **not** population-level precision.
- It cannot show that N = 500 is sufficient.

**Sizes.** {50, 100, 200, 300, 400, 500}, capped and deduplicated: qsar uses {50, 100, 200, 211}.

**Replicates.** 200 random replicates: one class-stratified ordering each, with nested prefixes.
- **Seed:** dedicated (`subset_size.seed = 20261220`).
- **Shared IDs:** identical for the MLP and logistic runs of a dataset, verified byte for byte.
- **Canonical prefix** (b = 0): reported separately and excluded from every summary.

## 2. Exact endpoint reproduction

**Result.** In all 18 artifacts, the n = n_eval endpoint reproduces the existing analysis **exactly**: 520,992 values checked.

**Values compared,** for SA@3, RA@3, SRA@3 and FA@3, across the canonical and random replicates:
- the state means, eligible counts and statuses at every checkpoint;
- the H1 estimates (full-test and subset ROC-AUC);
- the H3a and H3b class-weighted estimates;
- the correctness counts and class coverage.

**Enforcement:**
- any mismatch is an error;
- a test shows that a 1e-12 perturbation is detected.

## 3. Pilot stability summaries (MLP, FA@3; medians over the three seeds' per-run summaries)

Deviation Δ = θ_b(n) − θ_ref over the 200 random replicates. All estimates are defined at every n (defined share 1.0), so no undefined replicates occur in the pilot. The full table is in `reports/generated/m8-pilot/subset_summary.txt`.

| Dataset | Estimand | n = 50: Δ 5–95% (overlap 0.10 / 0.24) | n = 200 | n = 400 |
|---|---|---|---|---|
| MagicTelescope | FA@3 state mean (primary checkpoint) | −0.021 to 0.022 | −0.010 to 0.010 | −0.004 to 0.004 |
| MagicTelescope | H1-type r (full-test AUC) | −0.16 to 0.18 | −0.05 to 0.07 | −0.03 to 0.04 |
| MagicTelescope | H3a-type r | −0.23 to 0.19 | −0.09 to 0.09 | −0.03 to 0.04 |
| qsar-biodeg | H1-type r | −0.20 to 0.10 | −0.03 to 0.03 (overlap 0.95) | – |
| qsar-biodeg | H3a-type r | −0.19 to 0.18 | −0.03 to 0.03 (overlap 0.95) | – |
| spambase | H1-type r | −0.24 to 0.24 | −0.09 to 0.09 | −0.04 to 0.04 |
| spambase | H3a-type r | −0.23 to 0.19 | −0.09 to 0.08 | −0.03 to 0.03 |

**Structural convergence.** The deviations shrink as the overlap n / n_eval grows, partly **by construction**.
- For qsar, n = 200 already shares 95% of the reference instances.
- Only the small-n behaviour reflects empirical stability, and even that is conditional on the existing subset.

**H1 with subset ROC-AUC** (sensitivity) varies much more, because the performance series itself is recomputed on the subsample. For example, MagicTelescope at n = 50 ranges from −0.26 to 0.52.

**Near-zero references** (|θ_ref| < 0.05; a descriptive flag only):
- one spambase MLP run, for H3a and H3b;
- its sign agreement is preserved and reported (0.50–0.77), never used to exclude.

**Correctness eligibility** (≥ 30 and ≥ 30 per class) rarely holds at subsample sizes:
- MLP MagicTelescope reaches `negative_only` from n = 300 to 400;
- qsar and spambase are `neither` at every n, as at N = 500.

## 4. Figures

Previews are in `reports/generated/m8-pilot/figures/`, as PDF, PNG and source-data CSV for each figure.

| Tier | Figure | Values verified |
|---|---|---|
| Main | M1 family-level H1 forest | 28 |
| Main | M2 ROC-AUC and FA@3 trajectories | 810 |
| Main | M3 RQ2 training progression (overall, initialisation included, first differences, early, late, partial on step) | 138 |
| Main | M4 RQ3: FA@3 against \|z\| and (2y − 1)z by true class | 576 |
| Supplementary | S1 10 × 10 method-pair FA@3 heatmap (per dataset; run → dataset → family → mean) | 405 |
| Supplementary | S2 subset-size stability | 1,536 |
| Supplementary | S3 SAP §9.4 sensitivity of H1 | 89 |
| Supplementary | S4 probability-target sensitivity | 288 |

**Verification.** Every plotted value is checked against tables re-read from the store: the analysis, the evaluations and the subset-size artifacts. That is 3,870 values in total. Test runs show that a single altered value is detected.

**Selection, fixed before drawing:**
- **Datasets:** all, ordered by d. With more than 6 datasets, the 0/25/50/75/100th percentiles of d, rounding positions half up.
- **Runs:** every MLP seed is drawn, with seed min(seeds) highlighted.
- Nothing is selected by estimate.

**Labelling:**
- every figure carries "pilot: implementation validation, not inferential", the analysis ID and the SAP version;
- untestable family-level results are labelled as such, with no bootstrap intervals below 6 families;
- RQ2 is described as training progression only;
- the probability target appears only as its SAP sensitivity analysis.

## 5. Reproducibility, caching and cost

**Reproducibility.** All 19 M8 artifacts (18 subset-size and 1 figures) are **byte-identical** in the main store and in two fresh stores: one with 1 worker in canonical order, one with 3 workers in random order. PDF and PNG exports are byte-reproducible (tested).

**Caching.** A rerun creates nothing.

**Cost:**

| Stage | CPU time | Peak memory | Storage |
|---|---|---|---|
| `subset_size` (18 artifacts) | 168 s total (≤ 11 s per run) | 0.6 GB per worker | 22 MB |
| `figures` | 5 s | 1.4 GB | 2.3 MB |

- Wall time: 54 s with 4 workers.
- Benchmark estimate (about 190 logit runs): about 0.5 CPU-hour and about 250 MB for subset sizes; figures in minutes.

## 6. Tests

- **Total:** 458 offline tests pass; ruff is clean.
- **New M8 tests (synthetic experiment):**
  - shared and seeded orderings, the canonical order, class-proportional prefixes;
  - exact endpoint reproduction (perturbation detected);
  - summary statistics against replicates;
  - undefined handling (n < 30 instances: defined share 0, reasons kept) and the near-zero flag;
  - the figure manifest and tiers;
  - byte-reproducible export and detection of source tampering;
  - the dataset-selection rule;
  - the M7 runner tests extended to the new stages (workers, order, interruption, shards).

## 7. Limitations

1. **Conditional stability only.** Deviations are relative to the existing subset; the reference endpoint is deterministic, and convergence near n_eval is partly structural.
2. **Three pilot datasets.** No family-level inference. The figures demonstrate the pipeline, not results.
3. **Outcome-independent selection.** The rule for more than 6 datasets is tested on synthetic tables only.
4. **Cosmetic.** In S1 the one-line note sits close to the status line. Fixing it requires a figure-specification version bump, deferred.
5. **Typesetting.** Font metrics follow matplotlib's bundled DejaVu Sans. Matching the venue's typeface is a later choice.

## 8. Corrections after review (2026-12-20)

**Provenance:** code `a589258` (clean); `analysis-d18497a6e25c` (v6); `figures-37b2ef43b04c` (v3). The visual review package is in `reports/generated/m8-review/` (+ ZIP; not versioned).

| Check | Result |
|---|---|
| Pre-existing analysis tables (15) | identical to v5 (`analysis-ccdff822765f`), except the `analysis_id` provenance column |
| Matched local comparison (684 rows: 18 probability-target runs (12 runs × 21 metric specifications, 6 runs × 15) × 2 estimands; all statuses `ok`) | logit-only and probability-only exclusions: 0. Matched estimates equal the original single-target estimates in **684 of 684** rows, and the originals equal the run-level estimates. **No pilot estimate changes.** |
| Figure source verification | 6,069 plotted values verified (M1 34, M2 1,359, M3 174, M4 1,520, S1 859, S2 1,353, S3 119, S4 651), including the M4 quartiles and every derived aggregate and count |
| Synthetic benchmark-scale rendering | all eight figures in both styles; 25,983 values verified on the synthetic tables |
| Fonts | embedded TrueType subsets only (STIXGeneral / DejaVu Sans); no Type 3 |
| Reproducibility | analysis (17 files) and figures (41 files) byte-identical in two fresh stores (1 worker canonical; 3 workers reverse); 32 exports identical across 8 processes |
| Caching | rerun executes 0 tasks; `store verify` clean |
| Tests | 484 offline and 2 network tests pass; ruff clean |
| Cost | analysis v6 and figures: 38 s wall, 1.5 GB peak; subset-size artifacts reused |

**Corrections:**
- **S1:** the footnote spacing is fixed, and the "mean over families" panel now covers every family.
- **S4:** three panels using the matched estimates.
- **M4:** class labels are now integers.

## 9. Visualisation and reporting revision after the visual review (2026-12-20)

**Provenance:**
- code `304b5c4`;
- `figures-52b6a426b80c` (figures stage 5, spec 5, style 4);
- analysis `analysis-d18497a6e25c` (unchanged; every other stage cached);
- review package: `reports/generated/m8-review/` plus `m8-review.zip` (not versioned).

The v3 package is kept as `m8-review-v3`.

| Check | Result |
|---|---|
| Scientific estimates | Analysis artifact unchanged. Every figure source CSV is identical to v3 on all shared columns, apart from renamed display labels. New columns are counts only: M1 `n_checkpoints`; S3 defined/eligible/planned families; S4 `step`, `coincides`. |
| Source verification | 7,875 pilot values verified (M1 43, M2 1,359, M3 174, M4 1,520 per layout, S1 859, S2 1,353, S3 180, S4 867); 32,623 on the synthetic benchmark-scale tables |
| Dimensions | Pilot publication sizes, in inches: M1 3.25 × 2.31; M2 6.75 × 3.90; M3 3.25 × 3.77; M4 A 6.75 × 4.85; M4 B 6.75 × 4.00; S1 6.75 × 6.05; S2 6.75 × 4.80; S3 6.75 × 4.25; S4 6.75 × 3.10. Benchmark-scale maximum is 6.75 × 7.45 (M4 A; S2 7.30; S1 split into 6.05 + 3.30). All are within 6.75 × 8. |
| Layout audit (every publication page, pilot and synthetic) | Minimum type 7.0 pt. No text outside the figure, no overlapping text, no text below a 4.5:1 contrast ratio. |
| S3 family coverage (pilot) | FA@3 and FA@5: 3 defined / 3 eligible / 3 planned. FA@10: 2 / 2 / 3 (MagicTelescope, d = 10, is k-ineligible). |
| Coinciding checkpoints (pilot) | M2: qsar-biodeg's primary, minimum-loss and maximum-ROC-AUC checkpoints coincide; MagicTelescope's minimum-loss and maximum-ROC-AUC coincide; spambase's primary and minimum-loss coincide. S4: 39 of 72 global comparisons are at coinciding checkpoints. |
| M4 x axis | Median share of the axis width spanned by the central 80% of bin medians. Pilot: 0.46 / 0.47 (linear) against 0.64 / 0.61 (symlog), for \|z\| / (2y−1)z. Synthetic: 0.52 / 0.45 against 0.73 / 0.73. |
| Fonts | 52 PDFs, TrueType subsets only, no Type 3. Publication: STIXGeneral only. Development: DejaVu Sans only. |
| Reproducibility | The figures artifact was rebuilt in two scratch stores in separate processes (one with a different hash seed): all 46 files are byte-identical to the main store. A rerun executes 0 tasks; `store verify` passes all 1,672 artifacts. |
| Tests | 494 offline and 2 network tests pass; ruff clean. New tests cover: dimensions at 1, 3 and 6 panels and at benchmark scale; an audit that detects each fault; dynamic S3 coverage (including planned families from the completeness record); benchmark-v6 top-k eligibility against SAP §3.1; one verified source shared by both M4 layouts and both scales; representation of coinciding checkpoints. |
| Cost | Figures stage: 13 s, 1.5 GB peak |

**Remaining limitations:**
1. The audit covers text only. Overlap between annotations and data markers, such as the S4 count text, was checked visually.
2. The captions in the manifest are drafts. The 1-inch caption allowance holds for captions of up to about 8 lines at 9 pt; the S2 and M4 captions are near that length and should be shortened for the paper.
3. Benchmark-scale checks use synthetic tables, not benchmark results.

## 10. Final decisions and the matched-dataset comparison of k (2026-12-21)

**Provenance:**
- code `1b0e3ac`;
- `analysis-6f4d77e107dc` (analyses v7);
- `figures-dbbde3ba3b84` (figures stage 6);
- package `reports/generated/m8-review/` plus `m8-review.zip` (not versioned; v5 kept as `m8-review-v5`).

| Check | Result |
|---|---|
| Matched population (pilot) | openml-1494 (d = 41) and openml-44 (d = 57) matched: 2 datasets, 2 families. openml-1120 (d = 10) excluded: k = 10 ≥ d = 10. |
| Reference means (MLP, H1, FA, complete case) | Matched: FA@3 0.454696, FA@5 0.527478, FA@10 0.676741, equal to the lead's references. All-eligible, unchanged: 0.212052 (3 families), 0.340213 (3), 0.676741 (2). |
| Independent recomputation (plain pandas, all 12,924 summary rows) | All 10,764 defined matched means equal (maximum difference 0.0); undefined pattern identical |
| Non-defined rows | 1,284 "not computed", where a k has no run-level estimates among the matched datasets: correctness and the available-pairs and flag-excluded local estimands at the maximum-validation-ROC-AUC checkpoint (SAP audit, F1). 876 "undefined" (correct-vs-incorrect below 30/30). No contributing-dataset differences across k in the pilot. |
| Existing estimates | All 16 pre-existing analysis tables identical to v6 apart from `analysis_id`; stage digests identical apart from the version; figure source data identical to figures v5 |
| ST1 | 806 values verified (pilot); 14/19 datasets and 12/15 families at synthetic benchmark scale |
| M4 | Layout B, symlog default and linear alternative; 6.75 × 4.0 in; layout audit clean |
| Reproducibility | Analysis (21 files) and figures (49 files) rebuilt in two cloned stores (worker process; in-process with another hash seed): byte-identical, same IDs. Only the 2 affected tasks ran; a rerun executes 0 tasks; `store verify` passes all 1,674 artifacts. |
| Frozen inputs | SAP SHA-256 `241012b6…` equals the freeze record (last change `b89611b`); benchmark-v6 SHA-256 `3c846400…` equals the pinned value (last change `0e400df`) |
| Tests | 504 offline and 2 network tests pass; ruff clean |
| Cost | Analysis and figures: 62 s, 1.6 GB peak |

## 11. Phase 1 closure corrections (ADR-017, 2026-12-21)

**Provenance:**
- code `e137244`;
- `analysis-ad2f024ebe2e` (analysis_runs v3, analyses v8);
- `figures-e45eec9acc88`;
- package `reports/generated/m8-review/` plus `m8-review.zip`, with `analysis_exports/` (not versioned; v6 kept as `m8-review-v6`).

| Check | Result |
|---|---|
| Unchanged estimates | Every v7 run-level row identical in v8: run estimates 105,306, state-local 188,640, correctness at 0.5 4,952, hypotheses 21, and all other per-state tables. Figure source data, ST1 and subset-size content identical apart from provenance IDs. Matched-k: H1 FA 0.454696 / 0.527478 / 0.676741, unchanged. |
| F1 coverage | 36,288 expected labelled-checkpoint estimands: 26,952 defined, 5,880 undefined (correct-vs-incorrect below 30/30), 3,456 ineligible (k = 10 on MagicTelescope), 0 not applicable, **0 uncomputed** |
| F1, previously uncomputed matched-k rows (1,284) | 1,080 defined, 204 undefined (30/30 rule); none uncomputed |
| F1 changes | 3,756 family-level sensitivity summaries changed, all F1-affected and none confirmatory or secondary. Correctness at maximum validation ROC-AUC 252 and minimum validation loss 84; local available-pairs and flag-excluded at maximum validation ROC-AUC 1,080 + 1,080 and at minimum validation loss 630 + 630. Defined families rose from 1 to 3 in 900; median \|Δ mean\| 0.020 (90th percentile 0.34, maximum 0.93); 499 sign changes. |
| F2 thresholds (336 specifications compared with 0.5, 240 defined at both) | Validation balanced-accuracy threshold: median \|Δ\| 0.012 (maximum 0.25); 44 sign differences; more defined families in 84. Training prior: median \|Δ\| 0.011 (maximum 0.29); 90 sign differences; more defined families in 42. MLP logit FA@3, primary: 0.0173 (0.5), 0.0175 (validation balanced accuracy), 0.0118 (prior), one defined family each. |
| F3 bins | 5,000 per-state bin rows (106 empty, kept); 800 summaries. MLP logit primary confidence: [0.9, 1.0] holds 73.5% of instances raw and 64.1% temperature-scaled; same eligible instances on both scales. |
| Independent validation (SciPy and pandas, evaluation files read directly) | F1 local (available pairs, FA@5, \|z\|): 100 estimates, maximum difference 9e-17. F2 (validation balanced accuracy, SA@3): 100, exact. F3: 2,500 of the 5,000 per-state bin rows (one scale per quantity: confidence raw, p_true temperature-scaled, p1 raw; counts and means) and all 800 aggregated summaries, exact. Extended on 2026-12-21 (P2.0) to all 5,000 per-state rows, both scales of every quantity (counts, defined counts, class composition, means, medians): exact. Matched k: 15,408 defined, exact. |
| F4, F7 | Degenerate-vector report: 4 unit tests plus a CLI integration test (denominators equal the vectors at every grouping). Family eligibility and reasons; MagicTelescope listed for FA@10 as `k_ineligible: k >= d for every dataset`. |
| Reproducibility | All 56 new artifacts (650 files) byte-identical across the main store (1 worker), a clone with 4 workers and a clone in-process with another hash seed. A rerun executes 0 tasks; `store verify` passes all 1,730 artifacts. |
| Frozen inputs | SAP SHA-256 `241012b6…` and benchmark-v6 `3c846400…` unchanged |
| Tests | 542 offline and 2 network tests pass; ruff clean |
| Cost | 56 tasks: 320 s with one worker, 2.4 GB peak |
