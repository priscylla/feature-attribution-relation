# ADR-016: Scientific visualisation and nested explanation-subset size evaluation (M8)

- Status: Accepted (2026-12-20)
- Decided by: the project lead, approving [proposals/m8-visualization-and-subset-size.md](../proposals/m8-visualization-and-subset-size.md) with revisions to D6 and D7
- Scope: the three pilot datasets and the frozen SAP v2.0

## Context

M8 adds two things:
- basic scientific figures of the existing analyses;
- a description of how stable the estimates are when computed from fewer of the instances already attributed.

N = 500 (ADR-003), the frozen SAP v2.0, the hypotheses and the estimands are unchanged.

## Decision

### Subset-size evaluation

**Framing.** This is **conditional subsampling stability relative to the existing evaluation subset**.
- It is not population-level precision.
- It cannot show that N = 500 is sufficient.
- The results are descriptive and never change N, the eligibility rules or the SAP.

**D1, sizes.** {50, 100, 200, 300, 400, 500}, capped at n_eval = min(n_test, 500) and deduplicated; n_eval is the endpoint.

**D2, replicates.**
- B = 200 random replicates. Each is one class-stratified ordering of the evaluation-subset IDs (`stratified_order`), with nested prefixes across sizes.
- Replicate b = 0 is the canonical `eval_order.parquet` prefix sequence. It is **kept separate** and never enters the replicate summaries.
- **Seed.** A dedicated subsampling seed (`SubsetSizeConfig.seed`, independent of training, attribution and bootstrap seeds) is derived as `derive_seed(seed, "subset-size", eval_set_id, b)`.
- **Shared samples.** Identical `eval_set_id` and b give identical sampled IDs across every comparable run (both models, all seeds), and across methods, metrics and checkpoints.

**D3, reference.** The deterministic n_eval estimate.
- The n_eval endpoint **must reproduce the existing analysis exactly**: estimates, eligibility decisions and undefined cases (statuses). This is verified on every per-run artifact, and a mismatch is an error.
- No estimate is computed at n > n_eval.
- Structural convergence (the overlap fraction n / n_eval) is reported next to every stability summary.

**D4, estimands.**
- **Target:** logit only.
- **Model and metrics:** MLP with FA@3 is primary; SA@3, RA@3 and SRA@3 are secondary; logistic regression is exploratory and labelled.
- **Global:**
  - complete-case model-state agreement (≥ 30 eligible instances) at the 30 checkpoints;
  - the H1-type r_S with full-test ROC-AUC over the 29 post-initialisation checkpoints (≥ 10);
  - as a sensitivity, the same r_S with explanation-subset ROC-AUC recomputed on the subsample.
- **Local, primary checkpoint:**
  - H3a and H3b-type class-size-weighted within-class r_S (≥ 10 per class);
  - correct-versus-incorrect eligibility counts per class (≥ 30 and ≥ 30).
- **No inference.**

**D5, tolerances.** None: continuous reporting only.

**D6, near-zero references.**
- Signed **and** absolute deviations are reported for every defined estimate.
- No relative errors are used.
- |θ_ref| < 0.05 is **only a descriptive flag**, meaning sign agreement may be uninformative.
- The sign-agreement values are preserved.
- The flag is never used for exclusion or for any decision.

**Every stability summary carries:**
- the number of defined random replicates and their share;
- eligibility (eligible instances per state, per-class counts);
- the overlap fraction;
- the canonical replicate's deviation, kept separate.

### Figures

**D7, main paper** (provisional; pilot previews only):

| # | Figure |
|---|---|
| M1 | Family-level H1 forest plot |
| M2 | ROC-AUC and FA@3 training trajectories |
| M3 | RQ2 training-progression robustness: early and late regimes, first differences, partial r_S on step (with the overall H1 and initialisation included as references) |
| M4 | RQ3: local FA@3 against confidence \|z\| and signed margin (2y − 1)z, stratified by true class |

**Supplementary:**
- **S1:** the 10 × 10 method-pair FA@3 heatmap at the primary checkpoint, family blocks outlined (as originally proposed);
- the subset-size stability curves;
- the SAP §9.4 sensitivity panel;
- the probability-target sensitivity analysis;
- heterogeneity.

**Engineering diagnostics** stay in validation reports only.

**Outcome-independent selection of illustrative runs and datasets** (M2, M4; fixed before any figure is drawn):
- **Datasets:** every dataset when there are at most 6. Otherwise, the datasets at the 0th, 25th, 50th, 75th and 100th percentiles of the input dimension d, with ties broken by `dataset_key`. This uses dataset characteristics only, never estimates.
- **Runs:** every seed of the primary model is drawn as a thin line. The seed `min(seeds)` is the highlighted illustrative run. Seeds are exchangeable and assigned before training, so this choice is independent of outcomes.
- No figure selects runs, datasets or panels by estimate, sign or significance.

**SAP fidelity:**
- **RQ labels:** RQ1, global (H1); RQ2, training progression only, because E2–E6 are not implemented; RQ3, local (H3a, H3b, S4).
- **Checkpoints:** 30, with 29 for H1.
- **Probability target:** only its existing sensitivity analysis.
- **Sensitivities:** labelled "SAP §9.4 sensitivity".
- **Pilot status:** no significance wording unless a hypothesis is reportable as confirmatory. Untestable hypotheses (fewer than 6 families) are labelled as such. Every pilot figure is labelled "pilot: implementation validation, not inferential".
- **Partial analyses** carry a PARTIAL watermark.

**D8, library and export.**
- matplotlib only, declared as a dependency;
- a versioned style;
- the Okabe–Ito palette;
- embedded TrueType (Type 42) fonts;
- ICML widths;
- PDF without timestamps, plus 300-dpi PNG;
- byte-reproducible exports, tested.

**D9, packaging.** A content-addressed `figures` stage, identified by the analysis ID, the subset-size artifacts, and the figure-specification, style and matplotlib versions. Each figure has a source-data CSV and provenance; the source data are verified against the analysis tables. Stage `subset_size` holds one artifact per (run, logit), with parents its per-run analysis, evaluation and eval set. Both stages run under the M7 runner.

**D10, scope.** The pilot now; the benchmark only within a separately authorised run.

## Consequences

- No new attribution, agreement, training or evaluation is computed. M8 reads the existing artifacts.
- New configuration sections (`subset_size`, `figures`) have defaults and do not alter any existing identity.
- Pilot outputs are implementation validation and description only.

## Implementation and pilot outcomes (addendum, 2026-12-20)

**Code.** `6ff6f83`.
- **Modules:** `farel.analysis.subset_size` (stage `subset_size` v1) and `farel.figures` (style, builders, stage `figures` v1, figure-specification and style version 1).
- **Configuration:** sections `subset_size` and `figures`.
- **Runner:** both stages run under the M7 runner.
- **Dependency:** matplotlib 3.11.2 declared.

**Routine choices made during implementation:**
- percentile positions in the dataset-selection rule are rounded half up, explicitly (Python's `round()` rounds halves to even);
- the M4 bins are class-specific quintiles within each run;
- the S1 "mean over families" panel follows the SAP aggregation chain (run → dataset → family);
- the overlap fraction is shown in S2's x tick labels.

**Pilot outcomes** ([m8-pilot.md](../pilot/m8-pilot.md); validation only):
- **Endpoint:** exact in all 18 artifacts (520,992 values).
- **Figure sources:** all verified (3,870 values).
- **Reproducibility:** the 19 artifacts are byte-identical across fresh stores, worker counts and orders.
- **Eligibility:** every pilot estimate is defined at every n ≥ 50. Correctness eligibility is rare at subsample sizes.
- **Near-zero flag:** one spambase run, flagged descriptively.
- **Cost:** 168 CPU-s for the subset-size stage, 5 s for figures.
