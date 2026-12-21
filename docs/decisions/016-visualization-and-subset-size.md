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

## Corrections after review (amendment, 2026-12-20)

The lead approved the subset-size methodology and the figure organisation, and conditionally approved M8 closure. The frozen SAP v2.0, N = 500, the hypotheses, the estimands and the eligibility criteria are unchanged.

Code: `296d8be` (analysis v6, figures v2) and `a589258` (figures v3). Evidence: [m8-pilot.md §8](../pilot/m8-pilot.md).

### Matched probability-target comparison (analysis layer; analyses v6)

**New table.** `target_comparison_local` recomputes the H3a and H3b-type class-weighted estimates of **both** attribution targets on the identical intersection of their complete-case-eligible instances, at the primary checkpoint, per metric.

**Minimums:** at least 30 matched instances, and at least 10 per class (`class_adjusted`).

**Recorded:**
- the eligible count of each target, the matched count and the matched class counts;
- the logit-only and probability-only exclusions;
- the matched statuses;
- the original single-target estimates.

**Usage.** S4 uses the matched estimates. All other tables are unchanged.

**Pilot outcome.** No estimate changes. The two targets' eligible sets coincide at every primary checkpoint, because the degenerate probability vectors occur only at the final checkpoint.

### Figures (stage v3; specification and style v3)

**Statistical computations stay in the analysis layer.**

**Every figure has an independent verifier** that recomputes every plotted quantity from re-read source tables:
- values;
- derived aggregates (S1 dataset, family and overall means);
- the M4 first and third quartiles and bin medians;
- intervals;
- displayed counts;
- labelled checkpoints;
- highlights;
- family notes.

`PLOTTED` lists the drawn columns. A test alters each of them in turn and requires detection.

**Scalability:**
- families and seeds are coloured only when they fit the 8-colour palette, so colours never repeat; otherwise they are drawn neutrally, with a prominent aggregate (M3, S3, S2);
- S4 has three panels (global, H3a, H3b) encoded by model architecture, with an identity line;
- S1's overall panel aggregates every MLP run over all families (run → dataset → family → mean), independently of the illustrative panels, and labels the population it represents.

**Benchmark-scale rendering.** All eight figures are rendered and verified on synthetic tables (19 datasets, 15 families, 5 seeds, both models and targets, missing and undefined estimates, coinciding labelled checkpoints) in `farel.figures.synthetic`. These are clearly labelled synthetic examples.

**Styles:**
- **Development:** kept, with notes and titles.
- **Publication:** STIXGeneral serif, Times-compatible and bundled with matplotlib, hence platform-identical.
  - 8.5 pt labels; 7.5 pt ticks and legends; lines ≥ 0.5 pt;
  - no overall figure titles or in-figure notes (captions are in the manifest; provenance in the manifest and PDF metadata);
  - panel labels kept;
  - the pilot status line kept, and watermarks for partial or synthetic outputs.

**Fonts.** Embedded TrueType (Type 42) subsets, with no Type 3. They are audited by `style.pdf_fonts`, a pdffonts substitute, because poppler is not installed. Type 1 export of TeX Gyre Termes would need a TeX installation (alternatives in the review report).

**Determinism.** Constrained-layout positions could differ in the last bits between processes, which was observed as a rare one-file byte difference. Positions are therefore snapped to a 1e-4 figure-fraction grid and the layout is frozen before export. 32 exports are byte-identical across 8 processes, with a cross-process test.

**Versions.** Superseded artifacts are kept: analyses v5 and figures v1 and v2.

## Amendment 2: visualisation and reporting revision after the visual review (2026-12-20)

### Decision and scope

**The lead's review.** The lead reviewed the v3 package and approved:
- the technical implementation of M8;
- the matched-target correction;
- STIXGeneral as the current publication font.

They asked for a final visualisation and reporting revision.

**Unchanged:** SAP v2.0, benchmark-v6, N = 500, estimands, hypotheses, eligibility rules, numerical results and predetermined selection rules. No upstream artifact was recomputed: the analysis is still `analysis-d18497a6e25c`.

**Records:** code `304b5c4`; artifact `figures-52b6a426b80c` (figures stage 5, spec 5, style 4); evidence in [m8-pilot.md §9](../pilot/m8-pilot.md).

### Layout and typography

**Size.** Publication figures fit the ICML text area (6.75 × 9 in), keeping at least 1 in for the caption: **at most 6.75 × 8 in**.
- Dataset rows shrink when six panels are shown.
- `max_datasets` is capped at 6.
- S1 continues over pages of four panels.

**Type.**
- Every text is at least **7 pt** at the final printed size: labels 8 pt; ticks, legends, numerical annotations and the status line 7 pt.
- STIXGeneral, TrueType-embedded, in vector PDF.
- The development style pins its own mathtext font, so it no longer depends on render order.

**Layout audit.** `style.audit` runs on every exported page and is recorded in the manifest. It renders the page, collects the texts actually drawn, and reports:
- the figure size;
- the smallest type;
- texts outside the figure;
- overlapping texts;
- texts below a 4.5:1 contrast ratio, against white or against the heatmap cell colour.

Tests require a clean audit for the pilot, for the benchmark-scale synthetic tables, and for 1, 3 and 6 dataset panels.

### Figures

**M1:**
- Spearman ρ_S notation;
- an explanatory axis label;
- a full caption stating that the association is not causal.

**M2:**
- legend outside the data panels;
- a strip of the illustrative run's labelled checkpoints, where coinciding selections are aligned and joined by a line;
- x ticks at 0, 10² and 10⁴;
- non-highlighted seeds drawn darker;
- y axes shared within each metric row (evaluated: it makes datasets comparable and removes repeated tick labels; dataset-specific detail is somewhat compressed).

**M3:**
- two-line estimator labels with the defined/planned run counts;
- the caption keeps the RQ2 qualification (training progression only; E2–E6 not implemented).

**M4:**
- **Two layouts** for the lead's choice: A, compact (datasets as rows), is the stage default; B (datasets as columns, H3a and H3b as rows) is rendered as `M4_rq3_local_layout_B`, tier "review alternative". The layout not chosen will be removed under a new specification version.
- **Symmetric-log x axis** (linear between −1 and 1). It is a display transformation only; the source is identical across layouts and scales, and a test asserts this.
- True classes are distinguished by marker shape as well as colour.
- Correlations are stated to be computed from individual instances, not the bin medians.
- All seeds, the five quantile bins, the IQR bands and the fixed selection are kept.

**S1:**
- lower triangle only;
- cell text black or white, whichever contrasts more with the cell;
- the overall panel comes first and aggregates every eligible family;
- pages of four panels.

**S2:**
- actual numerical spacing of the sample sizes, with the axis shared across panels;
- tick labels on the bottom row only;
- a legend entry and the caption explain the band (seed min(seeds)) and the percentages (the lowest defined share);
- the structural-convergence limitation is kept.

**S3** (mandatory reporting correction):
- every row reports its contributing families, computed dynamically:
  - **defined:** a defined family estimate;
  - **eligible:** the specification applies, e.g. k < d (`family_inference.n_families_planned`);
  - **planned:** the families of the experiment's planned units, from the completeness record;
- the diamond is open when fewer than the planned families contribute;
- the caption explains that rows can differ in population;
- a specification missing from the analysis is shown as "not in the analysis", never dropped;
- pilot: FA@10 has 2 defined, 2 eligible and 3 planned families, while FA@3 and FA@5 have 3/3/3;
- benchmark scale (verified against benchmark-v6 and SAP §3.1): k = 3: 19 datasets and 15 families; k = 5: 18 and 14; k = 10: 14 and 12.

**S4:**
- smaller, translucent markers;
- coinciding labelled checkpoints counted in the panel and explained;
- the requirement text reads: "All panels require at least 30 matched instances. H3a and H3b additionally require at least 10 instances per true class."

### Versions

- `figures-753227852482` (stage 4) was created during this revision. It counted the units mapping's 15 families as "planned" in the pilot, and two axis labels touched the status line. It is superseded and retained.
- The v3 artifact `figures-37b2ef43b04c` is also retained.

### Open points for the lead

1. The choice of M4 layout, A or B, and of the x axis, symlog or linear.
2. SAP §3.1 specifies a **matched-dataset comparison of k values** (the 14 datasets eligible for k = 3, 5 and 10). The analysis layer does not implement it yet. It is not part of S3, and it was not added here, because the lead excluded new analyses in this revision. Implementing it would be an analysis-stage version bump with no change to the SAP.

## Amendment 3: final figure decisions and the k comparison table (2026-12-21)

**Decisions** (lead, 2026-12-21):
- **M4:** layout B (datasets as columns, H3a and H3b as rows).
- **x axis:** the symmetric-log x axis is the default; the linear-axis alternative is preserved.
- **Fonts and tools:** STIXGeneral is kept; no Poppler and no other system dependency.

**Implementation:** code `1b0e3ac`; figures stage 6 and spec 6 (`figures-dbbde3ba3b84`, on analyses v7 `analysis-6f4d77e107dc`).

**M4 axis.**
- **Symlog parameters** (`farel.figures.build.SYMLOG`): base 10; linear for |x| ≤ 1 (`linthresh` = 1); linear region one decade wide (`linscale` = 1).
- **Ticks:** 0 and signed powers of ten within the data range, thinned to at most 4 (layout B).
- **Display only.** The transformation affects the display only. The plotted source data of the symlog default (`M4_rq3_local`) and of the linear alternative (`M4_rq3_local_linear`, tier "alternative: linear x axis") are identical; a test asserts this.
- Layout A remains available as a builder option but is no longer rendered.

**Table ST1.**
- **Content:** the matched-dataset comparison of k (ADR-014 implementation addendum of 2026-12-21), for H1, H3a and H3b × FA, SA, RA, SRA × k = 3, 5, 10, with the all-eligible estimates alongside.
- **Files:** CSV source data, Markdown and LaTeX (booktabs).
- **Verification:** every reported quantity is checked against the analysis table. The matched population, its reasons and the counts are re-derived independently from the effective d of every planned dataset.
- **Unchanged:** S3 is not redesigned.

**Superseded and retained:** `figures-52b6a426b80c` (stage 5) and `analysis-d18497a6e25c` (v6).
