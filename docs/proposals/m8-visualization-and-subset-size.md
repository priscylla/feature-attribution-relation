# M8 proposal: basic scientific visualisation and nested explanation-subset size evaluation

- Status: **proposal for approval** (2026-12-20). Nothing in M8 is implemented.
- Scope: the three pilot datasets only. Benchmark application is only within a separately authorised benchmark run.
- Constraints:
  - N = 500 remains the approved primary explanation subset (ADR-003);
  - the frozen SAP v2.0 is unchanged;
  - pilot results do not change the protocol;
  - no new attribution, agreement or model computation.

## 1. Objectives and framing

**Subset-size evaluation.** It describes **conditional subsampling stability relative to the existing evaluation subset**: how much an estimate moves when it is computed from *fewer of the same instances* already attributed (N = 500, or the full test partition when n_test < 500).
- **It cannot:**
  - establish population-level precision;
  - estimate the sampling variance of the N = 500 estimate;
  - show how the estimate would change with *more* instances;
  - **demonstrate that N = 500 is sufficient.**
- **Relation to ADR-003 §8.** That section foresaw evaluating nested sizes "before N is finalised". The lead has since fixed N = 500. The results are therefore **descriptive** and never change N, the eligibility rules or the SAP. Any marked instability is reported to the lead, with no automatic consequence.

**Visualisation.** Reproducible figures of the *existing* analyses, faithful to the SAP's classes, labels and checkpoint definitions (§7). They are organised into main-paper, supplementary and engineering tiers (§8).

## 2. Sampling design

**Population.** For one dataset, the instance IDs of its evaluation subset, from `load_eval_set(eval_set_id)`: n_eval = min(n_test, 500).

**Replicates.** For each replicate b = 1…B:
- one **class-stratified random ordering** of these IDs is drawn;
- it uses the existing construction `stratified_order` (`src/farel/data/eval_subset.py`), whose every prefix is class-proportional to within one instance (ADR-003 §2a);
- the generator is seeded with `derive_seed(seed, "subset-size", eval_set_id, b)`.

**Nested prefixes.** Size n uses the **first n IDs** of the replicate's ordering, so the subsets of one replicate are nested across sizes.

**Shared samples.** The sampled IDs depend only on (eval_set_id, b). They are therefore **shared across**:
- the ten methods and 45 pairs;
- all checkpoints, metrics and policies;
- every comparable run on the same evaluation set: both models and all seeds.

So differences between runs, models or checkpoints at a given (n, b) are never driven by different instances.

**Canonical replicate.** b = 0 is the canonical `eval_order.parquet` prefix sequence, which defines the N = 500 subset itself. It is reported separately and is not pooled with the random replicates.

**Proposed B:** 200 random replicates (open for approval, D2).

## 3. Sizes and the reference endpoint

**Grid.** The candidate grid is {50, 100, 200, 300, 400, 500} (D1).
- The effective grid of a dataset is `sorted(set(min(n, n_eval) for n in grid))`, so capped sizes are **deduplicated**, and n_eval is always the endpoint.
- The smallest size is 50, because each model state needs ≥ 30 eligible instances (SAP R1).

**Pilot grids:**

| Dataset | n_eval (class 0 / class 1) | Effective grid |
|---|---|---|
| MagicTelescope | 500 (176 / 324) | 50, 100, 200, 300, 400, 500 |
| spambase | 500 (303 / 197) | 50, 100, 200, 300, 400, 500 |
| qsar-biodeg | 211 (140 / 71) | 50, 100, 200, 211 |

Seven benchmark datasets have n_test < 500 (114–313). Sizes above n_eval are "not applicable", never extrapolated.

**Reference.** θ_ref is the existing estimate at n = n_eval. It is **deterministic**: every replicate contains all n_eval instances at the endpoint, so the deviation there is 0 by construction. No estimate at n > n_eval is computed (no new attributions, D3).

**Structural convergence versus empirical stability.** As n → n_eval, any subsample shares a fraction n / n_eval of its instances with the reference set, so deviations shrink **partly by construction**, whatever the data. Each stability curve therefore reports this overlap fraction alongside it. Agreement with the reference at large n is described as structural convergence, not as evidence of precision. Only the behaviour at small n relative to n_eval (for example n ≤ n_eval / 2) is informative about empirical stability, and even that is conditional on the 500 instances.

## 4. Estimands

Logit target only. The definitions are those of SAP §4–§6, unchanged.

**Global (RQ1-type), per run:**
- **model-state agreement:** FA@3, complete case, mean over the subsample's eligible instances, defined with ≥ 30 eligible instances, at all **30 checkpoints**;
- **H1-type estimate:** r_S between full-test ROC-AUC and state agreement across the **29 post-initialisation checkpoints**, defined with ≥ 10 eligible checkpoints.
  - Full-test ROC-AUC does not depend on n; only agreement varies.
  - The explanation-subset ROC-AUC variant does vary with n and is shown separately as a sensitivity.

**Local (RQ3-type), primary checkpoint:**
- **H3a and H3b-type:** the class-size-weighted within-class r_S with |z| and with (2y − 1)z, needing ≥ 10 instances per class;
- **correctness eligibility:** ≥ 30 correct and ≥ 30 incorrect instances per class, as counts and eligibility only.

**Specifications** (D4):
- primary: MLP, FA@3;
- secondary: SA@3, RA@3, SRA@3;
- logistic regression: exploratory, shown separately.

**No inference.** No family-level inference (3 pilot families), no tests, and no adjustment of any hypothesis.

## 5. Deviations, tolerances, undefined values and eligibility

**Continuous reporting** for every estimand, run and n:
- Δ_b(n) = θ_b(n) − θ_ref: the median, the 5th–95th percentile range, and the mean absolute deviation over the defined replicates;
- the sign-agreement rate P(sign θ_b(n) = sign θ_ref);
- the replicate SD;
- the canonical replicate's Δ_0(n).

This reporting does not depend on any threshold.

**Tolerances: left open** (D5). There are two options.
1. **No tolerance:** continuous reporting only. *Recommended for the pilot.* Any fixed constant chosen now would be arbitrary, and could not be justified from the population-level precision this design does not measure.
2. **Scale-relative bands,** as descriptive reference lines only, never decision rules:
   - correlations: c · SE_Fisher(n_eval), back-transformed;
   - state-level FA means: c · SD of the run's state means across the 29 checkpoints, i.e. the signal H1 uses.

   The constant c needs the lead's choice.

**Undefined estimates.** An estimate is undefined at (n, b) when there are too few eligible instances, checkpoints or class members, or a constant series.
- It is counted per n as `undefined_rate(n)`, with reasons (SAP status codes).
- It is **excluded** from the Δ summaries and never imputed.
- If θ_ref itself is undefined, the estimand is excluded at every n and listed.

**Near-zero references** (D6). When |θ_ref| is below a bound to be approved (proposed: 0.05 for correlations):
- only absolute deviations are reported, never relative errors;
- the sign-agreement rate is marked uninformative.

**Changing eligibility.** For each n the report gives:
- the share of replicates in which the estimand is defined;
- the eligible-instance count per state;
- per-class counts and class eligibility (H3: ≥ 10; correctness: ≥ 30 and ≥ 30).

Δ summaries are conditional on definition, and are always shown with that share. A curve is drawn only where the share is reported.

**Eligibility, missingness and degenerate vectors.**
- The complete-case filters and exclusion reasons are recomputed on each subsample from the existing per-run instance tables, including the `exclusions` and flag columns.
- Model states below 30 and the class eligibility are reported per n.
- In the pilot logit target no vector is degenerate (M6), so complete-case losses arise only from the subsample size itself.

## 6. Cost and reuse

**Inputs reused:** no new attribution, agreement, training or evaluation.
- the per-run `instance.parquet` tables of `analysis_runs` (instance complete-case means for every metric and checkpoint, plus the flags);
- the evaluation `instances` and `global_metrics` tables;
- `eval_sets` (orders and IDs).

**Code reused:**
- `stratified_order`, `derive_seed`;
- `state_means_on`, `correlation`, `class_adjusted` and `correctness_contrasts` (`farel.analysis`).

**Packaging.** A content-addressed stage, `subset_size`, with one artifact per (run, target = logit). Its parents are the per-run analysis, the evaluation and the eval set. It runs under the M7 runner, with the same exactness, provenance and partial safeguards.

**Estimated cost:**
- **Pilot:** 18 logit runs × ≤ 6 sizes × 201 replicates × 4 metrics, vectorised over checkpoints: minutes of CPU, < 1 GB memory, a few MB of storage;
- **Benchmark:** about 10× (190 logit runs).

## 7. Fidelity to the SAP (labels, checkpoints, targets)

**Research questions** (research plan; SAP §6):
- **RQ1, the global relationship and its generalisability:** H1 (E1) across datasets, families, model architectures and method pairs.
- **RQ2, robustness:** E2–E6 are not implemented, so figures can address only robustness to *training progression*:
  - the S1b variants (early and late regimes, partial r_S on step);
  - first differences;
  - initialisation included.

  Figures say so explicitly.
- **RQ3, the local relationship:** E9, H3a, H3b and the S4 analyses (positive-class logit; correct − incorrect).

**Checkpoints:**
- 30 checkpoints (step 0 plus 29 post-initialisation, log-spaced);
- H1 uses the 29;
- the labelled checkpoints are primary, minimum validation loss, exact maximum validation ROC-AUC and final. They are 2–4 distinct steps per run, and coinciding labels are drawn once with all labels.

**Classes.** k = 5 and 10, SA⁰ and SRA⁰, the pair policies, numerical-flag exclusion, matched instances and Fisher z appear only in figures labelled **"SAP §9.4 sensitivity"**, never as RQ2. Logistic regression is labelled exploratory.

**Probability target.** It appears **only** as the existing SAP sensitivity analysis:
- H3a and H3b at the primary checkpoint;
- global agreement at matched labelled checkpoints and instances;
- **never** H1 or trajectories.

It is entirely separate from the logit-only subset-size analysis.

**Inference wording:**
- titles and captions never claim significance unless a hypothesis is `reportable_as_confirmatory` with a rejection;
- untestable hypotheses (fewer than 6 families) are labelled "untestable", never as "no association";
- analyses with `experiment_complete = false` carry a **PARTIAL** watermark.

## 8. Proposed figures

**Main paper** (provisional, for approval, D7; benchmark versions only after authorisation):

| # | RQ | Figure |
|---|---|---|
| M1 | RQ1 | Family-level H1 forest plot: mean (and median) family estimate with bootstrap interval, positive and negative counts, the untestable mark below 6 families; MLP primary |
| M2 | RQ1 | Example per-run trajectories: full-test ROC-AUC and FA@3 state agreement against log step, labelled checkpoints marked |
| M3 | RQ3 | Instance FA@3 against \|z\| and against (2y − 1)z, by true class (binned medians with interquartile bands, primary checkpoint), with the H3a and H3b family estimates |
| M4 | RQ1 | 10 × 10 method-pair FA@3 at the primary checkpoint, family blocks outlined |

**Supplementary:**
- leave-one-family-out and by-origin H1 forests;
- RQ2 training-progression variants;
- the SAP §9.4 sensitivity panel (k, metrics, policies, Fisher z);
- heterogeneity: within- and between-family, family cells, family-balanced, leave-one-method-out;
- correct versus incorrect by eligible class, and confidence bands;
- the probability-target sensitivity analysis;
- FA_adj with k/d;
- logistic regression (exploratory);
- **subset-size stability curves** (logit): Δ against n with replicate bands, the overlap fraction n / n_eval and the definition share, for the global and local estimands.

**Engineering diagnostics** (validation reports only, never in the paper):
- degenerate-vector rates by |z| bin;
- coverage and exclusion heatmaps;
- partial-correlation collinearity counts;
- runtime, memory and storage per stage.

## 9. Libraries, reproducibility and export

**Library (D8).** matplotlib only, already installed as a transitive dependency (3.11). It will be declared and pinned in `pyproject.toml`. No seaborn or plotly.

**Style:**
- a versioned style file;
- the Okabe–Ito colour-blind-safe palette;
- a fixed font, with TrueType (Type 42) embedding;
- ICML widths of 3.25 in (one column) and 6.75 in (two columns).

**Export:**
- vector PDF with no timestamps (`metadata={"CreationDate": None, "ModDate": None}`) and a fixed `svg.hashsalt`;
- 300-dpi PNG previews;
- byte-reproducibility of the PDFs tested.

**Packaging (D9).** Each figure is an artifact of a `figures` stage, identified by the analysis ID, the figure-specification version and the style version. It carries:
- the figure's **source-data CSV**;
- the provenance: analysis ID, `experiment_complete`, SAP version, code commit.

`farel figures export` writes to `reports/generated/` (not versioned).

## 10. Decisions for approval

| | Decision | Recommendation |
|---|---|---|
| D1 | Size grid | {50, 100, 200, 300, 400, 500}, capped at n_eval and deduplicated |
| D2 | Replicates | B = 200 stratified random orderings with nested prefixes; canonical order reported as b = 0 |
| D3 | Reference | the deterministic n_eval estimate; no larger-N computation |
| D4 | Estimands | logit only; MLP FA@3 primary; SA, RA and SRA secondary; logistic exploratory |
| D5 | Tolerances | none (continuous reporting only); option 2 only with the lead's constants |
| D6 | Near-zero references | bound 0.05 for correlations: absolute deviation only, sign agreement uninformative |
| D7 | Main-paper figures | M1–M4 as listed; all others supplementary or engineering |
| D8 | Library and export | matplotlib only, PDF with Type 42 fonts plus PNG, reproducible bytes |
| D9 | Figure packaging | content-addressed `figures` stage with source-data CSV and provenance |
| D10 | Scope and use | pilot now; benchmark only within an authorised run; results never change N, eligibility rules or the SAP |
