# M7 validation: stage runner and streaming analysis (2026-12-20)

**Purpose.** This report validates the stage runner and the streaming analysis ([ADR-015](../decisions/015-stage-runner-and-streaming-analysis.md)). It is engineering validation only.

**Scope:**
- **Data:** only the existing pilot artifacts (MagicTelescope, qsar-biodeg, spambase; 18 runs) and synthetic experiments.
- **Not done:**
  - no benchmark dataset was processed;
  - the M3 stress probe was only planned (dry run). Its test partitions remain unexamined.
  - no methodology, benchmark or configuration was changed.

**Provenance:**
- code: `19303bf` (runner) and `f1812e3` (attribution robustness);
- raw outputs: `reports/generated/m7-runner/` (not versioned);
- fresh stores: APFS clones of the upstream M3–M5 stages in a scratch directory.

## 1. Planning and dry run

**Pilot:**
- the planner derives **853 tasks** (3 data, 3 backgrounds, 18 train, 18 select, 18 evaluate, 360 attribute, 360 vector diagnostics, 36 agreements, 36 per-run analyses, 1 combined analysis) in 1.5 s;
- the identity of **every existing pilot artifact** matches the plan exactly;
- the plan computes identities without building anything.

**Empty store, M3 stress probe** (dry run only; nothing written):
- 60 probability-target attributions are `unresolved`, because they need the selection;
- the analysis is `unresolved`;
- rough estimates: attribution about 19 CPU-hours, peak about 3.5 GB (KernelSHAP at d = 500), about 1.8 GB storage.

## 2. Streaming analysis equals the corrected M6 analysis

**Comparison.** The new combined analysis (`analysis-08ec39ea7a73`, analyses v4) against the corrected M6 analysis (`analysis-07b3693d57de`, v3):
- **all 15 tables are identical** (`assert_frame_equal`, exact): 237,778 instance rows, 504,360 pair-mean rows, 105,306 run estimates, 15,250 family-inference rows;
- this holds for chunk sizes 1, 3, 8 and 100;
- the data files are **byte-identical** across chunk sizes (fixed row groups).

**Synthetic integration test.** The M6 stage digests (state agreement, run estimates, hypotheses) are unchanged by the streaming refactor: only the stage-version list changed.

## 3. Determinism: workers, order and threads

The M6/M7 stages (360 vector diagnostics, 36 agreements, 36 per-run analyses, 1 analysis) were recomputed in fresh stores:

| Run | Workers | Order | Threads | Wall | CPU (user + sys) | Peak RSS | Identical to main store |
|---|---|---|---|---|---|---|---|
| F1 | 4 | random | default | 86 s | 250 s | 1.1 GB (largest worker) | 433 / 433 |
| F2 | 1 | canonical | 1 | 158 s | 163 s | 1.3 GB | 433 / 433 |
| F3 | 0 (in-process) | reverse | default | 157 s | 161 s | 1.8 GB (single process) | 433 / 433 |

**Per-stage cost** (F2 journal, CPU):

| Stage | CPU | Peak worker RSS |
|---|---|---|
| vector diagnostics | 13 s | 0.7 GB |
| agreements | 72 s | 1.3 GB |
| per-run analyses | 36 s | 1.1 GB |
| combined analysis | 28 s | 0.9 GB |

The combined analysis peaks at 0.96 GB in the main store, against 1.45 GB for the M6 monolithic stage.

**Storage:** per-run analyses 30 MB; combined analysis 28 MB; journals < 10 kB.

**Attribution after the warning fix.** 20 pilot attribution artifacts were recomputed with the runner (qsar MLP seed 0):
- nine methods (all except KernelSHAP) for both targets, plus KernelSHAP and LIME again for the probability target, after the target-function change;
- all are **byte-identical** to the M5 artifacts.

**Synthetic experiment** (2 datasets × 2 models × 2 targets; 199 artifacts):
- byte-identical in-process, with 2 workers, in random order, and after an injected interruption;
- before the fix, the recorded DeepSHAP warnings depended on process history; see ADR-015.

## 4. Caching, interruption and resumption

**Caching:**
- rerunning the pilot executes nothing;
- the main store gained only the combined analysis.

**Interruption and resumption:**

| Scenario | State after the interruption | Resume | Result |
|---|---|---|---|
| SIGKILL of the whole process group after 45 s (F4) | 360 vector diagnostics and 29 agreements complete; **no partial artifact** at a final path; 2 orphaned temporary directories, reported by the dry run | 44 tasks | 433 / 433 byte-identical |
| SIGINT after 60 s (F5) | exit code 130; 35 agreements complete; no temporary directories; reported incomplete | 38 tasks | 433 / 433 byte-identical |

**Integrity:** `farel store verify` on F4 checked 1,212 artifacts, 0 failures.

**Injected failures** (synthetic integration tests):
- without `--keep-going`, the runner stops after the wave;
- with it, only the dependants of the failed task are blocked;
- completed work is never redone.

## 5. Incomplete inputs (never treated as complete)

| Scenario | Outcome |
|---|---|
| LIME attributions absent, attribution stage not selected (F6) | 324 vector diagnostics computed. Each of the 36 agreements and 36 per-run analyses is `blocked`, naming the missing attribution; the analysis is `unresolved`; exit code 1 |
| Seed 2 absent, `--seeds 0 1` (F7) | Without `--allow-partial`, the analysis is not run (exit code 1). With it: `analysis-97cded48d72b`, `complete: false`, 24 of 36 planned (dataset, model, seed, target) available, the 12 missing listed, a "PARTIAL EXPERIMENT" note, and an identity different from the complete analysis |
| Agreement with missing rows, methods or vector diagnostics | detected by the per-run input check (unit tests) and recorded in the completeness record |

## 6. Memory stress (synthetic: the pilot's 36 per-run tables repeated)

| Table | Parts | Rows | Streaming peak | In-memory concatenation peak |
|---|---|---|---|---|
| instance agreement | 36 | 0.24 M | 0.66 GB | 0.66 GB |
| instance agreement | 144 | 0.95 M | 0.79 GB | 1.29 GB |
| instance agreement | 360 | 2.38 M (≈ benchmark) | 1.03 GB | 2.20 GB |
| state pair means | 360 | 5.04 M | 0.56 GB | 1.17 GB |

Streaming grows sublinearly: Arrow keeps its memory pool, and the row-group metadata is retained. Concatenation grows linearly. The streamed files are about 10–20% larger (smaller row groups).

## 7. Tests

- **Total:** 428 offline tests pass, plus 2 network tests (deselected by default); ruff clean.
- **New for M7:** 13 integration tests and 10 unit tests (pipeline units).
- **What they cover:**
  - the dry run;
  - end-to-end execution with complete and cached reruns;
  - worker count and order invariance;
  - interruption and resumption;
  - keep-going;
  - partial experiments;
  - shards;
  - streaming equivalence and byte identity across chunk sizes;
  - identity tracking of the vector diagnostics and the units mapping;
  - heterogeneous parquet parts;
  - completeness records;
  - input checks;
  - units files;
  - selections.

## 8. Limitations

See ADR-015, Consequences. In particular:
- cost estimates are rough;
- the run-level estimates of the combined analysis are held in memory (benchmark estimate 1–2 GB, not measured);
- small tasks parallelise poorly (1.85× with 4 workers on the pilot);
- the Slurm template is untested;
- torch-based stages should use one fixed `--threads` per experiment;
- 36 `analysis_runs` artifacts in the main store were created during development (dirty tree) and are byte-identical to clean recomputations.

## 9. Corrections after review and re-validation (2026-12-20)

**Corrections:**
- shard states and exit codes (`7cdf87e`);
- exact input keys, uniqueness and partial-analysis provenance (`f285c55`, `analysis_runs` v2 and `analyses` v5 in one commit).

Definitions are in the ADR-015 amendment. Outputs are in `reports/generated/m7-closure/` (not versioned).

### 9.1 Equivalence with the corrected M6 analysis

**Comparison.** The new combined analysis `analysis-ccdff822765f` (v5, main store, computed at `f285c55` with a clean tree) against `analysis-07b3693d57de` (v3).

**Columns dropped,** and only these:
- `analysis_id`, `experiment_complete`, `sap_version` from every table;
- `reportable_as_confirmatory` from `hypotheses`;
- `condition_id` from `run_estimates`.

**Result.** All 15 tables are **identical**, with the remaining column names in the same order and `assert_frame_equal(check_exact=True)`. This covers every estimate, eligibility count and status, coverage, exclusion reason, class, p-value and `reject`. The hypotheses are unchanged; all are untestable with 3 families.

**Synthetic integration test.** The M6 stage digests are unchanged once only the new columns are dropped; the recorded digest was refreshed after this check.

**Export.** `farel analysis report` reuses the same analysis and writes `PROVENANCE.json`: complete, commit `f285c55`, clean.

### 9.2 Reproducibility, shards and concurrency (fresh stores)

| Store | Execution | Shard exits | Identical to main | `store verify` |
|---|---|---|---|---|
| R1 | per stage, shards 0/3, 1/3 and 2/3 in mixed orders (2, 0, 1 / 1, 2, 0 / 0, 2, 1 / 2, 1, 0) | all 0; analysis shards without the task are `empty` | 433 / 433 | 433 OK |
| R2 | per stage, shards 0/2 and 1/2 running **concurrently** in one store | all 0 | 433 / 433 | 433 OK |
| R3 | one run, 4 workers (106 s wall, 307 s CPU) | 0 | 433 / 433 | 433 OK |

- A final unsharded run executes 0 tasks in R1 and R2.
- No temporary directories are left in any store.
- Main store: the corrections created 36 `analysis_runs` v2 artifacts and one `analyses` v5 artifact (46 s wall). The superseded v1/v4 artifacts are retained.

### 9.3 Pilot edge checks

| Scenario | Exit code | Reported state |
|---|---|---|
| Seed 2 missing (`--seeds 0 1`) | 1 | `failed`: the analysis is `unresolved_blocked` |
| Seed 2 missing, with `--allow-partial` | 0 | `analysis-d78e117f49b0`, experiment complete: **false**; PARTIAL warning |
| `--stages vector_diagnostics agreements analysis_runs --shard 0/2` while shard 1 is pending | 3 | `waiting`: 18 per-run analyses wait on shard 1 |
| … after shard 1/2 has run | 0 | `complete` |
| `--stages agreements` without attributions | 1 | `failed`: 36 blocked |
| Analysis shards owning no task | 0 | `empty` |

**Duplicates on the pilot:** a duplicated (run, target) row, a duplicated planned unit and a duplicated family mapping are each rejected with `InputError`.

### 9.4 Tests

- **Total:** 454 offline tests (previously 428) and 2 network tests pass; ruff is clean.
- **New tests:**
  - shard order, first shard alone, empty, `unresolved_blocked`, waiting, shard failure and resumption, concurrent shards (per stage and all stages), CLI exit codes, final equivalence;
  - completion-state units;
  - completeness-record errors (duplicates, unplanned units, condition clashes, duplicated run-target rows);
  - unit and hierarchy guards;
  - partial hypotheses and labelled exports;
  - exact-key tampering: a duplicated pair, an unexpected instance or step with the counts unchanged, an evaluation duplicate, vector diagnostics swapped or from another run, each refused without writing anything;
  - unknown stage names.

**M7 is closed.**
