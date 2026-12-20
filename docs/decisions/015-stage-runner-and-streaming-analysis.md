# ADR-015: Stage runner and streaming analysis (M7)

- Status: Accepted (implementation authorised 2026-12-20; routine engineering choices, pending the project lead's review)
- Date: 2026-12-20
- Decided by: the project lead authorised M7 together with M6 closure; the choices below are engineering, not methodology

## Context

ADR-001 deferred two things to M7: a Slurm-capable executor, and end-to-end orchestration of the content-addressed stages.

M6 exposed two problems for benchmark scale:
- the `analyses` stage held every run's instance table in memory, an estimated 5–10 GB;
- its identity omitted the vector-diagnostics artifacts it reads, which supply numerical flags and vector statuses, and the dataset-to-family mapping.

M7 requirements:
- configuration-driven execution;
- explicit dependencies;
- a dry run;
- deterministic, memory-bounded, parallel, resumable, atomic execution;
- explicit detection of missing work;
- no partial run passed off as a complete experiment;
- compatibility with Slurm.

The benchmark, research questions, attribution methods, metrics, hypotheses and the frozen SAP v2.0 are unchanged.

## Decision

### Planning (`farel.pipeline.plan`)

`build_plan` derives one task per artifact from the experiment configuration alone. The data task produces its dataset's four data artifacts.

**Stages, in order:**

`data → train → select → evaluate → background → attribute → vector_diagnostics → agreements → analysis_runs → analysis`

**Identities:**
- Each identity is computed with the stage's own ID function. The data-stage ID functions are now exposed; IDs are unchanged.
- Nothing is executed. Planning reads only completion markers and small metadata.
- Each task lists its explicit dependencies.

**Unresolved tasks.** Two kinds of task stay `unresolved` until their inputs exist:
- probability-target attributions, whose labelled checkpoints come from the selection;
- the combined analysis, whose identity includes the completeness record.

**Statuses:** `cached`, `ready`, `waiting`, `blocked` (with the reason and the offending dependency), `unresolved` and `excluded`.

**Selection.** It restricts *execution* by dataset, model, seed, target, method and stage. It never changes the experiment's definition: the planned set is always the whole configuration.

**Settings.** `ExperimentConfig.pipeline` holds the targets (default: logit and probability, as approved in ADR-013 amendment 2) and the streaming chunk size. It never enters an identity.

### Dry run (`farel pipeline plan`)

The dry run reports, per stage:
- task counts by status;
- blocked and unresolved work with reasons;
- leftover temporary build directories from interrupted writers;
- rough estimates of CPU-hours, peak memory and storage (`farel.pipeline.cost`).

The estimates use coefficients measured on the pilot (one laptop, d = 10–57), extrapolated with a power of d. They are planning aids, not guarantees.

The dry run writes nothing.

### Execution (`farel pipeline run`)

**Waves.** The runner re-plans, then executes the ready tasks of the earliest stage with any (a *wave*), and repeats until nothing is ready.

**Tasks.** Each task calls the stage's existing function, so atomic persistence is unchanged: the artifact is built in a temporary directory and renamed into place with its SHA-256 marker. The runner checks that the artifact produced matches the one planned.

**Workers:**
- processes started with `spawn`;
- `--workers 0` runs in-process.

**Threads:** `--threads n` fixes the intra-op threads of torch and BLAS in every task. The default keeps the libraries' defaults, as the stage commands do.

**Sharding:** `--shard i/n` executes a deterministic hash partition of the ready tasks. A Slurm array template is in `configs/slurm/pipeline-stage-array.sbatch`; it has not been executed.

**Failures:**
- by default, the runner stops after the current wave;
- with `--keep-going`, independent tasks continue and dependants are reported as blocked.

**Journal:** a JSONL journal under `<store>/.runner/` records every task: wall time, CPU time, worker peak memory and any error. Journals are not artifacts.

**Exit codes:** 0 only when the selected work is complete with no failure; 130 on interrupt.

### Streaming analysis (`farel.analysis.stage`)

**Per-run artifacts.** A new stage, `analysis_runs` (version 1), produces one artifact per (run, target).
- **Parents:** the agreement, the evaluation and the **ten vector-diagnostics artifacts**.
- **Content:** the per-run tables, plus an internal input check covering the methods, the checkpoints, the instances per checkpoint and the 45 pairs per instance.

**Combined artifact.** `analyses` (version 4) combines them.
- **Streaming:** the large tables are streamed from the per-run artifacts in canonical (target, run) order. Pass 1 unifies the column types; pass 2 appends chunks as fixed-size row groups of 65,536 rows.
- **Equivalence:** the result equals `pd.concat` written in one go, and the bytes do not depend on the chunk size.
- **In memory:** only the run-level estimates and the family summaries.

**Identity** (an addition, not a rewrite: ADR-009 is unchanged). The identity includes:
- the per-run artifacts, and through them the vector diagnostics;
- the dataset-to-family mapping (`units`: manifest and mapping);
- the **completeness record**: the planned and available (dataset, model, seed, target), the missing and unplanned ones, and the runs with incomplete inputs.

**Incomplete experiments:**
- an incomplete experiment is **refused**;
- with `--allow-partial`, it is computed under a different identity, with `complete: false`, the missing list and a "PARTIAL EXPERIMENT" note.

**Units file.** `dataset_units` also accepts a units file (`units: [{dataset_key, family, origin}]`) for synthetic experiments.

### Determinism fix in attribution

**Problem.** Torch emits its "non-writable NumPy array" warning once per process. An attribution artifact's recorded warnings could therefore depend on which task ran earlier in the same worker: observed for DeepSHAP when task order and worker assignment varied.

**Fix.** Read-only arrays are copied before conversion. Values are unchanged.

**Effect on existing artifacts.** The existing pilot artifacts never recorded this warning, and 20 recomputed pilot attribution artifacts (nine methods, both targets) are **byte-identical**. So no attribution stage-version bump is needed.

## Alternatives considered

- **A static DAG tool (Snakemake, Luigi), or submitit.** Rejected, as in ADR-001. Identities depend on intermediate outputs (labelled checkpoints and completeness), and the stages are Python-object-configured. Re-planning after each wave handles both without a second identity system.
- **Lock files to avoid duplicated work between concurrent runners.** Not adopted. The atomic rename already makes concurrency safe, and sharding avoids overlap. Locks on shared filesystems add stale-lock failure modes.
- **A process per task** (`max_tasks_per_child=1`) for isolation. Not adopted, because of the spawn overhead on 10⁵ small tasks. The determinism issue it would have masked was fixed at its source.
- **Partitioned output tables** (one file per run in the combined artifact). Not adopted: they would change the layout of the M6 analysis outputs. Streaming into single files keeps the tables identical.

## Consequences

**Validation.** The full evidence is in [docs/pilot/m7-runner.md](../pilot/m7-runner.md).
- The streaming analysis reproduces every table of the corrected M6 analysis exactly (`analysis-07b3693d57de`), for chunk sizes 1–100.
- The pilot M6/M7 stages recomputed with 0, 1 and 4 workers, canonical, reverse and random orders, and 1 or default threads are byte-identical: 433 artifacts.
- Interrupted runs (SIGKILL and SIGINT) resume to identical artifacts.
- Missing inputs, missing seeds and failures are reported, and never treated as complete.

**Memory.** The combined analysis no longer grows with every instance table:
- pilot: 0.96 GB peak (M6: 1.45 GB);
- streaming the benchmark-sized instance table (2.4 M rows): 1.03 GB peak against 2.20 GB in memory.

**API change.** `run_analysis` now requires the planned set. `farel analysis run|report` derive it from the experiment.

**Limitations:**
1. **Cost estimates** are rough outside d = 10–57 and on other hardware.
2. **Combined-analysis memory** still holds the run-level estimates and the family inference. At benchmark scale this is about 1 M rows; estimated at 1–2 GB, not measured.
3. **Small tasks are dominated by spawn and import overhead.** The pilot reaches a 1.85× speed-up with 4 workers.
4. **Concurrent runners on overlapping tasks** can duplicate work, though never corrupt it.
5. **Slurm:** template only, untested on a cluster. It needs a shared filesystem with atomic rename within the store, and one array per stage with job dependencies.
6. **Thread settings and bitwise identity.** Bitwise identity across different thread settings is verified for the numpy stages only. Torch-based stages should be run with one fixed `--threads` value per experiment; the journal records it.
7. **Leftover temporary directories** from killed writers are reported, never removed automatically.
8. **Development provenance.** 36 `analysis_runs` artifacts in the main store were created during development, at `67fae56` with a dirty tree. They are byte-identical to fresh recomputations at `19303bf` (clean), and are kept.

## Corrections after review (amendment, 2026-12-20)

The lead approved M7 closure conditionally on the corrections below. They are engineering changes: the frozen SAP v2.0, hypotheses, estimands and procedures are unchanged. Code: `7cdf87e` (shards), `f285c55` (inputs and provenance). Evidence: [m7-runner.md §9](../pilot/m7-runner.md).

### Completion levels and exit codes

| Level | Meaning |
|---|---|
| **Execution** | each task ran without error (journal) |
| **Shard state** (`shard_state`) | the invocation's *assigned* tasks: selected, resolved (with an artifact ID) and, with `--shard i/n`, in that shard. See the states below. |
| **Selection complete** | every selected task, across all shards, is cached and none is unresolved |
| **Experiment complete** | the combined analysis exists and its completeness record covers every planned unit |

**Shard states:**

| State | Condition | Exit code |
|---|---|---|
| `complete` | every assigned task is cached, none failed, and no selected work is unresolved | 0 |
| `empty` | nothing assigned and no unresolved selected work | 0 |
| `waiting` | assigned tasks wait on work outside the shard or selection, or selected work is unresolved but pending | 3 |
| `failed` | an assigned task failed or is blocked, or selected work is `unresolved_blocked` | 1 |

An interrupt exits 130.

**Unresolved work.** Unresolved tasks have no identity yet, so they cannot be assigned to a shard. They count against every shard of the selection:
- as `waiting` while their upstream is pending;
- as `failed` when an upstream task is blocked, excluded or failed. This is the new status `unresolved_blocked`.

A shard with nothing assigned but pending unresolved work is therefore `waiting`, never `empty`.

**Other changes:**
- Unknown stage or target names are rejected; they previously selected nothing.
- The Slurm template now documents the exit codes for `afterok`, the environment and the thread variables.
- `configs/slurm/submit-pipeline.sh` **prints** the dependent submission chain. Nothing was submitted.

### Units and exact inputs (`farel.analysis.inputs`)

**Unit of analysis:** (dataset_key, `condition_id`, seed, target).
- `condition_id` = the hash of the run specification without its seed, read from the run artifact.
- It prepares the ground for E2–E5 without implementing them.
- Two conditions of one model kind on the same (dataset, seed, target) are refused, so they are never pooled silently.

**Hard errors** (never treated as missingness):
- duplicated planned or available units;
- duplicated (run, target) rows;
- unplanned units;
- a duplicated or incomplete dataset-family mapping;
- duplicated run-level estimates (also refused by `hierarchy()`);
- any input-key mismatch.

Only *missing* planned units make an experiment partial.

**Exact Cartesian products,** with expected sets from upstream: S is the steps of the ten attribution artifacts; I is the instance IDs of their evaluation subset.
- **Agreement rows** == S × I × 45 canonical pairs. Duplicated, unexpected and missing keys are counted separately, so a missing key cannot be masked by an extra one.
- **Evaluation instances** are unique, and their restriction to S equals S × I.
- **Every vector-diagnostics frame** == S × I.
- **Identities:** methods, attribution IDs, runs, targets and evaluation parents are checked.

**Enforcement.** Mismatches are refused before any computation, and uniqueness is enforced before every join.

### Partial-experiment safeguards

**New columns,** the exhaustive list:
- every table of the combined analysis: `analysis_id`, `experiment_complete`, `sap_version`, plus the same fields in the parquet metadata;
- `hypotheses`: `reportable_as_confirmatory`;
- `run_estimates`: `condition_id`.

**Partial analyses:**
- nothing is rejected;
- the statuses read `partial experiment: not confirmatory: …`;
- nothing is reportable as confirmatory;
- raw p-values are kept for diagnostics.

**Exports.** `farel analysis report` writes `PROVENANCE.json`, and prefixes every file of a partial experiment with `PARTIAL__`. The runner prints a PARTIAL warning.

`--allow-partial` remains, for explicitly requested development and diagnostic runs.

### Versions (atomic)

`analysis_runs` 1 → 2 and `analyses` 4 → 5 were changed in **one commit** (`f285c55`). The main-store artifacts were created only after that commit. The superseded `analysis_runs` v1 and `analyses` v4 artifacts are retained.

### Validation (pilot)

- **Equivalence.** `analysis-ccdff822765f` (v5) equals the corrected M6 analysis `analysis-07b3693d57de` in all 15 tables, after dropping exactly the new columns listed above: same remaining column order, exact equality.
- **Reproducibility.** All 433 M6/M7 artifacts are byte-identical in three fresh stores: per-stage shards in mixed orders, concurrent shard pairs, and 4 workers. `store verify` passes, and reruns create nothing.
- **Tests:** 454 offline and 2 network tests pass; ruff is clean.

**M7 closed** on 2026-12-20 under the lead's conditional approval.
