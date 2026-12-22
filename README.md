# feature-attribution-relation

Framework for studying whether, when and why better-performing models show greater agreement among feature-attribution methods. It covers tabular binary classification, at the model level (global) and the instance level (local).

Research questions, experimental roadmap and implementation plan: [docs/research-plan.md](docs/research-plan.md).

Status: **Phase 1 (framework and pilot, M0–M8) is closed (2026-12-21)**; see the [Phase 1 completion report](docs/phase1-report.md) and the [SAP implementation audit](docs/sap-audit.md). The final, frozen benchmark is benchmark-v6: 19 datasets, 15 independent dataset-family units ([docs/datasets/benchmark-v6.md](docs/datasets/benchmark-v6.md), manifest `configs/benchmark/benchmark-v6.yaml`). The statistical analysis plan (SAP v2.0, [docs/analysis-protocol.md](docs/analysis-protocol.md)) is frozen. Phase 2 (experimental design and full-scale execution) started on 2026-12-21. The E1/E9 production plan is in [docs/proposals/p2.0-benchmark-execution.md](docs/proposals/p2.0-benchmark-execution.md); its approved planning decisions are in [ADR-018](docs/decisions/018-phase2-e1-e9-production-planning.md). No benchmark experiment has been executed.

## Setup

```bash
pip install --user uv        # if uv is not installed
uv sync                      # creates .venv with Python 3.12 and all dependencies
uv run pytest                # offline test suite
uv run pytest -m network     # tests that download from OpenML
```

## Usage

```bash
# Build cached datasets, splits, preprocessed matrices and explanation subsets
uv run farel data build --config configs/smoke/data.yaml

# Candidate dataset inventory (metadata tiers 1-2); add --tier3 to download data
uv run farel data inventory --config configs/datasets/discovery.yaml

# UCI/PMLB screening against the OpenML inventory (same criteria, review and rules)
uv run farel data external --inventory <inventory dir> --out <dir>

# Benchmark manifest from the reviewed screenings; committed snapshot; verification
uv run farel data manifest --inventory <dir> --external <dir>/external_screening.csv \
  --out <file> --id <id> --max-train 100000 [--final]
uv run farel data snapshot --inventory <dir> --external <csv> --prefix docs/datasets/<id> --manifest <file>
uv run farel data verify --manifest configs/benchmark/benchmark-v6.yaml   # integrity, positive classes, C11
uv run farel store verify

# M3: train an experiment (dataset x model x seed), summarise it, check bitwise reproducibility
uv run farel train --config configs/pilot/m3.yaml
uv run farel runs select --config configs/pilot/m3.yaml   # (re)apply the selection rule, no training
uv run farel runs report --config configs/pilot/m3.yaml --out reports/generated/m3-pilot
uv run farel runs check-repro --config configs/pilot/m3.yaml

# M4: evaluate trained runs (test metrics only here; never feeds training or selection)
uv run farel evaluate run --config configs/pilot/m3.yaml
uv run farel evaluate report --config configs/pilot/m3.yaml --out reports/generated/m4-pilot

# M5: attributions (ten methods, all checkpoints); stability calibration; float64 check
uv run farel attribute stability --config configs/pilot/m3.yaml --out reports/generated/m5-stability.json
uv run farel attribute check-float64 --config configs/pilot/m3.yaml
uv run farel attribute run --config configs/pilot/m3.yaml
uv run farel attribute report --config configs/pilot/m3.yaml --out reports/generated/m5-pilot
# probability-target sensitivity (labelled checkpoints only); restrict work for parallel processes
uv run farel attribute run --config configs/pilot/m3.yaml --target probability --labelled-only
uv run farel attribute run --config configs/pilot/m3.yaml --datasets openml-44 --methods kernel_shap

# M6: vector diagnostics and pairwise agreement (never computes attributions), then the frozen
# statistical analysis plan (docs/analysis-protocol.md, SAP v2.0)
uv run farel agreement run --config configs/pilot/m3.yaml                      # logit, all checkpoints
uv run farel agreement run --config configs/pilot/m3.yaml --target probability # labelled checkpoints
uv run farel agreement report --config configs/pilot/m3.yaml --out reports/generated/m6-pilot/agreement
uv run farel analysis run --config configs/pilot/m3.yaml --with-probability
uv run farel analysis report --config configs/pilot/m3.yaml --with-probability --out reports/generated/m6-pilot/analysis

# M7: the stage runner (ADR-015). Plan first (dry run: cached / ready / blocked work and rough
# resource estimates; executes nothing), then run end to end; resumable after interruption.
uv run farel pipeline plan --config configs/pilot/m3.yaml --out reports/generated/m7-runner/plan.csv
uv run farel pipeline run --config configs/pilot/m3.yaml --workers 4
uv run farel pipeline run --config configs/pilot/m3.yaml --stages attribute --methods lime --keep-going
# Slurm arrays (template, untested): configs/slurm/pipeline-stage-array.sbatch (--shard i/n)
# Exit codes: 0 the assigned work is complete (or the shard is empty), 1 failed/blocked or
# unresolvable selected work, 3 waiting on work outside the shard/selection, 130 interrupted.
# Three levels are reported: shard state, selection complete (all shards), experiment complete
# (the combined analysis covers every planned unit). --allow-partial analyses are labelled
# PARTIAL in every table and export (PROVENANCE.json) and are never confirmatory.
# Submission chain (printed only): configs/slurm/submit-pipeline.sh CONFIG
# M8 (ADR-016): the runner also computes the subset-size stability (stage subset_size,
# logit) and the figures (stage figures: PDF, PNG and verified source-data CSV per figure)
uv run farel pipeline run --config configs/pilot/m3.yaml --stages subset_size figures
# The combined analysis also holds the matched-dataset comparison of k (k_matched_*; SAP §3.1),
# labelled-checkpoint coverage, correctness-threshold sensitivities and probability-bin
# summaries (ADR-017); `farel analysis report` exports every table to CSV.

# Full reproduction of the final benchmark: docs/datasets/benchmark-v6.md, section 7
```

Artifacts go to `artifacts/<stage>/<artifact_id>/`. Each artifact is immutable, written atomically, and has a `_COMPLETE.json` marker recording its config, parent IDs, environment and timing. A rerun reuses complete artifacts.

## Layout

```
src/farel/
  hashing.py, ids.py, seeding.py, registry.py   content hashing, IDs, seeds, plugin registries
  config/        pydantic config base, YAML loading, sweep expansion
  storage/       artifact store (atomic writes, markers), parquet/json IO
  pipeline/      stage runner: planning, dry run, cost estimates, execution (M7)
  figures/       scientific figures with verified source data (M8)
  data/          sources (OpenML, synthetic), feature typing, eligibility, discovery,
                 dedup, target encoding, split, eval subset, preprocessing, conditions, pipeline
  models/        architectures, checkpoint schedules, training runs, stable probabilities,
                 metrics and selection, experiment driver, run reports (M3)
  evaluation/    evaluation stage: metrics, calibration, bootstrap, instance quantities,
                 subgroups, regimes (M4)
  agreement/     pairwise agreement metrics (FA/SA/RA/SRA, rank correlations, cosine), tie
                 expectations, vector diagnostics, stages vector_diagnostics and agreements (M6)
  analysis/      SAP v2.0: aggregation, estimands, hierarchical inference, multiplicity,
                 stage analyses, frozen-protocol record (M6); subset-size stability (M8);
                 matched-dataset k comparison; labelled-checkpoint sensitivities and
                 probability bins (ADR-017)
  attribution/   ten attribution methods, shared backgrounds, stability calibration (M5)
configs/         benchmark/ (benchmark manifest), datasets/ (discovery pool, TabZilla list, feature
                 overrides, dataset rules, reviewed decisions), pilot/ (data, M3 pilot), probe/, smoke/
docs/            research-plan.md, decisions/ (ADRs), datasets/ (inventory snapshots and reviews)
tests/           unit/, property/, integration/
```

## Decisions

See [docs/decisions/](docs/decisions/README.md).
