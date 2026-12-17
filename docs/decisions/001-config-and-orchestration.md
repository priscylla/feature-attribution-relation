# ADR-001: Configuration and orchestration

- Status: Accepted
- Date: 2026-12-16
- Decided by: project lead (approved option among alternatives)

## Context
The benchmark will produce on the order of 10^5–10^6 artifacts (datasets × splits × conditions × runs × checkpoints × methods). These must be cacheable, resumable and eventually run on Slurm. The identity of each artifact must be derived from its configuration so that identical work is never repeated and results can be traced back to configs.

## Decision
- Configurations are YAML files validated by pydantic models (`farel.config`).
- Every config has a canonical JSON serialisation and a SHA-256 content hash. Artifact IDs are a readable slug plus a short hash of the config together with the IDs of upstream artifacts.
- Sweeps are expanded by a small in-house expander (Cartesian product over declared axes).
- The pipeline consists of idempotent stages. A stage is complete when its completion marker exists, and outputs are written atomically (temp file plus rename). A rerun skips stages that are already complete.
- Slurm execution (job arrays or submitit) will be added as an executor in M7, without changing stage code.

## Alternatives considered
- **Hydra:** powerful composition and sweeps, but output directories are per run rather than per artifact, content-hash caching would have to be bolted on, and composition adds hidden complexity.
- **Snakemake:** native Slurm support and a file DAG, but awkward with a very large number of dynamically generated artifacts and with Python-object configs.

## Consequences
- Determinism of IDs depends on canonical serialisation, which tests enforce: key order, float formatting and default values must be stable.
- Any change to a config value changes the hash and therefore triggers recomputation. Changing a default in a schema changes every hash that uses that default, so schema defaults must be versioned deliberately (`schema_version` field).
