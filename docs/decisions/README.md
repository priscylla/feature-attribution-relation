# Decision log (ADRs)

Each methodological or consequential architectural decision gets one record. Records are append-only: to change a decision, add a new ADR that supersedes the old one and update the old record's status.

| ADR | Title | Status |
|---|---|---|
| [001](001-config-and-orchestration.md) | Configuration and orchestration | Accepted |
| [002](002-numeric-only-primary-benchmark.md) | Numeric-only primary benchmark and preprocessing | Accepted |
| [003](003-explanation-subset.md) | Fixed, nested explanation subsets of the test set | Accepted (amended) |
| [004](004-dataset-discovery-and-selection.md) | Dataset discovery and selection | Accepted (criteria: see ADR-008) |
| [005](005-routine-engineering-defaults.md) | Routine engineering defaults | Accepted |
| [006](006-scope-rq4-rq5-removed.md) | Scope narrowed to model performance (RQ4, RQ5 removed) | Accepted (amended) |
| [007](007-dataset-rules.md) | Dataset-specific rules: missing-value sentinels, positive class, unresolved conventions | Accepted |
| [008](008-benchmark-selection.md) | Benchmark selection (criteria C1–C10), amendments (expansion, C5 ≥ 500, banded C6, data origin, external repositories, benchmark-v5, freeze, numerical criterion C11 and final benchmark-v6) | Accepted |
| [009](009-cache-invalidation-and-integrity.md) | Cache invalidation via stage implementation versions; artifact integrity | Accepted |
| [010](010-attribution-libraries-and-target.md) | Attribution libraries, unified interface, primary target (positive-class logit); amendment: revised ten-method set (Feature Ablation, DeepSHAP) | Accepted (amended; method configuration pending, see M5 proposal) |
| [011](011-models-training-and-records.md) | Models, training, checkpoints and prediction records (M3); amendment: final protocol (10,000 steps, tolerance-based selection) | Accepted (amended) |
| [012](012-evaluation.md) | Evaluation of model states and statistical analysis protocol (M4) | Accepted (amended); protocol superseded by SAP v2.0 (ADR-014) |
| [013](013-attribution-generation.md) | Feature-attribution generation (M5): configuration, stability criterion, escalation, numerical checks; amendment 1 (numerical corrections), amendment 2 (probability-target sensitivity design) | Accepted (amended; M5 closed 2026-12-19) |
| [014](014-agreement-and-analysis-plan.md) | Attribution agreement (M6) and the frozen statistical analysis plan v2.0; corrections after review; implementation of the matched-dataset k comparison | Accepted (M6 closed 2026-12-20; implementation addendum 2026-12-21) |
| [015](015-stage-runner-and-streaming-analysis.md) | Stage runner, dry run, resumable parallel execution, streaming analysis (M7) | Accepted (amended after review; M7 closed 2026-12-20) |
| [016](016-visualization-and-subset-size.md) | Scientific visualisation and nested explanation-subset size evaluation (M8); corrections after review; visualisation and reporting revision; final figure decisions and table ST1 | Accepted (amended three times) |
| [017](017-phase1-closure-corrections.md) | Phase 1 closure corrections: uniform labelled-checkpoint coverage, correctness thresholds, probability-bin summaries (fixed bins), degenerate-vector report tests, family-level reasons | Accepted (implemented 2026-12-21; Phase 1 closed) |
| [018](018-phase2-e1-e9-production-planning.md) | Phase 2 E1/E9 production planning: configuration, Euler with PBS Pro, fresh store, code and environment freeze, validation slice, blinding, roadmap order (P2.0 D1–D10) | Accepted (planning only; no execution authorised) |

## Template

```markdown
# ADR-NNN: Title

- Status: Proposed | Accepted | Superseded by ADR-MMM
- Date: YYYY-MM-DD
- Decided by: (who approved)

## Context
## Decision
## Alternatives considered
## Consequences (scientific and engineering)
```
