# ADR-018: Phase 2 E1/E9 production planning: configuration, platform, store, freeze, validation and blinding (P2.0 D1–D10)

- Status: Accepted (2026-12-21) as design and planning decisions. **They do not authorise benchmark execution or cluster access.**
- Date: 2026-12-21
- Decided by: the project lead, approving decisions D1–D10 of the P2.0 proposal ([proposals/p2.0-benchmark-execution.md](../proposals/p2.0-benchmark-execution.md), revision 1, commit `f08cece`). The lead selected the Euler cluster (ICMC-USP), and corrected the proposal's scheduler assumption: Euler runs Altair PBS Professional, not Slurm.
- Scope: how E1/E9 are instantiated and executed. benchmark-v6, SAP v2.0, the research questions, the hypotheses and every earlier ADR are unchanged.

## Context

Phase 2 started on 2026-12-21. P2.0 proposed:
- the production configuration (audit finding F5);
- the execution environment;
- the handling of pilot artifacts;
- the code and environment freeze;
- a validation slice with acceptance criteria fixed in advance;
- blinding;
- the roadmap order of E2–E6.

## Decision

| # | Decision |
|---|---|
| D1 | The production configuration is `configs/benchmark/e1-e9.yaml`: the approved pilot configuration with the benchmark-v6 manifest (19 datasets, 15 families) and seeds 0–4. |
| D2 | Production runs on Euler (ICMC-USP) under **PBS Pro**, CPU-only, with one computational thread per worker. |
| D3 | A fresh production store; no pilot or engineering-probe computational results are reused. Artifact identities exclude the platform, so a shared store would mix platforms silently. |
| D4 | A tagged Git commit, the frozen `uv.lock` and complete environment provenance. Containerisation only if justified. |
| D5 | The five-dataset validation slice (madelon, Santander, phoneme, wdbc, spambase; both models; seed 0) and its technical acceptance and stopping criteria, as proposed. |
| D6 | Blinding: the combined analysis and figures are not computed until the full E1/E9 run is complete **and** the E4 design is approved. Until then, only technical outputs are inspected. |
| D7 | The ADR-013 stability diagnostic on madelon and Santander is report-only. The attribution budgets stay frozen. |
| D8 | A proposal for PBS Pro execution support is prepared. The scheduler-independent runner and the Slurm support are kept. |
| D9 | A verified backup outside the production working store is required. The destination is pending. |
| D10 | Roadmap order E4 → E2 → E3 → E5 → E6, with E4 designed and approved before E1/E9 is unblinded. |

## Alternatives considered

The alternatives are listed per decision in §6 of the P2.0 proposal, revision 1:
- the local machine as the platform;
- reusing artifacts where IDs match;
- no freeze;
- a larger or smaller slice;
- computing results under restricted access instead of deferring them;
- skipping the stability diagnostic;
- manual job submission;
- another roadmap order.

## Consequences

- **Scientific:** no methodological change. The frozen design is instantiated as specified. Blinding prevents E1/E9 association results from influencing the E4 design. Logistic regression stays a separate exploratory reference.
- **Engineering:**
  - The computational plan is revised for Euler and PBS Pro (P2.0 revision 2).
  - That revision adds an HPC smoke-test stage, S0.5.
  - It proposes PBS support (D8) and lists the remaining decisions (D11–D19, and the D9 destination).
  - PBS support is implemented only after the lead approves that revision. Nothing runs on Euler before the lead approves S0.
