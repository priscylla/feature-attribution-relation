# Guidelines for agents and contributors

These rules apply throughout every development phase of this project.

## Version control

- **Branch:** commit directly to `main`. Do not create development, feature or other branches.
- **Identity:** commits use the repository-local identity, for both author and committer:

  ```bash
  git config --local user.name "Priscylla Silva"
  git config --local user.email "mss.priscylla@gmail.com"
  ```

  Before committing, verify the effective configuration and the current branch:

  ```bash
  git config --show-origin --get user.name
  git config --show-origin --get user.email
  git branch --show-current   # must print: main
  ```

- **No AI co-author signatures:** commit messages must not contain `Co-Authored-By` lines or other AI attribution.
- **Incremental commits:** make meaningful, incremental commits for completed and *validated* milestones (lint and tests pass before committing).
- **What to commit:** source code, decision records, documentation, configuration files, automated tests, and reviewed snapshots explicitly approved for versioning (e.g. dataset inventory snapshots, the benchmark manifest).
- **What never to commit:** downloaded/raw datasets, caches (`data/cache/`), generated artifacts (`artifacts/`), temporary reports (`reports/generated/`), large computational outputs, credentials, and local environment files (`.venv/`, editor settings).
- **Milestone report:** after completing each milestone, report the commit hash, commit message, test summary and known limitations.

## Research collaboration

- Methodological, experimental, statistical or consequential architectural decisions require the project lead's approval before implementation. Present alternatives, trade-offs and a recommendation.
- Record approved decisions as ADRs in [docs/decisions/](docs/decisions/README.md); supersede rather than rewrite accepted ADRs.
- Do not advance to a new development phase without explicit authorization.
- Never fabricate results or assume hypotheses hold. Do not treat correlation as causation, prediction confidence as correctness, or attribution agreement as explanation faithfulness.
- Routine, reversible engineering choices may be made without blocking, but must be documented.

## Development

```bash
uv sync
uv run ruff check src tests
uv run pytest              # offline suite
uv run pytest -m network   # tests that download from OpenML
```
