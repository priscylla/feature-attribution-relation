# ADR-005: Routine engineering defaults

- Status: Accepted (reversible; any of these may be changed on request)
- Date: 2026-12-16
- Decided by: proposed by assistant; included in the approved Phase 1 plan

| Topic | Default | Reason |
|---|---|---|
| Environment | `uv`, Python 3.12 pinned (`.python-version`) | Broadest compatibility with PyTorch, Captum, SHAP, numba and HPC module stacks |
| Device | CPU first, device configurable | Small tabular models; bitwise determinism is far easier on CPU than on MPS/CUDA |
| Split | Stratified 60/20/20 train/val/test, seeded | Validation for model selection/early stopping; test is never used for fitting |
| Instance identity | `instance_id` = row index in the source dataset version | Stable across splits, conditions and models |
| Seeds | Hierarchical seeds derived from config hashes (`numpy.random.SeedSequence`) | Independent, reproducible streams per component |
| OpenML cache | `data/cache/openml` (gitignored) | Downloads are reproducible and never committed |
| Tables | Parquet (pyarrow); DuckDB for analysis (added at M8) | Columnar, compressed, no database server needed on HPC |
| Checkpoints | safetensors (added at M3) | Safe (no pickle), fast, framework-neutral |
| Tests | pytest + hypothesis; network tests marked `network` and skipped by default | Fast offline test suite; download tests run explicitly |
| Positive class | **Approved 2026-12-17.** Precedence: explicit `positive_class` in the dataset spec, then a documented convention (ADR-007), then the minority class (exact ties: lexicographically larger label). The mapping is decided once on the full dataset at the dataset stage, before any split or intervention, persisted with original labels (`_y_raw`) and a mapping hash, and never recomputed downstream | Does not affect ROC-AUC, confidence or correctness, but flips the sign of positive-class attributions and the meaning of p1, so it must be fixed across splits, runs, architectures, checkpoints and conditions |
| Preprocessed dtype | float32 (configurable) | Matches PyTorch model input; statistics are computed in float64 |
