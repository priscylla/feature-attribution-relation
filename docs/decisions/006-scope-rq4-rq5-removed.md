# ADR-006: Research scope narrowed to model performance (RQ4 and RQ5 removed)

- Status: Accepted
- Date: 2026-12-17
- Decided by: project lead

## Context
The original design had five research questions. RQ4 (mechanisms: dataset properties, learned-function characteristics and prediction-level properties) and RQ5 (explanation quality: whether agreement is associated with faithfulness) widened the study well beyond its core. The project lead chose to focus on model performance, at the global and local levels.

## Decision
- **Retained research questions:**
  - **RQ1 Generalizability:** is the performance–agreement relationship consistent across datasets, architectures and attribution methods?
  - **RQ2 Robustness:** does it persist regardless of training progression and the mechanism used to vary performance?
  - **RQ3 Local predictive behavior:** how are predicted probabilities, confidence, correctness and predicted class associated with instance-level agreement?
- **Removed:** RQ4 (mechanisms) and RQ5 (explanation quality).
- **Experiments retained:** E1 (training dynamics), E2 (label noise), E3 (training size), E4 (independent models), E5 (performance-matched models), E6 (negative controls and distribution shifts), E9 (local prediction analysis).
- **Experiments dropped:** E7 (mechanistic experiments on synthetic data) and E8 (explanation quality: faithfulness and robustness).
- The *why* of the global relationship is addressed only through RQ3/E9: decomposing global agreement into the composition of instances over confidence and correctness versus change within strata. This decomposition is associational, not causal.
- The synthetic data source stays as built, for automated tests and controlled sanity checks. No mechanistic experiments will be built on it.
- Dataset properties, such as the share of binary features, are recorded descriptively only. They are not modelled as explanatory variables of the relationship.

## Consequences
- **No claims about faithfulness or explanation quality.** Attribution agreement is reported as agreement only. The paper must state explicitly that agreement does not imply faithfulness and that this question is out of scope.
- **Fewer pipeline stages:** no faithfulness stage (perturbation/deletion curves) is needed.
- **Open recommendation (decision pending, project lead):** even without RQ4, near-linear models make gradient-based methods agree almost by construction, and early checkpoints are close to linear. Agreement could therefore rise with performance for reasons unrelated to performance itself, which threatens the interpretation of RQ1/RQ2. The recommendation is to log cheap per-checkpoint model-complexity proxies (e.g. weight norms, fraction of active ReLU units, R² of a linear surrogate) as **control variables**, not as a research question. To be decided before M3 (models and checkpointing).
