# ADR-007: Dataset-specific rules (missing-value sentinels, positive class, unresolved conventions)

- Status: Accepted
- Date: 2026-12-17
- Decided by: project lead

## Context
Some datasets encode missing measurements with numeric values (e.g. zeros in the Pima Indians Diabetes data). Treating such values as real measurements distorts both models and attributions, but treating values as missing without documentation is an undocumented assumption. Some datasets also document which class is "positive".

## Decision
1. **No universal sentinel policy.** Values (e.g. zeros) are never automatically interpreted as missing.
2. **Explicit, versioned rules** in `configs/datasets/dataset_rules.yaml` (with `rules_version`), one entry per dataset:
   - `missing_value_sentinels`: allowed **only** when reliable source documentation identifies the values as missing; the source is mandatory. Matching values are replaced by NaN at the dataset stage, before typing. Imputation statistics are fitted on the training partition only (ADR-002).
   - `positive_class`: a documented positive-class convention, with its source. Precedence: explicit dataset spec > documented rule > minority-class default (ADR-005).
   - `unresolved_conventions`: suspected but undocumented conventions, with description and evidence; `action: exclude`. The dataset is excluded from the pipeline (`DatasetNotEligibleError`) and from the inventory (reason `unresolved_missing_value_convention`), and the exclusion is documented.
3. **Identity:** a dataset's own rule entry is part of its artifact ID. Editing it changes that dataset's ID and everything downstream; editing other datasets' rules or bumping `rules_version` does not. `rules_version` and the applied rule are recorded in the dataset metadata, along with the number of sentinel replacements per feature.
4. **Diabetes (openml-37):** positive class `tested_positive` is documented (OpenML description, section 9). Its implausible zeros (plas 5, pres 35, skin 227, insu 374, mass 11 of 768) are an **unresolved convention**: the source documentation states "Missing Attribute Values: None". The dataset is excluded.

## Consequences
- Datasets with undocumented sentinel conventions that are *not* known to us remain undetected. This is a limitation of any benchmark built from public repositories and will be stated as such.
- Adding a documented rule later is cheap and only invalidates that dataset's artifacts.
