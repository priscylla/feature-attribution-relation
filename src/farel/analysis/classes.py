"""Analysis classes of SAP v2.0 §9.4, assigned to every estimand specification.

An estimand specification is a dict over ``stage.SPEC_KEYS`` (model, target, analysis,
checkpoint, metric, policy, variant, estimator, performance, predictor, measure). Its class:

1. ``exploratory``: logistic regression (all estimands, including the probability target).
2. ``confirmatory`` / ``secondary``: an exact match of a hypothesis specification (H1, H3a,
   H3b; S1a, S1b, S3a, S3b, S4). H2 and S2 are pending (E4).
3. ``descriptive_heterogeneity``: per pair, family cells, within/between family,
   family-balanced and leave-one-method-out (trajectory and local heterogeneity).
4. ``supplementary``: confidence-band comparisons.
5. ``sensitivity``: any listed sensitivity component (k = 5 and 10; SA0, SRA0; available pairs;
   numerical-flag exclusion; matched instances; initialisation included; subset ROC-AUC;
   first differences; labelled checkpoints other than the primary for RQ3; the probability
   target; correctness with both classes required; alternative correctness thresholds;
   temperature scaling of probability-binned summaries).
6. ``complementary``: any listed complementary component (Spearman, Kendall and cosine
   agreement; r_P and tau_b for H1; FA_adj; unadjusted pooled, equal-weighted and per-class
   RQ3 estimates; median difference and Cliff's delta; descriptive summaries by
   probability bin).
7. ``descriptive``: agreement levels (never tested).
8. ``exploratory``: any remaining combination not listed in the SAP (for example a secondary
   metric combined with a secondary H1 variant).

Every applicable component is kept in ``tags`` so that, for example, a Pearson H1 under
available pairs is ``sensitivity`` with the tags ``sensitivity: available_pairs`` and
``complementary: pearson``. Classes govern interpretation only: the confirmatory and secondary
corrections apply exclusively to the hypothesis table (Holm; BY with BH sensitivity); for
every other class family-level p-values are descriptive and support no significance claim.
"""

from __future__ import annotations

from typing import Any

CONFIRMATORY, SECONDARY = "confirmatory", "secondary"
COMPLEMENTARY, SENSITIVITY = "complementary", "sensitivity"
SUPPLEMENTARY, DESCRIPTIVE = "supplementary", "descriptive"
HETEROGENEITY, EXPLORATORY = "descriptive_heterogeneity", "exploratory"
CLASSES = (CONFIRMATORY, SECONDARY, COMPLEMENTARY, SENSITIVITY, SUPPLEMENTARY, DESCRIPTIVE,
           HETEROGENEITY, EXPLORATORY)
INFERENTIAL_USE = {CONFIRMATORY: "Holm (m = 4)", SECONDARY: "BY (BH sensitivity)"}

_SENS_POLICIES = ("available_pairs", "flag_excluded", "matched_instances")
_SECONDARY_METRICS = ("sa_k3", "ra_k3", "sra_k3")


def _components(spec: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """Sensitivity, complementary and secondary components of a specification."""
    sens: list[str] = []
    comp: list[str] = []
    sec: list[str] = []
    a, metric = spec["analysis"], spec["metric"]
    if spec["target"] == "probability":
        sens.append("probability target")
    if metric.endswith(("_k5", "_k10")):
        sens.append(f"k = {metric.rsplit('_k', 1)[1]}")
    if metric.startswith(("sa0_", "sra0_")):
        sens.append(f"{metric.split('_')[0].upper()} (no zero-zero credit)")
    if metric in ("spearman", "kendall", "cosine"):
        comp.append(f"{metric} agreement")
    if metric in _SECONDARY_METRICS:
        sec.append(f"{metric.split('_')[0].upper()}@3")
    if spec["policy"] in _SENS_POLICIES:
        sens.append(spec["policy"])
    if a == "trajectory":
        if spec["variant"] in ("init_included", "first_differences"):
            sens.append(spec["variant"])
        if spec["performance"] == "roc_auc_subset":
            sens.append("subset ROC-AUC")
        if spec["estimator"] in ("pearson", "kendall"):
            comp.append(f"{spec['estimator']} association")
        if spec["variant"] in ("early", "late"):
            sec.append(f"{spec['variant']} regime")
        if spec["estimator"] == "partial_step":
            sec.append("partial on step")
    if a in ("local", "correctness", "probability_bin") and spec["checkpoint"] not in (
            "primary", ""):
        sens.append(f"checkpoint {spec['checkpoint']}")
    if a == "local":
        est, pred = spec["estimator"], spec["predictor"]
        if pred == "logit":
            if est == "pooled":
                sec.append("positive-class logit (unadjusted)")
            elif est in ("class0", "class1"):
                comp.append("positive-class logit, per class")
            else:
                sec.append(f"positive-class logit, {est} (not specified)")
        elif est in ("pooled", "equal_weighted", "class0", "class1"):
            comp.append(f"{est} RQ3 estimate")
    if a == "correctness":
        if spec["estimator"] == "both_required":
            sens.append("correctness, both classes required")
        if spec["measure"] in ("median_diff", "cliffs_delta"):
            comp.append(spec["measure"])
        if spec["measure"] == "mean_diff" and spec["estimator"] == "eligible_classes":
            sec.append("correct minus incorrect")
    if a == "correctness" and str(spec["variant"]).startswith("threshold:"):
        sens.append(f"correctness threshold {spec['variant'].split(':', 1)[1]}")
    if a == "probability_bin":
        comp.append("descriptive summary by probability bin")
        if spec["variant"] == "temperature_scaled":
            sens.append("temperature scaling")
    if a == "level_fa_adj":
        comp.append("FA_adj")
    return sens, comp, sec


def classify(spec: dict[str, Any], hypothesis_index: dict[tuple, tuple[str, str]],
             keys: list[str]) -> dict[str, str]:
    """Class, hypothesis label (if any), tags and inferential use of one specification."""
    hyp = hypothesis_index.get(tuple(spec[k] for k in keys))
    sens, comp, sec = _components(spec)
    tags = ([f"sensitivity: {t}" for t in sens] + [f"complementary: {t}" for t in comp]
            + [f"secondary component: {t}" for t in sec])
    a = spec["analysis"]
    if spec["model"] == "logistic":
        cls = EXPLORATORY
        tags = ["exploratory: logistic regression", *tags]
    elif hyp is not None:
        cls = CONFIRMATORY if hyp[0] == "primary" else SECONDARY
    elif a in ("trajectory_heterogeneity", "local_heterogeneity"):
        cls = HETEROGENEITY
    elif a == "confidence_bands":
        cls = SUPPLEMENTARY
    elif sens:
        cls = SENSITIVITY
    elif comp:
        cls = COMPLEMENTARY
    elif a == "level":
        cls = DESCRIPTIVE
    else:
        cls = EXPLORATORY
        tags = ["exploratory: combination not listed in SAP v2.0 §9.4", *tags]
    return {"class": cls, "hypothesis": "" if hyp is None or cls == EXPLORATORY else hyp[1],
            "class_tags": " | ".join(tags),
            "inferential_use": INFERENTIAL_USE.get(cls, "none (descriptive p only)")}
