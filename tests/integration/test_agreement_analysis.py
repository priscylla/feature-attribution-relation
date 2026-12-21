"""M6 stages on trained synthetic runs: vector diagnostics, agreements and the SAP v2.0
analysis (integration, caching, integrity, reproducibility and stage-version digests).

Refresh the digests after a deliberate change (and a stage-version bump):
``FAREL_UPDATE_STAGE_DIGESTS=1 uv run pytest tests/integration/test_agreement_analysis.py``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from farel.agreement.metrics import pairwise_agreement
from farel.agreement.pairs import METHODS, N_PAIRS
from farel.agreement.specs import AgreementConfig
from farel.agreement.stage import (
    AGR_STAGE,
    AGR_STAGE_VERSION,
    VD_STAGE,
    VD_STAGE_VERSION,
    load_agreement_meta,
    load_agreements,
    load_vector_diagnostics,
    materialize_agreements,
    materialize_vector_diagnostics,
)
from farel.analysis.protocol import protocol_record
from farel.analysis.specs import AnalysisConfig
from farel.analysis.stage import (
    ANALYSIS_STAGE,
    ANALYSIS_STAGE_VERSION,
    load_analysis_meta,
    load_analysis_table,
    run_analysis,
)
from farel.attribution.experiment import labelled_steps
from farel.attribution.specs import (
    AttributionSettings,
    GradientShapSpec,
    KernelShapSpec,
    LimeSpec,
    SmoothGradSpec,
)
from farel.attribution.stage import attribute_run, load_attributions, materialize_background
from farel.data.pipeline import DataBuildConfig, build_data
from farel.data.specs import EvalSubsetConfig, SyntheticDatasetSpec
from farel.evaluation.specs import EvaluationConfig
from farel.evaluation.stage import evaluate_run
from farel.hashing import content_hash
from farel.models.selection import select_run
from farel.models.specs import (
    CheckpointSelectionRule,
    LogisticSpec,
    MLPSpec,
    RunSpec,
    TrainingCheckpointSchedule,
    TrainingConfig,
)
from farel.models.training import load_run_info, train_run
from farel.storage import ArtifactStore, read_parquet

DIGEST = Path(__file__).resolve().parents[1] / "data" / "agreement_stage_digest.json"
DATA = DataBuildConfig(
    datasets=(SyntheticDatasetSpec(n_samples=600, n_features=6, n_informative=3,
                                   n_interactions=1, seed=11),),
    eval_subset=EvalSubsetConfig(max_size=40),
)
TRAIN = TrainingConfig(max_steps=60, checkpoints=TrainingCheckpointSchedule(n_points=12))
FAST = AttributionSettings(
    methods=(*(s for s in AttributionSettings().methods
               if s.method not in ("smoothgrad", "gradient_shap", "kernel_shap", "lime")),
             SmoothGradSpec(n_samples=8), GradientShapSpec(n_samples=40),
             KernelShapSpec(n_samples=200), LimeSpec(n_samples=200)),
    background={"size": 20},
)
AGREE = AgreementConfig()
ANALYSIS = AnalysisConfig(n_boot=200)


def planned_of(store: ArtifactStore, rows: pd.DataFrame) -> pd.DataFrame:
    """The planned units of this hand-built experiment (every row is planned)."""
    from farel.analysis.inputs import run_condition

    return rows.assign(condition_id=[run_condition(store, r) for r in rows.run_id])[
        ["dataset_key", "model", "condition_id", "seed", "target"]]


def build(root: Path) -> dict:
    """Train two runs, evaluate, attribute (logit: all steps; probability: labelled steps),
    then compute vector diagnostics, agreements and the analysis."""
    store = ArtifactStore(root)
    d = build_data(DATA, store, root / "cache").iloc[0]
    bg = materialize_background(store, d.prepared_id, FAST.background)
    rows = []
    for model in (MLPSpec(hidden=(8,)), LogisticSpec()):
        rid = train_run(store, d.prepared_id, d.dataset_key,
                        RunSpec(model=model, training=TRAIN, seed=0))
        sel = select_run(store, rid, CheckpointSelectionRule())
        ev = evaluate_run(store, rid, d.split_id, d.eval_set_id, sel,
                          EvaluationConfig(bootstrap_n=0))
        by_method = {s.method: s for s in FAST.methods}
        for target, steps in (("logit", load_run_info(store, rid)["checkpoint_steps"]),
                              ("probability", labelled_steps(store, rid, sel))):
            settings = FAST.model_copy(update={"target": target})
            ids = [attribute_run(store, rid, d.prepared_id, d.eval_set_id, bg, by_method[m],
                                 settings, list(steps)) for m in METHODS]
            vds = [materialize_vector_diagnostics(store, a, AGREE) for a in ids]
            agr = materialize_agreements(store, ids, AGREE)
            rows.append({"dataset_key": d.dataset_key, "model": model.kind, "seed": 0,
                         "run_id": rid, "evaluation_id": ev, "agreement_id": agr,
                         "vector_diagnostics_ids": vds, "target": target,
                         "attribution_ids": ids})
    rows = pd.DataFrame(rows)
    units = pd.DataFrame({"dataset_key": [d.dataset_key], "family": ["synthetic-family"],
                          "origin": ["simulated"]})
    aid = run_analysis(store, rows, ANALYSIS, units, planned=planned_of(store, rows))
    return {"store": store, "rows": rows, "analysis_id": aid, "units": units}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return build(tmp_path_factory.mktemp("m6") / "artifacts")


def test_agreements_match_direct_computation(built):
    store, rows = built["store"], built["rows"]
    for r in rows.itertuples():
        meta = load_agreement_meta(store, r.agreement_id)
        assert meta["k_eligible"] == {"3": True, "5": True, "10": False}  # d = 6
        assert meta["methods"] == list(METHODS)
        pairs = load_agreements(store, r.agreement_id)
        frames = [load_attributions(store, a) for a in r.attribution_ids]
        n_rows = len(frames[0])
        assert len(pairs) == n_rows * N_PAIRS
        assert "fa_k10" not in pairs and "fa_k5" in pairs
        A = np.stack([f[[c for c in f.columns if c.startswith("a0")]].to_numpy() for f in frames],
                     axis=1)
        direct = pairwise_agreement(A, (3, 5))
        for col in ("fa_k3", "sra_k3", "ra_k5", "spearman", "kendall", "cosine"):
            stored = pairs[col].to_numpy().reshape(-1, N_PAIRS)
            np.testing.assert_allclose(stored, direct[col], atol=1e-6, equal_nan=True)
        assert (pairs["rank_status"].to_numpy().reshape(-1, N_PAIRS) == direct["rank_status"]).all()


def test_vector_diagnostics_cover_every_vector(built):
    store, rows = built["store"], built["rows"]
    for r in rows.itertuples():
        for a, vd in zip(r.attribution_ids, r.vector_diagnostics_ids, strict=True):
            dg = load_vector_diagnostics(store, vd)
            assert len(dg) == len(load_attributions(store, a))
            assert {"vector_status", "n_zero", "zero_fraction", "n_unique_values",
                    "n_unique_magnitudes", "l1_norm", "l2_norm", "max_abs", "magnitude_range",
                    "numerical_flags", "attribution_target", "tie_group_size_k3",
                    "boundary_gap_rel_k5"} <= set(dg.columns)
            assert (dg["attribution_target"] == r.target).all()


def test_analysis_outputs_and_hypotheses(built):
    store, aid = built["store"], built["analysis_id"]
    meta = load_analysis_meta(store, aid)
    assert meta["protocol"] == protocol_record()
    hyp = load_analysis_table(store, aid, "hypotheses")
    assert list(hyp[hyp.family == "primary"].hypothesis) == ["H1", "H2", "H3a", "H3b"]
    assert len(hyp) == 4 + 3 + 3 + 3 + 3 + 3 + 2
    assert hyp.loc[hyp.hypothesis == "H2", "status"].iloc[0].startswith("pending")
    # one family only: every test is untestable; p = 1 is a placeholder, raw p undefined
    assert hyp["p_raw"].isna().all() and hyp["p_placeholder_used"].all()
    assert hyp["reject"].isna().all()
    state = load_analysis_table(store, aid, "state_agreement")
    assert set(state.policy) == {"complete_case", "available_pairs", "flag_excluded"}
    assert {"n_subset", "n_eligible", "n_excluded", "coverage_pct", "status"} <= set(state)
    # numerical-flag exclusion: every flagged instance-checkpoint is excluded at state level
    inst = load_analysis_table(store, aid, "instance_agreement")
    fx = state[(state.metric == "fa_k3") & (state.policy == "flag_excluded")]
    n_flagged = int((inst["flagged"] & np.isfinite(inst["fa_k3__cc"])).sum())
    assert int(fx["n_flag_excluded"].sum()) == n_flagged
    assert int(fx["n_eligible"].sum()) == int(np.isfinite(inst["fa_k3__cc"]).sum()) - n_flagged
    fa = state[(state.metric == "fa_k3") & (state.target == "logit")]
    assert np.isfinite(fa["mean_fa_adj"]).any() and (fa["chance_k_over_d"] == 0.5).all()
    runs = load_analysis_table(store, aid, "run_estimates")
    h1 = runs[(runs.analysis == "trajectory") & (runs.metric == "fa_k3")
              & (runs.policy == "complete_case") & (runs.variant == "overall")
              & (runs.estimator == "spearman") & (runs.performance == "roc_auc_test")]
    assert len(h1) == 2 and set(h1.model) == {"mlp", "logistic"}
    assert set(runs.analysis) >= {"trajectory", "local", "correctness", "level",
                                  "level_fa_adj", "trajectory_heterogeneity",
                                  "local_heterogeneity"}
    local = runs[(runs.analysis == "local") & (runs.target == "probability")]
    assert len(local) and set(local.checkpoint) <= {"primary", "min_val_loss",
                                                    "max_val_roc_auc", "final"}
    assert not ((runs.analysis == "trajectory") & (runs.target == "probability")).any()
    comp = load_analysis_table(store, aid, "target_comparison")
    assert len(comp) and (comp["n_matched"] <= comp["n_logit_eligible"]).all()
    fam = load_analysis_table(store, aid, "family_inference")
    assert (fam["sign_test_status"].str.startswith("untestable")).all()
    # SAP v2.0 §9.4 classes (correction: previously every MLP estimand was "confirmatory")
    assert set(fam.loc[fam.model == "logistic", "class"]) == {"exploratory"}
    mlp = fam[fam.model == "mlp"]
    assert set(mlp["class"]) >= {"confirmatory", "secondary", "complementary", "sensitivity",
                                 "descriptive", "descriptive_heterogeneity"}
    conf = mlp[mlp["class"] == "confirmatory"]
    assert sorted(conf.hypothesis) == ["H1", "H3a", "H3b"]
    assert sorted(mlp.loc[mlp["class"] == "secondary", "hypothesis"]) == sorted(
        h for h in hyp.hypothesis if h not in ("H1", "H2", "H3a", "H3b")
        and not h.startswith("H2["))
    assert (fam.loc[~fam["class"].isin(["confirmatory", "secondary"]), "inferential_use"]
            .str.startswith("none")).all()
    assert (comp["status"] == "ok").all() == (comp["n_matched"] >= 30).all()
    assert {"reason", "n_undefined_pairs", "n_instances"} <= set(
        load_analysis_table(store, aid, "exclusions").columns)
    partial = runs[(runs.estimator == "partial_step")]
    coll = partial["status"] == "undefined: control collinear"
    assert (partial.loc[coll, "collinear_with_step"].isin(["performance", "agreement", "both"])
            ).all()
    for name in ("instance_agreement", "state_pair_means", "state_heterogeneity",
                 "state_local", "correctness", "coverage", "dataset_estimates",
                 "family_estimates"):
        assert len(load_analysis_table(store, aid, name))


def test_caching_and_integrity(built):
    store, rows = built["store"], built["rows"]
    before = {s: set(store.list_ids(s)) for s in (VD_STAGE, AGR_STAGE, ANALYSIS_STAGE)}
    for r in rows.itertuples():
        assert materialize_agreements(store, r.attribution_ids, AGREE) == r.agreement_id
    assert run_analysis(store, rows, ANALYSIS, built["units"],
                        planned=planned_of(store, rows)) == built["analysis_id"]
    assert {s: set(store.list_ids(s)) for s in before} == before
    for stage, ids in before.items():
        for i in ids:
            assert store.verify(stage, i) == []


def test_bitwise_reproducible_in_a_fresh_store(built, tmp_path):
    other = build(tmp_path / "artifacts")
    a, b = built["store"], other["store"]
    assert other["analysis_id"] == built["analysis_id"]
    for stage in (VD_STAGE, AGR_STAGE, ANALYSIS_STAGE):
        assert sorted(a.list_ids(stage)) == sorted(b.list_ids(stage))
        for i in a.list_ids(stage):
            fa = {k: v["sha256"] for k, v in a.marker(stage, i)["files"].items()}
            fb = {k: v["sha256"] for k, v in b.marker(stage, i)["files"].items()}
            assert fa == fb, (stage, i)


def _digest(df: pd.DataFrame) -> list:
    out = []
    for c in sorted(df.columns):
        v = df[c].to_numpy()
        if np.issubdtype(v.dtype, np.floating):
            out.append([None if np.isnan(x) else round(float(x), 6) for x in v])
        else:
            out.append([x.item() if hasattr(x, "item") else str(x) for x in v])
    return out


def test_stage_outputs_match_versions(built):
    store, rows, aid = built["store"], built["rows"], built["analysis_id"]
    parts = []
    for r in rows.itertuples():
        parts.append(_digest(load_agreements(store, r.agreement_id)))
        parts.append(_digest(load_vector_diagnostics(store, r.vector_diagnostics_ids[0])))
    # the analysis_id provenance column changes with every version bump: not content
    analysis = [_digest(load_analysis_table(store, aid, n).drop(columns=["analysis_id"]))
                for n in
                ("state_agreement", "run_estimates", "hypotheses")]
    current = {"versions": [VD_STAGE_VERSION, AGR_STAGE_VERSION, ANALYSIS_STAGE_VERSION],
               "digest": content_hash(parts, length=None),
               "analysis_digest": content_hash(analysis, length=None)}
    if os.environ.get("FAREL_UPDATE_STAGE_DIGESTS") == "1":
        DIGEST.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        return
    recorded = json.loads(DIGEST.read_text())
    assert recorded["versions"] == current["versions"], "stage versions changed; refresh"
    assert recorded["digest"] == current["digest"], (
        "vector_diagnostics/agreements output changed without a stage-version bump")
    assert recorded["analysis_digest"] == current["analysis_digest"], (
        "analyses output changed without a stage-version bump")


def test_attribution_artifacts_never_created_by_m6(built):
    """M6 reads attributions; the attribution parquet files are unchanged by M6 stages."""
    store, rows = built["store"], built["rows"]
    for r in rows.itertuples():
        for a in r.attribution_ids:
            assert store.verify("attributions", a) == []
    vd = read_parquet(store.path(VD_STAGE, rows.iloc[0].vector_diagnostics_ids[0])
                      / "diagnostics.parquet")
    assert vd["vector_status"].isin([0, 1, 2, 3, 4]).all()
