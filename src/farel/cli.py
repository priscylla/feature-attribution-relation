"""Command-line entry point.

    farel data build      --config configs/smoke/data.yaml
    farel data inventory  --config configs/datasets/discovery.yaml [--tier3] [--only KEY ...]
    farel data external   --inventory DIR --out DIR
    farel data manifest   --inventory DIR --out FILE --id ID [--external CSV] [--final]
    farel data snapshot   --inventory DIR [--external CSV] --prefix PATH [--manifest FILE]
    farel data verify     --manifest FILE [--out CSV]
    farel train           --config configs/pilot/m3.yaml
    farel runs select     --config FILE
    farel runs report     --config FILE --out DIR
    farel runs check-repro --config FILE [--sample K]
    farel evaluate run    --config FILE
    farel evaluate report --config FILE --out DIR
    farel attribute run | stability | check-float64 | report --config FILE
    farel store verify    [--store artifacts] [--stage STAGE ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_STORE = Path("artifacts")
DEFAULT_CACHE = Path("data/cache")
DEFAULT_OVERRIDES = Path("configs/datasets/feature_overrides.yaml")
DEFAULT_RULES = Path("configs/datasets/dataset_rules.yaml")
DEFAULT_REVIEW = Path("configs/datasets/benchmark_review.yaml")


def _cmd_data_build(args: argparse.Namespace) -> int:
    from farel.config import load_config
    from farel.data.feature_types import FeatureOverrides
    from farel.data.pipeline import DataBuildConfig, build_data
    from farel.data.rules import DatasetRules
    from farel.storage import ArtifactStore

    config = load_config(args.config, DataBuildConfig)
    manifest = build_data(
        config, ArtifactStore(args.store), Path(args.cache),
        FeatureOverrides.from_yaml(args.overrides), DatasetRules.from_yaml(args.rules),
    )
    print(manifest.to_string(index=False))
    return 0


def _cmd_data_inventory(args: argparse.Namespace) -> int:
    from farel.config import load_config
    from farel.data.discovery import (
        DiscoveryConfig,
        OpenMLMetadataProvider,
        build_inventory,
        inventory_provenance,
        run_data_checks,
        write_inventory_report,
    )
    from farel.data.feature_types import FeatureOverrides
    from farel.data.review import BenchmarkReview, apply_review
    from farel.data.rules import DatasetRules
    from farel.data.sources.openml_source import load_openml
    from farel.data.specs import FeatureTypingConfig, OpenMLDatasetSpec

    config = load_config(args.config, DiscoveryConfig)
    rules = DatasetRules.from_yaml(args.rules)
    review = BenchmarkReview.from_yaml(args.review)
    provider = OpenMLMetadataProvider(Path(args.cache))
    result = build_inventory(config, provider, Path("."), progress=print, rules=rules)
    # Reviewed exclusions are applied before tier 3 (no needless downloads).
    result["inventory"] = apply_review(result["inventory"], review)
    if args.tier3:
        cache = Path(args.cache)

        def load(data_id: int, target: str | None):
            raw = load_openml(OpenMLDatasetSpec(data_id=data_id, target=target), cache)
            return raw.X, raw.y, raw.source_types

        result = run_data_checks(
            result, load, config.criteria, FeatureTypingConfig(),
            FeatureOverrides.from_yaml(args.overrides), config.feature_overlap_threshold,
            only_keys=args.only or None, progress=print, rules=rules,
        )
        result["inventory"] = apply_review(result["inventory"], review)
    provenance = inventory_provenance(config, result, rules.rules_version,
                                      "tier1;tier2;tier3" if args.tier3 else "tier1;tier2")
    provenance["review_version"] = review.review_version
    out = write_inventory_report(result, Path(args.out), provenance)
    print(f"Report written to {out}")
    return 0


def _cmd_data_manifest(args: argparse.Namespace) -> int:
    from datetime import UTC, datetime

    import pandas as pd

    from farel.config import load_config
    from farel.data.discovery import DiscoveryConfig
    from farel.data.manifest import (
        BenchmarkManifest,
        external_manifest_entries,
        manifest_entries,
    )
    from farel.data.origin import DatasetOrigins
    from farel.data.specs import EvalSubsetConfig, SplitConfig
    from farel.storage import read_json

    inv_dir = Path(args.inventory)
    inventory = pd.read_csv(inv_dir / "inventory.csv")
    external = pd.read_csv(args.external) if args.external else None
    pending = inventory[inventory.eligibility.isin(["pending_review", "pending_data_checks"])]
    if external is not None:
        ext_pending = external[external.eligibility == "pending_review"].rename(
            columns={"external_key": "dataset_key"})
        pending = pd.concat([pending, ext_pending], ignore_index=True)
    if len(pending) and not args.allow_pending:
        print("Unresolved candidates (decide them in the review file first):")
        cols = ["dataset_key", "name", "eligibility", "review_notes"]
        print(pending[cols].to_string(index=False))
        return 1
    provenance = read_json(inv_dir / "provenance.json")
    split = SplitConfig(max_train_instances=args.max_train)
    manifest = BenchmarkManifest(
        manifest_id=args.id,
        # A manifest is final only after the project lead's approval (--final).
        status="final" if (args.final and not len(pending)) else "draft",
        created_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        description=args.description,
        criteria=load_config(args.config, DiscoveryConfig).criteria,
        split=split,
        eval_subset=EvalSubsetConfig(),
        provenance={
            "inventory_generated_at_utc": provenance["generated_at_utc"],
            "inventory_code_commit": (provenance["environment"].get("git") or {}).get("commit"),
            "dataset_rules_version": provenance["dataset_rules_version"],
            "review_version": provenance.get("review_version"),
            "sources": [{k: s.get(k) for k in ("label", "kind", "ids", "path", "version_info")}
                        for s in provenance["sources"]],
            "tiers_run": provenance["tiers_run"],
        },
        entries=tuple(
            manifest_entries(inventory, split.test_frac, DatasetOrigins.from_yaml(args.origins))
            + (external_manifest_entries(external, split.test_frac,
                                         DatasetOrigins.from_yaml(args.origins),
                                         Path(args.cache) / "external")
               if external is not None else [])),
    )
    header = ("# Benchmark manifest (ADR-008). Generated by `farel data manifest`; do not edit.\n"
              "# Changes require a new manifest id and project-lead approval.\n")
    manifest.to_yaml(args.out, header)
    print(f"Manifest {manifest.manifest_id} ({manifest.status}) with "
          f"{len(manifest.entries)} datasets written to {args.out}")
    return 0


def _cmd_data_external(args: argparse.Namespace) -> int:
    from farel.config import load_config
    from farel.data.discovery import DiscoveryConfig
    from farel.data.external_screening import run_external_screening
    from farel.data.feature_types import FeatureOverrides
    from farel.data.review import BenchmarkReview
    from farel.data.rules import DatasetRules

    res = run_external_screening(
        Path(args.inventory), Path(args.out), Path(args.cache),
        load_config(args.config, DiscoveryConfig).criteria, DatasetRules.from_yaml(args.rules),
        BenchmarkReview.from_yaml(args.review), FeatureOverrides.from_yaml(args.overrides),
        progress=print,
    )
    print(res.eligibility.value_counts().to_string())
    print(f"External screening written to {args.out}")
    return 0


def _cmd_data_snapshot(args: argparse.Namespace) -> int:
    import pandas as pd

    from farel.data.external_screening import write_screening_snapshot
    from farel.data.manifest import BenchmarkManifest
    from farel.storage import read_json

    inv_dir = Path(args.inventory)
    prefix = Path(args.prefix)
    provenance: dict = {"openml_screening": read_json(inv_dir / "provenance.json")}
    external = Path(args.external) if args.external else None
    if external is not None:
        provenance["external_screening"] = read_json(external.parent / "external_provenance.json")
        cats = {name: pd.read_csv(external.parent / f"{name}.csv")
                for name in ("uci_catalogue", "pmlb_catalogue")
                if (external.parent / f"{name}.csv").exists()}
        if "uci_catalogue" in cats:
            uci = cats["uci_catalogue"]
            provenance["uci_catalogue"] = {
                "list_api": "https://archive.ics.uci.edu/api/datasets/list?filter=python",
                "n_datasets": len(uci),
                "pages_inaccessible": [str(s) for s in uci.loc[uci.page_error.fillna(False)
                                                                .astype(bool), "source_id"]],
                "pages_retrieved_utc": str(uci["retrieved_utc"].iloc[0]),
            }
        if "pmlb_catalogue" in cats:
            provenance["pmlb_catalogue"] = {
                "commit": provenance["external_screening"].get("pmlb_commit"),
                "n_binary_datasets": len(cats["pmlb_catalogue"]),
            }
    manifest = BenchmarkManifest.from_yaml(args.manifest) if args.manifest else None
    names = [f"{prefix.name}-screening-openml.csv"]
    if external is not None:
        names.append(f"{prefix.name}-screening-external.csv")
    names.append(f"{prefix.name}-related-pairs.csv")
    provenance["snapshot"] = {
        "files": names,
        "manifest": (f"{args.manifest} (status {manifest.status})" if manifest else None),
        "command": "farel data snapshot",
    }
    if args.note:
        provenance["snapshot"]["working_tree_note"] = args.note
    for p in write_screening_snapshot(inv_dir, external, prefix, provenance):
        print(f"wrote {p}")
    return 0


def _cmd_data_verify(args: argparse.Namespace) -> int:
    from farel.data.external_screening import verify_benchmark
    from farel.data.feature_types import FeatureOverrides
    from farel.data.manifest import BenchmarkManifest
    from farel.data.rules import DatasetRules
    from farel.storage import ArtifactStore

    manifest = BenchmarkManifest.from_yaml(args.manifest)
    threshold = args.max_abs_z
    if threshold is None:
        threshold = manifest.criteria.max_abs_standardized_value
    table = verify_benchmark(manifest, ArtifactStore(args.store), Path(args.cache),
                             FeatureOverrides.from_yaml(args.overrides),
                             DatasetRules.from_yaml(args.rules), max_abs_z=threshold)
    print(table.to_string(index=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
    bad = table[(table.integrity_problems != "")
                | (table.positive_label.astype(str) != table.manifest_positive_label.astype(str))]
    c11 = table[~table.c11_pass] if "c11_pass" in table else table.iloc[:0]
    missing = len(manifest.entries) - len(table)
    print(f"{manifest.manifest_id}: {len(table)} datasets built, {len(bad)} with problems, "
          f"{missing} missing, {len(c11)} violating C11"
          + (f" (|z| > {threshold:g}): {', '.join(c11.dataset_key)}" if len(c11) else ""))
    return 1 if (len(bad) or missing or len(c11)) else 0


def _experiment_inputs(args: argparse.Namespace):
    from farel.data.feature_types import FeatureOverrides
    from farel.data.rules import DatasetRules
    from farel.models.experiment import load_experiment
    from farel.storage import ArtifactStore

    return (load_experiment(args.config), ArtifactStore(args.store), Path(args.cache),
            FeatureOverrides.from_yaml(args.overrides), DatasetRules.from_yaml(args.rules))


def _cmd_train(args: argparse.Namespace) -> int:
    from farel.models.experiment import run_experiment

    cfg, store, cache, overrides, rules = _experiment_inputs(args)
    runs = run_experiment(cfg, store, cache, overrides, rules, progress=print)
    print(runs.to_string(index=False))
    return 0


def _cmd_runs_select(args: argparse.Namespace) -> int:
    from farel.models.experiment import select_experiment
    from farel.models.selection import load_selection

    cfg, store, cache, overrides, rules = _experiment_inputs(args)
    runs = select_experiment(cfg, store, cache, overrides, rules)
    for r in runs.itertuples():
        sel = load_selection(store, r.selection_id)
        steps = {k: (sel[k] or {}).get("step") for k in ("primary", "max_val_roc_auc",
                                                          "min_val_loss")}
        print(f"{r.run_id}: {steps}")
    print(f"{len(runs)} runs; {int(runs.selection_created.sum())} new selection artifacts "
          f"(rule: tolerance {cfg.selection.tolerance})")
    return 0


def _cmd_runs_report(args: argparse.Namespace) -> int:
    import pandas as pd

    from farel.models.experiment import planned_runs
    from farel.models.report import learning_curves, run_summary
    from farel.models.training import RUN_STAGE

    cfg, store, cache, overrides, rules = _experiment_inputs(args)
    runs, _ = planned_runs(cfg, store, cache, overrides, rules)  # never trains
    missing = [r for r in runs.run_id if not store.is_complete(RUN_STAGE, r)]
    if missing:
        print(f"{len(missing)} runs not trained yet (run `farel train` first): {missing[:5]}")
        return 1
    summary = pd.DataFrame([run_summary(store, r, cfg.selection) for r in runs.run_id])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "run_summary.csv", index=False)
    learning_curves(store, list(runs.run_id)).to_csv(out / "learning_curves.csv", index=False)
    cols = ["dataset_key", "model", "seed", "final_epochs", "train_loss_rel_drop_half_to_final",
            "primary_step", "primary_val_roc_auc", "primary_val_loss", "max_auc_step",
            "min_loss_step", "runtime_s", "artifact_mb"]
    print(summary[cols].to_string(index=False))
    print(f"Report written to {out}")
    return 0


def _cmd_runs_check_repro(args: argparse.Namespace) -> int:
    import tempfile

    from farel.models.experiment import check_reproducibility
    from farel.storage import ArtifactStore

    cfg, store, cache, overrides, rules = _experiment_inputs(args)
    with tempfile.TemporaryDirectory(dir=args.tmp) as tmp:
        result = check_reproducibility(cfg, store, ArtifactStore(Path(tmp) / "artifacts"), cache,
                                       overrides, rules, sample=args.sample, progress=print)
    print(result.to_string(index=False))
    if args.out:
        result.to_csv(args.out, index=False)
    bad = int((result.status != "identical").sum())
    print(f"{len(result)} runs retrained: {len(result) - bad} identical, {bad} not identical")
    return 1 if bad else 0


def _cmd_evaluate_run(args: argparse.Namespace) -> int:
    from farel.evaluation.experiment import evaluate_experiment

    cfg, store, cache, overrides, rules = _experiment_inputs(args)
    runs = evaluate_experiment(cfg, store, cache, overrides, rules, progress=print)
    print(f"{len(runs)} runs evaluated ({int(runs.evaluation_created.sum())} new)")
    return 0


def _cmd_evaluate_report(args: argparse.Namespace) -> int:
    from farel.evaluation.experiment import evaluate_experiment, evaluation_summary

    cfg, store, cache, overrides, rules = _experiment_inputs(args)
    runs = evaluate_experiment(cfg, store, cache, overrides, rules)  # reuses evaluations
    tables = evaluation_summary(store, runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    lab = tables["labelled"]
    show = lab[(lab.checkpoint == "primary")][
        ["dataset_key", "model", "seed", "eval_set", "step", "roc_auc", "roc_auc_se_delong",
         "log_loss", "brier", "ece", "frac_confidence_saturated", "temperature"]]
    print(show.to_string(index=False))
    print(f"Evaluation report written to {out}")
    return 0


def _cmd_attribute_run(args: argparse.Namespace) -> int:
    from farel.attribution.experiment import attribute_experiment

    cfg, store, cache, overrides, rules = _experiment_inputs(args)
    rows = attribute_experiment(cfg, store, cache, overrides, rules, target=args.target,
                                labelled_only=args.labelled_only, methods=args.methods,
                                progress=print, datasets=args.datasets)
    print(f"{len(rows)} attribution artifacts ({int(rows.created.sum())} new)")
    return 0


def _cmd_attribute_stability(args: argparse.Namespace) -> int:
    import json

    from farel.attribution.experiment import calibrate_budgets
    from farel.hashing import to_jsonable

    cfg, store, cache, overrides, rules = _experiment_inputs(args)
    results = calibrate_budgets(cfg, store, cache, overrides, rules, progress=print)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(to_jsonable(results), indent=2, allow_nan=True) + "\n")
    for r in results:
        print(r["method"], "converged" if r["converged"] else "NOT CONVERGED",
              "frozen:", r["frozen_spec"].model_dump())
    return 0


def _cmd_attribute_check_float64(args: argparse.Namespace) -> int:
    from farel.attribution.experiment import float64_checks

    cfg, store, cache, overrides, rules = _experiment_inputs(args)
    table = float64_checks(cfg, store, cache, overrides, rules)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
    print(table.groupby(["dataset_key", "model"])[["max_abs_diff", "max_rel_diff",
                                                   "n_sign_changes"]].max().to_string())
    bad = int((~table["pass"]).sum())
    print(f"{len(table)} checkpoints checked; {bad} above tolerance")
    return 1 if bad else 0


def _cmd_attribute_report(args: argparse.Namespace) -> int:
    from farel.attribution.experiment import attribute_experiment, attribution_report

    cfg, store, cache, overrides, rules = _experiment_inputs(args)
    rows = attribute_experiment(cfg, store, cache, overrides, rules, target=args.target,
                                labelled_only=args.labelled_only)
    if rows.created.any():
        print("warning: some attributions were computed now (they were missing)")
    tables = attribution_report(store, rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    print(tables["summary"].groupby("method")[["runtime_s", "mb"]].sum().to_string())
    return 0


def _cmd_agreement_run(args: argparse.Namespace) -> int:
    from farel.agreement.experiment import agreement_experiment

    cfg, store, cache, overrides, rules = _experiment_inputs(args)
    rows = agreement_experiment(cfg, store, cache, overrides, rules, target=args.target,
                                labelled_only=args.target == "probability", progress=print)
    print(f"{len(rows)} agreement artifacts ({int(rows.created.sum())} new)")
    return 0


def _cmd_agreement_report(args: argparse.Namespace) -> int:
    from farel.agreement.experiment import (
        agreement_experiment,
        agreement_summary,
        degenerate_report,
        tie_summary,
        vector_table,
    )

    cfg, store, cache, overrides, rules = _experiment_inputs(args)
    rows = agreement_experiment(cfg, store, cache, overrides, rules, target=args.target,
                                labelled_only=args.target == "probability")
    if rows.created.any():
        print("warning: some agreement artifacts were computed now (they were missing)")
    vectors = vector_table(store, rows)
    tables = {**{f"degenerate_{k}": v for k, v in degenerate_report(vectors).items()},
              **agreement_summary(store, rows), "ties": tie_summary(vectors)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}_{args.target}.csv", index=False)
    print(tables["degenerate_by_method"].query("count > 0").to_string(index=False))
    print(f"Agreement report written to {out}")
    return 0


def _analysis_rows(args: argparse.Namespace):
    import pandas as pd

    from farel.agreement.experiment import agreement_experiment

    cfg, store, cache, overrides, rules = _experiment_inputs(args)
    rows = [agreement_experiment(cfg, store, cache, overrides, rules, target="logit")]
    if args.with_probability:
        rows.append(agreement_experiment(cfg, store, cache, overrides, rules,
                                         target="probability", labelled_only=True))
    return cfg, store, pd.concat(rows, ignore_index=True)


def _run_analysis_cli(cfg, store, rows) -> str:
    import pandas as pd

    from farel.analysis.stage import dataset_units, run_analysis
    from farel.pipeline.plan import planned_units

    # the planned units come from the configuration (targets as requested), never from rows
    planned = pd.DataFrame(planned_units(cfg, sorted(set(rows["target"]))))
    return run_analysis(store, rows, cfg.analysis, dataset_units(cfg.analysis.units_manifest),
                        planned=planned,
                        chunk=cfg.pipeline.analysis_chunk,
                        units_manifest=cfg.analysis.units_manifest)


def _cmd_analysis_run(args: argparse.Namespace) -> int:
    from farel.analysis.stage import load_analysis_table

    cfg, store, rows = _analysis_rows(args)
    aid = _run_analysis_cli(cfg, store, rows)
    hyp = load_analysis_table(store, aid, "hypotheses")
    print(hyp[["family", "hypothesis", "status", "n_families_defined", "mean", "p_raw",
               "p_placeholder_used"]].to_string(index=False))
    print(f"analysis {aid}")
    return 0


def _cmd_analysis_report(args: argparse.Namespace) -> int:
    from farel.analysis.stage import ANALYSIS_STAGE

    cfg, store, rows = _analysis_rows(args)
    before = set(store.list_ids(ANALYSIS_STAGE))
    aid = _run_analysis_cli(cfg, store, rows)
    if aid not in before:
        print("warning: the analysis was computed now (it was missing)")
    out = Path(args.out)
    export_analysis(store, aid, out)
    print(f"Analysis {aid} exported to {out}")
    return 0


def export_analysis(store, aid: str, out: Path) -> bool:
    """CSV export with PROVENANCE.json; files of a partial experiment are prefixed PARTIAL__.

    Returns whether the experiment is complete."""
    import json

    from farel.analysis.stage import ANALYSIS_STAGE, load_analysis_meta, load_analysis_table

    meta = load_analysis_meta(store, aid)
    marker = store.marker(ANALYSIS_STAGE, aid)
    complete = bool(meta["completeness"]["complete"])
    prefix = "" if complete else "PARTIAL__"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(store.path(ANALYSIS_STAGE, aid).glob("*.parquet")):
        load_analysis_table(store, aid, f.stem).to_csv(out / f"{prefix}{f.stem}.csv",
                                                       index=False)
    prov = {"analysis_id": aid, "experiment_complete": complete,
            "status": "complete" if complete else
            "PARTIAL EXPERIMENT: not a complete analysis; not reportable as confirmatory",
            "completeness": meta["completeness"], "protocol": meta["protocol"],
            "analysis_run_ids": meta["analysis_run_ids"], "units": meta["units"],
            "code": marker["environment"]["git"], "created_at": marker["created_at"]}
    (out / "PROVENANCE.json").write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n")
    if not complete:
        print("WARNING: PARTIAL EXPERIMENT - exported tables are prefixed PARTIAL__ and are "
              "not reportable as confirmatory")
    return complete


def _pipeline_inputs(args: argparse.Namespace):
    from farel.pipeline.plan import Context, Selection

    ctx = Context(args.config, args.store, args.cache, args.overrides, args.rules)
    sel = Selection(datasets=tuple(args.datasets or ()), models=tuple(args.models or ()),
                    seeds=tuple(args.seeds or ()), targets=tuple(args.targets or ()),
                    methods=tuple(args.methods or ()), stages=tuple(args.stages or ()))
    return ctx, sel


def _cmd_pipeline_plan(args: argparse.Namespace) -> int:
    import pandas as pd

    from farel.pipeline.cost import estimate
    from farel.pipeline.plan import build_plan, classify, plan_table
    from farel.pipeline.summary import missing_dependencies, stage_summary, stale_temporaries

    ctx, sel = _pipeline_inputs(args)
    cfg, store, _cache, overrides, rules = ctx.load()
    tasks = classify(build_plan(cfg, store, overrides, rules, args.allow_partial), store, sel)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(f"Plan for {cfg.name} (targets: {', '.join(cfg.pipeline.targets)}); "
              f"dry run, nothing executed")
        print(stage_summary(tasks).to_string(index=False))
        miss = missing_dependencies(tasks)
        if len(miss):
            print("\nBlocked or unresolved:")
            print(miss.to_string(index=False))
        tmp = stale_temporaries(args.store)
        print(f"\nStale temporary build directories (interrupted writers; not artifacts): "
              f"{len(tmp)}")
    if args.out:
        table = plan_table(tasks)
        est = pd.DataFrame([estimate(t) for t in tasks])
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([table, est], axis=1).to_csv(out, index=False)
        print(f"Task list written to {out}")
    return 0


def _cmd_pipeline_run(args: argparse.Namespace) -> int:
    from farel.pipeline.execute import run

    ctx, sel = _pipeline_inputs(args)
    shard = None
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= i < n:
            raise SystemExit("--shard must be i/n with 0 <= i < n")
        shard = (i, n)
    rep = run(ctx, sel, workers=args.workers, keep_going=args.keep_going, shard=shard,
              order=args.order, order_seed=args.order_seed, threads=args.threads,
              allow_partial=args.allow_partial, progress=print)
    counts = rep.final.groupby(["stage", "status"], sort=False).size()
    print(counts.to_string())
    print(f"journal: {rep.journal}")
    c = rep.counts
    shard = f"shard {rep.shard[0]}/{rep.shard[1]}" if rep.shard else "no shard"
    print(f"executed {len(rep.results)} tasks, {len(rep.failed)} failed")
    print(f"{shard}: state {rep.shard_state} (assigned {c['assigned']}: cached "
          f"{c['assigned_cached']}, failed {c['assigned_failed']}, blocked "
          f"{c['assigned_blocked']}, waiting {c['assigned_waiting']}; unresolved selected work: "
          f"pending {c['unresolved_pending']}, blocked {c['unresolved_blocked']})")
    print(f"selection complete: {rep.selection_complete}; experiment complete: "
          f"{rep.experiment_complete}" + (f" ({rep.analysis_id})" if rep.analysis_id else ""))
    if rep.analysis_id and not rep.experiment_complete:
        print("WARNING: PARTIAL EXPERIMENT - the analysis is not a complete experiment and is "
              "not reportable as confirmatory")
    print(f"exit code {rep.exit_code}")
    return rep.exit_code


def _cmd_store_verify(args: argparse.Namespace) -> int:
    from farel.storage import ArtifactStore

    store = ArtifactStore(args.store)
    stages = args.stage or sorted(p.name for p in Path(args.store).iterdir()
                                  if p.is_dir() and not p.name.startswith("."))
    n_checked, n_bad = 0, 0
    for stage in stages:
        for art in store.list_ids(stage):
            n_checked += 1
            problems = store.verify(stage, art)
            if problems:
                n_bad += 1
                print(f"FAIL {stage}/{art}: " + "; ".join(problems))
    print(f"Verified {n_checked} artifacts: {n_checked - n_bad} ok, {n_bad} failed")
    return 1 if n_bad else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="farel")
    sub = parser.add_subparsers(dest="group", required=True)
    data = sub.add_parser("data").add_subparsers(dest="command", required=True)

    build = data.add_parser("build", help="materialise datasets, splits, prepared data, eval sets")
    build.add_argument("--config", required=True)
    build.add_argument("--store", default=str(DEFAULT_STORE))
    build.add_argument("--cache", default=str(DEFAULT_CACHE))
    build.add_argument("--overrides", default=str(DEFAULT_OVERRIDES))
    build.add_argument("--rules", default=str(DEFAULT_RULES))
    build.set_defaults(func=_cmd_data_build)

    inv = data.add_parser("inventory", help="build the candidate dataset inventory report")
    inv.add_argument("--config", required=True)
    inv.add_argument("--out", default="reports/generated/inventory")
    inv.add_argument("--cache", default=str(DEFAULT_CACHE))
    inv.add_argument("--overrides", default=str(DEFAULT_OVERRIDES))
    inv.add_argument("--rules", default=str(DEFAULT_RULES))
    inv.add_argument("--review", default=str(DEFAULT_REVIEW))
    inv.add_argument("--tier3", action="store_true", help="download data for remaining candidates")
    inv.add_argument("--only", nargs="*", help="restrict tier 3 to these dataset keys")
    inv.set_defaults(func=_cmd_data_inventory)

    man = data.add_parser("manifest", help="write the benchmark manifest from a reviewed inventory")
    man.add_argument("--inventory", required=True, help="inventory report directory (tier 3 run)")
    man.add_argument("--config", default="configs/datasets/discovery.yaml")
    man.add_argument("--out", required=True)
    man.add_argument("--id", required=True)
    man.add_argument("--description", default="")
    man.add_argument("--max-train", type=int, default=None)
    man.add_argument("--cache", default=str(DEFAULT_CACHE))
    man.add_argument("--origins", default="configs/datasets/dataset_origin.yaml")
    man.add_argument("--external", default=None,
                     help="reviewed external screening CSV (UCI) to include")
    man.add_argument("--final", action="store_true",
                     help="mark the manifest final (only after project-lead approval)")
    man.add_argument("--allow-pending", action="store_true",
                     help="write a draft manifest despite unresolved candidates")
    man.set_defaults(func=_cmd_data_manifest)

    ext = data.add_parser("external", help="screen UCI and PMLB candidates (ADR-008)")
    ext.add_argument("--inventory", required=True, help="OpenML inventory (tier 3)")
    ext.add_argument("--out", required=True,
                     help="output directory; catalogue snapshots found there are reused")
    ext.add_argument("--config", default="configs/datasets/discovery.yaml")
    ext.add_argument("--cache", default=str(DEFAULT_CACHE))
    ext.add_argument("--overrides", default=str(DEFAULT_OVERRIDES))
    ext.add_argument("--rules", default=str(DEFAULT_RULES))
    ext.add_argument("--review", default=str(DEFAULT_REVIEW))
    ext.set_defaults(func=_cmd_data_external)

    snap = data.add_parser("snapshot", help="write the committed screening snapshot of a run")
    snap.add_argument("--inventory", required=True, help="OpenML inventory (tier 3)")
    snap.add_argument("--external", default=None, help="external screening CSV")
    snap.add_argument("--prefix", required=True, help="e.g. docs/datasets/benchmark-v5")
    snap.add_argument("--manifest", default=None, help="manifest built from this run")
    snap.add_argument("--note", default=None, help="note on the working tree during the run")
    snap.set_defaults(func=_cmd_data_snapshot)

    ver = data.add_parser("verify", help="build a manifest's datasets and check every artifact")
    ver.add_argument("--manifest", required=True)
    ver.add_argument("--out", default=None, help="CSV of realised partition sizes")
    ver.add_argument("--max-abs-z", type=float, default=None,
                     help="C11 threshold (default: the manifest's criterion)")
    ver.add_argument("--store", default=str(DEFAULT_STORE))
    ver.add_argument("--cache", default=str(DEFAULT_CACHE))
    ver.add_argument("--overrides", default=str(DEFAULT_OVERRIDES))
    ver.add_argument("--rules", default=str(DEFAULT_RULES))
    ver.set_defaults(func=_cmd_data_verify)

    def _exp_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", required=True, help="experiment YAML (ExperimentConfig)")
        p.add_argument("--store", default=str(DEFAULT_STORE))
        p.add_argument("--cache", default=str(DEFAULT_CACHE))
        p.add_argument("--overrides", default=str(DEFAULT_OVERRIDES))
        p.add_argument("--rules", default=str(DEFAULT_RULES))

    train = sub.add_parser("train", help="train every (dataset, model, seed) of an experiment")
    _exp_args(train)
    train.set_defaults(func=_cmd_train)

    runs = sub.add_parser("runs").add_subparsers(dest="command", required=True)
    rep = runs.add_parser("report", help="convergence, selection and cost summary (train/val)")
    _exp_args(rep)
    rep.add_argument("--out", required=True)
    rep.set_defaults(func=_cmd_runs_report)
    sel = runs.add_parser("select", help="apply the selection rule to trained runs (no training)")
    _exp_args(sel)
    sel.set_defaults(func=_cmd_runs_select)
    repro = runs.add_parser("check-repro", help="retrain in a scratch store; compare all files")
    _exp_args(repro)
    repro.add_argument("--sample", type=int, default=None, help="first K runs only")
    repro.add_argument("--tmp", default=None, help="directory for the scratch store")
    repro.add_argument("--out", default=None, help="CSV of the comparison")
    repro.set_defaults(func=_cmd_runs_check_repro)

    evaluate = sub.add_parser("evaluate").add_subparsers(dest="command", required=True)
    ev_run = evaluate.add_parser("run", help="evaluate trained runs (M4; never trains)")
    _exp_args(ev_run)
    ev_run.set_defaults(func=_cmd_evaluate_run)
    ev_rep = evaluate.add_parser("report", help="labelled-checkpoint metrics, bootstrap, "
                                 "subgroups, regimes")
    _exp_args(ev_rep)
    ev_rep.add_argument("--out", required=True)
    ev_rep.set_defaults(func=_cmd_evaluate_report)

    attribute = sub.add_parser("attribute").add_subparsers(dest="command", required=True)
    at_run = attribute.add_parser("run", help="attributions for every run x method (M5)")
    _exp_args(at_run)
    at_run.add_argument("--target", choices=["logit", "probability"], default=None)
    at_run.add_argument("--labelled-only", action="store_true",
                        help="only the four labelled checkpoints (sensitivity analyses)")
    at_run.add_argument("--methods", nargs="*", default=None)
    at_run.add_argument("--datasets", nargs="*", default=None, help="dataset keys")
    at_run.set_defaults(func=_cmd_attribute_run)
    at_st = attribute.add_parser("stability", help="pre-registered stability / escalation")
    _exp_args(at_st)
    at_st.add_argument("--out", required=True, help="JSON results")
    at_st.set_defaults(func=_cmd_attribute_stability)
    at_f = attribute.add_parser("check-float64", help="float64 conversion vs stored logits")
    _exp_args(at_f)
    at_f.add_argument("--out", default=None)
    at_f.set_defaults(func=_cmd_attribute_check_float64)
    at_rep = attribute.add_parser("report", help="runtime, storage, numerical diagnostics")
    _exp_args(at_rep)
    at_rep.add_argument("--out", required=True)
    at_rep.add_argument("--target", choices=["logit", "probability"], default=None)
    at_rep.add_argument("--labelled-only", action="store_true")
    at_rep.set_defaults(func=_cmd_attribute_report)

    agreement = sub.add_parser("agreement").add_subparsers(dest="command", required=True)
    ag_run = agreement.add_parser("run", help="vector diagnostics and pairwise agreement (M6)")
    _exp_args(ag_run)
    ag_run.add_argument("--target", choices=["logit", "probability"], default="logit",
                        help="probability: the labelled checkpoints only (sensitivity)")
    ag_run.set_defaults(func=_cmd_agreement_run)
    ag_rep = agreement.add_parser("report", help="degenerate vectors, ties, distributions")
    _exp_args(ag_rep)
    ag_rep.add_argument("--target", choices=["logit", "probability"], default="logit")
    ag_rep.add_argument("--out", required=True)
    ag_rep.set_defaults(func=_cmd_agreement_report)

    analysis = sub.add_parser("analysis").add_subparsers(dest="command", required=True)
    an_run = analysis.add_parser("run", help="apply the frozen SAP v2.0 (M6)")
    _exp_args(an_run)
    an_run.add_argument("--with-probability", action="store_true",
                        help="include the probability-target sensitivity analysis")
    an_run.set_defaults(func=_cmd_analysis_run)
    an_rep = analysis.add_parser("report", help="export every analysis table to CSV")
    _exp_args(an_rep)
    an_rep.add_argument("--with-probability", action="store_true")
    an_rep.add_argument("--out", required=True)
    an_rep.set_defaults(func=_cmd_analysis_report)

    pipeline = sub.add_parser("pipeline").add_subparsers(dest="command", required=True)

    def _pipe_args(p: argparse.ArgumentParser) -> None:
        _exp_args(p)
        p.add_argument("--datasets", nargs="*", help="restrict execution to these datasets")
        p.add_argument("--models", nargs="*", help="model kinds (logistic, mlp)")
        p.add_argument("--seeds", nargs="*", type=int)
        p.add_argument("--targets", nargs="*", choices=["logit", "probability"])
        p.add_argument("--methods", nargs="*")
        from farel.pipeline.plan import STAGES

        p.add_argument("--stages", nargs="*", choices=STAGES,
                       help="stages to execute (default: all)")
        p.add_argument("--allow-partial", action="store_true",
                       help="allow the combined analysis of an incomplete experiment "
                            "(recorded and identified as partial)")

    pl_plan = pipeline.add_parser("plan", help="dry run: planned, cached and blocked work with "
                                               "estimated resources (executes nothing)")
    _pipe_args(pl_plan)
    pl_plan.add_argument("--out", help="write the task list (CSV)")
    pl_plan.set_defaults(func=_cmd_pipeline_plan)
    pl_run = pipeline.add_parser(
        "run", help="execute the plan end to end (resumable). Exit codes: 0 assigned work "
                    "complete (or empty shard), 1 failed or blocked, 3 waiting on work outside "
                    "the shard or selection, 130 interrupted")
    _pipe_args(pl_run)
    pl_run.add_argument("--workers", type=int, default=1,
                        help="worker processes (0: in-process)")
    pl_run.add_argument("--threads", type=int, default=None,
                        help="intra-op threads per task (default: library defaults)")
    pl_run.add_argument("--keep-going", action="store_true",
                        help="continue independent tasks after a failure")
    pl_run.add_argument("--shard", help="i/n: execute only shard i of n (e.g. Slurm arrays)")
    pl_run.add_argument("--order", choices=["canonical", "reverse", "random"],
                        default="canonical")
    pl_run.add_argument("--order-seed", type=int, default=0)
    pl_run.set_defaults(func=_cmd_pipeline_run)

    store = sub.add_parser("store").add_subparsers(dest="command", required=True)
    verify = store.add_parser("verify", help="recompute SHA-256 of every artifact file")
    verify.add_argument("--store", default=str(DEFAULT_STORE))
    verify.add_argument("--stage", nargs="*")
    verify.set_defaults(func=_cmd_store_verify)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
