"""Command-line entry point.

    farel data build      --config configs/smoke/data.yaml
    farel data inventory  --config configs/datasets/discovery.yaml [--tier3] [--only KEY ...]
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
    from farel.data.rules import DatasetRules
    from farel.data.sources.openml_source import load_openml
    from farel.data.specs import FeatureTypingConfig, OpenMLDatasetSpec

    config = load_config(args.config, DiscoveryConfig)
    provider = OpenMLMetadataProvider(Path(args.cache))
    result = build_inventory(config, provider, Path("."), progress=print,
                             rules=DatasetRules.from_yaml(args.rules))
    if args.tier3:
        cache = Path(args.cache)

        def load(data_id: int, target: str | None):
            raw = load_openml(OpenMLDatasetSpec(data_id=data_id, target=target), cache)
            return raw.X, raw.y, raw.source_types

        result = run_data_checks(
            result, load, config.criteria, FeatureTypingConfig(),
            FeatureOverrides.from_yaml(args.overrides), config.feature_overlap_threshold,
            only_keys=args.only or None, progress=print,
        )
    rules = DatasetRules.from_yaml(args.rules)
    provenance = inventory_provenance(config, result, rules.rules_version,
                                      "tier1;tier2;tier3" if args.tier3 else "tier1;tier2")
    out = write_inventory_report(result, Path(args.out), provenance)
    print(f"Report written to {out}")
    return 0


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
    inv.add_argument("--tier3", action="store_true", help="download data for remaining candidates")
    inv.add_argument("--only", nargs="*", help="restrict tier 3 to these dataset keys")
    inv.set_defaults(func=_cmd_data_inventory)

    store = sub.add_parser("store").add_subparsers(dest="command", required=True)
    verify = store.add_parser("verify", help="recompute SHA-256 of every artifact file")
    verify.add_argument("--store", default=str(DEFAULT_STORE))
    verify.add_argument("--stage", nargs="*")
    verify.set_defaults(func=_cmd_store_verify)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
