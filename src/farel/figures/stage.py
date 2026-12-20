"""Stage ``figures`` (M8, ADR-016 D9): content-addressed figures of one analysis.

``figures/<id>`` (parents: the analysis and the subset-size artifacts):
    <name>.pdf, <name>.png   the figure (deterministic export)
    <name>.csv               its source data (verified against the analysis tables)
    figures.json             manifest: tier, values verified, selection rule, provenance
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib

from farel.analysis.protocol import protocol_record
from farel.figures.build import FIGURES, Inputs
from farel.figures.specs import FigureConfig
from farel.figures.style import STYLE_VERSION, save, stamp
from farel.ids import make_id
from farel.storage import ArtifactStore, read_json, write_json

FIG_STAGE, FIG_STAGE_VERSION = "figures", 1
FIGURE_SPEC_VERSION = 1


def figures_id_for(analysis_id: str, subset_ids: list[str], config: FigureConfig) -> str:
    return make_id("figures", {"stage_version": FIG_STAGE_VERSION,
                               "spec_version": FIGURE_SPEC_VERSION,
                               "style_version": STYLE_VERSION,
                               "matplotlib": matplotlib.__version__, "config": config},
                   [analysis_id, *sorted(subset_ids)])


def materialize_figures(store: ArtifactStore, analysis_id: str, subset_ids: dict[str, str],
                        config: FigureConfig) -> str:
    """``subset_ids``: run_id -> subset_size artifact (logit)."""
    fid = figures_id_for(analysis_id, list(subset_ids.values()), config)

    def writer(out: Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        inp = Inputs(store, analysis_id, dict(subset_ids), config.max_datasets,
                     config.n_bands)
        complete = inp.complete
        label = (f"{config.status_label} | {analysis_id} | SAP "
                 f"{protocol_record()['sap_version']}")
        manifest = {}
        for name, (tier, build) in FIGURES.items():
            fig, src, n_checked = build(inp)
            stamp(fig, label, partial=not complete)
            save(fig, out / name)
            src.to_csv(out / f"{name}.csv", index=False)
            manifest[name] = {"tier": tier, "values_verified": int(n_checked),
                              "source_rows": len(src)}
        write_json({"analysis_id": analysis_id, "experiment_complete": complete,
                    "subset_size_ids": dict(sorted(subset_ids.items())),
                    "figures": manifest, "config": config,
                    "spec_version": FIGURE_SPEC_VERSION, "style_version": STYLE_VERSION,
                    "matplotlib": matplotlib.__version__, "protocol": protocol_record(),
                    "selection_rule": "datasets: all if <= max_datasets, else the 0/25/50/75/"
                    "100th percentiles of input dimension d (ties by dataset_key), ordered "
                    "by d; runs: every seed of the primary model drawn, seed min(seeds) "
                    "highlighted (outcome-independent, ADR-016)",
                    "status_label": config.status_label}, out / "figures.json")
        return {"n_figures": len(manifest), "runtime_s": round(time.perf_counter() - t0, 3)}

    store.get_or_create(FIG_STAGE, fid, writer,
                        config={"stage_version": FIG_STAGE_VERSION,
                                "spec_version": FIGURE_SPEC_VERSION,
                                "style_version": STYLE_VERSION,
                                "matplotlib": matplotlib.__version__, "config": config},
                        parents=[analysis_id, *sorted(subset_ids.values())])
    return fid


def load_figures_meta(store: ArtifactStore, fid: str) -> dict[str, Any]:
    return read_json(store.path(FIG_STAGE, fid) / "figures.json")
