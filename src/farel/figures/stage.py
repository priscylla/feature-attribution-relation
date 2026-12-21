"""Stage ``figures`` (M8, ADR-016 D9): content-addressed figures of one analysis.

``figures/<id>`` (parents: the analysis and the subset-size artifacts):
    <name>.pdf, <name>.png                 development style (review)
    <name>.publication.pdf/.png            publication style
    <name>_p<i>[.publication].pdf/.png     pages of a figure split over several pages (S1)
    <name>.csv                             source data, verified against the source tables
    <table>.csv, <table>.md, <table>.tex   supplementary tables (source data and renderings)
    figures.json                           manifest: tier, captions, files, values verified,
                                           font and layout audits, selection rule, status,
                                           provenance
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib

from farel.analysis.protocol import protocol_record
from farel.figures.build import FIGURES, TABLES, Inputs
from farel.figures.specs import FigureConfig
from farel.figures.style import (
    MODES,
    STYLE_VERSION,
    audit,
    freeze_layout,
    pdf_fonts,
    save,
    set_mode,
    stamp,
)
from farel.ids import make_id
from farel.storage import ArtifactStore, read_json, write_json

# 2: matched probability-target comparison (S4), palette rules, aggregates over all
#    families, complete source verification, publication style (M8 review)
# 3: layout snapped to a fixed grid and frozen before export (cross-process byte identity);
#    S4 legend inside the first panel
# 4: publication layout within the ICML text area, >= 7 pt type, layout audit; M1-M4 and
#    S1-S4 revisions after the visual review (ADR-016 amendment 2); M4 layout B as a review
#    alternative; S1 paged; S3 family coverage
# 5: S3 planned families from the experiment's planned units (v4 counted the units
#    mapping, i.e. the benchmark's 15 families, in the pilot); x labels clear of the status
#    line (v4 artifact superseded, retained)
# 6: M4 layout B with the symlog x axis (approved), the linear-axis alternative kept;
#    supplementary table ST1 (matched-dataset comparison of k; analyses v7)
FIG_STAGE, FIG_STAGE_VERSION = "figures", 6
FIGURE_SPEC_VERSION = 6
SELECTION_RULE = ("datasets: all if <= max_datasets, else the 0/25/50/75/100th percentiles of "
                  "the input dimension d (positions rounded half up), ordered by d; runs: "
                  "every seed of the primary model drawn, seed min(seeds) highlighted "
                  "(outcome-independent, ADR-016); aggregates over every eligible family")


def figures_id_for(analysis_id: str, subset_ids: list[str], config: FigureConfig) -> str:
    return make_id("figures", {"stage_version": FIG_STAGE_VERSION,
                               "spec_version": FIGURE_SPEC_VERSION,
                               "style_version": STYLE_VERSION,
                               "matplotlib": matplotlib.__version__, "config": config},
                   [analysis_id, *sorted(subset_ids)])


def render_all(inp: Inputs, out: Path, status: str, watermark: str | None,
               provenance: str) -> dict[str, Any]:
    """Build, verify, audit and export every figure in both styles; returns the manifest."""
    manifest = {}
    for name, (tier, build, verify) in FIGURES.items():
        entry: dict[str, Any] = {"tier": tier}
        for m in MODES:
            set_mode(m)
            figs, src = build(inp)
            figs = figs if isinstance(figs, list) else [figs]
            entry.setdefault("title", getattr(figs[0], "farel_title", ""))
            entry.setdefault("caption", getattr(figs[0], "farel_note", ""))
            entry["pages"] = len(figs)
            fonts, files, audits = set(), [], []
            for i, fig in enumerate(figs):
                stamp(fig, status, watermark)
                stem = name if len(figs) == 1 else f"{name}_p{i + 1}"
                base = out / (stem if m == "development" else f"{stem}.publication")
                freeze_layout(fig)
                a = audit(fig)
                audits.append(a if m == "publication" else
                              {k: a[k] for k in ("width_in", "height_in")})
                pdf, png = save(fig, base, subject=f"{name} | {provenance}")
                files += [pdf.name, png.name]
                fonts |= {f"{f['name']} ({f['subtype']}, "
                          f"{'embedded' if f['embedded'] else 'NOT embedded'})"
                          for f in pdf_fonts(pdf)}
            entry[f"fonts_{m}"] = sorted(fonts)
            entry[f"files_{m}"] = files
            entry[f"layout_{m}"] = audits
            if m == "development":
                entry["values_verified"] = int(verify(inp, src))
                entry["source_rows"] = len(src)
                src.to_csv(out / f"{name}.csv", index=False)
        set_mode("development")
        manifest[name] = entry
    return manifest


def render_tables(inp: Inputs, out: Path) -> dict[str, Any]:
    """Build, verify and export every supplementary table (CSV source, Markdown, LaTeX)."""
    manifest = {}
    for name, (tier, build, verify) in TABLES.items():
        texts, src = build(inp)
        src.to_csv(out / f"{name}.csv", index=False)
        (out / f"{name}.md").write_text(texts["md"], encoding="utf-8")
        (out / f"{name}.tex").write_text(texts["tex"], encoding="utf-8")
        manifest[name] = {"tier": tier, "caption": texts["caption"],
                          "values_verified": int(verify(inp, src)), "source_rows": len(src),
                          "files": [f"{name}.csv", f"{name}.md", f"{name}.tex"]}
    return manifest


def materialize_figures(store: ArtifactStore, analysis_id: str, subset_ids: dict[str, str],
                        config: FigureConfig) -> str:
    """``subset_ids``: run_id -> subset_size artifact (logit)."""
    fid = figures_id_for(analysis_id, list(subset_ids.values()), config)

    def writer(out: Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        inp = Inputs(store, analysis_id, dict(subset_ids), config.max_datasets,
                     config.n_bands)
        complete = inp.complete
        sap = protocol_record()["sap_version"]
        status = f"{config.status_label} | {analysis_id} | SAP {sap}".strip(" |")
        manifest = render_all(inp, out, status, None if complete else "PARTIAL EXPERIMENT",
                              f"{analysis_id}; SAP {sap}; "
                              f"{'complete' if complete else 'PARTIAL'}")
        tables = render_tables(inp, out)
        write_json({"analysis_id": analysis_id, "experiment_complete": complete,
                    "subset_size_ids": dict(sorted(subset_ids.items())),
                    "figures": manifest, "tables": tables, "config": config,
                    "spec_version": FIGURE_SPEC_VERSION, "style_version": STYLE_VERSION,
                    "styles": list(MODES), "matplotlib": matplotlib.__version__,
                    "protocol": protocol_record(), "selection_rule": SELECTION_RULE,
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
