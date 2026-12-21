"""Figures at benchmark scale on synthetic analysis tables (19 datasets, 15 families with
benchmark-v6's structure, 5 seeds, both models and targets, missing and undefined estimates,
coinciding labelled checkpoints): rendering in both styles, complete source verification
(every plotted column altered and detected), palette rules, aggregates over all families,
publication layout (text area, type size, clipping, overlap, contrast), family coverage,
fonts and reproducible export."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml

from farel.figures import build
from farel.figures.stage import render_all
from farel.figures.style import (
    MAX_HEIGHT,
    MAX_WIDTH,
    MIN_FONT_PT,
    MODES,
    RC,
    audit,
    figure,
    freeze_layout,
    pdf_fonts,
    save,
    set_mode,
    stamp,
)
from farel.figures.synthetic import STATUS, synthetic_inputs


@pytest.fixture(scope="module")
def syn():
    return synthetic_inputs(n_boot=50)


@pytest.fixture(scope="module")
def rendered(syn, tmp_path_factory):
    out = tmp_path_factory.mktemp("figs")
    return out, render_all(syn, out, STATUS, "SYNTHETIC EXAMPLE", "synthetic")


def test_synthetic_inputs_scale(syn):
    r = syn.runs
    assert r.dataset_key.nunique() == 19 and len(set(syn.family_of.values())) == 15
    assert set(r.seed) == {0, 1, 2, 3, 4} and set(r.model) == {"mlp", "logistic"}
    assert set(r.target) == {"logit", "probability"}
    re = syn.table("run_estimates")
    assert re.value.isna().any() and re.status.str.startswith("undefined").any()
    assert len(syn.subset_ids) == 19 * 5 - 1  # one subset-size artifact missing
    lab = syn.ev(r.evaluation_id.iloc[0])["labelled"]
    assert lab["primary"] == lab["max_val_roc_auc"]  # coinciding labelled checkpoints


def _pages(figs):
    return figs if isinstance(figs, list) else [figs]


def test_all_figures_render_in_both_styles(rendered):
    out, manifest = rendered
    assert len(manifest) == 9  # 8 figures + the M4 linear-axis alternative
    assert build.build_m4.__defaults__ == ("B", "symlog")  # approved default
    assert manifest["S1_pair_heatmap"]["pages"] == 2  # 6 panels: 4 + 2
    for name, e in manifest.items():
        assert e["values_verified"] > 0, name
        files = e["files_development"] + e["files_publication"]
        assert len(files) == 4 * e["pages"]
        for f in files:
            assert (out / f).stat().st_size > 0
        assert (out / f"{name}.csv").exists()
        assert all("NOT embedded" not in f for f in e["fonts_publication"])
        assert all("STIXGeneral" in f for f in e["fonts_publication"])
        assert all("DejaVuSans" in f for f in e["fonts_development"])
        assert e["caption"] and e["title"]


def test_pdf_fonts_are_embedded_truetype_never_type3(rendered):
    out, _ = rendered
    for pdf in out.glob("*.pdf"):
        fonts = pdf_fonts(pdf)
        assert fonts and all(f["embedded"] for f in fonts), pdf.name
        assert not any(f["subtype"] == "Type3" for f in fonts), pdf.name


def _alter(v):
    if isinstance(v, (bool, np.bool_)):
        return not v
    if isinstance(v, str):
        return v + " (altered)"
    if isinstance(v, (int, np.integer)):
        return v + 1
    return 0.5 if pd.isna(v) else v + 1e-6


@pytest.mark.parametrize("name", list(build.FIGURES))
def test_verification_detects_every_altered_plotted_quantity(syn, name):
    _, builder, verify = build.FIGURES[name]
    set_mode("development")
    figs, src = builder(syn)
    for f in _pages(figs):
        plt.close(f)
    assert verify(syn, src) > 0
    for col in build.PLOTTED[name]:
        assert col in src.columns, (name, col)
        rows = src.index[src[col].notna()]
        assert len(rows), (name, col)
        bad = src.copy()
        i = rows[len(rows) // 2]
        bad.at[i, col] = _alter(bad.at[i, col])
        with pytest.raises(build.SourceMismatch):
            verify(syn, bad)


def test_dropped_rows_are_detected(syn):
    _figs, src = build.build_s1(syn)
    with pytest.raises(build.SourceMismatch):
        build.verify_s1(syn, src.drop(index=src.index[src.level == "run"][:1]))


def test_s1_aggregate_uses_every_family(syn):
    _, src = build.build_s1(syn)
    allm = src[src.level == "all"]
    assert (allm.n_families == 15).all() and (allm.n_datasets == 19).all()
    assert (allm.n_runs == 95).all()
    assert len(syn.datasets()) == 5  # only five dataset panels are drawn
    fam = src[src.level == "family"]
    pair0 = fam[fam.pair == 0]["mean"].mean()
    assert allm[allm.pair == 0]["mean"].iloc[0] == pytest.approx(pair0, rel=1e-12)


def test_s4_uses_the_matched_estimates(syn):
    _, src = build.build_s4(syn)
    loc = syn.table("target_comparison_local")
    loc = loc[loc.metric == "fa_k3"]
    s = src[src.panel == "h3a"].set_index("run_id")
    t = loc[loc.estimand == "h3a"].set_index("run_id")
    assert np.array_equal(s.x.reindex(t.index).to_numpy(), t.logit_matched.to_numpy(),
                          equal_nan=True)
    assert set(src.panel) == {"global", "h3a", "h3b"} and set(src.model) == {"mlp", "logistic"}


def test_palette_never_repeats_colours():
    assert build._colors(list(range(8))) is not None
    assert len(set(build._colors(list(range(8))).values())) == 8
    assert build._colors(list(range(9))) is None  # neutral beyond the palette


def test_publication_style_properties(syn):
    set_mode("publication")
    try:
        for name, (_, builder, _) in build.FIGURES.items():
            figs, _ = builder(syn)
            for fig in _pages(figs):
                assert fig._suptitle is None, name  # no overall internal title
                for ax in fig.axes:
                    for line in ax.get_lines():
                        assert line.get_linewidth() >= 0.5, name
                    assert not ax.get_title(loc="left").startswith(("M1", "M3", "S3")), name
                plt.close(fig)
        assert RC["publication"]["font.serif"] == ["STIXGeneral"]
        assert RC["publication"]["axes.labelsize"] == 8
        assert min(RC["publication"][k] for k in ("xtick.labelsize", "ytick.labelsize",
                                                  "legend.fontsize")) >= MIN_FONT_PT
    finally:
        set_mode("development")


@pytest.mark.parametrize("mode", MODES)
def test_exports_are_byte_reproducible(syn, tmp_path, mode):
    set_mode(mode)
    try:
        outs = []
        for k in range(2):
            fig, _ = build.build_m4(syn)
            stamp(fig, STATUS, "SYNTHETIC EXAMPLE")
            outs.append([p.read_bytes() for p in save(fig, tmp_path / f"m4_{k}", "x")])
        assert outs[0] == outs[1]
    finally:
        set_mode("development")


def test_exports_identical_across_processes(tmp_path):
    """The constrained-layout solver can differ in the last bits between processes; the
    snapped, frozen layout makes exports identical (three fresh interpreters)."""
    import subprocess
    import sys

    code = ("import sys; from pathlib import Path; "
            "from farel.figures.synthetic import synthetic_inputs, STATUS; "
            "from farel.figures import build; "
            "from farel.figures.style import set_mode, save, stamp; "
            "inp = synthetic_inputs(n_boot=0); "
            "[(set_mode(m), (lambda f: (stamp(f[0], STATUS, 'SYNTHETIC EXAMPLE'), "
            "save(f[0], Path(sys.argv[1]) / f'{n}.{m}')))(b(inp))) "
            "for m in ('development', 'publication') "
            "for n, (_, b, _v) in build.FIGURES.items() if n in ('M4_rq3_local', "
            "'S4_probability_target', 'M1_h1_forest')]")
    outs = []
    for k in range(3):
        d = tmp_path / f"p{k}"
        d.mkdir()
        subprocess.run([sys.executable, "-c", code, str(d)], check=True)
        outs.append({p.name: p.read_bytes() for p in sorted(d.iterdir())})
    assert len(outs[0]) == 12 and outs[0] == outs[1] == outs[2]


def test_publication_figures_fit_the_text_area_and_pass_the_layout_audit(rendered):
    """ICML text area 6.75 x 9 in with >= 1 in for the caption; >= 7 pt type; no text outside
    the figure, overlapping text or low-contrast text, on every page (benchmark scale)."""
    _, manifest = rendered
    for name, e in manifest.items():
        assert len(e["layout_publication"]) == e["pages"]
        for a in e["layout_publication"]:
            assert a["width_in"] <= MAX_WIDTH and a["height_in"] <= MAX_HEIGHT, name
            assert a["fits_text_area"] and a["min_font_pt"] >= MIN_FONT_PT, (name, a)
            assert a["small_text_pt"] == [] and a["clipped"] == [], (name, a)
            assert a["overlapping"] == [] and a["low_contrast"] == [], (name, a)
    assert MAX_HEIGHT == 8.0 and MAX_WIDTH == 6.75


@pytest.mark.parametrize("n_datasets", [1, 3, 6])
def test_dimensions_hold_for_other_panel_counts(n_datasets):
    """Heights grow with the number of dataset panels (at most 6: ``max_datasets`` <= 6) but
    stay within the text area; S1 continues on further pages."""
    inp = synthetic_inputs(n_boot=0)
    keep = sorted(inp.runs.dataset_key.unique())[:n_datasets]
    inp.datasets = lambda: keep  # the panels shown (aggregates still use every family)
    set_mode("publication")
    try:
        for name, (_, builder, _) in build.FIGURES.items():
            figs, _ = builder(inp)
            for fig in _pages(figs):
                stamp(fig, STATUS)
                freeze_layout(fig)
                a = audit(fig)
                assert a["fits_text_area"], (name, n_datasets, a["height_in"])
                assert not (a["clipped"] or a["overlapping"] or a["small_text_pt"]), (name, a)
                plt.close(fig)
    finally:
        set_mode("development")


def test_audit_detects_small_clipped_overlapping_and_low_contrast_text():
    set_mode("publication")
    try:
        fig = figure(6.75, 9.5)
        ax = fig.add_subplot()
        ax.text(0.5, 0.5, "small", fontsize=6)
        ax.text(0.2, 0.2, "overlap A", fontsize=8)
        ax.text(0.2, 0.2, "overlap B", fontsize=8)
        ax.text(0.8, 0.8, "pale", color="#BBBBBB")
        fig.text(0.98, 0.5, "outside the figure")
        freeze_layout(fig)
        a = audit(fig)
        plt.close(fig)
    finally:
        set_mode("development")
    assert not a["fits_text_area"] and a["small_text_pt"] == [6.0]
    assert a["clipped"] == ["outside the figure"]
    assert ("overlap A", "overlap B") in a["overlapping"]
    assert "pale" in a["low_contrast"]


def test_s3_reports_family_coverage_dynamically(syn):
    """Top-k metrics are defined only when k < d: at benchmark scale FA@5 and FA@10 cover
    fewer families than FA@3; each row reports its own defined/eligible/planned counts."""
    _fig, src = build.build_s3(syn)
    o = src[src.level == "overall"].set_index("label")
    assert o.loc["FA@3 (primary)", "n_families_eligible"] == 15
    assert o.loc["FA@5", "n_families_eligible"] == 14
    assert o.loc["FA@10", "n_families_eligible"] == 12
    assert (o.n_families_planned == 15).all()
    # planned families are the experiment's (completeness record), not the units mapping
    comp = syn.meta["completeness"]
    saved = comp["planned"]
    comp["planned"] = [u for u in saved if u[0] in ("ds01", "ds02", "ds03")]  # 2 families
    try:
        f2, s2 = build.build_s3(syn)
        plt.close(f2)
    finally:
        comp["planned"] = saved
    assert (s2[s2.level == "overall"].n_families_planned == 2).all()
    assert (o.n_families_defined <= o.n_families_eligible).all()
    fam = src[src.level == "family"]
    for lab, x in o.iterrows():  # the drawn family points are exactly the defined ones
        v = fam[fam.label == lab].value
        assert int(np.isfinite(v).sum()) == x.n_families_defined, lab
    assert "FA@10" in _fig.farel_note and "eligible" in _fig.farel_note
    plt.close(_fig)
    # a specification missing from the analysis is reported, never dropped silently
    fi = syn.table("family_inference")
    syn._cache["family_inference"] = fi[fi.metric != "cosine"]
    try:
        fig, src2 = build.build_s3(syn)
        plt.close(fig)
    finally:
        syn._cache["family_inference"] = fi
    row = src2[(src2.level == "overall") & (src2.label == "cosine")].iloc[0]
    assert row.status == "not in the analysis" and row.n_families_defined == 0
    with pytest.raises(build.SourceMismatch):  # the re-read source still has the row
        build.verify_s3(syn, src2)


def test_benchmark_top_k_eligibility_matches_the_sap():
    """SAP §3.1: k = 3: 19 datasets / 15 families; k = 5: 18 / 14; k = 10: 14 / 12 (from the
    frozen benchmark-v6 manifest: input dimension d and family units)."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    entries = yaml.safe_load((root / "configs/benchmark/benchmark-v6.yaml").read_text())[
        "entries"]
    got = {}
    for k in (3, 5, 10):
        el = [e for e in entries if e["n_features"] > k]
        got[k] = (len(el), len({e["family_id"] or e["dataset_key"] for e in el}))
    assert got == {3: (19, 15), 5: (18, 14), 10: (14, 12)}
    from farel.figures.synthetic import FAMILY_INDEX, D  # the synthetic tables mirror it
    for k, (n_ds, n_fam) in got.items():
        assert sum(d > k for d in D) == n_ds
        assert len({f for f, d in zip(FAMILY_INDEX, D, strict=True) if d > k}) == n_fam


def test_m4_layouts_share_one_verified_source(syn):
    fa, sa = build.build_m4(syn)
    fb, sb = build.build_m4(syn, layout="B")
    fl, sl = build.build_m4(syn, xscale="linear")
    for f in (fa, fb, fl):
        plt.close(f)
    pd.testing.assert_frame_equal(sa, sb)
    pd.testing.assert_frame_equal(sa, sl)  # the scale is a display choice only
    assert "individual instances" in fa.farel_note and "not from the bin" in fa.farel_note
    with pytest.raises(ValueError):
        build.build_m4(syn, layout="C")


def test_coinciding_checkpoints_are_represented(syn):
    figs, src = build.build_m2(syn)
    plt.close(figs)
    assert src.labels.str.contains(r"\+").any()  # e.g. max_val_roc_auc+primary
    fig, s4 = build.build_s4(syn)
    plt.close(fig)
    g = s4[s4.panel == "global"]
    assert g.coincides.any() and "coincid" in fig.farel_note
    assert build.S4_REQUIREMENT in fig.farel_note


def test_st1_k_matched_table_is_verified_at_benchmark_scale(syn, tmp_path):
    """ST1: matched-dataset comparison of k (SAP §3.1): 14 datasets in 12 families at
    benchmark scale; every reported quantity verified; alterations detected."""
    from farel.figures.stage import render_tables

    texts, src = build.build_st1(syn)
    e = src[src.level == "estimate"]
    assert (e.n_datasets_matched == 14).all() and (e.n_families_matched == 12).all()
    assert (e.n_datasets_planned == 19).all() and (e.n_families_planned == 15).all()
    assert set(e.estimand) == {"H1", "H3a", "H3b"} and set(e.k) == {3, 5, 10}
    assert "no tests" in texts["caption"] and "\\toprule" in texts["tex"]
    assert build.verify_st1(syn, src) > 0
    for col in build.TABLE_COLUMNS["ST1_k_matched"]:
        rows = src.index[src[col].notna()]
        assert len(rows), col
        bad = src.copy()
        i = rows[len(rows) // 2]
        bad.at[i, col] = _alter(bad.at[i, col])
        with pytest.raises(build.SourceMismatch):
            build.verify_st1(syn, bad)
    m = render_tables(syn, tmp_path)
    assert m["ST1_k_matched"]["values_verified"] > 0
    for f in m["ST1_k_matched"]["files"]:
        assert (tmp_path / f).stat().st_size > 0
