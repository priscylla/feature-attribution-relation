"""Figures at benchmark scale on synthetic analysis tables (19 datasets, 15 families, 5 seeds,
both models and targets, missing and undefined estimates, coinciding labelled checkpoints):
rendering in both styles, complete source verification (every plotted column altered and
detected), palette rules, aggregates over all families, fonts and reproducible export."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from farel.figures import build
from farel.figures.stage import render_all
from farel.figures.style import MODES, RC, pdf_fonts, save, set_mode, stamp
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


def test_all_figures_render_in_both_styles(rendered):
    out, manifest = rendered
    assert len(manifest) == 8
    for name, e in manifest.items():
        assert e["values_verified"] > 0, name
        for stem in (name, f"{name}.publication"):
            for ext in (".pdf", ".png"):
                assert (out / f"{stem}{ext}").stat().st_size > 0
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
    fig, src = builder(syn)
    import matplotlib.pyplot as plt
    plt.close(fig)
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
    _fig, src = build.build_s1(syn)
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
            fig, _ = builder(syn)
            assert fig._suptitle is None, name  # no overall internal title
            for ax in fig.axes:
                if not ax.get_title(loc="left") and ax.get_ylabel() == "":
                    continue
                for line in ax.get_lines():
                    assert line.get_linewidth() >= 0.5, name
                assert not ax.get_title(loc="left").startswith(("M1", "M3", "S3")), name
            import matplotlib.pyplot as plt
            plt.close(fig)
        assert RC["publication"]["font.serif"] == ["STIXGeneral"]
        assert RC["publication"]["axes.labelsize"] == 8.5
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
