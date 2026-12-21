"""Figures of the existing analyses (M8, ADR-016): builders, source data and verifiers.

Each figure has a *builder* (draws only from its source-data table, which is written next to
it) and an independent *verifier*, which recomputes every plotted quantity - values,
derived aggregates, quartiles, intervals, displayed counts, labels and highlights - from
tables re-read from the store and raises ``SourceMismatch`` on any difference. ``PLOTTED``
lists, per figure, the source columns that are drawn (tested by deliberate alteration).
Statistical estimands are never computed here: they come from the analysis layer.

Main paper (provisional): M1 family-level H1 forest; M2 ROC-AUC and FA@3 trajectories;
M3 RQ2 training-progression robustness; M4 RQ3 local agreement against confidence and
signed margin by true class (layout B, datasets as columns; symlog x axis, with the
linear-axis alternative kept). Supplementary: S1 method-pair FA@3 heatmaps (lower triangle; split
over pages of four panels); S2 subset-size stability; S3 SAP §9.4 sensitivity with the
families contributing to each row; S4 probability-target sensitivity. A builder returns
``(figure, source)`` or ``([figures, ...], source)`` for figures spanning several pages.

Publication layout (ADR-016 amendment 2): every figure fits the ICML text area with room
for its caption, uses at least 7 pt type, and passes ``style.audit``.

Outcome-independent selection (ADR-016): datasets - all when <= ``max_datasets``, else the
0/25/50/75/100th percentiles of the input dimension d (positions rounded half up), ordered
by d; runs - every seed of the primary model drawn, seed ``min(seeds)`` highlighted.
Aggregates (overall means) always use every eligible family, never only the panels shown.
Colours: families or seeds are coloured only when there are at most 8 (the palette); beyond
that they are drawn neutrally and the aggregate is emphasised (no repeated colours).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from farel.agreement.pairs import METHODS, PAIRS
from farel.agreement.stage import load_agreement_meta
from farel.analysis.stage import _eval_inputs, load_analysis_meta, load_analysis_table
from farel.attribution.specs import FAMILIES
from farel.evaluation.stage import load_evaluation_table
from farel.figures.style import (
    CLASS_COLORS,
    MAX_HEIGHT,
    MODEL_STYLE,
    NEUTRAL,
    ONE_COLUMN,
    SERIES,
    TEXT_DARK,
    TWO_COLUMNS,
    axis_title,
    fig_title,
    figure,
    fs,
    note,
    text_color_on,
)
from farel.storage import ArtifactStore

PRIMARY = {"model": "mlp", "target": "logit", "metric": "fa_k3", "policy": "complete_case"}
H1 = {**PRIMARY, "analysis": "trajectory", "checkpoint": "", "variant": "overall",
      "estimator": "spearman", "performance": "roc_auc_test", "predictor": "", "measure": ""}
LOCAL = {**PRIMARY, "analysis": "local", "checkpoint": "primary", "variant": "",
         "estimator": "class_weighted", "performance": "", "measure": ""}
LABELS = ("primary", "min_val_loss", "max_val_roc_auc", "final")
RHO = r"$\rho_S$"
NAMES = {"openml-1120": "MagicTelescope", "openml-44": "spambase",
         "openml-1494": "qsar-biodeg"}


class SourceMismatch(ValueError):
    pass


@dataclass
class Inputs:
    """All data a figure may read; ``fresh``/``eval_table``/``subset_*`` re-read the store."""

    store: ArtifactStore | None
    analysis_id: str
    subset_ids: dict[str, str]  # run_id -> subset_size artifact
    max_datasets: int = 6
    n_bands: int = 5
    _cache: dict[str, Any] = field(default_factory=dict)

    def table(self, name: str) -> pd.DataFrame:
        if name not in self._cache:
            self._cache[name] = self.fresh(name)
        return self._cache[name]

    def fresh(self, name: str) -> pd.DataFrame:
        return load_analysis_table(self.store, self.analysis_id, name)

    @property
    def meta(self) -> dict[str, Any]:
        if "meta" not in self._cache:
            self._cache["meta"] = load_analysis_meta(self.store, self.analysis_id)
        return self._cache["meta"]

    @property
    def runs(self) -> pd.DataFrame:
        if "runs" not in self._cache:
            r = pd.DataFrame(self.meta["runs"])
            r["d"] = [int(load_agreement_meta(self.store, a)["n_features"])
                      for a in r["agreement_id"]]
            self._cache["runs"] = r
        return self._cache["runs"]

    def ev(self, evaluation_id: str) -> dict[str, Any]:
        key = f"ev:{evaluation_id}"
        if key not in self._cache:
            self._cache[key] = _eval_inputs(self.store, evaluation_id)
        return self._cache[key]

    def eval_table(self, evaluation_id: str, name: str) -> pd.DataFrame:
        return load_evaluation_table(self.store, evaluation_id, name)

    def subset_table(self, sid: str, name: str) -> pd.DataFrame:
        from farel.analysis.subset_size import load_subset_table

        return load_subset_table(self.store, sid, name)

    def subset_meta(self, sid: str) -> dict[str, Any]:
        from farel.analysis.subset_size import load_subset_meta

        return load_subset_meta(self.store, sid)

    @property
    def complete(self) -> bool:
        return bool(self.meta["completeness"]["complete"])

    def planned_families(self) -> set[str]:
        """Families of the experiment's planned datasets (completeness record)."""
        fam = self.family_of
        return {fam[u[0]] for u in self.meta["completeness"]["planned"]}

    @property
    def family_of(self) -> dict[str, str]:
        return {u["dataset_key"]: u["family"] for u in self.meta["units"]["mapping"]}

    def datasets(self) -> list[str]:
        """Outcome-independent dataset selection, ordered by input dimension d."""
        dims = self.runs.drop_duplicates("dataset_key").set_index("dataset_key")["d"]
        keys = sorted(dims.index, key=lambda k: (int(dims[k]), k))
        if len(keys) <= self.max_datasets:
            return keys
        # positions q (n - 1), rounded half up (explicit; not banker's rounding)
        idx = sorted({int(np.floor(q * (len(keys) - 1) + 0.5))
                      for q in (0, 0.25, 0.5, 0.75, 1.0)})
        return [keys[i] for i in idx]

    def primary_runs(self, dataset_key: str, target: str = "logit") -> pd.DataFrame:
        r = self.runs
        return r[(r.dataset_key == dataset_key) & (r.model == PRIMARY["model"])
                 & (r.target == target)].sort_values("seed")

    def evaluation_of(self, run_id: str) -> str:
        r = self.runs
        return r[(r.run_id == run_id) & (r.target == "logit")]["evaluation_id"].iloc[0]


# --------------------------------------------------------------------------- helpers


def _q(df: pd.DataFrame, **kw: Any) -> pd.DataFrame:
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b) and type(a) is not str and type(b) is not str
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return (a == b) or (pd.isna(a) and pd.isna(b))
    return (np.isnan(fa) and np.isnan(fb)) or fa == fb


class _Checker:
    def __init__(self, what: str) -> None:
        self.what, self.n = what, 0

    def eq(self, a: Any, b: Any, label: str) -> None:
        if not _same(a, b):
            raise SourceMismatch(f"{self.what}: {label}: plotted {a!r} != source {b!r}")
        self.n += 1

    def keys(self, plotted: set, source: set, label: str) -> None:
        if plotted != source:
            raise SourceMismatch(f"{self.what}: {label}: plotted keys differ from the source "
                                 f"({len(plotted ^ source)} differ)")
        self.n += 1


def _label(k: str) -> str:
    return NAMES.get(k, k)


def _family_note(fi_row: pd.Series) -> str:
    st = str(fi_row["sign_test_status"] if "sign_test_status" in fi_row else fi_row["status"])
    nf = int(fi_row["n_families_defined"])
    if st.startswith("untestable"):
        return f"untestable: {nf} families < 6 (descriptive only)"
    return f"{nf} families; {int(fi_row['n_positive'])}+ / {int(fi_row['n_negative'])}-"


def _primary_step(inp: Inputs, evaluation_id: str) -> int:
    """From the evaluation's checkpoints table (independent of the cached inputs)."""
    ck = inp.eval_table(evaluation_id, "checkpoints")
    return int(ck.loc[ck["is_primary"], "step"].iloc[0])


def _highlight(inp: Inputs, dataset_key: str) -> int:
    return int(inp.primary_runs(dataset_key)["seed"].min())


def _colors(keys: list, palette: list[str] = SERIES) -> dict | None:
    """One distinct colour per key when they fit in the palette; else None (neutral)."""
    return {k: palette[i] for i, k in enumerate(keys)} if len(keys) <= len(palette) else None


def _quartile_bins(x: np.ndarray, n_bands: int) -> np.ndarray:
    edges = np.quantile(x, np.linspace(0, 1, n_bands + 1))
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n_bands - 1)


def _num(v: float, fmt: str = ".2f") -> str:
    """A number for display, with a typographic minus."""
    return format(float(v), fmt).replace("-", "\u2212")


def _symlog_ticks(lo: float, hi: float, max_ticks: int = 5) -> list[float]:
    """0 and signed powers of ten within [lo, hi], thinned to at most ``max_ticks``."""
    cand = sorted({0.0, *(s * 10.0 ** e for e in range(0, 6) for s in (1.0, -1.0))})
    t = [c for c in cand if lo - 1e-12 <= c <= hi + 1e-12]
    if len(t) > max_ticks:
        t = [c for c in t if abs(c) != 1.0]
    if len(t) > max_ticks:
        t = [c for c in t if c == 0 or round(np.log10(abs(c))) % 2 == 0]
    return t


def _tick_label(v: float) -> str:
    return str(int(v)).replace("-", "\u2212")


# M4 x axis (display only; values, bins and estimates are unchanged): matplotlib's symmetric
# log scale, linear for |x| <= linthresh and logarithmic (base 10) beyond; linscale sets the
# width of the linear region in decades (1 = one decade)
SYMLOG = {"base": 10, "linthresh": 1.0, "linscale": 1.0}


def _set_symlog(ax: plt.Axes, lo: float, hi: float, max_ticks: int) -> None:
    ax.set_xscale("symlog", **SYMLOG)
    ticks = _symlog_ticks(lo, hi, max_ticks)
    ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(mticker.FixedFormatter([_tick_label(t) for t in ticks]))
    ax.xaxis.set_minor_locator(mticker.NullLocator())

# --------------------------------------------------------------------------- M1

def build_m1(inp: Inputs):
    re = _q(inp.table("run_estimates"), **H1)
    de = _q(inp.table("dataset_estimates"), **H1)
    fe = _q(inp.table("family_estimates"), **H1)
    fi = _q(inp.table("family_inference"), **H1).iloc[0]
    src = pd.concat([
        re.assign(level="run").rename(columns={"n": "n_checkpoints"})[
            ["level", "family", "dataset_key", "run_id", "seed", "value", "status",
             "n_checkpoints"]],
        de.assign(level="dataset", run_id="", seed=-1)[
            ["level", "family", "dataset_key", "run_id", "seed", "mean"]]
        .rename(columns={"mean": "value"}),
        fe.assign(level="family", dataset_key="", run_id="", seed=-1)[
            ["level", "family", "dataset_key", "run_id", "seed", "mean"]]
        .rename(columns={"mean": "value"}),
        pd.DataFrame([{"level": "overall", "family": "", "dataset_key": "", "run_id": "",
                       "seed": -1, "value": fi["mean"], "ci_low": fi["mean_ci_low"],
                       "ci_high": fi["mean_ci_high"], "status": fi["sign_test_status"],
                       "n_families_defined": fi["n_families_defined"],
                       "n_positive": fi["n_positive"], "n_negative": fi["n_negative"]}]),
    ], ignore_index=True)
    fams = sorted(fe["family"])
    fig = figure(ONE_COLUMN, min(MAX_HEIGHT, 1.35 + 0.24 * (len(fams) + 1)))
    ax = fig.add_subplot()
    ys = {f: i for i, f in enumerate(reversed(fams))}
    top = len(fams)
    for f in fams:
        y = ys[f]
        r = src[(src.level == "run") & (src.family == f)].sort_values(["dataset_key", "seed"])
        off = np.linspace(-0.2, 0.2, len(r)) if len(r) > 1 else np.zeros(len(r))
        ax.scatter(r.value, y + off, s=5, color=NEUTRAL, zorder=2, lw=0,
                   label="run (seed)" if y == 0 else None)
        d = src[(src.level == "dataset") & (src.family == f)]
        ax.scatter(d.value, [y] * len(d), s=40, facecolors="none", edgecolors=SERIES[1],
                   lw=0.8, zorder=4, label="dataset mean" if y == 0 else None)
        v = src[(src.level == "family") & (src.family == f)].value.iloc[0]
        ax.scatter([v], [y], s=16, color=SERIES[0], zorder=3,
                   label="family mean" if y == 0 else None)
    o = src[src.level == "overall"].iloc[0]
    if np.isfinite(o.ci_low):
        ax.plot([o.ci_low, o.ci_high], [top, top], color="black", lw=1.2)
    ax.scatter([o.value], [top], marker="D", s=24, color="black", zorder=4,
               label="mean over families")
    ax.axvline(0, color=TEXT_DARK, lw=0.5, ls="--")
    ax.set_yticks([*ys.values(), top])
    ax.set_yticklabels([_label(f) for f in ys]
                       + [f"mean over families ({int(o.n_families_defined)})"])
    ax.set_xlim(-1.05, 1.05)
    nck = sorted({int(v) for v in src.loc[src.level == "run", "n_checkpoints"].dropna()})
    ck = str(nck[0]) if len(nck) == 1 else f"{nck[0]}\u2013{nck[-1]}"
    ax.set_xlabel(f"Spearman {RHO}: full-test ROC-AUC vs FA@3\n"
                  f"(per run, {ck} post-initialisation checkpoints)")
    axis_title(ax, "M1  RQ1 / H1 (MLP, logit, complete case)", panel=False)
    fig.legend(loc="outside upper center", ncol=2, fontsize=fs("legend"), handletextpad=0.2,
               columnspacing=1.0)
    note(fig, f"H1 (RQ1): MLP, logit target, FA@3 (45-pair mean, complete case). For each run, "
         f"Spearman's ρ_S between full-test ROC-AUC and the FA@3 state mean across the {ck} "
         "post-initialisation checkpoints; ρ_S > 0 means that agreement increases as "
         "predictive performance increases during training (an association, not a causal "
         "effect). Grey points: runs (seeds); open circles: dataset means over seeds; blue "
         "points: family means over datasets; black diamond: mean over the "
         f"{int(o.n_families_defined)} defined families"
         + ("; line: family bootstrap 95% interval" if np.isfinite(o.ci_low)
            else "; no bootstrap interval (fewer than 6 families)")
         + f". Family level: {_family_note(fi)}.")
    return fig, src


def verify_m1(inp: Inputs, src: pd.DataFrame) -> int:
    c = _Checker("M1")
    re = _q(inp.fresh("run_estimates"), **H1).set_index("run_id")
    runs = src[src.level == "run"].set_index("run_id")
    c.keys(set(runs.index), set(re.index), "runs")
    for rid, r in runs.iterrows():
        c.eq(r.value, re.loc[rid, "value"], f"run {rid} value")
        c.eq(r.status, re.loc[rid, "status"], f"run {rid} status")
        c.eq(r.n_checkpoints, re.loc[rid, "n"], f"run {rid} checkpoints")
    for level, table, key in (("dataset", "dataset_estimates", "dataset_key"),
                              ("family", "family_estimates", "family")):
        t = _q(inp.fresh(table), **H1).set_index(key)
        s = src[src.level == level].set_index(key)
        c.keys(set(s.index), set(t.index), level)
        for k, r in s.iterrows():
            c.eq(r.value, t.loc[k, "mean"], f"{level} {k}")
    fi = _q(inp.fresh("family_inference"), **H1).iloc[0]
    o = src[src.level == "overall"].iloc[0]
    for col, fcol in (("value", "mean"), ("ci_low", "mean_ci_low"), ("ci_high", "mean_ci_high"),
                      ("status", "sign_test_status"), ("n_families_defined",
                                                       "n_families_defined"),
                      ("n_positive", "n_positive"), ("n_negative", "n_negative")):
        c.eq(o[col], fi[fcol], f"overall {col}")
    return c.n

# --------------------------------------------------------------------------- M2

STRIP = {"primary": ("*", 34, "primary (selected)"),
         "min_val_loss": ("v", 14, "min. val. loss"),
         "max_val_roc_auc": ("^", 14, "max. val. ROC-AUC"),
         "final": ("s", 11, "final")}


def build_m2(inp: Inputs):
    sa = _q(inp.table("state_agreement"), target="logit", metric="fa_k3",
            policy="complete_case")
    rows = []
    for k in inp.datasets():
        pr = inp.primary_runs(k)
        hl = int(pr.seed.min())
        for r in pr.itertuples():
            ev = inp.ev(r.evaluation_id)
            lab = {s: "+".join(sorted(n for n, v in ev["labelled"].items() if v == s))
                   for s in set(ev["labelled"].values())}
            st = sa[sa.run_id == r.run_id].set_index("step")
            for p in ev["perf"].itertuples():
                rows.append({"dataset_key": k, "run_id": r.run_id, "seed": int(r.seed),
                             "highlighted": bool(r.seed == hl), "step": int(p.step),
                             "roc_auc_test": p.roc_auc_test,
                             "fa_k3_mean": st.loc[p.step, "mean"],
                             "fa_k3_status": st.loc[p.step, "status"],
                             "labels": lab.get(int(p.step), "")})
    src = pd.DataFrame(rows)
    ks = list(dict.fromkeys(src.dataset_key))
    fig = figure(TWO_COLUMNS, 3.9)
    gs = fig.add_gridspec(3, len(ks), height_ratios=[1, 1, 0.62])
    dims = inp.runs.drop_duplicates("dataset_key").set_index("dataset_key")["d"]
    first: list[plt.Axes | None] = [None, None, None]
    max_step = int(src.step.max())
    for j, k in enumerate(ks):
        d = src[src.dataset_key == k]
        h = d[d.highlighted]
        has = {n: h[h.labels.str.split("+").apply(lambda x, n=n: n in x)] for n in LABELS}
        axes = []
        for i in range(3):
            ax = fig.add_subplot(gs[i, j], sharex=first[0], sharey=first[i])
            if first[i] is None:
                first[i] = ax
            axes.append(ax)
        for ax, col in ((axes[0], "roc_auc_test"), (axes[1], "fa_k3_mean")):
            for _, r in d.groupby("run_id"):
                hl = bool(r.highlighted.iloc[0])
                ax.plot(r.step, r[col], color=SERIES[0] if hl else NEUTRAL,
                        lw=1.3 if hl else 0.6, zorder=3 if hl else 2)
            p = has["primary"]
            ax.scatter(p.step, p[col], marker="*", s=34, color=SERIES[1], lw=0, zorder=5)
            for s in p.step:
                ax.axvline(s, color=TEXT_DARK, lw=0.5, ls=":", zorder=1)
        ax = axes[2]  # labelled checkpoints of the illustrative run
        ypos = {n: len(LABELS) - 1 - q for q, n in enumerate(LABELS)}
        for s, g in h[h.labels != ""].groupby("step"):
            names = g.labels.iloc[0].split("+")
            if len(names) > 1:  # coinciding selections: aligned and joined
                ys = [ypos[n] for n in names]
                ax.plot([s, s], [min(ys), max(ys)], color=TEXT_DARK, lw=0.8, zorder=2)
        for n in LABELS:
            mk, sz, _ = STRIP[n]
            ax.scatter(has[n].step, [ypos[n]] * len(has[n]), marker=mk, s=sz, lw=0,
                       color=SERIES[1] if n == "primary" else "black", zorder=3)
        ax.set_ylim(-0.7, len(LABELS) - 0.3)
        ax.set_yticks([ypos[n] for n in LABELS], [STRIP[n][2] for n in LABELS])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(0, max_step * 1.6)
        ticks = [t for t in (0, 100, 10000) if t <= max_step]
        ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(mticker.FixedFormatter(
            ["0" if t == 0 else f"$10^{{{int(np.log10(t))}}}$" for t in ticks]))
        ax.xaxis.set_minor_locator(mticker.FixedLocator([1, 10, 1000]))
        axes[0].tick_params(labelbottom=False)
        axes[1].tick_params(labelbottom=False)
        axis_title(axes[0], f"{_label(k)} (d = {int(dims[k])})", fontsize=fs("panel"))
        if j == 0:
            axes[0].set_ylabel("full-test\nROC-AUC")
            axes[1].set_ylabel("FA@3\n(state mean)")
        else:
            for a in axes:
                a.tick_params(labelleft=False)
    fig.axes[3 * (len(ks) // 2) + 2].set_xlabel("training step (symmetric log scale)")
    handles = [Line2D([], [], color=SERIES[0], lw=1.3, label="seed min(seeds): illustrative run"),
               Line2D([], [], color=NEUTRAL, lw=0.6, label="other seeds"),
               Line2D([], [], color=SERIES[1], marker="*", ls="none", ms=6,
                      label="primary checkpoint")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, fontsize=fs("legend"),
               handletextpad=0.3, columnspacing=1.2)
    nsteps = int(src.groupby("run_id").step.nunique().max())
    fig_title(fig, f"M2  RQ1: training trajectories (MLP, logit, {nsteps} checkpoints)")
    note(fig, f"M2 (RQ1): MLP, logit target. Full-test ROC-AUC (top) and the FA@3 state mean "
         f"(middle; 45-pair mean, complete case) at the {nsteps} checkpoints of every seed "
         "(grey) and of the pre-specified illustrative run, seed min(seeds) (blue). Star and "
         "dotted line: its primary checkpoint. Bottom strip: its labelled checkpoints; "
         "selections that coincide (same step) are aligned vertically and joined by a line, "
         "so no marker hides another. y axes are shared within each row. Datasets: "
         "outcome-independent selection, ordered by input dimension d.")
    return fig, src


def verify_m2(inp: Inputs, src: pd.DataFrame) -> int:
    c = _Checker("M2")
    sa = _q(inp.fresh("state_agreement"), target="logit", metric="fa_k3",
            policy="complete_case").set_index(["run_id", "step"])
    for rid, s in src.groupby("run_id"):
        evid = inp.evaluation_of(rid)
        g = inp.eval_table(evid, "global_metrics")
        g = g[(g.metric == "roc_auc") & (g.threshold == "none") & (g.eval_set == "test")]
        g = g.set_index("step")["value"]
        c.keys(set(s.step), set(int(x) for x in g.index), f"{rid} steps")
        ck = inp.eval_table(evid, "checkpoints").set_index("step")
        hl = _highlight(inp, s.dataset_key.iloc[0])
        for r in s.itertuples():
            c.eq(r.roc_auc_test, g.loc[r.step], f"{rid} ROC-AUC {r.step}")
            c.eq(r.fa_k3_mean, sa.loc[(rid, r.step), "mean"], f"{rid} FA {r.step}")
            c.eq(r.fa_k3_status, sa.loc[(rid, r.step), "status"], f"{rid} status {r.step}")
            labs = "+".join(sorted(n for n in LABELS if bool(ck.loc[r.step, f"is_{n}"])))
            c.eq(r.labels, labs, f"{rid} labels {r.step}")
            c.eq(r.highlighted, r.seed == hl, f"{rid} highlight")
    return c.n

# --------------------------------------------------------------------------- M3

RQ2_VARIANTS = [("overall", "spearman", "H1 overall (reference)"),
                ("init_included", "spearman", "initialisation included"),
                ("first_differences", "spearman", "first differences"),
                ("early", "spearman", "early regime"), ("late", "spearman", "late regime"),
                ("overall", "partial_step", "partial \u03c1 given step")]


def build_m3(inp: Inputs):
    rows = []
    fe, fi, re = inp.table("family_estimates"), inp.table("family_inference"), \
        inp.table("run_estimates")
    for var, est, lab in RQ2_VARIANTS:
        spec = {**H1, "variant": var, "estimator": est}
        f0 = _q(fi, **spec).iloc[0]
        r = _q(re, **spec)
        rows.append({"variant": var, "estimator": est, "label": lab, "level": "overall",
                     "family": "", "run_id": "", "value": f0["mean"],
                     "ci_low": f0["mean_ci_low"], "ci_high": f0["mean_ci_high"],
                     "n_runs": len(r), "n_runs_defined": int(np.isfinite(r.value).sum()),
                     "status": f0["sign_test_status"]})
        for f in _q(fe, **spec).itertuples():
            rows.append({"variant": var, "estimator": est, "label": lab, "level": "family",
                         "family": f.family, "run_id": "", "value": f.mean})
        for x in r.itertuples():
            rows.append({"variant": var, "estimator": est, "label": lab, "level": "run",
                         "family": x.family, "run_id": x.run_id, "value": x.value,
                         "status": x.status})
    src = pd.DataFrame(rows)
    fig = figure(ONE_COLUMN, 1.25 + 0.42 * len(RQ2_VARIANTS))
    ax = fig.add_subplot()
    fams = sorted(src[src.level == "family"].family.unique())
    col = _colors(fams)
    for i, (var, est, _lab) in enumerate(RQ2_VARIANTS):
        y = len(RQ2_VARIANTS) - 1 - i
        s = src[(src.variant == var) & (src.estimator == est)]
        r = s[s.level == "run"]
        ax.scatter(r.value, np.full(len(r), y - 0.22), s=4, color="#BBBBBB", zorder=2, lw=0,
                   label="runs" if i == 0 else None)
        for j, f in enumerate(fams):
            v = s[(s.level == "family") & (s.family == f)].value
            ax.scatter(v, [y] * len(v), s=12 if col else 9,
                       color=col[f] if col else NEUTRAL, zorder=3, lw=0,
                       label=(_label(f) if col else f"family means ({len(fams)})")
                       if i == 0 and (col or j == 0) else None)
        o = s[s.level == "overall"].iloc[0]
        if np.isfinite(o.ci_low):
            ax.plot([o.ci_low, o.ci_high], [y + 0.22, y + 0.22], color="black", lw=1.0)
        ax.scatter([o.value], [y + 0.22], marker="D", s=20, color="black", zorder=4,
                   label="mean over families" if i == 0 else None)
    ax.axvline(0, color=TEXT_DARK, lw=0.5, ls="--")
    counts = {lab: src[(src.label == lab) & (src.level == "overall")].iloc[0]
              for _, _, lab in RQ2_VARIANTS}
    ax.set_yticks(range(len(RQ2_VARIANTS)))
    ax.set_yticklabels([f"{lab}\n{int(counts[lab].n_runs_defined)}/{int(counts[lab].n_runs)} "
                        "runs defined" for _, _, lab in reversed(RQ2_VARIANTS)],
                       fontsize=fs("tick"))
    ax.set_ylim(-0.6, len(RQ2_VARIANTS) - 0.4)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel(f"Spearman {RHO}: full-test ROC-AUC vs FA@3")
    axis_title(ax, "M3  RQ2: training progression", panel=False)
    fig.legend(loc="outside upper center", ncol=2, fontsize=fs("legend"), handletextpad=0.2,
               columnspacing=1.0)
    o = src[(src.level == "overall") & (src.variant == "overall")
            & (src.estimator == "spearman")].iloc[0]
    note(fig, "M3 (RQ2, robustness to training progression only): MLP, logit target, FA@3 "
         "(45-pair mean, complete case). Each row is a pre-specified variant of the H1 "
         "trajectory correlation: the overall estimate (reference), initialisation included, "
         "first differences, early and late regimes, and the partial Spearman correlation "
         "given the training step. Grey: runs; coloured (or, beyond 8 families, dark grey) "
         "points: family means; black diamond: mean over families"
         + (" (untestable with fewer than 6 families; descriptive only)"
            if str(o.status).startswith("untestable") else "; line: family bootstrap 95% "
            "interval") + ". Labels give the defined/planned runs of each variant. E2-E6 are "
         "not implemented: this figure covers only robustness to training progression within "
         "RQ2.")
    return fig, src


def verify_m3(inp: Inputs, src: pd.DataFrame) -> int:
    c = _Checker("M3")
    re, fe, fi = inp.fresh("run_estimates"), inp.fresh("family_estimates"), \
        inp.fresh("family_inference")
    for var, est, _ in RQ2_VARIANTS:
        spec = {**H1, "variant": var, "estimator": est}
        s = src[(src.variant == var) & (src.estimator == est)]
        r = _q(re, **spec).set_index("run_id")
        sr = s[s.level == "run"].set_index("run_id")
        c.keys(set(sr.index), set(r.index), f"{var} runs")
        for rid, x in sr.iterrows():
            c.eq(x.value, r.loc[rid, "value"], f"{var} run {rid}")
            c.eq(x.status, r.loc[rid, "status"], f"{var} run {rid} status")
        f = _q(fe, **spec).set_index("family")
        sf = s[s.level == "family"].set_index("family")
        c.keys(set(sf.index), set(f.index), f"{var} families")
        for k, x in sf.iterrows():
            c.eq(x.value, f.loc[k, "mean"], f"{var} family {k}")
        o, f0 = s[s.level == "overall"].iloc[0], _q(fi, **spec).iloc[0]
        for col, fcol in (("value", "mean"), ("ci_low", "mean_ci_low"),
                          ("ci_high", "mean_ci_high"), ("status", "sign_test_status")):
            c.eq(o[col], f0[fcol], f"{var} overall {col}")
        c.eq(o.n_runs, len(r), f"{var} n_runs")
        c.eq(o.n_runs_defined, int(np.isfinite(r.value).sum()), f"{var} n_runs_defined")
    return c.n

# --------------------------------------------------------------------------- M4

CLASS_MARKERS = {0: "o", 1: "^"}
M4_PRED = {"abs_logit": ("H3a", "confidence $|z|$"),
           "true_class_logit": ("H3b", "signed margin $(2y-1)z$")}


def _m4_source(inp: Inputs) -> pd.DataFrame:
    ia = inp.table("instance_agreement")
    re = inp.table("run_estimates")
    fi = inp.table("family_inference")
    rows = []
    for k in inp.datasets():
        pr = inp.primary_runs(k)
        hl = int(pr.seed.min())
        for r in pr.itertuples():
            ev = inp.ev(r.evaluation_id)
            step = ev["labelled"]["primary"]
            a = ia[(ia.run_id == r.run_id) & (ia.target == "logit") & (ia.step == step)]
            g = a[["_instance_id", "fa_k3__cc"]].merge(
                ev["instances"][ev["instances"].step == step], on="_instance_id",
                validate="1:1")
            for pred in M4_PRED:
                e = _q(re, **LOCAL, predictor=pred)
                e = e[e.run_id == r.run_id]
                est = (e.value.iloc[0], e.status.iloc[0]) if len(e) else (np.nan, "missing")
                for cl in (0, 1):
                    gc = g[(g.y == cl) & np.isfinite(g.fa_k3__cc)]
                    if len(gc) < inp.n_bands:
                        continue
                    b = _quartile_bins(gc[pred].to_numpy(), inp.n_bands)
                    for j in range(inp.n_bands):
                        v = gc[b == j]
                        if not len(v):
                            continue
                        rows.append({"level": "bin", "dataset_key": k, "run_id": r.run_id,
                                     "seed": int(r.seed), "highlighted": bool(r.seed == hl),
                                     "step": int(step), "predictor": pred,
                                     "true_class": cl, "bin": j,
                                     "x_median": float(np.median(v[pred])),
                                     "fa_median": float(np.median(v.fa_k3__cc)),
                                     "fa_q25": float(np.quantile(v.fa_k3__cc, 0.25)),
                                     "fa_q75": float(np.quantile(v.fa_k3__cc, 0.75)),
                                     "n": len(v), "run_estimate": est[0],
                                     "run_estimate_status": est[1]})
    for pred in M4_PRED:
        f0 = _q(fi, **LOCAL, predictor=pred).iloc[0]
        rows.append({"level": "family_note", "predictor": pred,
                     "status": f0["sign_test_status"],
                     "n_families_defined": f0["n_families_defined"],
                     "n_positive": f0["n_positive"], "n_negative": f0["n_negative"]})
    return pd.DataFrame(rows)


def _m4_draw(ax: plt.Axes, d: pd.DataFrame) -> str:
    """Bin medians of every run of one panel; returns the illustrative run's estimate text."""
    for (_rid, cl), s in d.groupby(["run_id", "true_class"]):
        s = s.sort_values("bin")
        hl = bool(s.highlighted.iloc[0])
        colr = CLASS_COLORS[int(cl)]
        if hl:
            ax.fill_between(s.x_median, s.fa_q25, s.fa_q75, color=colr, alpha=0.16, lw=0)
        ax.plot(s.x_median, s.fa_median, color=colr, lw=1.3 if hl else 0.5,
                alpha=1 if hl else 0.6, marker=CLASS_MARKERS[int(cl)], ms=3.4 if hl else 1.8,
                zorder=3 if hl else 2)
    h = d[d.highlighted].drop_duplicates("run_id")
    if not len(h):
        return ""
    e = h.iloc[0]
    return (f"{RHO} = {_num(e.run_estimate)}" if np.isfinite(e.run_estimate)
            else f"{RHO} undefined")


def build_m4(inp: Inputs, layout: str = "B", xscale: str = "symlog"):
    """M4 in layout ``B`` (datasets as columns, H3a/H3b as rows; approved) or ``A``
    (datasets as rows); ``xscale``: symlog (approved default; ``SYMLOG``, display only) or
    linear (kept as the alternative)."""
    if layout not in ("A", "B") or xscale not in ("symlog", "linear"):
        raise ValueError(f"unknown M4 layout {layout!r} or scale {xscale!r}")
    src = _m4_source(inp)
    bins = src[src.level == "bin"]
    fam = {p: src[(src.level == "family_note") & (src.predictor == p)].iloc[0] for p in M4_PRED}
    ks = list(dict.fromkeys(bins.dataset_key))
    preds = list(M4_PRED)
    n = max(1, len(ks))
    if layout == "A":
        fig = figure(TWO_COLUMNS, 0.95 + min(1.3, (MAX_HEIGHT - 0.95) / n) * n)
        gs = fig.add_gridspec(n, 2)
        cell = {(k, p): gs[i, j] for i, k in enumerate(ks) for j, p in enumerate(preds)}
    else:
        fig = figure(TWO_COLUMNS, 4.0)
        gs = fig.add_gridspec(2, n)
        cell = {(k, p): gs[i, j] for j, k in enumerate(ks) for i, p in enumerate(preds)}
    shared_x: dict[str, plt.Axes] = {}
    shared_y: plt.Axes | None = None
    for (k, pred), spec in cell.items():
        ax = fig.add_subplot(spec, sharex=shared_x.get(pred), sharey=shared_y)
        shared_x.setdefault(pred, ax)
        shared_y = shared_y or ax
        d = bins[(bins.dataset_key == k) & (bins.predictor == pred)]
        txt = _m4_draw(ax, d)
        h, lab = M4_PRED[pred]
        i_row = ks.index(k) if layout == "A" else preds.index(pred)
        j_col = preds.index(pred) if layout == "A" else ks.index(k)
        n_rows = n if layout == "A" else 2
        if layout == "A":
            ax.set_title(txt, loc="right", fontsize=fs("annot"))
            if i_row == 0:
                axis_title(ax, f"{h}: FA@3 vs {lab}", fontsize=fs("panel"))
            if j_col == 0:
                ax.set_ylabel(f"{_label(k)}\nFA@3")
            if i_row == n_rows - 1:
                ax.set_xlabel(f"{lab} (bin median)")
        else:
            ax.set_title((f"{_label(k)}\n" if i_row == 0 else "") + txt, loc="center",
                         fontsize=fs("annot"))
            if j_col == 0:
                ax.set_ylabel(f"{h}\nFA@3")
            if j_col == n // 2:
                ax.set_xlabel(f"{lab} (bin median)")
        if j_col > 0:
            ax.tick_params(labelleft=False)
        if layout == "A" and i_row < n_rows - 1:
            ax.tick_params(labelbottom=False)
    ax0 = shared_y
    ax0.set_ylim(-0.02, 1.02)
    ax0.yaxis.set_major_locator(mticker.FixedLocator([0, 0.5, 1]))
    for pred, ax in shared_x.items():
        x = bins.loc[bins.predictor == pred, "x_median"]
        if xscale == "symlog" and len(x):
            lo = min(float(x.min()), 0.0) if pred == "abs_logit" else float(x.min())
            _set_symlog(ax, lo, float(x.max()), 5 if layout == "A" else 4)
            if pred == "abs_logit":
                ax.set_xlim(left=0)
        elif layout == "B":
            ax.xaxis.set_major_locator(mticker.MaxNLocator(3))
    handles = [Line2D([], [], color=CLASS_COLORS[0], marker=CLASS_MARKERS[0], ms=3.4, lw=1.3,
                      label="true class 0"),
               Line2D([], [], color=CLASS_COLORS[1], marker=CLASS_MARKERS[1], ms=3.4, lw=1.3,
                      label="true class 1"),
               Patch(facecolor="#9A9A9A", alpha=0.35, lw=0,
                     label="seed min(seeds): thick line, IQR band"),
               Line2D([], [], color="black", lw=0.5, alpha=0.6, label="other seeds (thin)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, fontsize=fs("legend"),
               handletextpad=0.3, columnspacing=1.2)
    fig_title(fig, "M4  RQ3: local agreement by true class (MLP, logit, primary checkpoint)")
    note(fig, "M4 (RQ3): MLP, logit target, primary checkpoint. Lines: medians of instance "
         f"FA@3 in {inp.n_bands} class-specific quantile bins of the predictor, per run (never "
         "pooled across runs), plotted at the bins' median predictor value; thick lines with "
         "the IQR band: the pre-specified illustrative run, seed min(seeds); thin lines: the "
         "other seeds. Colours and marker shapes: true class. ρ_S: the illustrative run's "
         "H3a or H3b estimate, the class-size-weighted within-class Spearman correlation "
         "computed from the individual instances, not from the bin medians shown."
         + (" x axis: symmetric log scale (base 10, linear for |x| <= 1, linear region one "
            "decade wide), a display transformation only; values, bins and estimates are "
            "unchanged." if xscale == "symlog" else " x axis: linear.")
         + f" Family level: H3a {_family_note(fam['abs_logit'])}; "
         f"H3b {_family_note(fam['true_class_logit'])}.")
    return fig, src


def verify_m4(inp: Inputs, src: pd.DataFrame) -> int:
    c = _Checker("M4")
    ia = inp.fresh("instance_agreement")
    re = inp.fresh("run_estimates")
    bins = src[src.level == "bin"]
    for (rid, pred, cl), s in bins.groupby(["run_id", "predictor", "true_class"]):
        evid = inp.evaluation_of(rid)
        step = _primary_step(inp, evid)
        c.eq(int(s.step.iloc[0]), step, f"{rid} primary step")
        ev = inp.eval_table(evid, "instances")
        g = ia[(ia.run_id == rid) & (ia.target == "logit") & (ia.step == step)].merge(
            ev[ev.step == step], on=["step", "_instance_id"], validate="1:1")
        gc = g[(g.y == cl) & np.isfinite(g.fa_k3__cc)]
        b = _quartile_bins(gc[pred].to_numpy(), inp.n_bands)
        present = sorted(set(b))
        c.keys(set(s.bin), set(present), f"{rid} {pred} {cl} bins")
        for x in s.itertuples():
            v = gc[b == x.bin]
            c.eq(x.n, len(v), f"{rid} bin n")
            c.eq(x.x_median, float(np.median(v[pred])), f"{rid} bin x")
            c.eq(x.fa_median, float(np.median(v.fa_k3__cc)), f"{rid} bin median")
            c.eq(x.fa_q25, float(np.quantile(v.fa_k3__cc, 0.25)), f"{rid} bin q25")
            c.eq(x.fa_q75, float(np.quantile(v.fa_k3__cc, 0.75)), f"{rid} bin q75")
        e = _q(re, **LOCAL, predictor=pred)
        e = e[e.run_id == rid]
        for x in s.itertuples():
            c.eq(x.run_estimate, e.value.iloc[0], f"{rid} {pred} estimate")
            c.eq(x.run_estimate_status, e.status.iloc[0], f"{rid} {pred} status")
            c.eq(x.highlighted, int(x.seed) == _highlight(inp, x.dataset_key),
                 f"{rid} highlight")
    fi = inp.fresh("family_inference")
    for x in src[src.level == "family_note"].itertuples():
        f0 = _q(fi, **LOCAL, predictor=x.predictor).iloc[0]
        for col, fcol in (("status", "sign_test_status"),
                          ("n_families_defined", "n_families_defined"),
                          ("n_positive", "n_positive"), ("n_negative", "n_negative")):
            c.eq(getattr(x, col), f0[fcol], f"family note {x.predictor} {col}")
    return c.n

# --------------------------------------------------------------------------- S1

def _pair_levels(inp: Inputs, pm: pd.DataFrame, primary_step: Callable[[str], int]
                 ) -> pd.DataFrame:
    """Run -> dataset -> family -> overall pair means over *every* MLP logit run."""
    runs = inp.runs[(inp.runs.model == PRIMARY["model"]) & (inp.runs.target == "logit")]
    fam_of = inp.family_of
    rows = []
    for r in runs.itertuples():
        step = primary_step(r.evaluation_id)
        p = _q(pm, run_id=r.run_id, target="logit", metric="fa_k3", step=step)
        for x in p.itertuples():
            rows.append({"level": "run", "dataset_key": r.dataset_key,
                         "family": fam_of[r.dataset_key], "run_id": r.run_id, "step": step,
                         "pair": int(x.pair), "mean": x.mean})
    run_df = pd.DataFrame(rows)
    ds = run_df.groupby(["family", "dataset_key", "pair"], as_index=False)["mean"].mean()
    fm = ds.groupby(["family", "pair"], as_index=False)["mean"].mean()
    allm = fm.groupby("pair", as_index=False)["mean"].mean().assign(
        n_families=fm.family.nunique(), n_datasets=ds.dataset_key.nunique(),
        n_runs=run_df.run_id.nunique())
    return pd.concat([run_df, ds.assign(level="dataset"), fm.assign(level="family"),
                      allm.assign(level="all")], ignore_index=True)


SHORT = {"saliency": "Saliency", "smoothgrad": "SmoothGrad", "input_x_gradient": "IxG",
         "integrated_gradients": "IG", "deeplift": "DeepLIFT", "gradient_shap": "GradSHAP",
         "deep_shap": "DeepSHAP", "kernel_shap": "KernelSHAP",
         "feature_ablation": "FeatAbl", "lime": "LIME"}


S1_PER_PAGE = 4  # panels per page (2 x 2); more panels continue on further pages


def _cell(v: float) -> str:
    s = f"{v:.2f}"
    return s[1:] if s.startswith("0") else s


def build_s1(inp: Inputs):
    src = _pair_levels(inp, inp.table("state_pair_means"),
                       lambda evid: int(inp.ev(evid)["labelled"]["primary"]))
    allm = src[src.level == "all"]
    tot = allm.iloc[0]
    panels = ["__all__", *inp.datasets()]
    pages = [panels[i:i + S1_PER_PAGE] for i in range(0, len(panels), S1_PER_PAGE)]
    fam = [FAMILIES[m] for m in METHODS]
    bounds = [i for i in range(1, len(METHODS)) if fam[i] != fam[i - 1]]
    labels = [SHORT[m] for m in METHODS]
    m = len(METHODS)
    cmap = plt.get_cmap("viridis")
    figs = []
    for pi, page in enumerate(pages):
        nrow = int(np.ceil(len(page) / 2))
        fig = figure(TWO_COLUMNS, 0.55 + 2.75 * nrow)
        im = None
        for idx, name in enumerate(page):
            ax = fig.add_subplot(nrow, 2, idx + 1)
            sub = allm if name == "__all__" else src[(src.level == "dataset")
                                                      & (src.dataset_key == name)]
            M = np.full((m, m), np.nan)  # lower triangle: row > column
            for x in sub.itertuples():
                i, j = PAIRS[int(x.pair)]
                M[max(i, j), min(i, j)] = x.mean
            L = M[1:, :-1]  # rows: methods 2..10; columns: methods 1..9
            im = ax.imshow(np.ma.masked_invalid(L), vmin=0, vmax=1, cmap=cmap)
            for r in range(m - 1):
                for c in range(m - 1):
                    if np.isfinite(L[r, c]):
                        bg = cmap(L[r, c])
                        t = ax.text(c, r, _cell(L[r, c]), ha="center", va="center",
                                    fontsize=fs("cell"), color=text_color_on(bg))
                        t.farel_bg = bg
            for b in bounds:  # method families, within the lower triangle
                ax.plot([-0.5, b - 0.5], [b - 1.5, b - 1.5], color="white", lw=1.4)
                ax.plot([b - 0.5, b - 0.5], [b - 1.5, m - 1.5], color="white", lw=1.4)
            ax.set_xlim(-0.5, m - 1.5)
            ax.set_ylim(m - 1.5, -0.5)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.tick_params(length=0)
            bottom = idx + 2 >= len(page)
            ax.set_xticks(range(m - 1), labels[:-1] if bottom else [], rotation=90)
            ax.set_yticks(range(m - 1), labels[1:] if idx % 2 == 0 else [])
            title = (f"mean over all {int(tot.n_families)} families ({int(tot.n_datasets)} "
                     f"datasets, {int(tot.n_runs)} MLP runs)" if name == "__all__"
                     else _label(name))
            axis_title(ax, title, fontsize=fs("panel"))
        fig.colorbar(im, ax=fig.axes, shrink=0.55, label="FA@3 (pair mean)")
        part = f" (page {pi + 1} of {len(pages)})" if len(pages) > 1 else ""
        fig_title(fig, "S1  Method-pair FA@3 at the primary checkpoint (MLP, logit, complete "
                  f"case){part}")
        note(fig, "S1: FA@3 of each method pair at the primary checkpoint (MLP, logit target, "
             "complete case), lower triangle of the symmetric 10 x 10 matrix (the diagonal is "
             "not defined); values with two decimals, leading zero omitted. First panel: every "
             f"MLP run, aggregated run -> dataset -> family -> mean over all "
             f"{int(tot.n_families)} families, independently of the dataset panels shown. "
             "Dataset panels (outcome-independent selection): means over seeds of the "
             "run-level pair means"
             + (f"; the panels continue over {len(pages)} pages" if len(pages) > 1 else "")
             + ". White lines separate method families. Descriptive.")
        figs.append(fig)
    return figs, src


def verify_s1(inp: Inputs, src: pd.DataFrame) -> int:
    c = _Checker("S1")
    ref = _pair_levels(inp, inp.fresh("state_pair_means"),
                       lambda evid: _primary_step(inp, evid))
    for level, keys in (("run", ["run_id", "pair"]), ("dataset", ["dataset_key", "pair"]),
                        ("family", ["family", "pair"]), ("all", ["pair"])):
        s = src[src.level == level].set_index(keys)
        r = ref[ref.level == level].set_index(keys)
        c.keys(set(s.index), set(r.index), level)
        for k, x in s.iterrows():
            c.eq(x["mean"], r.loc[k, "mean"], f"{level} {k}")
            if level == "all":
                for col in ("n_families", "n_datasets", "n_runs"):
                    c.eq(x[col], r.loc[k, col], f"all {col}")
    return c.n

# --------------------------------------------------------------------------- S2

S2_EST = [("state_mean", "FA@3 state mean"), ("h1_full_auc", f"H1-type {RHO}"),
          ("h3a", f"H3a-type {RHO}"), ("h3b", f"H3b-type {RHO}")]
S2_COLS = ("dev_median", "dev_p05", "dev_p95", "canonical_deviation", "defined_share",
           "n_eval", "near_zero_reference")


def _s2_rows(summary: pd.DataFrame, primary_step: int) -> pd.DataFrame:
    return summary[(summary.metric == "fa_k3")
                   & (((summary.estimand == "state_mean") & (summary.step == primary_step))
                      | summary.estimand.isin(["h1_full_auc", "h3a", "h3b"]))]


def build_s2(inp: Inputs):
    rows = []
    for k in inp.datasets():
        for r in inp.primary_runs(k).itertuples():
            sid = inp.subset_ids.get(r.run_id)
            if sid is None:
                continue
            meta = inp.subset_meta(sid)
            s = _s2_rows(inp.subset_table(sid, "summary"), meta["primary_step"])
            rows.append(s.assign(dataset_key=k, run_id=r.run_id, seed=int(r.seed),
                                 subset_id=sid))
    src = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    ks = list(dict.fromkeys(src.dataset_key)) if len(src) else []
    nr = max(1, len(ks))
    fig = figure(TWO_COLUMNS, 1.05 + min(1.25, (MAX_HEIGHT - 1.05) / nr) * nr)
    seeds = sorted(src.seed.unique()) if len(src) else []
    col = _colors(seeds)
    xmax = float(src.n_eval.max()) if len(src) else 500.0
    first_x: plt.Axes | None = None
    first_y: dict[str, plt.Axes] = {}
    for i, k in enumerate(ks):
        hl = _highlight(inp, k)
        for j, (e, lab) in enumerate(S2_EST):
            ax = fig.add_subplot(nr, len(S2_EST), i * len(S2_EST) + j + 1, sharex=first_x,
                                 sharey=first_y.get(e))
            first_x = first_x or ax
            first_y.setdefault(e, ax)
            d = src[(src.dataset_key == k) & (src.estimand == e)]
            n_eval = int(d.n_eval.iloc[0]) if len(d) else 0
            for seed, s in d.groupby("seed"):
                s = s.sort_values("n")
                cc = col[seed] if col else (SERIES[0] if seed == hl else NEUTRAL)
                if seed == hl:  # one band (the illustrative run) keeps the panel legible
                    ax.fill_between(s.n, s.dev_p05, s.dev_p95, color=cc, alpha=0.15, lw=0)
                ax.plot(s.n, s.dev_median, color=cc, lw=0.9 if (col or seed == hl) else 0.5,
                        marker="o", ms=1.6)
                ax.scatter(s.n, s.canonical_deviation, s=7, facecolors="none", edgecolors=cc,
                           lw=0.6, zorder=3)
            ax.axhline(0, color=TEXT_DARK, lw=0.5)
            if n_eval < xmax:
                ax.axvline(n_eval, color=TEXT_DARK, lw=0.5, ls=":")
            flags = []
            low = d.defined_share.min() if len(d) else 1.0
            if low < 1:
                flags.append(f"\u2265{low:.0%} defined")
            if bool(d.near_zero_reference.any()):
                flags.append(r"$|\mathrm{ref}|$ < 0.05")
            if flags:
                ax.set_title("; ".join(flags), loc="right", fontsize=fs("annot"))
            if i == 0:  # column header above the flags (titles share one offset)
                ax.annotate(lab, xy=(0, 1), xycoords="axes fraction", xytext=(0, 14),
                            textcoords="offset points", ha="left", va="bottom",
                            fontsize=fs("panel"))
            if j == 0:
                ax.set_ylabel(f"{_label(k)}\n\u0394 from n = {n_eval}")
            if i < nr - 1:
                ax.tick_params(labelbottom=False)
    if first_x is not None:
        first_x.set_xlim(0, xmax * 1.04)
        first_x.xaxis.set_major_locator(mticker.FixedLocator(
            [t for t in (100, 300, 500) if t <= xmax] or [round(xmax)]))
    for ax in fig.axes[-len(S2_EST):] if ks else []:
        ax.set_xlabel("subsample size n")
    handles = ([Line2D([], [], color=col[s], lw=0.9, marker="o", ms=1.6,
                       label=f"seed {s}: median deviation") for s in seeds] if col else
               [Line2D([], [], color=SERIES[0], lw=0.9, label="seed min(seeds): median"),
                Line2D([], [], color=NEUTRAL, lw=0.5, label="other seeds: median")])
    handles += [Patch(facecolor=col[min(seeds)] if col else SERIES[0], alpha=0.15, lw=0,
                      label="5\u201395% of replicates (seed min(seeds))"),
                Line2D([], [], ls="none", marker="o", mfc="none", mec="black", ms=3,
                       label="canonical prefix")]
    fig.legend(handles=handles, loc="outside upper center", ncol=min(4, len(handles)),
               fontsize=fs("legend"), handletextpad=0.3, columnspacing=1.0)
    fig_title(fig, "S2  Conditional subsampling stability relative to the existing subset "
              "(MLP, FA@3, logit)")
    note(fig, "S2: deviation of each estimate on nested random subsamples of size n from its "
         "value on the full explanation subset (n_eval, in the row label; dotted line when "
         "n_eval < 500), MLP, FA@3, logit target. x axis: actual sample sizes. Lines: median "
         "deviation over the random nested replicates, per seed; shaded band: 5-95% range "
         "of the replicates for seed min(seeds), the pre-specified illustrative run; open "
         "circles: the canonical prefix (kept separate). Percentage above a panel: the lowest "
         "share of replicates, over seeds and sizes, in which the estimate is defined (shown "
         "when below 100%; deviations are summarised over defined replicates only); "
         "|ref| < 0.05: near-zero reference. Deviations shrink partly by construction as the "
         "overlap n/n_eval with the reference set grows (structural convergence): this is "
         "conditional subsampling stability, not population precision, and it does not show "
         "that N = 500 is sufficient.")
    return fig, src


def verify_s2(inp: Inputs, src: pd.DataFrame) -> int:
    c = _Checker("S2")
    for sid, s in src.groupby("subset_id"):
        meta = inp.subset_meta(sid)
        fresh = _s2_rows(inp.subset_table(sid, "summary"), meta["primary_step"]).set_index(
            ["estimand", "n"])
        ss = s.set_index(["estimand", "n"])
        c.keys(set(ss.index), set(fresh.index), f"{sid} rows")
        for k, x in ss.iterrows():
            for col in S2_COLS:
                c.eq(x[col], fresh.loc[k, col], f"{sid} {k} {col}")
    return c.n

# --------------------------------------------------------------------------- S3

S3_SPECS = [("FA@3 (primary)", {}), ("FA@5", {"metric": "fa_k5"}),
            ("FA@10", {"metric": "fa_k10"}), ("SA@3", {"metric": "sa_k3"}),
            ("RA@3", {"metric": "ra_k3"}), ("SRA@3", {"metric": "sra_k3"}),
            ("SA$^0$@3", {"metric": "sa0_k3"}), ("SRA$^0$@3", {"metric": "sra0_k3"}),
            ("Spearman agreement", {"metric": "spearman"}),
            ("Kendall agreement", {"metric": "kendall"}), ("cosine", {"metric": "cosine"}),
            ("available pairs", {"policy": "available_pairs"}),
            ("numerical flags excluded", {"policy": "flag_excluded"}),
            ("matched instances", {"policy": "matched_instances"}),
            ("subset ROC-AUC", {"performance": "roc_auc_subset"})]
S3_COVERAGE = ("n_families_defined", "n_families_eligible", "n_families_planned")


def build_s3(inp: Inputs):
    """Every SAP §9.4 row, with the families contributing to it: defined (a defined family
    estimate), eligible (at least one dataset to which the specification applies, e.g.
    k < d; ``family_inference.n_families_planned``) and planned (families in the
    experiment)."""
    fi, fe = inp.table("family_inference"), inp.table("family_estimates")
    n_planned = len(inp.planned_families())
    rows = []
    for lab, upd in S3_SPECS:
        spec = {**H1, **upd}
        sp = {f"spec_{k}": v for k, v in spec.items()}
        q = _q(fi, **spec)
        if len(q) != 1:  # reported explicitly, never dropped silently
            rows.append({"label": lab, "level": "overall", "family": "", "value": np.nan,
                         "fisher_mean": np.nan, "status": "not in the analysis", "class": "",
                         "n_families_defined": 0, "n_families_eligible": 0,
                         "n_families_planned": n_planned, **sp})
            continue
        f0 = q.iloc[0]
        rows.append({"label": lab, "level": "overall", "family": "", "value": f0["mean"],
                     "fisher_mean": f0["fisher_mean"], "status": f0["sign_test_status"],
                     "class": f0["class"], "n_families_defined": int(f0["n_families_defined"]),
                     "n_families_eligible": int(f0["n_families_planned"]),
                     "n_families_planned": n_planned, **sp})
        for f in _q(fe, **spec).itertuples():
            rows.append({"label": lab, "level": "family", "family": f.family,
                         "value": f.mean, **sp})
    src = pd.DataFrame(rows)
    labels = [lab for lab, _ in S3_SPECS]
    fig = figure(TWO_COLUMNS, 1.25 + 0.2 * len(labels))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.2, 1.0])
    ax = fig.add_subplot(gs[0, 0])
    at = fig.add_subplot(gs[0, 1], sharey=ax)
    fams = sorted(src[src.level == "family"].family.unique())
    col = _colors(fams)
    ov = src[src.level == "overall"].set_index("label")
    for i, lab in enumerate(labels):
        y = len(labels) - 1 - i
        s = src[src.label == lab]
        for j, f in enumerate(fams):
            v = s[(s.level == "family") & (s.family == f)].value
            ax.scatter(v, [y] * len(v), s=8 if col else 6, color=col[f] if col else NEUTRAL,
                       zorder=3, lw=0, label=(_label(f) if col else f"family means "
                                              f"({len(fams)})")
                       if i == 0 and (col or j == 0) else None)
        o = ov.loc[lab]
        full = int(o.n_families_defined) == int(o.n_families_planned)
        ax.scatter([o.value], [y], marker="D", s=18, zorder=4, lw=0.9,
                   facecolors="black" if full else "white", edgecolors="black")
        ax.scatter([o.fisher_mean], [y], marker="|", s=40, color="black", zorder=4,
                   label="Fisher-z mean" if i == 0 else None)
        for x, cnt in zip((0, 1, 2), S3_COVERAGE, strict=True):
            at.text(x, y, str(int(o[cnt])), ha="center", va="center", fontsize=fs("annot"),
                    fontweight="bold" if cnt == "n_families_defined" and not full else None)
    ax.scatter([], [], marker="D", s=18, color="black",
               label="mean over families (all planned)")
    ax.scatter([], [], marker="D", s=18, facecolors="white", edgecolors="black", lw=0.9,
               label="mean over fewer families")
    ax.axvline(0, color=TEXT_DARK, lw=0.5, ls="--")
    ax.set_yticks(range(len(labels)), list(reversed(labels)))
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel(f"H1-type Spearman {RHO} (MLP, logit)")
    at.set_xlim(-0.6, 2.6)
    at.set_xticks([0, 1, 2], ["defined", "eligible", "planned"])
    at.xaxis.tick_top()
    at.tick_params(length=0, labelleft=False)
    for sp in at.spines.values():
        sp.set_visible(False)
    at.set_title("families", fontsize=fs("panel"), pad=14)
    axis_title(ax, "S3  SAP §9.4 sensitivity of H1", panel=False)
    fig.legend(loc="outside upper center", ncol=4, fontsize=fs("legend"), handletextpad=0.2,
               columnspacing=0.9)
    short = ov[ov.n_families_defined < ov.n_families_planned]
    note(fig, "S3: SAP §9.4 sensitivity of H1 (MLP, logit target); each row is one "
         "pre-specified specification. Points: family means; diamond: their mean (open when "
         "fewer than the planned families contribute); bar: Fisher-z mean. Right: families "
         "contributing to each row: defined (a defined family estimate), eligible (at least "
         "one dataset to which the specification applies; top-k metrics require k < d) and "
         "planned (the experiment's families). Differences between rows can reflect a change "
         "in the eligible or defined population as well as in the specification"
         + (f" (here: {', '.join(short.index)})" if len(short) else "")
         + "; the SAP's matched-dataset comparison of k values is not part of this figure. "
         "Descriptive; no significance claims.")
    return fig, src


def verify_s3(inp: Inputs, src: pd.DataFrame) -> int:
    c = _Checker("S3")
    fi, fe = inp.fresh("family_inference"), inp.fresh("family_estimates")
    fam_of = {u["dataset_key"]: u["family"] for u in inp.meta["units"]["mapping"]}
    n_planned = len({fam_of[u[0]] for u in inp.meta["completeness"]["planned"]})
    c.keys(set(src.label), {lab for lab, _ in S3_SPECS}, "rows")
    for lab, s in src.groupby("label", sort=False):
        spec = {k[5:]: s.iloc[0][k] for k in s.columns if k.startswith("spec_")}
        o = s[s.level == "overall"].iloc[0]
        q = _q(fi, **spec)
        c.eq(o.n_families_planned, n_planned, f"{lab} planned families")
        if len(q) != 1:
            c.eq(o.status, "not in the analysis", f"{lab} status")
            c.eq(len(s[s.level == "family"]), 0, f"{lab} families")
            continue
        f0 = q.iloc[0]
        for col, fcol in (("value", "mean"), ("fisher_mean", "fisher_mean"),
                          ("status", "sign_test_status"), ("class", "class"),
                          ("n_families_defined", "n_families_defined"),
                          ("n_families_eligible", "n_families_planned")):
            c.eq(o[col], f0[fcol], f"{lab} {col}")
        f = _q(fe, **spec).set_index("family")
        sf = s[s.level == "family"].set_index("family")
        c.keys(set(sf.index), set(f.index), f"{lab} families")
        c.eq(int(np.isfinite(sf.value.astype(float)).sum()), o.n_families_defined,
             f"{lab} defined families drawn")
        for k, x in sf.iterrows():
            c.eq(x.value, f.loc[k, "mean"], f"{lab} {k}")
    return c.n

# --------------------------------------------------------------------------- S4

S4_PANELS = [("global", "FA@3 state mean\n(matched labelled checkpoints)", (0, 1)),
             ("h3a", f"H3a-type {RHO}\n(matched instances, primary)", (-1, 1)),
             ("h3b", f"H3b-type {RHO}\n(matched instances, primary)", (-1, 1))]
S4_REQUIREMENT = ("All panels require at least 30 matched instances. H3a and H3b additionally "
                  "require at least 10 instances per true class.")


def build_s4(inp: Inputs):
    model_of = inp.runs.drop_duplicates("run_id").set_index("run_id")["model"]
    tc = _q(inp.table("target_comparison"), metric="fa_k3")
    loc = _q(inp.table("target_comparison_local"), metric="fa_k3")
    g = tc.assign(panel="global", x=tc.mean_logit, y=tc.mean_probability,
                  x_status=tc.status, y_status=tc.status,
                  coincides=tc.duplicated(["run_id", "step"], keep=False))[
        ["panel", "run_id", "checkpoint", "step", "x", "y", "n_matched", "x_status",
         "y_status", "coincides"]]
    lo = loc.assign(panel=loc.estimand, x=loc.logit_matched, y=loc.probability_matched,
                    x_status=loc.logit_matched_status, y_status=loc.probability_matched_status,
                    coincides=False)[
        ["panel", "run_id", "checkpoint", "step", "x", "y", "n_matched", "x_status",
         "y_status", "coincides"]]
    src = pd.concat([g, lo], ignore_index=True)
    src["model"] = model_of.loc[src.run_id].to_numpy()
    fig = figure(TWO_COLUMNS, 3.1)
    for p, (panel, title, lim) in enumerate(S4_PANELS):
        ax = fig.add_subplot(1, 3, p + 1)
        d = src[src.panel == panel]
        ok = np.isfinite(d.x) & np.isfinite(d.y)
        for model, sty in MODEL_STYLE.items():
            s = d[(d.model == model) & ok]
            ax.scatter(s.x, s.y, s=6, marker=sty["marker"], lw=0.5,
                       facecolors=sty["color"] if sty["filled"] else "none",
                       edgecolors="none" if sty["filled"] else sty["color"],
                       alpha=0.5 if sty["filled"] else 0.7,
                       label=(f"{model}{' (exploratory)' if model == 'logistic' else ''}")
                       if p == 0 else None)
        txt = f"{int(ok.sum())}/{len(d)} defined"
        if panel == "global":
            txt += f"\n{int((d.coincides & ok).sum())} at coinciding checkpoints"
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, fontsize=fs("annot"), va="top")
        ax.plot(lim, lim, color=TEXT_DARK, lw=0.5, ls="--")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_box_aspect(1)
        ax.set_xlabel("logit target")
        if p == 0:
            ax.set_ylabel("probability target")
        axis_title(ax, title, fontsize=fs("panel"))
    fig.legend(loc="outside upper center", ncol=2, fontsize=fs("legend"), handletextpad=0.2,
               markerscale=1.6)
    fig_title(fig, "S4  SAP §9.4 sensitivity: probability target (labelled checkpoints "
              "only; not H1)")
    note(fig, "S4: SAP §9.4 sensitivity of the attribution target; logit target (x) against "
         "probability target (y), both computed on identical instances (the intersection of "
         "the two targets' eligible instances). " + S4_REQUIREMENT + " Global panel: one "
         "point per run and labelled checkpoint; labelled checkpoints can coincide (the same "
         "step selected by several rules), in which case the comparisons are identical and "
         "their points overlap exactly (counted in the panel). H3a and H3b: the primary "
         "checkpoint. Filled circles: MLP; open squares: logistic regression (exploratory); "
         "markers are small and partly transparent to show overlap. Dashed: equality. "
         "Counts: defined/planned comparisons. Not H1; no trajectories.")
    return fig, src


def verify_s4(inp: Inputs, src: pd.DataFrame) -> int:
    c = _Checker("S4")
    model_of = {r["run_id"]: r["model"] for r in inp.meta["runs"]}
    tcf = _q(inp.fresh("target_comparison"), metric="fa_k3")
    dup = tcf.duplicated(["run_id", "step"], keep=False).to_numpy()
    tc = tcf.assign(coincides=dup).set_index(["run_id", "checkpoint"])
    s = src[src.panel == "global"].set_index(["run_id", "checkpoint"])
    c.keys(set(s.index), set(tc.index), "global")
    for k, x in s.iterrows():
        c.eq(x.x, tc.loc[k, "mean_logit"], f"global {k} logit")
        c.eq(x.y, tc.loc[k, "mean_probability"], f"global {k} probability")
        c.eq(x.n_matched, tc.loc[k, "n_matched"], f"global {k} n")
        c.eq(x.step, tc.loc[k, "step"], f"global {k} step")
        c.eq(x.coincides, tc.loc[k, "coincides"], f"global {k} coincides")
        c.eq(x.x_status, tc.loc[k, "status"], f"global {k} status")
        c.eq(x.y_status, tc.loc[k, "status"], f"global {k} status")
        c.eq(x.model, model_of[k[0]], f"global {k} model")
    loc = _q(inp.fresh("target_comparison_local"), metric="fa_k3")
    for est in ("h3a", "h3b"):
        t = loc[loc.estimand == est].set_index("run_id")
        s = src[src.panel == est].set_index("run_id")
        c.keys(set(s.index), set(t.index), est)
        for k, x in s.iterrows():
            c.eq(x.x, t.loc[k, "logit_matched"], f"{est} {k} logit")
            c.eq(x.y, t.loc[k, "probability_matched"], f"{est} {k} probability")
            c.eq(x.n_matched, t.loc[k, "n_matched"], f"{est} {k} n")
            c.eq(x.step, t.loc[k, "step"], f"{est} {k} step")
            c.eq(x.coincides, False, f"{est} {k} coincides")
            c.eq(x.x_status, t.loc[k, "logit_matched_status"], f"{est} {k} status")
            c.eq(x.y_status, t.loc[k, "probability_matched_status"], f"{est} {k} status")
            c.eq(x.model, model_of[k], f"{est} {k} model")
    return c.n



# --------------------------------------------------------------------------- ST1 (table)

ST1_ESTIMANDS = [("H1", {**H1}),
                 ("H3a", {**LOCAL, "predictor": "abs_logit"}),
                 ("H3b", {**LOCAL, "predictor": "true_class_logit"})]
ST1_BASES = [("fa", "FA"), ("sa", "SA"), ("ra", "RA"), ("sra", "SRA")]
ST1_COLS = ("mean", "median", "n_positive", "n_negative", "n_datasets_matched",
            "n_datasets_defined", "n_families_matched", "n_families_defined",
            "n_datasets_planned", "n_families_planned", "contributors_differ_across_k",
            "datasets_missing_vs_other_k", "undefined_datasets", "status",
            "all_eligible_mean", "all_eligible_n_families_defined")
ST1_POP_COLS = ("family", "d", "matched", "reason")


def _st1_rows(summary: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for est, spec in ST1_ESTIMANDS:
        q = summary
        for k, v in spec.items():
            if k != "metric":
                q = q[q[k] == v]
        q = q[q["base"].isin([b for b, _ in ST1_BASES])]
        parts.append(q.assign(estimand=est))
    out = pd.concat(parts, ignore_index=True)
    order = {b: i for i, (b, _) in enumerate(ST1_BASES)}
    return out.assign(_o=out["base"].map(order)).sort_values(
        ["estimand", "_o", "k"], kind="stable").drop(columns="_o").reset_index(drop=True)


def build_st1(inp: Inputs) -> tuple[dict[str, str], pd.DataFrame]:
    """Supplementary table: matched-dataset comparison of k (SAP §3.1) for the confirmatory
    estimands with FA, SA, RA and SRA, next to the all-eligible analysis; and the matched
    population. Returns the Markdown and LaTeX renderings and the source data."""
    est = _st1_rows(inp.table("k_matched_summary"))
    pop = inp.table("k_matched_population")
    src = pd.concat([
        est.assign(level="estimate")[["level", "estimand", "base", "k", "metric", *ST1_COLS]],
        pop.assign(level="population")[["level", "dataset_key", *ST1_POP_COLS]]],
        ignore_index=True)
    e = src[src.level == "estimate"]
    p = src[src.level == "population"]
    pm = p[p.matched.astype(bool)]
    nm, fm = len(pm), pm.family.nunique()
    npl, fpl = len(p), p.family.nunique()
    name = dict(ST1_BASES)

    def num(v: float) -> str:
        return "" if not np.isfinite(v) else f"{v:.3f}"

    def differ(x: pd.Series) -> str:
        if not bool(x.contributors_differ_across_k):
            return "no"
        miss = x.datasets_missing_vs_other_k
        return f"yes (missing here: {miss})" if isinstance(miss, str) and miss else "yes"

    head = ("| Estimand | Metric | k | Matched mean | Families defined / matched | Datasets "
            "defined / matched | All-eligible mean (families) | Contributors differ across "
            "k |\n|---|---|---|---|---|---|---|---|")
    md_rows = [f"| {x.estimand} | {name[x.base]}@{int(x.k)} | {int(x.k)} | {num(x['mean'])} | "
               f"{int(x.n_families_defined)} / {int(x.n_families_matched)} | "
               f"{int(x.n_datasets_defined)} / {int(x.n_datasets_matched)} | "
               f"{num(x.all_eligible_mean)} ({int(x.all_eligible_n_families_defined)}) | "
               f"{differ(x)} |" for _, x in e.iterrows()]
    excluded = "; ".join(f"{x.dataset_key} ({x.reason})" for x in p.itertuples()
                         if not x.matched) or "none"
    if not len(e):
        md_rows = ["| (no specification is estimated at more than one k in this experiment) "
                   "| | | | | | | |"]
    caption = (f"Matched-dataset comparison of k (SAP §3.1; sensitivity, descriptive, no "
               f"tests): MLP, logit target, complete case; {nm} of {npl} planned datasets "
               f"({fm} of {fpl} families) are eligible for every k (k < d). Run -> dataset -> "
               "family arithmetic means over the matched datasets, equal family weights; the "
               "all-eligible estimate (every dataset with k < d) is shown for comparison. "
               f"Excluded datasets: {excluded}.")
    md = f"{caption}\n\n{head}\n" + "\n".join(md_rows) + "\n"

    def tex(v: float) -> str:
        return "--" if not np.isfinite(v) else f"${v:.3f}$"

    tex_rows = [f"{x.estimand} & {name[x.base]}@{int(x.k)} & {tex(x['mean'])} & "
                f"{int(x.n_families_defined)}/{int(x.n_families_matched)} & "
                f"{int(x.n_datasets_defined)}/{int(x.n_datasets_matched)} & "
                f"{tex(x.all_eligible_mean)} ({int(x.all_eligible_n_families_defined)}) \\\\"
                for _, x in e.iterrows()]
    latex = ("% " + caption.replace("%", "\\%") + "\n\\begin{tabular}{llrccr}\n\\toprule\n"
             "Estimand & Metric & Matched mean & Families & Datasets & All-eligible mean "
             "(families) \\\\\n\\midrule\n" + "\n".join(tex_rows)
             + "\n\\bottomrule\n\\end{tabular}\n")
    return {"md": md, "tex": latex, "caption": caption}, src


def verify_st1(inp: Inputs, src: pd.DataFrame) -> int:
    c = _Checker("ST1")
    fresh = _st1_rows(inp.fresh("k_matched_summary")).set_index(["estimand", "metric"])
    e = src[src.level == "estimate"].set_index(["estimand", "metric"])
    c.keys(set(e.index), set(fresh.index), "estimates")
    for k, x in e.iterrows():
        for col in (*ST1_COLS, "base", "k"):
            c.eq(x[col], fresh.loc[k, col], f"{k} {col}")
    # population: re-derived independently from the effective d of every planned dataset
    # (agreement metadata) and the configured k values
    d_of = inp.runs.drop_duplicates("dataset_key").set_index("dataset_key")["d"]
    ks = sorted(int(col[len("eligible_k"):]) for col in inp.fresh("k_matched_population")
                .columns if col.startswith("eligible_k"))  # the configured k values
    if not ks:
        raise SourceMismatch("ST1: no configured k values in the population table")
    fam = inp.family_of
    planned = sorted({u[0] for u in inp.meta["completeness"]["planned"]})
    p = src[src.level == "population"].set_index("dataset_key")
    c.keys(set(p.index), set(planned), "population")
    for ds in planned:
        d = d_of.get(ds)
        c.eq(p.loc[ds, "matched"], bool(d is not None and all(k < d for k in ks)),
             f"{ds} matched")
        c.eq(p.loc[ds, "family"], fam[ds], f"{ds} family")
        if d is not None:
            c.eq(p.loc[ds, "d"], d, f"{ds} d")
            bad = [k for k in ks if not k < d]
            c.eq(p.loc[ds, "reason"], "eligible for every k" if not bad else
                 f"k_ineligible: k = {', '.join(map(str, bad))} >= d = {d}", f"{ds} reason")
        else:
            c.eq(str(p.loc[ds, "reason"]).startswith("unknown d"), True, f"{ds} reason")
    matched = p[p.matched.astype(bool)]
    for col, v in (("n_datasets_matched", len(matched)),
                   ("n_families_matched", matched.family.nunique()),
                   ("n_datasets_planned", len(planned)),
                   ("n_families_planned", len({fam[x] for x in planned}))):
        for x in e[col]:
            c.eq(x, v, col)
    return c.n


TABLES: dict[str, tuple[str, Callable, Callable]] = {
    "ST1_k_matched": ("supplementary table", build_st1, verify_st1),
}
TABLE_COLUMNS = {"ST1_k_matched": (*ST1_COLS, *ST1_POP_COLS)}

FIGURES: dict[str, tuple[str, Callable, Callable]] = {
    "M1_h1_forest": ("main", build_m1, verify_m1),
    "M2_trajectories": ("main", build_m2, verify_m2),
    "M3_rq2_training_progression": ("main", build_m3, verify_m3),
    "M4_rq3_local": ("main", build_m4, verify_m4),  # layout B, symlog x axis (approved)
    "M4_rq3_local_linear": ("alternative: linear x axis", partial(build_m4, xscale="linear"),
                            verify_m4),
    "S1_pair_heatmap": ("supplementary", build_s1, verify_s1),
    "S2_subset_size_stability": ("supplementary", build_s2, verify_s2),
    "S3_sap_sensitivity": ("supplementary", build_s3, verify_s3),
    "S4_probability_target": ("supplementary", build_s4, verify_s4),
}
_M4_PLOTTED = ("x_median", "fa_median", "fa_q25", "fa_q75", "n", "run_estimate",
               "run_estimate_status", "highlighted", "status", "n_families_defined")
PLOTTED = {
    "M1_h1_forest": ("value", "status", "ci_low", "ci_high", "n_families_defined",
                     "n_positive", "n_negative", "n_checkpoints"),
    "M2_trajectories": ("roc_auc_test", "fa_k3_mean", "fa_k3_status", "labels",
                        "highlighted"),
    "M3_rq2_training_progression": ("value", "status", "ci_low", "ci_high", "n_runs",
                                    "n_runs_defined"),
    "M4_rq3_local": _M4_PLOTTED,
    "M4_rq3_local_linear": _M4_PLOTTED,
    "S1_pair_heatmap": ("mean", "n_families", "n_datasets", "n_runs"),
    "S2_subset_size_stability": S2_COLS,
    "S3_sap_sensitivity": ("value", "fisher_mean", "status", "class", *S3_COVERAGE),
    "S4_probability_target": ("x", "y", "n_matched", "x_status", "y_status", "model", "step",
                              "coincides"),
}
