"""Figures of the existing analyses (M8, ADR-016): builders, source data and verifiers.

Each figure has a *builder* (draws only from its source-data table, which is written next to
it) and an independent *verifier*, which recomputes every plotted quantity - values,
derived aggregates, quartiles, intervals, displayed counts, labels and highlights - from
tables re-read from the store and raises ``SourceMismatch`` on any difference. ``PLOTTED``
lists, per figure, the source columns that are drawn (tested by deliberate alteration).
Statistical estimands are never computed here: they come from the analysis layer.

Main paper (provisional): M1 family-level H1 forest; M2 ROC-AUC and FA@3 trajectories;
M3 RQ2 training-progression robustness; M4 RQ3 local agreement against confidence and
signed margin by true class. Supplementary: S1 10 x 10 method-pair FA@3 heatmap; S2
subset-size stability; S3 SAP §9.4 sensitivity; S4 probability-target sensitivity.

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
from typing import Any

import numpy as np
import pandas as pd

from farel.agreement.pairs import METHODS, PAIRS
from farel.agreement.stage import load_agreement_meta
from farel.analysis.stage import _eval_inputs, load_analysis_meta, load_analysis_table
from farel.attribution.specs import FAMILIES
from farel.evaluation.stage import load_evaluation_table
from farel.figures.style import (
    CLASS_COLORS,
    MODEL_STYLE,
    NEUTRAL,
    ONE_COLUMN,
    SERIES,
    TWO_COLUMNS,
    axis_title,
    fig_title,
    figure,
    fs,
    note,
)
from farel.storage import ArtifactStore

PRIMARY = {"model": "mlp", "target": "logit", "metric": "fa_k3", "policy": "complete_case"}
H1 = {**PRIMARY, "analysis": "trajectory", "checkpoint": "", "variant": "overall",
      "estimator": "spearman", "performance": "roc_auc_test", "predictor": "", "measure": ""}
LOCAL = {**PRIMARY, "analysis": "local", "checkpoint": "primary", "variant": "",
         "estimator": "class_weighted", "performance": "", "measure": ""}
LABELS = ("primary", "min_val_loss", "max_val_roc_auc", "final")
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


# --------------------------------------------------------------------------- M1


def build_m1(inp: Inputs):
    re = _q(inp.table("run_estimates"), **H1)
    de = _q(inp.table("dataset_estimates"), **H1)
    fe = _q(inp.table("family_estimates"), **H1)
    fi = _q(inp.table("family_inference"), **H1).iloc[0]
    src = pd.concat([
        re.assign(level="run")[["level", "family", "dataset_key", "run_id", "seed", "value",
                                "status"]],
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
    fig = figure(ONE_COLUMN, 1.35 + 0.3 * (len(fams) + 1))
    ax = fig.add_subplot()
    ys = {f: i for i, f in enumerate(reversed(fams))}
    top = len(fams)
    for f in fams:
        y = ys[f]
        r = src[(src.level == "run") & (src.family == f)].sort_values(["dataset_key", "seed"])
        off = np.linspace(-0.2, 0.2, len(r)) if len(r) > 1 else np.zeros(len(r))
        ax.scatter(r.value, y + off, s=5, color=NEUTRAL, zorder=2, lw=0,
                   label="run" if y == 0 else None)
        d = src[(src.level == "dataset") & (src.family == f)]
        ax.scatter(d.value, [y] * len(d), s=44, facecolors="none", edgecolors=SERIES[1],
                   lw=0.8, zorder=4, label="dataset mean" if y == 0 else None)
        v = src[(src.level == "family") & (src.family == f)].value.iloc[0]
        ax.scatter([v], [y], s=16, color=SERIES[0], zorder=3,
                   label="family mean" if y == 0 else None)
    o = src[src.level == "overall"].iloc[0]
    if np.isfinite(o.ci_low):
        ax.plot([o.ci_low, o.ci_high], [top, top], color="black", lw=1.2)
    ax.scatter([o.value], [top], marker="D", s=26, color="black", zorder=4,
               label="mean over families")
    ax.axvline(0, color="#777777", lw=0.6, ls="--")
    ax.set_yticks([*ys.values(), top])
    ax.set_yticklabels([_label(f) for f in ys] + [f"All families ({int(o.n_families_defined)})"])
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("H1: Spearman r (full-test ROC-AUC, FA@3)")
    axis_title(ax, "M1  RQ1 / H1 (MLP, logit, complete case)", panel=False)
    fig.legend(loc="outside upper center", ncol=4, fontsize=fs(5.2), handletextpad=0.1,
               columnspacing=0.8)
    note(fig, "29 post-initialisation checkpoints per run; " + _family_note(fi)
         + ("; interval: family bootstrap 95%" if np.isfinite(o.ci_low)
            else "; no bootstrap interval (< 6 families)"))
    return fig, src


def verify_m1(inp: Inputs, src: pd.DataFrame) -> int:
    c = _Checker("M1")
    re = _q(inp.fresh("run_estimates"), **H1).set_index("run_id")
    runs = src[src.level == "run"].set_index("run_id")
    c.keys(set(runs.index), set(re.index), "runs")
    for rid, r in runs.iterrows():
        c.eq(r.value, re.loc[rid, "value"], f"run {rid} value")
        c.eq(r.status, re.loc[rid, "status"], f"run {rid} status")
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

MARKS = {"primary": ("*", 40), "min_val_loss": ("v", 14), "max_val_roc_auc": ("^", 14),
         "final": ("s", 12)}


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
    fig = figure(TWO_COLUMNS, 3.2)
    gs = fig.add_gridspec(2, len(ks))
    dims = inp.runs.drop_duplicates("dataset_key").set_index("dataset_key")["d"]
    for j, k in enumerate(ks):
        d = src[src.dataset_key == k]
        axes = [fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])]
        for i, (col, lab) in enumerate((("roc_auc_test", "full-test ROC-AUC"),
                                        ("fa_k3_mean", "FA@3 (state mean)"))):
            ax = axes[i]
            for _, r in d.groupby("run_id"):
                hl = bool(r.highlighted.iloc[0])
                ax.plot(r.step, r[col], color=SERIES[0] if hl else "#BBBBBB",
                        lw=1.2 if hl else 0.6, zorder=3 if hl else 2)
                if hl:
                    for name, (mk, sz) in MARKS.items():
                        p = r[r.labels.str.split("+").apply(lambda x, n=name: n in x)]
                        ax.scatter(p.step, p[col], marker=mk, s=sz, color=SERIES[1],
                                   zorder=4, label=name.replace("_", " ") if (i, j) == (0, 0)
                                   else None)
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlim(left=0)
            if i == 0:
                axis_title(ax, f"{_label(k)} (d = {int(dims[k])})")
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("training step (symlog)")
            if j == 0:
                ax.set_ylabel(lab)
    fig.axes[0].legend(loc="lower right", fontsize=fs(5), handletextpad=0.1,
                       borderaxespad=0.2)
    fig_title(fig, "M2  RQ1: training trajectories (MLP, logit, 30 checkpoints)")
    note(fig, "Grey: every seed; blue: seed min(seeds), the pre-specified illustrative run; "
         "markers: its labelled checkpoints (coinciding labels overlap). Panels: datasets "
         "ordered by d (outcome-independent selection).")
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

RQ2_VARIANTS = [("overall", "spearman", "H1 (overall, reference)"),
                ("init_included", "spearman", "initialisation included"),
                ("first_differences", "spearman", "first differences"),
                ("early", "spearman", "early regime"), ("late", "spearman", "late regime"),
                ("overall", "partial_step", "partial r on step")]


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
    fig = figure(ONE_COLUMN, 3.0)
    ax = fig.add_subplot()
    fams = sorted(src[src.level == "family"].family.unique())
    col = _colors(fams)
    for i, (var, est, _lab) in enumerate(RQ2_VARIANTS):
        y = len(RQ2_VARIANTS) - 1 - i
        s = src[(src.variant == var) & (src.estimator == est)]
        r = s[s.level == "run"]
        ax.scatter(r.value, np.full(len(r), y - 0.22), s=4, color="#BBBBBB", zorder=2, lw=0)
        for j, f in enumerate(fams):
            v = s[(s.level == "family") & (s.family == f)].value
            ax.scatter(v, [y] * len(v), s=12 if col else 9,
                       color=col[f] if col else NEUTRAL, zorder=3,
                       label=(_label(f) if col else f"family means ({len(fams)})")
                       if i == 0 and (col or j == 0) else None)
        o = s[s.level == "overall"].iloc[0]
        if np.isfinite(o.ci_low):
            ax.plot([o.ci_low, o.ci_high], [y + 0.22, y + 0.22], color="black", lw=1.0)
        ax.scatter([o.value], [y + 0.22], marker="D", s=22, color="black", zorder=4,
                   label="mean over families" if i == 0 else None)
    ax.axvline(0, color="#777777", lw=0.6, ls="--")
    counts = {lab: src[(src.label == lab) & (src.level == "overall")].iloc[0]
              for _, _, lab in RQ2_VARIANTS}
    ax.set_yticks(range(len(RQ2_VARIANTS)))
    ax.set_yticklabels([f"{lab} ({int(counts[lab].n_runs_defined)}/{int(counts[lab].n_runs)})"
                        for _, _, lab in reversed(RQ2_VARIANTS)], fontsize=fs(5.8))
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Spearman r (ROC-AUC, FA@3)")
    axis_title(ax, "M3  RQ2: training progression", panel=False)
    fig.legend(loc="outside upper center", ncol=2, fontsize=fs(5.2), handletextpad=0.1)
    o = src[(src.level == "overall") & (src.variant == "overall")
            & (src.estimator == "spearman")].iloc[0]
    note(fig, "MLP, logit, FA@3, complete case. Grey: runs; (defined/planned runs). "
         + ("Untestable: < 6 families (descriptive only). " if
            str(o.status).startswith("untestable") else "Line: family bootstrap 95%. ")
         + "E2-E6 are not implemented: RQ2 covers training progression only.")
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


def build_m4(inp: Inputs):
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
            for pred in ("abs_logit", "true_class_logit"):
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
    for pred in ("abs_logit", "true_class_logit"):
        f0 = _q(fi, **LOCAL, predictor=pred).iloc[0]
        rows.append({"level": "family_note", "predictor": pred,
                     "status": f0["sign_test_status"],
                     "n_families_defined": f0["n_families_defined"],
                     "n_positive": f0["n_positive"], "n_negative": f0["n_negative"]})
    src = pd.DataFrame(rows)
    bins = src[src.level == "bin"]
    fam = {p: src[(src.level == "family_note") & (src.predictor == p)].iloc[0]
           for p in ("abs_logit", "true_class_logit")}
    ks = list(dict.fromkeys(bins.dataset_key))
    fig = figure(TWO_COLUMNS, 1.0 + 1.5 * len(ks))
    gs = fig.add_gridspec(len(ks), 2)
    titles = {"abs_logit": ("confidence |z|", "H3a"),
              "true_class_logit": ("signed margin (2y - 1)z", "H3b")}
    for i, k in enumerate(ks):
        for j, pred in enumerate(("abs_logit", "true_class_logit")):
            ax = fig.add_subplot(gs[i, j])
            d = bins[(bins.dataset_key == k) & (bins.predictor == pred)]
            for (_rid, cl), s in d.groupby(["run_id", "true_class"]):
                s = s.sort_values("bin")
                hl = bool(s.highlighted.iloc[0])
                colr = CLASS_COLORS[int(cl)]
                if hl:
                    ax.fill_between(s.x_median, s.fa_q25, s.fa_q75, color=colr, alpha=0.18,
                                    lw=0)
                ax.plot(s.x_median, s.fa_median, color=colr, lw=1.2 if hl else 0.5,
                        alpha=1 if hl else 0.5, marker="o" if hl else None, ms=2,
                        label=f"true class {int(cl)}" if hl and i == 0 and j == 0 else None)
            h = d[d.highlighted].drop_duplicates("run_id")
            if len(h):
                e = h.iloc[0]
                txt = (f"{titles[pred][1]} r = {e.run_estimate:.2f} (highlighted run)"
                       if np.isfinite(e.run_estimate) else
                       f"{titles[pred][1]}: {e.run_estimate_status}")
                ax.text(0.02, 0.04, txt, transform=ax.transAxes, fontsize=fs(5.5))
            ax.set_ylim(-0.02, 1.02)
            if i == len(ks) - 1:
                ax.set_xlabel(f"{titles[pred][0]} (bin median)")
            if j == 0:
                ax.set_ylabel(f"{_label(k)}\nFA@3 (median, IQR)")
            if i == 0:
                axis_title(ax, f"{titles[pred][1]}: FA@3 vs {titles[pred][0]}")
    fig.axes[0].legend(loc="upper left", fontsize=fs(5.5), ncol=2, borderaxespad=0.2)
    fig_title(fig, "M4  RQ3: local agreement by true class (MLP, logit, primary checkpoint)")
    note(fig, f"{inp.n_bands} class-specific quantile bins per run (never pooled across runs); "
         f"thick: seed min(seeds) with IQR band; thin: other seeds.\nFamily level: H3a "
         f"{_family_note(fam['abs_logit'])}; H3b {_family_note(fam['true_class_logit'])}.")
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


def build_s1(inp: Inputs):
    src = _pair_levels(inp, inp.table("state_pair_means"),
                       lambda evid: int(inp.ev(evid)["labelled"]["primary"]))
    allm = src[src.level == "all"]
    tot = allm.iloc[0]
    panels = [*inp.datasets(), "__all__"]
    fam = [FAMILIES[m] for m in METHODS]
    bounds = [i for i in range(1, len(METHODS)) if fam[i] != fam[i - 1]]
    labels = [SHORT[m] for m in METHODS]
    ncol = 2
    nrow = int(np.ceil(len(panels) / ncol))
    fig = figure(TWO_COLUMNS, 0.4 + 2.9 * nrow)
    im = None
    for idx, name in enumerate(panels):
        ax = fig.add_subplot(nrow, ncol, idx + 1)
        sub = allm if name == "__all__" else src[(src.level == "dataset")
                                                  & (src.dataset_key == name)]
        M = np.full((len(METHODS), len(METHODS)), np.nan)
        for x in sub.itertuples():
            i, j = PAIRS[int(x.pair)]
            M[i, j] = M[j, i] = x.mean
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
        for i in range(len(METHODS)):
            for j in range(len(METHODS)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=fs(4),
                            color="white" if M[i, j] < 0.6 else "black")
        for b in bounds:
            ax.axhline(b - 0.5, color="white", lw=1.2)
            ax.axvline(b - 0.5, color="white", lw=1.2)
        ax.set_xticks(range(len(METHODS)), labels, rotation=90, fontsize=fs(5))
        ax.set_yticks(range(len(METHODS)), labels if idx % ncol == 0 else [],
                      fontsize=fs(5))
        title = (f"all {int(tot.n_families)} families ({int(tot.n_datasets)} datasets, "
                 f"{int(tot.n_runs)} MLP runs)" if name == "__all__" else _label(name))
        axis_title(ax, title)
    fig.colorbar(im, ax=fig.axes, shrink=0.5, label="FA@3 (pair mean)")
    fig_title(fig, "S1  Method-pair FA@3 at the primary checkpoint (MLP, logit, complete case)")
    note(fig, "Dataset panels: mean over seeds of the run-level pair means (outcome-"
         "independent panel selection). Last panel: every MLP run, run -> dataset -> family "
         "-> mean over all families, independent of the panels shown. White lines: method "
         "families. Descriptive.")
    return fig, src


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

S2_EST = [("state_mean", "FA@3 state mean"), ("h1_full_auc", "H1-type r"),
          ("h3a", "H3a-type r"), ("h3b", "H3b-type r")]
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
    fig = figure(TWO_COLUMNS, 0.5 + 1.25 * max(1, len(ks)))
    seeds = sorted(src.seed.unique()) if len(src) else []
    col = _colors(seeds)
    for i, k in enumerate(ks):
        hl = _highlight(inp, k)
        for j, (e, lab) in enumerate(S2_EST):
            ax = fig.add_subplot(len(ks), len(S2_EST), i * len(S2_EST) + j + 1)
            d = src[(src.dataset_key == k) & (src.estimand == e)]
            ticks = sorted(d.n.unique())
            at = {t: q for q, t in enumerate(ticks)}  # sizes at equal spacing
            for seed, s in d.groupby("seed"):
                s = s.sort_values("n")
                x = s.n.map(at)
                cc = col[seed] if col else (SERIES[0] if seed == hl else NEUTRAL)
                if seed == hl:  # one band (the highlighted run) keeps the panel legible
                    ax.fill_between(x, s.dev_p05, s.dev_p95, color=cc, alpha=0.15, lw=0)
                ax.plot(x, s.dev_median, color=cc, lw=0.9 if (col or seed == hl) else 0.5,
                        label=(f"seed {seed}" if col else
                               ("seed min(seeds)" if seed == hl else None))
                        if i == 0 and j == 0 else None)
                ax.scatter(x, s.canonical_deviation, s=6, facecolors="none", edgecolors=cc,
                           lw=0.6, label="canonical prefix"
                           if i == 0 and j == 0 and seed == min(seeds) else None)
            low = d.groupby("n").defined_share.min()  # one label per size: lowest share
            for nn, share in low[low < 1].items():
                ax.text(at[nn], 1.0, f"{share:.0%}", transform=ax.get_xaxis_transform(),
                        fontsize=fs(4.3), ha="center", va="bottom", color="#555555")
            ax.axhline(0, color="#777777", lw=0.5)
            n_eval = int(d.n_eval.iloc[0])
            ax.set_xticks(range(len(ticks)), [str(t) for t in ticks], fontsize=fs(4.8))
            if i == 0:
                axis_title(ax, lab, fontsize=fs(6.5))
            if j == 0:
                ax.set_ylabel(f"{_label(k)}\nΔ from n = {n_eval}")
            if bool(d.near_zero_reference.any()):
                ax.text(0.98, 0.95, "|ref| < 0.05", transform=ax.transAxes,
                        fontsize=fs(4.5), ha="right", va="top", color="#D55E00")
    fig.legend(loc="outside right center", fontsize=fs(5.5))
    fig_title(fig, "S2  Conditional subsampling stability relative to the existing subset "
              "(MLP, FA@3, logit)")
    note(fig, "x axis: subsample size n (overlap with the reference set: n / n_eval, n_eval in "
         "the y label). Line: median of the deviation over the random nested replicates; band "
         "(seed min(seeds)): 5-95%; open circles: canonical prefix (kept separate); % above a "
         "panel: lowest defined share < 100% across seeds.\nDeviations shrink "
         "partly by construction as the overlap n/n_eval grows (structural convergence). "
         "Not population precision; does not show that N = 500 is sufficient.")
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
            ("SA0@3", {"metric": "sa0_k3"}), ("SRA0@3", {"metric": "sra0_k3"}),
            ("Spearman agreement", {"metric": "spearman"}),
            ("Kendall agreement", {"metric": "kendall"}), ("cosine", {"metric": "cosine"}),
            ("available pairs", {"policy": "available_pairs"}),
            ("numerical flags excluded", {"policy": "flag_excluded"}),
            ("matched instances", {"policy": "matched_instances"}),
            ("subset ROC-AUC", {"performance": "roc_auc_subset"})]


def build_s3(inp: Inputs):
    fi, fe = inp.table("family_inference"), inp.table("family_estimates")
    rows = []
    for lab, upd in S3_SPECS:
        spec = {**H1, **upd}
        q = _q(fi, **spec)
        if len(q) != 1:
            continue
        f0 = q.iloc[0]
        rows.append({"label": lab, "level": "overall", "family": "", "value": f0["mean"],
                     "fisher_mean": f0["fisher_mean"], "status": f0["sign_test_status"],
                     "class": f0["class"], **{f"spec_{k}": v for k, v in spec.items()}})
        for f in _q(fe, **spec).itertuples():
            rows.append({"label": lab, "level": "family", "family": f.family,
                         "value": f.mean, **{f"spec_{k}": v for k, v in spec.items()}})
    src = pd.DataFrame(rows)
    labels = list(dict.fromkeys(src.label))
    fig = figure(ONE_COLUMN, 1.2 + 0.2 * len(labels))
    ax = fig.add_subplot()
    fams = sorted(src[src.level == "family"].family.unique())
    col = _colors(fams)
    for i, lab in enumerate(labels):
        y = len(labels) - 1 - i
        s = src[src.label == lab]
        for j, f in enumerate(fams):
            v = s[(s.level == "family") & (s.family == f)].value
            ax.scatter(v, [y] * len(v), s=8 if col else 6, color=col[f] if col else NEUTRAL,
                       zorder=3, lw=0, label=(_label(f) if col else f"family means "
                                              f"({len(fams)})")
                       if i == 0 and (col or j == 0) else None)
        o = s[s.level == "overall"].iloc[0]
        ax.scatter([o.value], [y], marker="D", s=16, color="black", zorder=4,
                   label="mean over families" if i == 0 else None)
        ax.scatter([o.fisher_mean], [y], marker="|", s=40, color="black", zorder=4,
                   label="Fisher-z mean" if i == 0 else None)
    ax.axvline(0, color="#777777", lw=0.6, ls="--")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(list(reversed(labels)), fontsize=fs(5.5))
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("H1-type Spearman r (MLP, logit)")
    axis_title(ax, "S3  SAP §9.4 sensitivity of H1", panel=False)
    fig.legend(loc="outside upper center", ncol=3, fontsize=fs(5), handletextpad=0.1,
               columnspacing=0.6)
    note(fig, "Family means and their mean (all families); descriptive, no significance "
         "claims.")
    return fig, src


def verify_s3(inp: Inputs, src: pd.DataFrame) -> int:
    c = _Checker("S3")
    fi, fe = inp.fresh("family_inference"), inp.fresh("family_estimates")
    for lab, s in src.groupby("label", sort=False):
        spec = {k[5:]: s.iloc[0][k] for k in s.columns if k.startswith("spec_")}
        o, f0 = s[s.level == "overall"].iloc[0], _q(fi, **spec).iloc[0]
        for col, fcol in (("value", "mean"), ("fisher_mean", "fisher_mean"),
                          ("status", "sign_test_status"), ("class", "class")):
            c.eq(o[col], f0[fcol], f"{lab} {col}")
        f = _q(fe, **spec).set_index("family")
        sf = s[s.level == "family"].set_index("family")
        c.keys(set(sf.index), set(f.index), f"{lab} families")
        for k, x in sf.iterrows():
            c.eq(x.value, f.loc[k, "mean"], f"{lab} {k}")
    return c.n


# --------------------------------------------------------------------------- S4

S4_PANELS = [("global", "FA@3 state mean\n(matched labelled checkpoints)", (0, 1)),
             ("h3a", "H3a-type r\n(matched instances, primary)", (-1, 1)),
             ("h3b", "H3b-type r\n(matched instances, primary)", (-1, 1))]


def build_s4(inp: Inputs):
    model_of = inp.runs.drop_duplicates("run_id").set_index("run_id")["model"]
    tc = _q(inp.table("target_comparison"), metric="fa_k3")
    loc = _q(inp.table("target_comparison_local"), metric="fa_k3")
    g = tc.assign(panel="global", x=tc.mean_logit, y=tc.mean_probability,
                  x_status=tc.status, y_status=tc.status)[
        ["panel", "run_id", "checkpoint", "x", "y", "n_matched", "x_status", "y_status"]]
    lo = loc.assign(panel=loc.estimand, x=loc.logit_matched, y=loc.probability_matched,
                    x_status=loc.logit_matched_status, y_status=loc.probability_matched_status)[
        ["panel", "run_id", "checkpoint", "x", "y", "n_matched", "x_status", "y_status"]]
    src = pd.concat([g, lo], ignore_index=True)
    src["model"] = model_of.loc[src.run_id].to_numpy()
    fig = figure(TWO_COLUMNS, 2.4)
    for p, (panel, title, lim) in enumerate(S4_PANELS):
        ax = fig.add_subplot(1, 3, p + 1)
        d = src[src.panel == panel]
        for model, sty in MODEL_STYLE.items():
            s = d[(d.model == model) & np.isfinite(d.x) & np.isfinite(d.y)]
            ax.scatter(s.x, s.y, s=9, marker=sty["marker"], lw=0.6,
                       facecolors=sty["color"] if sty["filled"] else "none",
                       edgecolors=sty["color"],
                       label=(f"{model}{' (exploratory)' if model == 'logistic' else ''}")
                       if p == 0 else None)
        n_def = int((np.isfinite(d.x) & np.isfinite(d.y)).sum())
        ax.text(0.03, 0.95, f"{n_def}/{len(d)} defined", transform=ax.transAxes,
                fontsize=fs(5), va="top")
        ax.plot(lim, lim, color="#777777", lw=0.6, ls="--")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.set_xlabel("logit target")
        if p == 0:
            ax.set_ylabel("probability target")
        axis_title(ax, title, fontsize=fs(6))
    fig.axes[0].legend(loc="lower right", fontsize=fs(5), handletextpad=0.1,
                       borderaxespad=0.2)
    fig_title(fig, "S4  SAP §9.4 sensitivity: probability target (labelled checkpoints "
              "only; not H1)")
    note(fig, "Both targets on identical instances (intersection of eligible instances; "
         ">= 30 matched; >= 10 per class). Filled circles: MLP; open squares: logistic "
         "regression (exploratory). Dashed: equality. Counts: defined/planned comparisons.")
    return fig, src


def verify_s4(inp: Inputs, src: pd.DataFrame) -> int:
    c = _Checker("S4")
    model_of = {r["run_id"]: r["model"] for r in inp.meta["runs"]}
    tc = _q(inp.fresh("target_comparison"), metric="fa_k3").set_index(["run_id",
                                                                         "checkpoint"])
    s = src[src.panel == "global"].set_index(["run_id", "checkpoint"])
    c.keys(set(s.index), set(tc.index), "global")
    for k, x in s.iterrows():
        c.eq(x.x, tc.loc[k, "mean_logit"], f"global {k} logit")
        c.eq(x.y, tc.loc[k, "mean_probability"], f"global {k} probability")
        c.eq(x.n_matched, tc.loc[k, "n_matched"], f"global {k} n")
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
            c.eq(x.x_status, t.loc[k, "logit_matched_status"], f"{est} {k} status")
            c.eq(x.y_status, t.loc[k, "probability_matched_status"], f"{est} {k} status")
            c.eq(x.model, model_of[k], f"{est} {k} model")
    return c.n


FIGURES: dict[str, tuple[str, Callable, Callable]] = {
    "M1_h1_forest": ("main", build_m1, verify_m1),
    "M2_trajectories": ("main", build_m2, verify_m2),
    "M3_rq2_training_progression": ("main", build_m3, verify_m3),
    "M4_rq3_local": ("main", build_m4, verify_m4),
    "S1_pair_heatmap": ("supplementary", build_s1, verify_s1),
    "S2_subset_size_stability": ("supplementary", build_s2, verify_s2),
    "S3_sap_sensitivity": ("supplementary", build_s3, verify_s3),
    "S4_probability_target": ("supplementary", build_s4, verify_s4),
}
PLOTTED = {
    "M1_h1_forest": ("value", "status", "ci_low", "ci_high", "n_families_defined",
                     "n_positive", "n_negative"),
    "M2_trajectories": ("roc_auc_test", "fa_k3_mean", "fa_k3_status", "labels",
                        "highlighted"),
    "M3_rq2_training_progression": ("value", "status", "ci_low", "ci_high", "n_runs",
                                    "n_runs_defined"),
    "M4_rq3_local": ("x_median", "fa_median", "fa_q25", "fa_q75", "n", "run_estimate",
                     "run_estimate_status", "highlighted", "status", "n_families_defined"),
    "S1_pair_heatmap": ("mean", "n_families", "n_datasets", "n_runs"),
    "S2_subset_size_stability": S2_COLS,
    "S3_sap_sensitivity": ("value", "fisher_mean", "status", "class"),
    "S4_probability_target": ("x", "y", "n_matched", "x_status", "y_status", "model"),
}
