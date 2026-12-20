"""Figures of the existing analyses (M8, ADR-016): source data, verification and plots.

Every figure is drawn only from its source-data table, which is written next to it. Each
builder verifies its source data against tables re-read from the store (analysis,
evaluation and subset-size artifacts) and returns the number of values checked.

Main paper (provisional): M1 family-level H1 forest; M2 ROC-AUC and FA@3 trajectories;
M3 RQ2 training-progression robustness; M4 RQ3 local agreement against confidence and
signed margin by true class. Supplementary: S1 10 x 10 method-pair FA@3 heatmap; S2
subset-size stability; S3 SAP §9.4 sensitivity; S4 probability-target sensitivity.

Outcome-independent selection (ADR-016): datasets - all when <= ``max_datasets``, else the
0/25/50/75/100th percentiles of the input dimension d (ties by dataset_key), ordered by d;
runs - every seed of the primary model drawn, seed ``min(seeds)`` highlighted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from farel.agreement.pairs import METHODS, PAIRS
from farel.agreement.stage import load_agreement_meta
from farel.analysis.stage import (
    _eval_inputs,
    load_analysis_meta,
    load_analysis_table,
)
from farel.attribution.specs import FAMILIES
from farel.evaluation.stage import load_evaluation_table
from farel.figures.style import (
    CLASS_COLORS,
    ONE_COLUMN,
    SERIES,
    TWO_COLUMNS,
    figure,
)
from farel.storage import ArtifactStore

PRIMARY = {"model": "mlp", "target": "logit", "metric": "fa_k3", "policy": "complete_case"}
H1 = {**PRIMARY, "analysis": "trajectory", "checkpoint": "", "variant": "overall",
      "estimator": "spearman", "performance": "roc_auc_test", "predictor": "", "measure": ""}
SPEC = ["model", "target", "analysis", "checkpoint", "metric", "policy", "variant",
        "estimator", "performance", "predictor", "measure"]
NAMES = {"openml-1120": "MagicTelescope", "openml-44": "spambase",
         "openml-1494": "qsar-biodeg"}


class SourceMismatch(ValueError):
    pass


@dataclass
class Inputs:
    store: ArtifactStore
    analysis_id: str
    subset_ids: dict[str, str]  # run_id -> subset_size artifact
    max_datasets: int = 6
    n_bands: int = 5
    _cache: dict[str, Any] = field(default_factory=dict)

    def table(self, name: str) -> pd.DataFrame:
        if name not in self._cache:
            self._cache[name] = load_analysis_table(self.store, self.analysis_id, name)
        return self._cache[name]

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

    @property
    def complete(self) -> bool:
        return bool(self.meta["completeness"]["complete"])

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


def _q(df: pd.DataFrame, **kw: Any) -> pd.DataFrame:
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def _same(a: Any, b: Any) -> bool:
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return a == b
    return (np.isnan(fa) and np.isnan(fb)) or fa == fb


def _check(rows: pd.DataFrame, fresh: pd.DataFrame, keys: list[str], cols: dict[str, str],
           what: str) -> int:
    """Every plotted value equals the freshly loaded table's value at the same keys."""
    m = rows.merge(fresh[[*keys, *cols.values()]].rename(
        columns={v: f"__{k}" for k, v in cols.items()}), on=keys, how="left",
        validate="many_to_one")
    n = 0
    for k in cols:
        for a, b in zip(m[k], m[f"__{k}"], strict=True):
            if not _same(a, b):
                raise SourceMismatch(f"{what}: {k} {a} != {b}")
            n += 1
    return n


def _fresh(inp: Inputs, name: str) -> pd.DataFrame:
    return load_analysis_table(inp.store, inp.analysis_id, name)


def _family_note(fi_row: pd.Series) -> str:
    st = str(fi_row["sign_test_status"])
    nf = int(fi_row["n_families_defined"])
    if st.startswith("untestable"):
        return f"untestable: {nf} families < 6 (descriptive only)"
    return f"{nf} families; {int(fi_row['n_positive'])}+ / {int(fi_row['n_negative'])}-"


def _label(k: str) -> str:
    return NAMES.get(k, k)


# --------------------------------------------------------------------------- M1


def m1_h1_forest(inp: Inputs):
    """Family-level H1 forest: run values, dataset and family means, overall mean."""
    re = _q(inp.table("run_estimates"), **H1)
    de = _q(inp.table("dataset_estimates"), **H1)
    fe = _q(inp.table("family_estimates"), **H1)
    fi = _q(inp.table("family_inference"), **H1).iloc[0]
    src = pd.concat([
        re.assign(level="run")[["level", "family", "dataset_key", "run_id", "seed", "value",
                                "status"]],
        de.assign(level="dataset", run_id="", seed=-1)[["level", "family", "dataset_key",
                                                        "run_id", "seed", "mean"]]
        .rename(columns={"mean": "value"}),
        fe.assign(level="family", dataset_key="", run_id="", seed=-1)[
            ["level", "family", "dataset_key", "run_id", "seed", "mean"]]
        .rename(columns={"mean": "value"}),
        pd.DataFrame([{"level": "overall", "family": "", "dataset_key": "", "run_id": "",
                       "seed": -1, "value": fi["mean"], "ci_low": fi["mean_ci_low"],
                       "ci_high": fi["mean_ci_high"], "status": fi["sign_test_status"]}]),
    ], ignore_index=True)
    n = _check(src[src.level == "run"], _q(_fresh(inp, "run_estimates"), **H1), ["run_id"],
               {"value": "value", "status": "status"}, "M1 runs")
    n += _check(src[src.level == "dataset"], _q(_fresh(inp, "dataset_estimates"), **H1),
                ["dataset_key"], {"value": "mean"}, "M1 datasets")
    n += _check(src[src.level == "family"], _q(_fresh(inp, "family_estimates"), **H1),
                ["family"], {"value": "mean"}, "M1 families")
    ff = _q(_fresh(inp, "family_inference"), **H1).iloc[0]
    ov = src[src.level == "overall"].iloc[0]
    for col, fcol in (("value", "mean"), ("ci_low", "mean_ci_low"),
                      ("ci_high", "mean_ci_high"), ("status", "sign_test_status")):
        if not _same(ov[col], ff[fcol]):
            raise SourceMismatch(f"M1 overall {col}")
        n += 1
    fams = sorted(fe["family"])
    fig = figure(ONE_COLUMN, 1.35 + 0.38 * (len(fams) + 1))
    ax = fig.add_subplot()
    ys = {f: i for i, f in enumerate(reversed(fams))}
    top = len(fams)
    for f in fams:
        y = ys[f]
        r = src[(src.level == "run") & (src.family == f)].sort_values(["dataset_key", "seed"])
        ax.scatter(r.value, y + np.linspace(-0.18, 0.18, len(r)) if len(r) > 1 else [y],
                   s=6, color="#999999", zorder=2, label="run" if y == 0 else None)
        d = src[(src.level == "dataset") & (src.family == f)]
        ax.scatter(d.value, [y] * len(d), s=60, facecolors="none", edgecolors=SERIES[1],
                   lw=0.8, zorder=4, label="dataset mean" if y == 0 else None)
        v = src[(src.level == "family") & (src.family == f)].value.iloc[0]
        ax.scatter([v], [y], s=18, color=SERIES[0], zorder=3,
                   label="family mean" if y == 0 else None)
    o = src[src.level == "overall"].iloc[0]
    if np.isfinite(o.ci_low):
        ax.plot([o.ci_low, o.ci_high], [top, top], color="black", lw=1.2)
    ax.scatter([o.value], [top], marker="D", s=24, color="black", zorder=4,
               label="mean over families")
    ax.axvline(0, color="#777777", lw=0.6, ls="--")
    ax.set_yticks([*ys.values(), top])
    ax.set_yticklabels([f"{_label(f)}" for f in ys] + ["All families"])
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("H1: Spearman r (full-test ROC-AUC, FA@3)")
    ax.set_title("M1  RQ1 / H1 (MLP, logit, complete case)", loc="left")
    fig.legend(loc="outside upper center", ncol=4, fontsize=5.2, handletextpad=0.1,
               columnspacing=0.8)
    fig.farel_note = ("29 post-initialisation checkpoints per run; " + _family_note(fi)
                      + ("" if np.isfinite(o.ci_low) else "; no bootstrap interval (< 6 "
                                                          "families)"))
    return fig, src, n


# --------------------------------------------------------------------------- M2


def m2_trajectories(inp: Inputs):
    """ROC-AUC and FA@3 state agreement against training step (all seeds; min seed
    highlighted; labelled checkpoints of the highlighted run)."""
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
                rows.append({"dataset_key": k, "run_id": r.run_id, "seed": r.seed,
                             "highlighted": r.seed == hl, "step": int(p.step),
                             "roc_auc_test": p.roc_auc_test,
                             "fa_k3_mean": st.loc[p.step, "mean"],
                             "fa_k3_status": st.loc[p.step, "status"],
                             "labels": lab.get(int(p.step), "")})
    src = pd.DataFrame(rows)
    fresh = _q(_fresh(inp, "state_agreement"), target="logit", metric="fa_k3",
               policy="complete_case")
    n = _check(src, fresh, ["run_id", "step"], {"fa_k3_mean": "mean",
                                                "fa_k3_status": "status"}, "M2 agreement")
    for r in src.drop_duplicates("run_id").itertuples():
        evid = inp.runs.set_index(["run_id", "target"]).loc[(r.run_id, "logit"),
                                                            "evaluation_id"]
        g = load_evaluation_table(inp.store, evid, "global_metrics")
        g = g[(g.metric == "roc_auc") & (g.threshold == "none") & (g.eval_set == "test")]
        n += _check(src[src.run_id == r.run_id], g.rename(columns={"value": "auc"}),
                    ["step"], {"roc_auc_test": "auc"}, "M2 ROC-AUC")
    ks = list(dict.fromkeys(src.dataset_key))
    fig = figure(TWO_COLUMNS, 3.2)
    gs = fig.add_gridspec(2, len(ks))
    marks = {"primary": ("*", 40), "min_val_loss": ("v", 14), "max_val_roc_auc": ("^", 14),
             "final": ("s", 12)}
    for j, k in enumerate(ks):
        d = src[src.dataset_key == k]
        axes = [fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])]
        for i, (col, lab) in enumerate((("roc_auc_test", "full-test ROC-AUC"),
                                        ("fa_k3_mean", "FA@3 (state mean)"))):
            ax = axes[i]
            for _, r in d.groupby("run_id"):
                hl = bool(r.highlighted.iloc[0])
                ax.plot(r.step, r[col], color=SERIES[0] if hl else "#BBBBBB",
                        lw=1.2 if hl else 0.7, zorder=3 if hl else 2)
                if hl:
                    for name, (mk, sz) in marks.items():
                        p = r[r.labels.str.contains(name)]
                        ax.scatter(p.step, p[col], marker=mk, s=sz, color=SERIES[1],
                                   zorder=4, label=name.replace("_", " ") if (i, j) == (0, 0)
                                   else None)
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlim(left=0)
            if i == 0:
                d_k = int(inp.runs.set_index("dataset_key").loc[k, "d"].iloc[0])
                ax.set_title(f"{_label(k)} (d = {d_k})", loc="left")
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("training step (symlog)")
            if j == 0:
                ax.set_ylabel(lab)
    fig.axes[0].legend(loc="lower right", fontsize=5, handletextpad=0.1, borderaxespad=0.2)
    fig.suptitle("M2  RQ1: training trajectories (MLP, logit, 30 checkpoints)", x=0.01,
                 ha="left", fontsize=7.5)
    fig.farel_note = ("Grey: every seed; blue: seed min(seeds), the pre-specified illustrative "
                      "run; markers: its labelled checkpoints. Panels: datasets ordered by d.")
    return fig, src, n


# --------------------------------------------------------------------------- M3

RQ2_VARIANTS = [("overall", "spearman", "H1 (overall, reference)"),
                ("init_included", "spearman", "initialisation included"),
                ("first_differences", "spearman", "first differences"),
                ("early", "spearman", "early regime"), ("late", "spearman", "late regime"),
                ("overall", "partial_step", "partial r on step")]


def m3_rq2_progression(inp: Inputs):
    """RQ2 (training progression only; E2-E6 not implemented): H1 variants."""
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
    n = 0
    for var, est, _ in RQ2_VARIANTS:
        spec = {**H1, "variant": var, "estimator": est}
        s = src[(src.variant == var) & (src.estimator == est)]
        n += _check(s[s.level == "run"], _q(_fresh(inp, "run_estimates"), **spec),
                    ["run_id"], {"value": "value", "status": "status"}, f"M3 {var}")
        n += _check(s[s.level == "family"], _q(_fresh(inp, "family_estimates"), **spec),
                    ["family"], {"value": "mean"}, f"M3 {var}")
        n += _check(s[s.level == "overall"].assign(k=1),
                    _q(_fresh(inp, "family_inference"), **spec).assign(k=1), ["k"],
                    {"value": "mean", "status": "sign_test_status"}, f"M3 {var}")
    fig = figure(ONE_COLUMN, 3.0)
    ax = fig.add_subplot()
    fams = sorted(src[src.level == "family"].family.unique())
    for i, (var, est, _lab) in enumerate(RQ2_VARIANTS):
        y = len(RQ2_VARIANTS) - 1 - i
        s = src[(src.variant == var) & (src.estimator == est)]
        r = s[s.level == "run"]
        ax.scatter(r.value, np.full(len(r), y - 0.22), s=4, color="#AAAAAA", zorder=2)
        for j, f in enumerate(fams):
            v = s[(s.level == "family") & (s.family == f)].value
            ax.scatter(v, [y + 0.0] * len(v), s=14, color=SERIES[j % len(SERIES)],
                       zorder=3, label=_label(f) if i == 0 else None)
        o = s[s.level == "overall"].iloc[0]
        ax.scatter([o.value], [y + 0.22], marker="D", s=16, color="black", zorder=4,
                   label="mean over families" if i == 0 else None)
    ax.axvline(0, color="#777777", lw=0.6, ls="--")
    counts = {lab: src[(src.label == lab) & (src.level == "overall")].iloc[0]
              for _, _, lab in RQ2_VARIANTS}
    ax.set_yticks(range(len(RQ2_VARIANTS)))
    ax.set_yticklabels([f"{lab} ({int(counts[lab].n_runs_defined)}/{int(counts[lab].n_runs)})"
                        for _, _, lab in reversed(RQ2_VARIANTS)], fontsize=5.8)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Spearman r (ROC-AUC, FA@3)")
    ax.set_title("M3  RQ2: training progression", loc="left")
    o = src[(src.level == "overall") & (src.variant == "overall")
            & (src.estimator == "spearman")].iloc[0]
    fig.legend(loc="outside upper center", ncol=2, fontsize=5.2, handletextpad=0.1)
    fig.farel_note = ("MLP, logit, FA@3, complete case. Grey: runs; (defined/planned runs). "
                      + ("Untestable: < 6 families (descriptive only). " if
                         str(o.status).startswith("untestable") else "")
                      + "E2-E6 are not implemented: RQ2 covers training progression only.")
    return fig, src, n


# --------------------------------------------------------------------------- M4


def m4_rq3_local(inp: Inputs):
    """Instance FA@3 against |z| and (2y - 1)z by true class, primary checkpoint; class-
    specific quantile bins per run (never pooled across runs)."""
    ia = inp.table("instance_agreement")
    re = inp.table("run_estimates")
    rows, est_rows = [], []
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
                for c in (0, 1):
                    gc = g[(g.y == c) & np.isfinite(g.fa_k3__cc)]
                    if len(gc) < inp.n_bands:
                        continue
                    edges = np.quantile(gc[pred], np.linspace(0, 1, inp.n_bands + 1))
                    b = np.clip(np.searchsorted(edges, gc[pred], side="right") - 1, 0,
                                inp.n_bands - 1)
                    for j in range(inp.n_bands):
                        v = gc[b == j]
                        if not len(v):
                            continue
                        rows.append({"dataset_key": k, "run_id": r.run_id, "seed": r.seed,
                                     "highlighted": r.seed == hl, "step": step,
                                     "predictor": pred, "true_class": c, "bin": j,
                                     "x_median": float(np.median(v[pred])),
                                     "fa_median": float(np.median(v.fa_k3__cc)),
                                     "fa_q25": float(np.quantile(v.fa_k3__cc, 0.25)),
                                     "fa_q75": float(np.quantile(v.fa_k3__cc, 0.75)),
                                     "n": len(v)})
            for pred in ("abs_logit", "true_class_logit"):
                e = _q(re, **{**PRIMARY, "analysis": "local", "checkpoint": "primary",
                              "estimator": "class_weighted", "predictor": pred})
                e = e[e.run_id == r.run_id].iloc[0]
                est_rows.append({"dataset_key": k, "run_id": r.run_id, "predictor": pred,
                                 "value": e.value, "status": e.status})
    src = pd.DataFrame(rows)
    est = pd.DataFrame(est_rows)
    # verification: bin statistics recomputed from the freshly loaded instance table
    n = 0
    fia = _fresh(inp, "instance_agreement")
    for (run_id, pred, c), s in src.groupby(["run_id", "predictor", "true_class"]):
        step = int(s.step.iloc[0])
        evid = inp.runs.set_index(["run_id", "target"]).loc[(run_id, "logit"), "evaluation_id"]
        ev = load_evaluation_table(inp.store, evid, "instances")
        g = fia[(fia.run_id == run_id) & (fia.target == "logit") & (fia.step == step)].merge(
            ev[ev.step == step], on=["step", "_instance_id"])
        gc = g[(g.y == c) & np.isfinite(g.fa_k3__cc)]
        edges = np.quantile(gc[pred], np.linspace(0, 1, inp.n_bands + 1))
        b = np.clip(np.searchsorted(edges, gc[pred], side="right") - 1, 0, inp.n_bands - 1)
        for x in s.itertuples():
            v = gc[b == x.bin]
            if not (len(v) == x.n and _same(float(np.median(v.fa_k3__cc)), x.fa_median)
                    and _same(float(np.median(v[pred])), x.x_median)):
                raise SourceMismatch(f"M4 bins {run_id} {pred} {c} {x.bin}")
            n += 3
    pe = {**PRIMARY, "analysis": "local", "checkpoint": "primary",
          "estimator": "class_weighted"}
    for pred in ("abs_logit", "true_class_logit"):
        n += _check(est[est.predictor == pred], _q(_fresh(inp, "run_estimates"), **pe,
                                                   predictor=pred),
                    ["run_id"], {"value": "value", "status": "status"}, "M4 estimates")
    src = src.merge(est.rename(columns={"value": "run_estimate", "status": "run_estimate_status"}),
                    on=["dataset_key", "run_id", "predictor"], how="left")
    fi = inp.table("family_inference")
    fam = {p: _q(fi, **pe, predictor=p).iloc[0] for p in ("abs_logit", "true_class_logit")}
    ks = list(dict.fromkeys(src.dataset_key))
    fig = figure(TWO_COLUMNS, 1.0 + 1.5 * len(ks))
    gs = fig.add_gridspec(len(ks), 2)
    titles = {"abs_logit": ("confidence |z|", "H3a"),
              "true_class_logit": ("signed margin (2y - 1)z", "H3b")}
    for i, k in enumerate(ks):
        for j, pred in enumerate(("abs_logit", "true_class_logit")):
            ax = fig.add_subplot(gs[i, j])
            d = src[(src.dataset_key == k) & (src.predictor == pred)]
            for (_run_id, c), s in d.groupby(["run_id", "true_class"]):
                s = s.sort_values("bin")
                hl = bool(s.highlighted.iloc[0])
                col = CLASS_COLORS[int(c)]
                if hl:
                    ax.fill_between(s.x_median, s.fa_q25, s.fa_q75, color=col, alpha=0.18,
                                    lw=0)
                ax.plot(s.x_median, s.fa_median, color=col, lw=1.2 if hl else 0.5,
                        alpha=1 if hl else 0.45, marker="o" if hl else None, ms=2,
                        label=f"true class {c}" if hl and i == 0 and j == 0 else None)
            h = d[d.highlighted].drop_duplicates("run_id")
            if len(h):
                e = h.iloc[0]
                txt = (f"{titles[pred][1]} r = {e.run_estimate:.2f} (highlighted run)"
                       if np.isfinite(e.run_estimate) else
                       f"{titles[pred][1]}: {e.run_estimate_status}")
                ax.text(0.02, 0.04, txt, transform=ax.transAxes, fontsize=5.5)
            ax.set_ylim(-0.02, 1.02)
            if i == len(ks) - 1:
                ax.set_xlabel(f"{titles[pred][0]} (bin median)")
            if j == 0:
                ax.set_ylabel(f"{_label(k)}\nFA@3 (median, IQR)")
            if i == 0:
                ax.set_title(f"{titles[pred][1]}: FA@3 vs {titles[pred][0]}", loc="left")
    fig.axes[0].legend(loc="upper left", fontsize=5.5, ncol=2, borderaxespad=0.2)
    fig.suptitle("M4  RQ3: local agreement by true class (MLP, logit, primary checkpoint)",
                 x=0.01, ha="left", fontsize=7.5)
    fig.farel_note = (f"{inp.n_bands} class-specific quantile bins per run (never pooled "
                      f"across runs); thick: seed min(seeds) with IQR band; thin: other seeds."
                      f"\nFamily level: H3a {_family_note(fam['abs_logit'])}; H3b "
                      f"{_family_note(fam['true_class_logit'])}.")
    return fig, src, n


# --------------------------------------------------------------------------- S1


def s1_pair_heatmap(inp: Inputs):
    """10 x 10 method-pair FA@3 at the primary checkpoint: mean over the MLP seeds of each
    dataset (run -> dataset), and the mean over datasets; family blocks outlined."""
    pm = inp.table("state_pair_means")
    rows = []
    for k in inp.datasets():
        for r in inp.primary_runs(k).itertuples():
            step = inp.ev(r.evaluation_id)["labelled"]["primary"]
            p = _q(pm, run_id=r.run_id, target="logit", metric="fa_k3", step=step)
            for x in p.itertuples():
                rows.append({"dataset_key": k, "run_id": r.run_id, "step": step,
                             "pair": int(x.pair), "mean": x.mean})
    runs_src = pd.DataFrame(rows)
    n = _check(runs_src, _fresh(inp, "state_pair_means").query(
        "target == 'logit' and metric == 'fa_k3'"), ["run_id", "step", "pair"],
        {"mean": "mean"}, "S1 pair means")
    ds = runs_src.groupby(["dataset_key", "pair"], as_index=False)["mean"].mean()
    fam_of = {u["dataset_key"]: u["family"] for u in inp.meta["units"]["mapping"]}
    fm = (ds.assign(family=ds.dataset_key.map(fam_of))
          .groupby(["family", "pair"], as_index=False)["mean"].mean())
    allm = (fm.groupby("pair", as_index=False)["mean"].mean()
            .assign(dataset_key="mean over families"))
    src = pd.concat([runs_src.assign(level="run"), ds.assign(level="dataset"),
                     fm.assign(level="family"), allm.assign(level="all")], ignore_index=True)
    panels = [*dict.fromkeys(ds.dataset_key), "mean over families"]
    fam = [FAMILIES[m] for m in METHODS]
    bounds = [i for i in range(1, len(METHODS)) if fam[i] != fam[i - 1]]
    ncol = 2
    nrow = int(np.ceil(len(panels) / ncol))
    fig = figure(TWO_COLUMNS, 0.3 + 3.0 * nrow)
    for idx, name in enumerate(panels):
        ax = fig.add_subplot(nrow, ncol, idx + 1)
        sub = src[(src.dataset_key == name) & (src.level.isin(["dataset", "all"]))]
        M = np.full((len(METHODS), len(METHODS)), np.nan)
        for x in sub.itertuples():
            i, j = PAIRS[int(x.pair)]
            M[i, j] = M[j, i] = x.mean
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
        for i in range(len(METHODS)):
            for j in range(len(METHODS)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=4,
                            color="white" if M[i, j] < 0.6 else "black")
        for b in bounds:
            ax.axhline(b - 0.5, color="white", lw=1.2)
            ax.axvline(b - 0.5, color="white", lw=1.2)
        short = [m.replace("integrated_gradients", "IG").replace("input_x_gradient", "IxG")
                 .replace("feature_ablation", "FeatAbl").replace("gradient_shap", "GradSHAP")
                 .replace("kernel_shap", "KernelSHAP").replace("deep_shap", "DeepSHAP")
                 .replace("smoothgrad", "SmoothGrad").replace("saliency", "Saliency")
                 .replace("deeplift", "DeepLIFT").replace("lime", "LIME") for m in METHODS]
        ax.set_xticks(range(len(METHODS)), short, rotation=90, fontsize=5)
        ax.set_yticks(range(len(METHODS)), short if idx % ncol == 0 else [], fontsize=5)
        ax.set_title(_label(name), loc="left")
    fig.colorbar(im, ax=fig.axes, shrink=0.5, label="FA@3 (pair mean)")
    fig.suptitle("S1  Method-pair FA@3 at the primary checkpoint (MLP, logit, complete case)",
                 fontsize=7.5, x=0.01, ha="left")
    fig.farel_note = ("Per dataset: mean over seeds of the run-level pair means; last panel: "
                      "run -> dataset -> family -> mean over families. White lines: method "
                      "families. Descriptive.")
    return fig, src, n


# --------------------------------------------------------------------------- S2


def s2_subset_stability(inp: Inputs):
    """Subset-size stability (conditional on the existing subset): deviation from the n_eval
    reference against n; random replicates (median, 5-95%) and the canonical prefix
    separately; defined share and overlap fraction shown."""
    from farel.analysis.subset_size import load_subset_meta, load_subset_table

    rows = []
    for k in inp.datasets():
        for r in inp.primary_runs(k).itertuples():
            sid = inp.subset_ids.get(r.run_id)
            if sid is None:
                continue
            meta = load_subset_meta(inp.store, sid)
            s = load_subset_table(inp.store, sid, "summary")
            s = s[(s.metric == "fa_k3") & (((s.estimand == "state_mean")
                                            & (s.step == meta["primary_step"]))
                                           | s.estimand.isin(["h1_full_auc", "h3a", "h3b"]))]
            rows.append(s.assign(dataset_key=k, run_id=r.run_id, seed=r.seed,
                                 subset_id=sid))
    src = pd.concat(rows, ignore_index=True)
    n = 0
    for sid, s in src.groupby("subset_id"):
        fresh = load_subset_table(inp.store, sid, "summary")
        n += _check(s, fresh, ["metric", "estimand", "step", "n"],
                    {c: c for c in ("dev_median", "dev_p05", "dev_p95", "canonical_deviation",
                                    "defined_share", "reference", "absdev_mean",
                                    "sign_agreement")}, "S2 summary")
    ests = [("state_mean", "FA@3 state mean (primary)"), ("h1_full_auc", "H1-type r"),
            ("h3a", "H3a-type r"), ("h3b", "H3b-type r")]
    ks = list(dict.fromkeys(src.dataset_key))
    fig = figure(TWO_COLUMNS, 0.5 + 1.25 * len(ks))
    for i, k in enumerate(ks):
        for j, (e, lab) in enumerate(ests):
            ax = fig.add_subplot(len(ks), len(ests), i * len(ests) + j + 1)
            d = src[(src.dataset_key == k) & (src.estimand == e)]
            ticks = sorted(d.n.unique())
            at = {t: q for q, t in enumerate(ticks)}  # sizes at equal spacing
            for seed, s in d.groupby("seed"):
                s = s.sort_values("n")
                x = s.n.map(at)
                col = SERIES[int(seed) % len(SERIES)]
                ax.fill_between(x, s.dev_p05, s.dev_p95, color=col, alpha=0.12, lw=0)
                ax.plot(x, s.dev_median, color=col, lw=0.9, label=f"seed {seed}"
                        if i == 0 and j == 0 else None)
                ax.scatter(x, s.canonical_deviation, s=6, facecolors="none",
                           edgecolors=col, lw=0.6, label="canonical prefix"
                           if i == 0 and j == 0 and seed == d.seed.min() else None)
                low = s[s.defined_share < 1]
                for r in low.itertuples():
                    ax.text(at[r.n], r.dev_p95, f"{r.defined_share:.0%}", fontsize=4.5,
                            ha="center", va="bottom")
            ax.axhline(0, color="#777777", lw=0.5)
            n_eval = int(d.n_eval.iloc[0])
            ax.set_xticks(range(len(ticks)), [f"{t}\n{t / n_eval:.2f}" for t in ticks],
                          fontsize=4.8)
            if i == 0:
                ax.set_title(lab, loc="left", fontsize=6.5)
            if j == 0:
                ax.set_ylabel(f"{_label(k)}\nΔ from n = {n_eval}")
            if bool(d.near_zero_reference.any()):
                ax.text(0.98, 0.95, "|ref| < 0.05", transform=ax.transAxes, fontsize=4.5,
                        ha="right", va="top", color="#D55E00")
    fig.legend(loc="outside right center", fontsize=5.5)
    fig.suptitle("S2  Conditional subsampling stability relative to the existing subset "
                 "(MLP, FA@3, logit)", x=0.01, ha="left", fontsize=7.5)
    fig.farel_note = ("x axis: subsample size n (upper) and overlap n / n_eval (lower). "
                      "Line: median, band: 5-95% of the deviation over the random nested "
                      "replicates; open circles: canonical prefix (kept separate); % : defined "
                      "share < 100%.\nDeviations shrink partly by construction as the overlap "
                      "n/n_eval grows (structural convergence). Not population precision; does "
                      "not show that N = 500 is sufficient.")
    return fig, src, n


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


def s3_sensitivity(inp: Inputs):
    """SAP §9.4 sensitivity of the H1 family-level mean (with Fisher-z averaging)."""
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
    n = 0
    ffi, ffe = _fresh(inp, "family_inference"), _fresh(inp, "family_estimates")
    for lab, s in src.groupby("label", sort=False):
        spec = {k[5:]: s.iloc[0][k] for k in s.columns if k.startswith("spec_")}
        n += _check(s[s.level == "overall"].assign(k=1), _q(ffi, **spec).assign(k=1), ["k"],
                    {"value": "mean", "fisher_mean": "fisher_mean", "class": "class"},
                    f"S3 {lab}")
        n += _check(s[s.level == "family"], _q(ffe, **spec), ["family"], {"value": "mean"},
                    f"S3 {lab}")
    labels = list(dict.fromkeys(src.label))
    fig = figure(ONE_COLUMN, 1.2 + 0.2 * len(labels))
    ax = fig.add_subplot()
    fams = sorted(src[src.level == "family"].family.unique())
    for i, lab in enumerate(labels):
        y = len(labels) - 1 - i
        s = src[src.label == lab]
        for j, f in enumerate(fams):
            v = s[(s.level == "family") & (s.family == f)].value
            ax.scatter(v, [y] * len(v), s=8, color=SERIES[j % len(SERIES)], zorder=3,
                       label=_label(f) if i == 0 else None)
        o = s[s.level == "overall"].iloc[0]
        ax.scatter([o.value], [y], marker="D", s=14, color="black", zorder=4,
                   label="mean over families" if i == 0 else None)
        ax.scatter([o.fisher_mean], [y], marker="|", s=40, color="black", zorder=4,
                   label="Fisher-z mean" if i == 0 else None)
    ax.axvline(0, color="#777777", lw=0.6, ls="--")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(list(reversed(labels)), fontsize=5.5)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("H1-type Spearman r (MLP, logit)")
    ax.set_title("S3  SAP §9.4 sensitivity of H1", loc="left")
    fig.legend(loc="outside upper center", ncol=3, fontsize=5, handletextpad=0.1,
               columnspacing=0.6)
    fig.farel_note = "Family means and their mean; descriptive, no significance claims."
    return fig, src, n


# --------------------------------------------------------------------------- S4


def s4_probability_target(inp: Inputs):
    """Probability-target sensitivity (labelled checkpoints only; never H1): global FA@3 at
    matched labelled checkpoints, and H3a/H3b at the primary checkpoint, logit vs
    probability; logistic regression exploratory."""
    tc = inp.table("target_comparison")
    runs = inp.runs.drop_duplicates("run_id").set_index("run_id")
    g = tc[(tc.metric == "fa_k3")].assign(
        dataset_key=lambda d: runs.loc[d.run_id, "dataset_key"].to_numpy(),
        model=lambda d: runs.loc[d.run_id, "model"].to_numpy())
    re = inp.table("run_estimates")
    loc = re[(re.analysis == "local") & (re.checkpoint == "primary") & (re.metric == "fa_k3")
             & (re.policy == "complete_case") & (re.estimator == "class_weighted")
             & re.predictor.isin(["abs_logit", "true_class_logit"])]
    piv = loc.pivot_table(index=["run_id", "dataset_key", "model", "predictor"],
                          columns="target", values="value").reset_index()
    src = pd.concat([g.assign(panel="global")[["panel", "run_id", "dataset_key", "model",
                                               "checkpoint", "mean_logit", "mean_probability",
                                               "n_matched", "status"]],
                     piv.assign(panel="local").rename(columns={"logit": "mean_logit",
                                                               "probability":
                                                               "mean_probability"})],
                    ignore_index=True)
    n = _check(src[src.panel == "global"].assign(metric="fa_k3"),
               _fresh(inp, "target_comparison"), ["run_id", "checkpoint", "metric"],
               {"mean_logit": "mean_logit", "mean_probability": "mean_probability",
                "n_matched": "n_matched"}, "S4 global")
    fre = _fresh(inp, "run_estimates")
    for tgt, col in (("logit", "mean_logit"), ("probability", "mean_probability")):
        fl = fre[(fre.analysis == "local") & (fre.checkpoint == "primary")
                 & (fre.metric == "fa_k3") & (fre.policy == "complete_case")
                 & (fre.estimator == "class_weighted") & (fre.target == tgt)]
        n += _check(src[src.panel == "local"], fl.rename(columns={"value": col}),
                    ["run_id", "predictor"], {col: col}, f"S4 local {tgt}")
    fig = figure(TWO_COLUMNS, 2.5)
    markers = {"mlp": "o", "logistic": "s"}
    ks = sorted(src.dataset_key.unique())
    for p, (panel, title, lim) in enumerate((
            ("global", "FA@3 state mean, matched labelled checkpoints", (0, 1)),
            ("local", "H3a/H3b-type r at the primary checkpoint", (-1, 1)))):
        ax = fig.add_subplot(1, 2, p + 1)
        d = src[src.panel == panel]
        for j, k in enumerate(ks):
            for model, mk in markers.items():
                s = d[(d.dataset_key == k) & (d.model == model)]
                ax.scatter(s.mean_logit, s.mean_probability, s=10, marker=mk,
                           facecolors=SERIES[j] if model == "mlp" else "none",
                           edgecolors=SERIES[j], lw=0.6,
                           label=(f"{_label(k)} ({model}"
                                  f"{', exploratory' if model == 'logistic' else ''})")
                           if p == 0 else None)
        ax.plot(lim, lim, color="#777777", lw=0.6, ls="--")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_xlabel("logit target")
        ax.set_ylabel("probability target")
        ax.set_title(title, loc="left", fontsize=6.5)
    fig.legend(loc="outside right center", fontsize=5)
    fig.suptitle("S4  SAP §9.4 sensitivity: probability target (labelled checkpoints only; "
                 "not H1)", fontsize=7.5, x=0.01, ha="left")
    fig.farel_note = ("Matched checkpoints and instances; right panel: both H3a and H3b run "
                      "estimates. Filled: MLP; open: logistic regression (exploratory). "
                      "Dashed: equality.")
    return fig, src, n


FIGURES = {"M1_h1_forest": ("main", m1_h1_forest),
           "M2_trajectories": ("main", m2_trajectories),
           "M3_rq2_training_progression": ("main", m3_rq2_progression),
           "M4_rq3_local": ("main", m4_rq3_local),
           "S1_pair_heatmap": ("supplementary", s1_pair_heatmap),
           "S2_subset_size_stability": ("supplementary", s2_subset_stability),
           "S3_sap_sensitivity": ("supplementary", s3_sensitivity),
           "S4_probability_target": ("supplementary", s4_probability_target)}
