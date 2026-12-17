"""Candidate datasets from external catalogues (UCI, PMLB) and their overlap with OpenML.

External candidates are screened with the same requirements as OpenML
candidates (ADR-008):

* tier 1/2 (catalogue metadata): classification task, n >= min_instances,
  feature count range, documented provenance (description checks), predictor
  types from the source metadata (categorical / date / string predictors
  excluded), identifier columns removed as non-predictors;
* tier 3 (data): binary target, minority size, missingness after documented
  conventions, typing heuristics, duplicate/conflicting records, row order,
  sentinel codes;
* overlap: each candidate is compared with OpenML datasets by normalised
  name and by a *name-independent content fingerprint* (column order and
  column names ignored, labels mapped by frequency rank). Copies of OpenML
  datasets are not added as independent datasets.

Catalogue snapshots are cached under the data cache and pinned (PMLB commit,
UCI retrieval date) for provenance.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import html
import io
import json
import re
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PMLB_RAW = "https://raw.githubusercontent.com/EpistasisLab/pmlb/{commit}/{path}"
# PMLB stores data files with Git LFS: the raw URL returns a pointer file.
PMLB_MEDIA = "https://media.githubusercontent.com/media/EpistasisLab/pmlb/{commit}/{path}"
UCI_LIST = "https://archive.ics.uci.edu/api/datasets/list?filter=python"
UCI_PAGE = "https://archive.ics.uci.edu/dataset/{uci_id}"
UCI_DATA = "https://archive.ics.uci.edu/static/public/{uci_id}/data.csv"
PLACEHOLDER = re.compile(r"none yet\. see our contributing guide", re.I)


# --------------------------------------------------------------------------- http + cache


def _fetch(url: str, path: Path, timeout: int = 120, retries: int = 3) -> bytes:
    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "farel-dataset-screening"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(data)
            tmp.rename(path)
            return data
        except Exception as exc:  # network errors are retried, then reported
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Could not fetch {url}: {last!r}")


# --------------------------------------------------------------------------- PMLB


def pmlb_catalogue(commit: str, cache_dir: Path) -> pd.DataFrame:
    """Binary classification datasets of PMLB at a pinned commit, with metadata."""
    base = cache_dir / "pmlb" / commit
    summary = _fetch(PMLB_RAW.format(commit=commit, path="pmlb/all_summary_stats.tsv"),
                     base / "all_summary_stats.tsv").decode()
    rows = [r for r in csv.DictReader(io.StringIO(summary), delimiter="\t")
            if r["task"] == "classification" and float(r["n_classes"]) == 2]
    out = []
    for r in rows:
        name = r["dataset"]
        meta_raw = _fetch(PMLB_RAW.format(commit=commit, path=f"datasets/{name}/metadata.yaml"),
                          base / name / "metadata.yaml").decode()
        meta = yaml.safe_load(meta_raw) or {}
        features = meta.get("features") or []
        description = " ".join(str(meta.get(k) or "") for k in ("description", "source",
                                                                 "publication"))
        undocumented = all(PLACEHOLDER.search(str(meta.get(k) or "None yet. See our "
                                                  "contributing guide"))
                           for k in ("description", "source"))
        out.append({
            "source": "pmlb", "source_id": name, "name": name,
            "deprecated": name.startswith("_deprecated"),
            "n_instances": int(r["n_instances"]), "n_features": int(r["n_features"]),
            "n_classes": 2,
            "description": "" if undocumented else description,
            "documented": not undocumented,
            "feature_types": json.dumps({f.get("name"): f.get("type") for f in features
                                         if isinstance(f, dict)}),
            "id_columns": json.dumps([]),
            "target": "target",
            "data_url": PMLB_MEDIA.format(commit=commit, path=f"datasets/{name}/{name}.tsv.gz"),
            "provenance_url": f"https://github.com/EpistasisLab/pmlb/tree/{commit}/datasets/{name}",
        })
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- UCI


_TAG = re.compile(r"<[^>]+>")


def _text(fragment: str) -> str:
    return " ".join(html.unescape(_TAG.sub(" ", fragment)).split())


def _embedded_variables(page: str, uci_id: int | None) -> list[dict[str, str]] | None:
    """Full variable list from the page's embedded JSON (the HTML table shows only 10 rows)."""
    decoder = json.JSONDecoder()
    for m in re.finditer(r'\\"variables\\":\[', page):
        chunk = page[m.end() - 1: m.end() - 1 + 500_000].replace('\\"', '"')
        try:
            items, _ = decoder.raw_decode(chunk)
        except ValueError:
            continue
        if not items or not all(isinstance(i, dict) and "role" in i for i in items):
            continue
        if uci_id is not None and any(i.get("datasetID") not in (uci_id, None) for i in items):
            continue
        return [{"name": str(i.get("name")), "role": str(i.get("role")),
                 "type": str(i.get("type")),
                 "missing": "yes" if i.get("missingValues") else "no"} for i in items]
    return None


def parse_uci_page(page: str, uci_id: int | None = None) -> dict[str, Any]:
    """Characteristics, counts, variables and summary text of a UCI dataset page."""
    fields: dict[str, Any] = {}
    for label in ("Dataset Characteristics", "Subject Area", "Associated Tasks",
                  "Feature Type", "# Instances", "# Features"):
        m = re.search(re.escape(label) + r"</h1>\s*<p[^>]*>(.*?)</p>", page, re.S)
        fields[label] = _text(m.group(1)) if m else None
    variables = []
    table = re.search(r"<table[^>]*>(.*?Variable Name.*?)</table>", page, re.S)
    if table:
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table.group(1), re.S):
            cells = [_text(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
            if len(cells) >= 3:
                variables.append({"name": cells[0], "role": cells[1], "type": cells[2],
                                  "missing": cells[-1] if len(cells) > 3 else ""})
    head = page.split("Dataset Characteristics", 1)[0]
    abstracts = re.findall(r"<span[^>]*>([^<]{20,})</span></p>", head)
    sections = re.findall(
        r'<p class="text-md font-semibold">([^<]+)</p>\s*<div>\s*<p[^>]*>(.*?)</p>', page, re.S)
    info = {_text(k): _text(v) for k, v in sections}
    embedded = _embedded_variables(page, uci_id)
    fields["variables_source"] = "embedded_json" if embedded else "html_table"
    fields["variables"] = embedded if embedded else variables
    fields["abstract"] = _text(abstracts[-1]) if abstracts else ""
    fields["info"] = info
    fields["text"] = " ".join(x for x in (fields["abstract"], *info.values()) if x)
    return fields


def _int(s: Any) -> int | None:
    try:
        return int(str(s).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def uci_catalogue(cache_dir: Path, progress: Callable[[str], None] | None = None) -> pd.DataFrame:
    log = progress or (lambda _m: None)
    base = cache_dir / "uci"
    listing = json.loads(_fetch(UCI_LIST, base / "list_python.json"))["data"]
    out = []
    for item in listing:
        uci_id = int(item["id"])
        try:
            page = _fetch(UCI_PAGE.format(uci_id=uci_id), base / str(uci_id) / "page.html").decode(
                "utf-8", errors="replace")
        except RuntimeError as exc:
            log(f"uci {uci_id}: page unavailable ({exc})")
            out.append({"source": "uci", "source_id": str(uci_id), "name": item["name"],
                        "page_error": True})
            continue
        f = parse_uci_page(page, uci_id)
        variables = f["variables"]
        targets = [v for v in variables if v["role"].lower() == "target"]
        out.append({
            "source": "uci", "source_id": str(uci_id), "name": item["name"],
            "characteristics": f["Dataset Characteristics"], "tasks": f["Associated Tasks"],
            "feature_type": f["Feature Type"],
            "n_instances": _int(f["# Instances"]), "n_features": _int(f["# Features"]),
            "n_targets": len(targets),
            "target": targets[0]["name"] if len(targets) == 1 else None,
            "target_type": targets[0]["type"] if len(targets) == 1 else None,
            "feature_types": json.dumps({v["name"]: v["type"] for v in variables
                                         if v["role"].lower() == "feature"}),
            "id_columns": json.dumps([v["name"] for v in variables if v["role"].lower() == "id"]),
            "description": f["text"], "documented": len(f["text"]) >= 100,
            "data_url": item.get("url") or UCI_DATA.format(uci_id=uci_id),
            "provenance_url": UCI_PAGE.format(uci_id=uci_id),
            "page_error": False,
        })
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- data access


def load_external(row: dict[str, Any], cache_dir: Path) -> tuple[pd.DataFrame, pd.Series,
                                                                 dict[str, str]]:
    """(X, y_raw, source_types) for an external candidate (identifier columns removed)."""
    src, sid = row["source"], str(row["source_id"])
    if src == "pmlb":
        url = str(row["data_url"]).replace("https://raw.githubusercontent.com/EpistasisLab/",
                                           "https://media.githubusercontent.com/media/"
                                           "EpistasisLab/")
        path = cache_dir / "pmlb" / "data" / f"{sid}.tsv.gz"
        if path.exists() and path.read_bytes()[:2] != b"\x1f\x8b":
            path.unlink()  # cached Git LFS pointer from an earlier download
        raw = _fetch(url, path)
        df = pd.read_csv(io.BytesIO(gzip.decompress(raw)), sep="\t")
    elif src == "uci":
        raw = _fetch(row["data_url"], cache_dir / "uci" / sid / "data.csv")
        df = pd.read_csv(io.BytesIO(raw))
    else:
        raise ValueError(f"Unknown external source {src!r}")
    target = row["target"]
    if target not in df.columns:
        raise ValueError(f"{src}-{sid}: target {target!r} not in data")
    ftypes = json.loads(row.get("feature_types") or "{}")
    ids = set(json.loads(row.get("id_columns") or "[]"))
    X = df.drop(columns=[c for c in df.columns if c == target or c in ids])
    source_types = {c: _source_type(src, ftypes.get(c)) for c in X.columns}
    return X, df[target], source_types


def _source_type(src: str, declared: str | None) -> str:
    t = (declared or "").lower()
    if src == "uci":
        if t in ("categorical",):
            return "nominal"
        if t in ("date",):
            return "date"
        if t in ("continuous", "integer", "binary"):
            return "numeric"
        return "unknown"
    if src == "pmlb":
        return {"categorical": "nominal", "continuous": "numeric", "binary": "numeric",
                "ordinal": "numeric"}.get(t, "unknown")
    return "unknown"


# --------------------------------------------------------------------------- overlap


def content_fingerprint(X: pd.DataFrame, y: Any, digits: int = 6, decimals: int | None = 6) -> str:
    """Fingerprint independent of row order, column order, column names and label coding.

    Numeric columns are compared at 6 significant digits; labels are mapped to
    their frequency rank (ties by sorted label), so 'g'/'h' and 0/1 codings of
    the same data match.
    """
    # Constant columns carry no information and are often dropped by curators: ignore them.
    varying = [c for c in X.columns if X[c].nunique(dropna=False) > 1]
    cols = [_round_significant(pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=np.float64),
                               digits, decimals) for c in varying]
    labels = pd.Series(np.asarray(y)).astype(str)
    counts = labels.value_counts()
    order = sorted(counts.index, key=lambda lab: (-counts[lab], lab))
    code = labels.map({lab: i for i, lab in enumerate(order)}).to_numpy(dtype=np.float64)
    mat = np.column_stack([*cols, code]) if cols else code[:, None]
    col_keys = [hashlib.sha256(np.sort(mat[:, j]).tobytes()).hexdigest()
                for j in range(mat.shape[1] - 1)]
    mat = np.column_stack([mat[:, np.argsort(col_keys, kind="stable")], mat[:, -1]])
    rows = np.sort([hashlib.sha256(r.tobytes()).hexdigest() for r in mat])
    return hashlib.sha256("".join(rows).encode()).hexdigest()[:16]


def _round_significant(v: np.ndarray, digits: int = 6, decimals: int | None = None) -> np.ndarray:
    """Round to ``digits`` significant digits, then (optionally) to ``decimals`` decimal
    places (repositories store small values with fixed decimals); NaN mapped to +inf."""
    out = np.full(v.shape, np.inf)
    ok = np.isfinite(v) & (v != 0)
    out[v == 0] = 0.0
    scale = 10.0 ** (digits - 1 - np.floor(np.log10(np.abs(v[ok]))))
    out[ok] = np.round(v[ok] * scale) / scale
    if decimals is not None:
        out[ok] = np.round(out[ok], decimals) + 0.0  # + 0.0 turns -0.0 into 0.0
    return out


def content_fingerprints(X: pd.DataFrame, y: Any) -> tuple[str, str]:
    """(fine, coarse) fingerprints: 6 significant digits / 6 decimals and 4 / 4.

    Two datasets are treated as copies when either fingerprint matches; the coarse
    one absorbs differences in stored precision between repositories."""
    return content_fingerprint(X, y, 6, 6), content_fingerprint(X, y, 4, 4)


@dataclass(frozen=True)
class OverlapMatch:
    openml_key: str
    how: str  # content_fingerprint | name_and_shape | name


def normalise_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


# --------------------------------------------------------------------------- screening


def _catalogue_reasons(r: dict[str, Any], criteria: Any) -> tuple[list[str], list[str]]:
    """Tier 1-2 reasons from catalogue metadata: (exclusions, review flags)."""
    from farel.data.eligibility import size_reasons
    from farel.data.quality import EXCLUDE_UNDOCUMENTED, description_checks

    ex: list[str] = []
    flags: list[str] = []
    if r.get("page_error") is True:
        return [], ["review_quality:catalogue_unavailable"]
    if r["source"] == "pmlb" and r.get("deprecated"):
        ex.append("deprecated_version")
    if r["source"] == "uci":
        tasks = str(r.get("tasks") or "")
        if "classification" not in tasks.lower():
            ex.append(f"not_classification_task:{tasks or 'unknown'}")
        no_target = r.get("n_targets") in (0, None) or r.get("n_targets") != r.get("n_targets")
        if no_target:
            # Metadata gap (no target declared on the UCI page): not evidence about the data.
            # Target-independent criteria still apply; only if they pass is a review needed.
            ftype = str(r.get("feature_type") or "").lower()
            ex += size_reasons(r.get("n_instances"), r.get("n_features"), criteria)
            if criteria.numeric_only and "categorical" in ftype:
                ex.append("categorical_predictors:declared_feature_type")
            if not r.get("documented"):
                ex.append(EXCLUDE_UNDOCUMENTED)
            return (ex, []) if ex else ([], ["review_metadata:no_declared_target"])
        if r.get("n_targets") != 1:
            ex.append(f"multi_target:{r.get('n_targets')}")
        tt = str(r.get("target_type") or "").lower()
        if tt == "continuous":
            ex.append("not_binary_target:continuous")
    ftypes = json.loads(r.get("feature_types") or "{}")
    n_feat = len(ftypes) if ftypes else r.get("n_features")
    ex += size_reasons(r.get("n_instances"), n_feat, criteria)
    if not r.get("documented"):
        ex.append(EXCLUDE_UNDOCUMENTED)
    else:
        d_ex, d_flags = description_checks(r.get("description"), r.get("name"))
        ex += [e for e in d_ex if e not in ex]
        flags += d_flags
    types = [_source_type(r["source"], t) for t in ftypes.values()]
    if criteria.numeric_only:
        if types.count("nominal"):
            ex.append(f"categorical_predictors:{types.count('nominal')}")
        if types.count("date"):
            ex.append(f"unsupported_predictors:{types.count('date')}")
    return ex, flags


def screen_external(
    catalogue: pd.DataFrame,
    criteria: Any,
    load: Callable[[dict[str, Any]], tuple[pd.DataFrame, pd.Series, dict[str, str]]],
    openml_names: dict[str, list[str]],
    openml_fingerprints: dict[str, str],
    openml_status: dict[str, str],
    typing_config: Any,
    thresholds: Any,
    progress: Callable[[str], None] | None = None,
    overrides: Any = None,
    rules: Any = None,
) -> pd.DataFrame:
    """Screen external candidates; returns one row per candidate with status and reasons.

    ``openml_names``: normalised name -> OpenML dataset keys (all candidates).
    ``openml_fingerprints``: OpenML key -> content fingerprint (tier-3 checked datasets).
    ``openml_status``: OpenML key -> eligibility in the OpenML screening.
    """
    from farel.data.eligibility import tier3_reasons
    from farel.data.feature_types import summarise_typing, type_features
    from farel.data.quality import data_quality, quality_flags

    log = progress or (lambda _m: None)
    by_fp: dict[str, list[str]] = {}
    for key, fps in openml_fingerprints.items():
        for fp in ([fps] if isinstance(fps, str) else fps):
            by_fp.setdefault(fp, []).append(key)
    rows = []
    for r in catalogue.to_dict("records"):
        key = f"{r['source']}-{r['source_id']}"
        out = {"external_key": key, **{k: r.get(k) for k in (
            "source", "source_id", "name", "n_instances", "n_features", "provenance_url",
            "data_url", "target")}}
        ex, flags = _catalogue_reasons(r, criteria)
        name_hits = openml_names.get(normalise_name(r.get("name", "")), [])
        out["openml_name_matches"] = ";".join(sorted(name_hits))
        out["excluded_at_tier"] = "catalogue" if ex else ""
        if ex:
            out.update(eligibility="excluded", reasons=";".join(ex), review_notes=";".join(flags))
            rows.append(out)
            continue
        if any(f.startswith(("review_metadata:", "review_quality:catalogue_unavailable"))
               for f in flags):
            # Target or catalogue information missing: cannot be checked on data automatically.
            out.update(eligibility="pending_review", reasons="", review_notes=";".join(flags))
            rows.append(out)
            continue
        log(f"external tier3: {key} ({r.get('name')})")
        try:
            X, y_raw, source_types = load(r)
        except Exception as exc:  # tooling failure: review item, not evidence
            out.update(eligibility="pending_review", reasons="",
                       review_notes=";".join([*flags, f"review_quality:load_failed:"
                                                     f"{type(exc).__name__}"]))
            rows.append(out)
            continue
        keep = ~y_raw.isna().to_numpy()
        X, y_raw = X.loc[keep].reset_index(drop=True), y_raw.loc[keep].reset_index(drop=True)
        feats = type_features(X, source_types, typing_config,
                              overrides.for_dataset(key) if overrides is not None else None)
        summary = summarise_typing(feats)
        t3_ex, t3_review = tier3_reasons(summary, len(X), criteria)
        k = y_raw.astype(str).nunique()
        if k != 2:
            t3_ex.append(f"not_binary_target:{k}_classes")
        counts = y_raw.astype(str).value_counts()
        minority = int(counts.min()) if len(counts) else 0
        t3_ex += criteria.minority_reasons(len(X), minority)
        missing = float(X.isna().to_numpy().mean()) if X.size else 0.0
        if criteria.max_missing_rate is not None and missing > criteria.max_missing_rate:
            t3_ex.append(f"missing_rate_above_max:{missing:.3f}")
        q = data_quality(X, y_raw)
        review = flags + t3_review + quality_flags(q, thresholds)
        try:
            from farel.data.target import encode_binary_target

            rule = rules.for_dataset(key) if rules is not None else None
            doc = rule.positive_class if rule is not None else None
            _, _, tinfo = encode_binary_target(
                y_raw, documented_positive=doc.label if doc else None,
                documented_source=doc.source if doc else None)
            out["positive_label"], out["positive_rule"] = tinfo["positive_label"], tinfo["rule"]
        except ValueError:
            pass
        fps = content_fingerprints(X, y_raw) if summary.n_features else ("", "")
        fp = fps[0]
        copies = sorted({k for f in fps for k in by_fp.get(f, [])})
        out.update({
            "n_instances": len(X), "n_features": X.shape[1], "minority_count": minority,
            "missing_rate_effective": missing, "content_fingerprint": fp,
            "openml_content_matches": ";".join(copies),
            **{f"q_{a}": b for a, b in q.items()},
        })
        if copies:
            status = {c: openml_status.get(c, "unknown") for c in copies}
            if any(s == "eligible" for s in status.values()):
                t3_ex.append("copy_of_eligible_openml_dataset:" + "|".join(copies))
            else:
                review.append("review_overlap:copy_of_non_eligible_openml:" + "|".join(
                    f"{c}={s}" for c, s in status.items()))
        elif name_hits:
            review.append("review_overlap:same_name_as_openml_different_content:"
                          + "|".join(sorted(name_hits)))
        out["excluded_at_tier"] = "data" if t3_ex else ""
        out.update(
            eligibility="excluded" if t3_ex else ("pending_review" if review else "eligible"),
            reasons=";".join(t3_ex), review_notes=";".join(review))
        rows.append(out)
    return pd.DataFrame(rows)
