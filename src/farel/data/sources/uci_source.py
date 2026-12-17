"""UCI Machine Learning Repository datasets (cached data.csv and dataset page)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from farel.data.external import UCI_DATA, UCI_PAGE, _fetch, load_external, parse_uci_page
from farel.data.sources.base import SOURCES, RawData
from farel.data.specs import UCIDatasetSpec


@SOURCES.register("uci")
def load_uci(spec: UCIDatasetSpec, cache_dir: Path) -> RawData:
    base = Path(cache_dir) / "external"
    page_bytes = _fetch(UCI_PAGE.format(uci_id=spec.uci_id),
                        base / "uci" / str(spec.uci_id) / "page.html")
    info = parse_uci_page(page_bytes.decode("utf-8", errors="replace"), spec.uci_id)
    variables = info["variables"]
    row = {
        "source": "uci", "source_id": str(spec.uci_id), "target": spec.target,
        "feature_types": json.dumps({v["name"]: v["type"] for v in variables
                                     if v["role"].lower() == "feature"}),
        "id_columns": json.dumps([v["name"] for v in variables if v["role"].lower() == "id"]),
        "data_url": UCI_DATA.format(uci_id=spec.uci_id),
    }
    X, y, source_types = load_external(row, base)
    data_bytes = (base / "uci" / str(spec.uci_id) / "data.csv").read_bytes()
    return RawData(
        dataset_key=f"uci-{spec.uci_id}",
        name=info.get("abstract", "")[:60] or f"uci-{spec.uci_id}",
        X=X.reset_index(drop=True),
        y=y.reset_index(drop=True),
        source_types=source_types,
        provenance={
            "source": "uci", "uci_id": spec.uci_id, "target": spec.target,
            "url": UCI_PAGE.format(uci_id=spec.uci_id), "data_url": row["data_url"],
            "page_sha256": hashlib.sha256(page_bytes).hexdigest(),
            "data_sha256": hashlib.sha256(data_bytes).hexdigest(),
            "variables_source": info.get("variables_source"),
        },
    )
