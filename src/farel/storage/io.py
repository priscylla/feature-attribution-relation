"""Deterministic file IO helpers.

Parquet files are written without the pandas index and with fixed writer
options so that identical data produces byte-identical files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from farel.hashing import to_jsonable

PARQUET_COMPRESSION = "zstd"


def write_parquet(df: pd.DataFrame, path: str | Path,
                  metadata: dict[str, str] | None = None) -> None:
    table = pa.Table.from_pandas(df, preserve_index=False)
    # Drop pandas metadata: it can embed version strings and is not needed to
    # read the data back, and keeping files minimal aids byte-level reproducibility.
    # ``metadata`` (deterministic key-value pairs, e.g. provenance) replaces it if given.
    table = table.replace_schema_metadata(metadata)
    pq.write_table(table, str(path), compression=PARQUET_COMPRESSION, write_statistics=True)


def read_parquet(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    return pq.read_table(str(path), columns=columns).to_pandas()


def write_json(obj: Any, path: str | Path) -> None:
    text = json.dumps(to_jsonable(obj), indent=2, sort_keys=True, allow_nan=False)
    Path(path).write_text(text + "\n", encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
