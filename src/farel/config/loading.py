from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


def load_yaml(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_config[M: BaseModel](path: str | Path, model: type[M]) -> M:
    """Load a YAML file and validate it against a pydantic model."""
    data = load_yaml(path)
    if data is None:
        data = {}
    return model.model_validate(data)
