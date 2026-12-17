"""Data origin of benchmark datasets (empirical / artificial / simulated), with evidence.

* ``empirical``  measurements or records of real-world entities or events;
* ``artificial`` produced by a mathematical or statistical generator without a
  domain model (e.g. Breiman's ringnorm/twonorm, MADELON);
* ``simulated``  produced by a domain simulator (e.g. Monte Carlo event
  simulation in physics, power-grid dynamics).

Results are reported by origin; the classification is documented per dataset
in ``configs/datasets/dataset_origin.yaml`` and copied into the manifest.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from farel.config.base import FrozenConfig
from farel.config.loading import load_yaml

Origin = Literal["empirical", "artificial", "simulated"]


class DatasetOrigin(FrozenConfig):
    dataset_key: str
    origin: Origin
    evidence: str = Field(min_length=10)


class DatasetOrigins(FrozenConfig):
    origins: tuple[DatasetOrigin, ...] = ()

    @model_validator(mode="after")
    def _unique(self) -> DatasetOrigins:
        keys = [o.dataset_key for o in self.origins]
        dup = sorted({k for k in keys if keys.count(k) > 1})
        if dup:
            raise ValueError(f"Duplicate origin entries: {dup}")
        return self

    def of(self, key: str) -> str | None:
        return next((o.origin for o in self.origins if o.dataset_key == key), None)

    @classmethod
    def from_yaml(cls, path: str | Path) -> DatasetOrigins:
        path = Path(path)
        return cls.model_validate(load_yaml(path) or {}) if path.exists() else cls()
