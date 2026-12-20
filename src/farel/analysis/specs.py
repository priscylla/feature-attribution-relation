"""Analysis configuration: the thresholds of the frozen SAP v2.0 (§4, §6-§10).

The defaults are the approved values; changing one is a protocol amendment (ADR-014).
"""

from __future__ import annotations

from pydantic import Field

from farel.config.base import FrozenConfig


class AnalysisConfig(FrozenConfig):
    units_manifest: str = "configs/benchmark/benchmark-v6.yaml"
    primary_k: int = 3
    confirmatory_model: str = "mlp"
    min_instances_state: int = Field(default=30, ge=1)
    min_checkpoints: int = Field(default=10, ge=2)
    min_regime_checkpoints: int = Field(default=5, ge=2)
    min_class: int = Field(default=10, ge=2)
    min_subgroup: int = Field(default=30, ge=1)
    min_families: int = Field(default=6, ge=1)
    min_configurations: int = Field(default=10, ge=2)
    n_boot: int = Field(default=10_000, ge=0)
    boot_level: float = Field(default=0.95, gt=0, lt=1)
    boot_seed: int = 0
    fisher_clip: float = Field(default=1e-6, gt=0, lt=1)
    alpha: float = 0.05
    q: float = 0.05
    n_bands: int = Field(default=5, ge=2)


class SubsetSizeConfig(FrozenConfig):
    """Nested explanation-subset size evaluation (M8, ADR-016)."""

    sizes: tuple[int, ...] = (50, 100, 200, 300, 400, 500)
    replicates: int = Field(default=200, ge=1)
    # dedicated subsampling seed, independent of training, attribution and bootstrap seeds
    seed: int = 20261220
    metrics: tuple[str, ...] = ("fa_k3", "sa_k3", "ra_k3", "sra_k3")
    near_zero_bound: float = Field(default=0.05, gt=0)  # descriptive flag only (D6)
