"""The ten methods, their 45 unordered pairs and the four method families (ADR-013/014)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from farel.attribution.specs import FAMILIES

METHODS: tuple[str, ...] = tuple(FAMILIES)  # fixed order: pair indices depend on it
FAMILY_ORDER: tuple[str, ...] = ("gradient_sensitivity", "reference_based_contribution",
                                 "shapley_estimator", "other_model_agnostic")
PAIRS: tuple[tuple[int, int], ...] = tuple(combinations(range(len(METHODS)), 2))
PAIR_I = np.array([i for i, _ in PAIRS], dtype=np.intp)
PAIR_J = np.array([j for _, j in PAIRS], dtype=np.intp)
N_PAIRS = len(PAIRS)


def _cell(fa: str, fb: str) -> str:
    a, b = sorted((fa, fb), key=FAMILY_ORDER.index)
    return a if a == b else f"{a}|{b}"


def pair_table() -> pd.DataFrame:
    """One row per pair: index, methods, families, family cell, within-family flag and the
    family-balanced weight (each of the 10 cells gets 1/10, split equally over its pairs)."""
    rows = []
    for p, (i, j) in enumerate(PAIRS):
        fa, fb = FAMILIES[METHODS[i]], FAMILIES[METHODS[j]]
        rows.append({"pair": p, "method_a": METHODS[i], "method_b": METHODS[j],
                     "family_a": fa, "family_b": fb, "cell": _cell(fa, fb),
                     "within_family": fa == fb})
    df = pd.DataFrame(rows)
    n_cells = df["cell"].nunique()
    df["family_balanced_weight"] = 1.0 / (n_cells * df.groupby("cell")["pair"].transform("size"))
    return df


def method_weights(pair_weights: np.ndarray) -> dict[str, float]:
    """Effective weight of each method under a pair weighting (half of each pair's weight)."""
    w = np.zeros(len(METHODS))
    for p, (i, j) in enumerate(PAIRS):
        w[i] += pair_weights[p] / 2
        w[j] += pair_weights[p] / 2
    return dict(zip(METHODS, w.tolist(), strict=True))
