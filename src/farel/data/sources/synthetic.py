"""Synthetic binary classification with a known data-generating process.

x ~ N(0, Sigma) with Toeplitz correlation Sigma_ij = rho^|i-j|
f(x) = intercept + signal_scale * (w . x_informative + sum_k v_k x_a_k x_b_k)
y ~ Bernoulli(sigmoid(f(x)))

The ground-truth coefficients, interaction pairs and per-instance true
probabilities are stored as provenance, so Bayes-optimal performance and
ground-truth feature relevance are available for automated tests and sanity
checks (mechanistic experiments were removed from scope, see ADR-006).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from scipy.special import expit

from farel.data.sources.base import SOURCES, RawData
from farel.data.specs import SyntheticDatasetSpec
from farel.hashing import content_hash
from farel.seeding import make_rng


def generate_gaussian_logit(spec: SyntheticDatasetSpec) -> tuple[pd.DataFrame, np.ndarray, dict]:
    rng = make_rng(spec.seed, "synthetic", spec.generator, content_hash(spec))
    d, k = spec.n_features, spec.n_informative
    cov = toeplitz(spec.correlation ** np.arange(d))
    X = rng.multivariate_normal(np.zeros(d), cov, size=spec.n_samples, method="cholesky")

    # Informative features are spread over the feature index so that, with
    # correlation, uninformative features also sit next to informative ones.
    informative = np.sort(rng.choice(d, size=k, replace=False))
    weights = rng.normal(0.0, 1.0, size=k)

    pairs: list[tuple[int, int]] = []
    inter_w = np.zeros(0)
    if spec.n_interactions:
        all_pairs = [(informative[i], informative[j]) for i in range(k) for j in range(i + 1, k)]
        chosen = rng.choice(len(all_pairs), size=spec.n_interactions, replace=False)
        pairs = [tuple(map(int, all_pairs[c])) for c in sorted(chosen)]
        inter_w = rng.normal(0.0, spec.interaction_scale, size=len(pairs))

    linear = X[:, informative] @ weights
    inter = sum((w * X[:, a] * X[:, b] for w, (a, b) in zip(inter_w, pairs, strict=True)),
                start=np.zeros(spec.n_samples))
    logit = spec.intercept + spec.signal_scale * (linear + inter)
    p_true = expit(logit)
    y = (rng.random(spec.n_samples) < p_true).astype(np.int8)

    columns = [f"x{i:03d}" for i in range(d)]
    ground_truth = {
        "informative_features": [columns[i] for i in informative],
        "linear_weights": {columns[i]: float(w) for i, w in zip(informative, weights, strict=True)},
        "interactions": [
            {"a": columns[a], "b": columns[b], "weight": float(w)}
            for (a, b), w in zip(pairs, inter_w, strict=True)
        ],
        "intercept": spec.intercept,
        "signal_scale": spec.signal_scale,
    }
    return pd.DataFrame(X, columns=columns), y, {"ground_truth": ground_truth, "p_true": p_true}


@SOURCES.register("synthetic")
def load_synthetic(spec: SyntheticDatasetSpec, cache_dir: Path) -> RawData:
    X, y, extra = generate_gaussian_logit(spec)
    key = f"synthetic-{content_hash(spec)}"
    return RawData(
        dataset_key=key,
        name=f"synthetic-{spec.generator}",
        X=X,
        y=pd.Series(y, name="y"),
        source_types={c: "numeric" for c in X.columns},
        provenance={
            "source": "synthetic",
            "spec": spec.model_dump(mode="json"),
            "ground_truth": extra["ground_truth"],
        },
        y_is_encoded=True,
        instance_aux={"generator_p1": extra["p_true"]},
    )
