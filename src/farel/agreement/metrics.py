"""Pairwise agreement of the ten attribution vectors of an instance (SAP v2.0 §3).

For a batch ``A`` of shape (n, 10, d) (n instances x 10 methods in ``pairs.METHODS`` order)
``pairwise_agreement`` returns one value per (instance, pair) for:

* ``fa_k``, ``sa_k``, ``ra_k``, ``sra_k`` (and sensitivity ``sa0_k``, ``sra0_k``) for each
  k < d: expected values under independent random tie-breaking (``topk``);
* ``spearman``: Pearson correlation of the mid-ranks of |a| and |b|;
* ``kendall``: Kendall tau-b of |a| and |b|, computed exactly as the cosine of the vectors
  of pairwise signs sgn(m_i - m_j);
* ``cosine``: signed cosine similarity.

Ranking-based metrics are NaN unless both vectors are ``valid`` (``rank_status``); the
cosine is NaN for an all-zero or a non-finite vector (``cosine_status``). Norms are
computed after an exact power-of-two rescaling of each vector (``vectors.pow2_rescale``), so a
non-zero vector never has a zero norm (no underflow) and no norm overflows; the cosine is
invariant to positive rescaling of either vector. Undefined values are never imputed.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from farel.agreement.pairs import PAIR_I, PAIR_J
from farel.agreement.topk import expected_topk
from farel.agreement.vectors import ALL_ZERO, NON_FINITE, VALID, pow2_rescale, vector_status

# Pair status codes (uint8)
PAIR_OK, DEGENERATE_A, DEGENERATE_B, DEGENERATE_BOTH, ZERO_NORM, PAIR_NON_FINITE = 0, 1, 2, 3, 4, 5
PAIR_STATUS_NAMES = {PAIR_OK: "ok", DEGENERATE_A: "undefined: degenerate_a",
                     DEGENERATE_B: "undefined: degenerate_b",
                     DEGENERATE_BOTH: "undefined: degenerate_both",
                     ZERO_NORM: "undefined: zero_norm", PAIR_NON_FINITE: "undefined: non_finite"}
TOPK_METRICS = ("fa", "sa", "ra", "sra", "sa0", "sra0")


def metric_columns(d: int, ks: tuple[int, ...]) -> list[str]:
    cols = [f"{m}_k{k}" for k in ks if k < d for m in TOPK_METRICS]
    return [*cols, "spearman", "kendall", "cosine"]


def _gram_unit(X: np.ndarray) -> np.ndarray:
    """Gram matrix of row-normalised X (n, m, p); all-zero rows give NaN.

    Rows are rescaled by an exact power of two before normalisation (scale-safe norms).
    """
    S, _ = pow2_rescale(X)
    norm = np.sqrt((S * S).sum(axis=2, keepdims=True))
    with np.errstate(invalid="ignore", divide="ignore"):
        Z = S / norm
    return np.einsum("nip,njp->nij", Z, Z)


def _kendall(M: np.ndarray, chunk: int) -> np.ndarray:
    n, m, d = M.shape
    iu, ju = np.triu_indices(d, 1)
    out = np.empty((n, m, m))
    for s in range(0, n, chunk):
        Mc = M[s:s + chunk]
        S = np.sign(Mc[:, :, iu] - Mc[:, :, ju]).astype(np.float32)  # exact small integers
        num = np.einsum("nip,njp->nij", S, S, dtype=np.float64)
        cnt = np.einsum("nip,nip->ni", S, S, dtype=np.float64)  # untied pairs per vector
        with np.errstate(invalid="ignore", divide="ignore"):
            out[s:s + chunk] = num / np.sqrt(cnt[:, :, None] * cnt[:, None, :])
    return out


def pairwise_agreement(A: np.ndarray, ks: tuple[int, ...] = (3, 5, 10),
                       max_elements: int = 20_000_000) -> dict[str, np.ndarray]:
    """All approved metrics for every (instance, pair); see the module docstring."""
    A = np.asarray(A, dtype=np.float64)
    n, m, d = A.shape
    status = vector_status(A.reshape(n * m, d)).reshape(n, m)
    valid = status == VALID
    va, vb = valid[:, PAIR_I], valid[:, PAIR_J]
    rank_status = np.where(va & vb, PAIR_OK,
                           np.where(~va & ~vb, DEGENERATE_BOTH,
                                    np.where(~va, DEGENERATE_A, DEGENERATE_B))).astype(np.uint8)
    Af = np.where(np.isfinite(A), A, 0.0)
    M = np.abs(Af)
    nonfinite = status == NON_FINITE
    zero = status == ALL_ZERO  # the only vectors with a zero norm (scale-safe norms)
    cos_status = np.where(nonfinite[:, PAIR_I] | nonfinite[:, PAIR_J], PAIR_NON_FINITE,
                          np.where(zero[:, PAIR_I] | zero[:, PAIR_J], ZERO_NORM,
                                   PAIR_OK)).astype(np.uint8)
    out: dict[str, np.ndarray] = {"rank_status": rank_status, "cosine_status": cos_status}
    rank_ok = rank_status == PAIR_OK

    def pick(G: np.ndarray, ok: np.ndarray) -> np.ndarray:
        return np.where(ok, G[:, PAIR_I, PAIR_J], np.nan)

    for k in ks:
        if k >= d:
            continue
        chunk = max(1, max_elements // (m * d * k))
        parts = [expected_topk(Af[s:s + chunk], k) for s in range(0, n, chunk)]
        for name in TOPK_METRICS:
            G = np.concatenate([p[name] for p in parts]) if parts else np.empty((0, m, m))
            out[f"{name}_k{k}"] = pick(G, rank_ok)
    R = rankdata(M, axis=2)  # mid-ranks for ties
    out["spearman"] = pick(_gram_unit(R - R.mean(axis=2, keepdims=True)), rank_ok)
    n_feature_pairs = max(1, d * (d - 1) // 2)
    out["kendall"] = pick(_kendall(M, max(1, max_elements // (m * n_feature_pairs))), rank_ok)
    out["cosine"] = pick(_gram_unit(Af), cos_status == PAIR_OK)
    return out


def chance_adjusted_fa(fa: np.ndarray, k: int, d: int) -> np.ndarray:
    """Kuncheva index (FA - k/d) / (1 - k/d); descriptive (SAP v2.0 §3)."""
    if not 0 < k < d:
        raise ValueError("chance adjustment needs 0 < k < d")
    return (np.asarray(fa, dtype=np.float64) - k / d) / (1 - k / d)
