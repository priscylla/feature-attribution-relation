"""Top-k agreement with analytic expectations under random tie-breaking (SAP v2.0 §3.2).

Each vector's exact ties in |a| are broken by an independent, uniform random permutation
(independently for the two vectors of a pair). For a feature j in a tie group occupying
the 0-based sorted positions [s, e]:

    pi(j, r) = 1 / (e - s + 1)   for r in [s, e]       (rank probabilities)
    P(j)     = sum_{r < k} pi(j, r)                    (top-k inclusion probability)

By linearity of expectation and independence of the two tie-breaks:

    E[FA]  = (1/k) sum_j P_a(j) P_b(j)
    E[SA]  = (1/k) sum_j P_a(j) P_b(j) 1[sgn a_j = sgn b_j]
    E[RA]  = (1/k) sum_j sum_{r<k} pi_a(j, r) pi_b(j, r)
    E[SRA] = (1/k) sum_j sum_{r<k} pi_a(j, r) pi_b(j, r) 1[sgn a_j = sgn b_j]

with the three-valued sign (0 matches only 0). SA0 and SRA0 (sensitivity) give no credit
to zero-zero matches. Without ties these are exactly Krishna et al.'s definitions.
"""

from __future__ import annotations

import numpy as np

from farel.agreement.vectors import sorted_tie_structure


def inclusion_probabilities(M: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """``P`` (n, d) top-k inclusion and ``Pi`` (n, d, k) rank probabilities for magnitudes M."""
    d = M.shape[1]
    if not 0 < k < d:
        raise ValueError(f"top-k needs 0 < k < d (k={k}, d={d})")
    order, _, start, end = sorted_tie_structure(M)
    size = (end - start + 1).astype(np.float64)
    p_sorted = np.clip(k - start, 0, end - start + 1) / size
    r = np.arange(k)
    pi_sorted = ((start[:, :, None] <= r) & (r <= end[:, :, None])) / size[:, :, None]
    P = np.empty_like(p_sorted)
    np.put_along_axis(P, order, p_sorted, axis=1)
    Pi = np.empty_like(pi_sorted)
    np.put_along_axis(Pi, order[:, :, None], pi_sorted, axis=1)
    return P, Pi


def expected_topk(A: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """Expected FA, SA, RA, SRA, SA0, SRA0 for every pair of rows within each group.

    ``A`` has shape (n, m, d): n groups (instances) of m vectors (methods). Returns arrays of
    shape (n, m, m). Non-finite values must be masked by the caller (they are treated as 0).
    """
    n, m, d = A.shape
    Af = np.where(np.isfinite(A), A, 0.0)
    P, Pi = inclusion_probabilities(np.abs(Af).reshape(n * m, d), k)
    P = P.reshape(n, m, d)
    Pi = Pi.reshape(n, m, d, k)
    sgn = np.sign(Af)
    out = {"fa": np.einsum("nid,njd->nij", P, P) / k}
    sa = {}
    sra = {}
    for v in (-1.0, 0.0, 1.0):
        mask = (sgn == v).astype(np.float64)
        Q = P * mask
        sa[v] = np.einsum("nid,njd->nij", Q, Q)
        R = (Pi * mask[..., None]).reshape(n, m, d * k)
        sra[v] = np.einsum("nix,njx->nij", R, R)
    out["sa"] = (sa[-1.0] + sa[0.0] + sa[1.0]) / k
    out["sa0"] = (sa[-1.0] + sa[1.0]) / k
    Pr = Pi.reshape(n, m, d * k)
    out["ra"] = np.einsum("nix,njx->nij", Pr, Pr) / k
    out["sra"] = (sra[-1.0] + sra[0.0] + sra[1.0]) / k
    out["sra0"] = (sra[-1.0] + sra[1.0]) / k
    return out
