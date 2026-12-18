"""Bayes-optimal L1 decision rules (discrete-continuous posterior median, MAP, mean) over candidates.

Under L1 loss E[|a - a_hat| | x], the Bayes-optimal point estimator is the
50th percentile (median) of the posterior predictive distribution p(a | x):

    p(a | x) = sum_{k=0}^{K} p_k * Laplace(a | mu_k, s_k)

where k = 1..K are calibrated geometric lattice candidates (with small scale s_k)
and k = 0 is the continuous fallback distribution (for missing-candidate / noise-only
images, with wider scale s_0).

When p(a | x) is bimodal (e.g., a vs b, or a vs a*sqrt(3)), posterior mean lands in
the low-density valley between modes and incurs systematically worse MAE than
posterior median. When probability mass is split across nearby or 3+ modes
(e.g., clustered candidates or trimodal a/2 vs a vs b), posterior median pools
cumulative probability mass and strictly dominates top-1 MAP selection under MAE.
"""

from typing import Dict, Sequence, Tuple

import numpy as np


def laplace_cdf(x: np.ndarray, mu: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """CDF of Laplace(mu, scale) where density is (1/(2s)) exp(-|x-mu|/s)."""
    z = (x - mu) / np.maximum(scale, 1e-6)
    return np.where(z < 0.0, 0.5 * np.exp(np.clip(z, -60.0, 0.0)), 1.0 - 0.5 * np.exp(np.clip(-z, -60.0, 0.0)))


def posterior_quantile_laplace_mixture(
    probs: Sequence[float],
    mus: Sequence[float],
    scales: Sequence[float],
    q: float = 0.5,
    n_iter: int = 40,
) -> float:
    """Compute exact q-quantile of a finite Laplace mixture via monotonic bisection."""
    p = np.asarray(probs, dtype=np.float64)
    m = np.asarray(mus, dtype=np.float64)
    s = np.maximum(np.asarray(scales, dtype=np.float64), 1e-6)
    psum = float(p.sum())
    if psum <= 0.0 or len(p) == 0:
        return 3.85
    p = p / psum

    lo = float(np.min(m - 12.0 * s))
    hi = float(np.max(m + 12.0 * s))
    # Ensure bracket strictly contains q
    while float(np.sum(p * laplace_cdf(lo, m, s))) > q:
        lo -= 2.0
    while float(np.sum(p * laplace_cdf(hi, m, s))) < q:
        hi += 2.0

    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        cdf = float(np.sum(p * laplace_cdf(mid, m, s)))
        if cdf < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def posterior_discrete_median(probs: Sequence[float], mus: Sequence[float]) -> float:
    """Exact weighted median of discrete point masses (s_k -> 0 limit)."""
    p = np.asarray(probs, dtype=np.float64)
    m = np.asarray(mus, dtype=np.float64)
    psum = float(p.sum())
    if psum <= 0.0 or len(p) == 0:
        return 3.85
    p = p / psum
    order = np.argsort(m)
    m_s = m[order]
    cdf = np.cumsum(p[order])
    idx = int(np.searchsorted(cdf, 0.5))
    idx = min(idx, len(m_s) - 1)
    return float(m_s[idx])


def posterior_mean(probs: Sequence[float], mus: Sequence[float]) -> float:
    p = np.asarray(probs, dtype=np.float64)
    m = np.asarray(mus, dtype=np.float64)
    psum = float(p.sum())
    if psum <= 0.0 or len(p) == 0:
        return 3.85
    return float(np.sum((p / psum) * m))


def posterior_map(probs: Sequence[float], mus: Sequence[float]) -> float:
    p = np.asarray(probs, dtype=np.float64)
    m = np.asarray(mus, dtype=np.float64)
    if len(p) == 0:
        return 3.85
    return float(m[int(np.argmax(p))])


def posterior_clustered_map(
    probs: Sequence[float],
    mus: Sequence[float],
    cluster_radius: float = 0.04,
) -> float:
    """Mode-pooled MAP: sum probability mass within +-cluster_radius of each candidate."""
    p = np.asarray(probs, dtype=np.float64)
    m = np.asarray(mus, dtype=np.float64)
    if len(p) == 0:
        return 3.85
    p = p / max(float(p.sum()), 1e-12)
    diff = np.abs(m[:, None] - m[None, :])
    mass = (diff <= cluster_radius) @ p
    best = int(np.argmax(mass))
    # Weighted median within winning cluster
    in_c = diff[best] <= cluster_radius
    return posterior_discrete_median(p[in_c], m[in_c])


def expected_l1_risk(
    a_hat: float,
    probs: Sequence[float],
    mus: Sequence[float],
    scales: Sequence[float],
) -> float:
    """Analytical E[|a - a_hat|] under Laplace mixture sum_k p_k Laplace(mu_k, s_k)."""
    p = np.asarray(probs, dtype=np.float64)
    m = np.asarray(mus, dtype=np.float64)
    s = np.maximum(np.asarray(scales, dtype=np.float64), 1e-6)
    p = p / max(float(p.sum()), 1e-12)
    d = np.abs(a_hat - m)
    # For X ~ Laplace(mu, s), E[|X - t|] = |t - mu| + s * exp(-|t - mu| / s)
    comp_l1 = d + s * np.exp(-np.clip(d / s, 0.0, 60.0))
    return float(np.sum(p * comp_l1))


def cluster_candidates_to_modes(
    cand_a: Sequence[float],
    logits: Sequence[float],
    cluster_radius: float = 0.018,
    vote_alpha: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicate near-identical geometric candidates into unique physical length modes.

    Prevents arbitrary generator multiplicity (e.g. two tags yielding the same wrong
    length 5.79 A) from double-counting probability mass in listwise softmax.
    Within each cluster, mode logit = max(logit) + vote_alpha * log(size), and
    mode location is the softmax-weighted median of cluster members (selecting the
    highest-scoring member cleanly when logits differ).

    Returns `(mode_a, mode_logits, mode_sizes)`.
    """
    ca = np.asarray(cand_a, dtype=np.float64)
    lg = np.asarray(logits, dtype=np.float64)
    n = len(ca)
    if n == 0:
        return np.empty(0), np.empty(0), np.empty(0)

    # Greedy clustering anchored on highest-logit unassigned candidate (deterministic)
    order = np.argsort(-lg, kind="mergesort")
    used = np.zeros(n, dtype=bool)
    mode_a_list, mode_lg_list, mode_sz_list = [], [], []
    for anchor in order:
        if used[anchor]:
            continue
        members = [i for i in range(n) if (not used[i]) and abs(ca[i] - ca[anchor]) <= cluster_radius]
        for i in members:
            used[i] = True
        m_a = ca[members]
        m_lg = lg[members]
        max_lg = float(np.max(m_lg))
        # Softmax weights inside cluster to pick precise mode center
        ex = np.exp(np.clip(m_lg - max_lg, -30.0, 0.0))
        w = ex / (float(np.sum(ex)) + 1e-12)
        center = posterior_discrete_median(w, m_a)
        mode_lg = max_lg + float(vote_alpha) * float(np.log(len(members)))
        mode_a_list.append(center)
        mode_lg_list.append(mode_lg)
        mode_sz_list.append(len(members))

    return (
        np.asarray(mode_a_list, dtype=np.float64),
        np.asarray(mode_lg_list, dtype=np.float64),
        np.asarray(mode_sz_list, dtype=np.float64),
    )


def posterior_grid_l1_optimal(
    probs: Sequence[float],
    mus: Sequence[float],
    scales: Sequence[float],
    grid_step: float = 0.01,
) -> float:
    """Exact Bayes-optimal L1 estimator restricted to grid `grid_step * Z`.

    Since R(y) = E[|a - y|] is convex with global minimizer at the continuous
    posterior median m*, the exact minimizer on `grid_step * Z` must be one of
    the two adjacent grid points bracketing m*.
    """
    med = posterior_quantile_laplace_mixture(probs, mus, scales, q=0.5)
    g_lo = np.floor(med / grid_step) * grid_step
    g_hi = np.ceil(med / grid_step) * grid_step
    if abs(g_hi - g_lo) < 1e-12:
        return round(float(g_lo), 6)
    r_lo = expected_l1_risk(float(g_lo), probs, mus, scales)
    r_hi = expected_l1_risk(float(g_hi), probs, mus, scales)
    return round(float(g_lo if r_lo <= r_hi else g_hi), 6)


def summarize_posterior_decisions(
    probs: Sequence[float],
    mus: Sequence[float],
    scales: Sequence[float],
) -> Dict[str, float]:
    """Return MAP, clustered MAP, posterior mean, discrete median, continuous median, and IQR."""
    a_map = posterior_map(probs, mus)
    a_cmap = posterior_clustered_map(probs, mus, cluster_radius=0.04)
    a_mean = posterior_mean(probs, mus)
    a_dmed = posterior_discrete_median(probs, mus)
    a_cmed = posterior_quantile_laplace_mixture(probs, mus, scales, q=0.5)
    q25 = posterior_quantile_laplace_mixture(probs, mus, scales, q=0.25)
    q75 = posterior_quantile_laplace_mixture(probs, mus, scales, q=0.75)
    return {
        "map": a_map,
        "clustered_map": a_cmap,
        "mean": a_mean,
        "discrete_median": a_dmed,
        "posterior_median": a_cmed,
        "q25": q25,
        "q75": q75,
        "iqr": q75 - q25,
        "expected_l1_at_median": expected_l1_risk(a_cmed, probs, mus, scales),
        "expected_l1_at_mean": expected_l1_risk(a_mean, probs, mus, scales),
        "expected_l1_at_map": expected_l1_risk(a_map, probs, mus, scales),
    }


def _self_test() -> None:
    # Case 1: Bimodal a vs b (0.65 at 3.50, 0.35 at 5.50) -> median beats mean by 23%!
    d1 = summarize_posterior_decisions([0.65, 0.35], [3.50, 5.50], [0.01, 0.01])
    assert abs(d1["posterior_median"] - 3.50) < 0.02
    assert d1["expected_l1_at_median"] < d1["expected_l1_at_mean"] - 0.15

    # Case 2: Trimodal a/2 vs a vs b (0.35 at 2.50, 0.30 at 5.00, 0.35 at 5.40) -> median beats MAP AND mean!
    d2 = summarize_posterior_decisions([0.35, 0.30, 0.35], [2.50, 5.00, 5.40], [0.01, 0.01, 0.01])
    assert abs(d2["posterior_median"] - 5.00) < 0.05
    assert d2["expected_l1_at_median"] < d2["expected_l1_at_map"] - 0.50
    assert d2["expected_l1_at_median"] < d2["expected_l1_at_mean"] - 0.05

    # Case 3: Split-mode cluster (0.30 at 3.99, 0.30 at 4.01 vs 0.40 at 6.90) -> median beats raw MAP!
    d3 = summarize_posterior_decisions([0.30, 0.30, 0.40], [3.99, 4.01, 6.90], [0.01, 0.01, 0.01])
    assert abs(d3["posterior_median"] - 4.00) < 0.03
    assert abs(d3["map"] - 6.90) < 0.01
    assert d3["expected_l1_at_median"] < d3["expected_l1_at_map"] - 0.50
    print("posterior_median.py self-test PASSED:")
    print("  Bimodal a vs b:", {k: round(v, 4) for k, v in d1.items()})
    print("  Trimodal a/2,a,b:", {k: round(v, 4) for k, v in d2.items()})
    print("  Split-cluster vs rival:", {k: round(v, 4) for k, v in d3.items()})


if __name__ == "__main__":
    _self_test()
