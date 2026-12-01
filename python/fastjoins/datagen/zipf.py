import numpy as np
from typing import Tuple

# ==========================================================================
# Bounded Zipf over exactly n keys
# ==========================================================================
# P(key = k) = (k + 1)^(-z) / H(n, z)   for k = 0 .. n-1
#
# z = 0 is uniform. Unlike the old generator (numpy zipf, then clip to n-1),
# no probability mass piles up on the last key, so there is exactly one hot
# key (key 0) and the distribution is defined for any z >= 0, including z < 1.


def bounded_zipf_probabilities(n: int, z: float) -> np.ndarray:
    """Probability of each key 0..n-1 under a bounded Zipf with exponent z."""
    if n < 1:
        raise ValueError("Zipf domain must have at least one key")
    if z < 0:
        raise ValueError("Zipf exponent z must be >= 0")
    ranks = np.arange(1, n + 1, dtype=np.float64)
    weights = ranks ** (-z)
    return weights / weights.sum()


def sample_bounded_zipf(rng: np.random.Generator, n: int, z: float, size: int) -> np.ndarray:
    """Draws `size` keys from 0..n-1 with replacement."""
    if z == 0:
        return rng.integers(0, n, size=size, dtype=np.int64)
    p = bounded_zipf_probabilities(n, z)
    return rng.choice(n, size=size, p=p).astype(np.int64)


def capped_zipf_degrees(rng: np.random.Generator, n: int, z: float, total: int, cap: int) -> Tuple[np.ndarray, int]:
    """
    How many rows each key gets (sums to `total`), with no key above `cap`.
    Used by the density knob: key b can pair with at most `cap` distinct
    values in the other column. Overflow is redistributed to keys below the
    cap, in proportion to their Zipf weight. Returns (degrees, rows_moved).
    """
    if total > n * cap:
        raise ValueError(f"cannot place {total} distinct pairs in a {n} x {cap} matrix (density > 1)")
    p = bounded_zipf_probabilities(n, z)
    degrees = rng.multinomial(total, p).astype(np.int64)

    rows_moved = 0
    while True:
        over = degrees > cap
        if not over.any():
            break
        excess = int((degrees[over] - cap).sum())
        rows_moved += excess
        degrees[over] = cap
        room = degrees < cap
        weights = np.where(room, p, 0.0)
        weights = weights / weights.sum()
        degrees += rng.multinomial(excess, weights).astype(np.int64)
    return degrees, rows_moved


# ==========================================================================
# Measured skew: maximum-likelihood fit of z
# ==========================================================================
def fit_bounded_zipf(counts: np.ndarray, n: int) -> float:
    """
    Fits z to observed key counts by maximum likelihood, assuming the most
    frequent key has rank 1, the next rank 2, and so on. Keys that never
    appear still count towards the domain n.
    """
    counts = np.sort(np.asarray(counts, dtype=np.float64))[::-1]
    if counts.sum() == 0 or n <= 1:
        return 0.0
    full = np.zeros(n)
    full[:len(counts)] = counts[:n]
    log_ranks = np.log(np.arange(1, n + 1, dtype=np.float64))
    total = full.sum()
    weighted_log_rank = float((full * log_ranks).sum())

    def neg_log_likelihood(z: float) -> float:
        log_h = np.log(np.exp(-z * log_ranks).sum())
        return z * weighted_log_rank + total * log_h

    # --- Golden-section search on z in [0, 6] ---
    lo, hi = 0.0, 6.0
    ratio = (np.sqrt(5) - 1) / 2
    a = hi - ratio * (hi - lo)
    b = lo + ratio * (hi - lo)
    fa, fb = neg_log_likelihood(a), neg_log_likelihood(b)
    for _ in range(80):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - ratio * (hi - lo)
            fa = neg_log_likelihood(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + ratio * (hi - lo)
            fb = neg_log_likelihood(b)
    return float((lo + hi) / 2)
