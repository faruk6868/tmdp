"""Statistics for comparing partitioners across partition seeds."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def paired_variance_test(
    baseline: np.ndarray, reference: np.ndarray, n_permutations: int = 20_000, seed: int = 0
) -> tuple[float, float]:
    """Is an outcome more variable across seeds under one partitioner than under another?

    Both arrays hold one value per partition seed, in the same seed order. Each arm is centred on
    its median, so a difference in level does not affect the test. The two arms are then swapped
    at random within seeds and the statistic is |log variance ratio|.

    Returns the ratio Var(baseline) / Var(reference) and the two-sided p-value.
    """
    baseline, reference = np.asarray(baseline, float), np.asarray(reference, float)
    if baseline.shape != reference.shape or baseline.ndim != 1 or len(baseline) < 3:
        raise ValueError("both arms need one value for each of the same three or more seeds")
    if not (np.isfinite(baseline).all() and np.isfinite(reference).all()):
        raise ValueError("both arms must be finite")
    a, b = baseline - np.median(baseline), reference - np.median(reference)
    if a.var() == 0 or b.var() == 0:
        raise ValueError("the variance ratio is undefined for a constant arm")
    observed = np.log(a.var(ddof=1) / b.var(ddof=1))
    swap = np.random.default_rng(seed).random((n_permutations, len(a))) < 0.5
    with np.errstate(divide="ignore"):
        permuted = np.log(np.where(swap, b, a).var(axis=1, ddof=1)
                          / np.where(swap, a, b).var(axis=1, ddof=1))
    extreme = np.sum(np.abs(permuted) >= abs(observed) - 1e-12)
    return float(np.exp(observed)), float((1 + extreme) / (n_permutations + 1))


def holm(p_values: Sequence[float]) -> np.ndarray:
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1.0)
    return out


def match_concentration(
    skew: Callable[[float, int], float], target: float,
    alphas: Sequence[float], seeds: Sequence[int],
) -> float:
    """Concentration at which a partitioner reaches a given median skew.

    `skew(alpha, seed)` returns the realised skew of one partition. Its median over the seeds is
    measured on the grid `alphas` and interpolated on the log scale. Use seeds here that are not
    used in the comparison itself. Raises ValueError if the target lies outside the curve.
    """
    alphas = np.sort(np.asarray(alphas, dtype=float))
    curve = np.array([np.median([skew(float(a), int(s)) for s in seeds]) for a in alphas])
    if not curve.min() <= target <= curve.max():
        raise ValueError(f"target {target:.3f} is outside the reachable range "
                         f"{curve.min():.3f} to {curve.max():.3f}")
    order = np.argsort(curve)
    return float(np.exp(np.interp(target, curve[order], np.log(alphas[order]))))
