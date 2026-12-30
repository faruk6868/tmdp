"""Heterogeneity and control measures. All divergences are in bits.

Every function takes `assignments` (client id -> row positions), so partitions from TMDP, from
tmdp.baselines or from any other tool can be measured in the same way.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np
import pandas as pd

from .partitioner import PartitionResult

Assignments = Mapping[int, np.ndarray]


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x / np.maximum(x.sum(axis=-1, keepdims=True), 1e-300)


def kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """KL(p || q) along the last axis. Infinite where q is zero and p is not."""
    p, q = np.broadcast_arrays(_normalise(p), _normalise(q))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p > 0, p * np.log2(p / q), 0.0).sum(axis=-1)


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence along the last axis: 0 if equal, 1 if disjoint."""
    p, q = _normalise(p), _normalise(q)
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


def client_histograms(assignments: Assignments, codes: np.ndarray, n_levels: int) -> np.ndarray:
    """(K, n_levels) sample counts, with clients in sorted id order."""
    codes = np.asarray(codes)
    return np.stack([np.bincount(codes[assignments[k]], minlength=n_levels)
                     for k in sorted(assignments)])


def mean_pairwise_jsd(histograms: np.ndarray, weighted: bool = False) -> float:
    """Mean JSD over all pairs of non-empty clients.

    With `weighted`, each pair counts in proportion to the product of its client sizes.
    """
    h = np.asarray(histograms, dtype=float)
    h = h[h.sum(axis=1) > 0]
    if len(h) < 2:
        return 0.0
    first, second = np.triu_indices(len(h), k=1)
    divergence = np.concatenate([jensen_shannon(h[i], h[i + 1:]) for i in range(len(h) - 1)])
    if not weighted:
        return float(divergence.mean())
    size = h.sum(axis=1)
    return float(np.average(divergence, weights=size[first] * size[second]))


def generalised_jsd(histograms: np.ndarray) -> float:
    """Size-weighted mean KL divergence of the clients from the pooled distribution."""
    h = np.asarray(histograms, dtype=float)
    h = h[h.sum(axis=1) > 0]
    return float(np.average(kl_divergence(h, h.sum(axis=0)), weights=h.sum(axis=1)))


def heterogeneity(
    assignments: Assignments, codes: np.ndarray, names: Sequence[str] | None = None
) -> pd.DataFrame:
    """JSD, JSD_w and GJSD of every dimension. `codes` is the (N, D) table of integer levels."""
    codes = np.asarray(codes)
    if codes.ndim == 1:
        codes = codes[:, None]
    names = list(names) if names is not None else [f"dim_{d}" for d in range(codes.shape[1])]
    rows = []
    for d, name in enumerate(names):
        h = client_histograms(assignments, codes[:, d], int(codes[:, d].max()) + 1)
        rows.append({"dimension": name, "jsd": mean_pairwise_jsd(h),
                     "jsd_w": mean_pairwise_jsd(h, weighted=True), "gjsd": generalised_jsd(h)})
    return pd.DataFrame(rows).set_index("dimension")


def dimension_marginals(joint: np.ndarray, cell_shape: Sequence[int], dim: int) -> np.ndarray:
    """(K, V_dim) client mass on each level of one dimension, from a (K, M) allocation."""
    table = np.asarray(joint).reshape((len(joint), *cell_shape))
    return table.sum(axis=tuple(1 + d for d in range(len(cell_shape)) if d != dim))


def control_report(result: PartitionResult) -> pd.DataFrame:
    """Requested, projected and realised JSD of every dimension, with the change at each stage.

    projection_change  = projected - requested  (feasibility correction, Stage 3)
    realisation_change = realised - projected   (discrete assignment, Stage 4)
    control_error      = realised - requested   (negative: the request was not reached)
    """
    rows = []
    for d, name in enumerate(result.dim_names):
        requested, projected, realised = (
            mean_pairwise_jsd(dimension_marginals(joint, result.cell_shape, d))
            for joint in (result.requested_joint, result.projected_joint, result.realised_joint))
        rows.append({"dimension": name, "requested": requested, "projected": projected,
                     "realised": realised, "projection_change": projected - requested,
                     "realisation_change": realised - projected,
                     "control_error": realised - requested})
    return pd.DataFrame(rows).set_index("dimension")


def _client_joints(assignments: Assignments, codes: np.ndarray):
    codes = np.asarray(codes)
    shape = tuple(int(c) + 1 for c in codes.max(axis=0))
    cells = np.ravel_multi_index(codes.T, shape)
    n_cells = int(np.prod(shape))
    h = client_histograms(assignments, cells, n_cells).astype(float)
    return h[h.sum(axis=1) > 0], np.bincount(cells, minlength=n_cells) / len(cells), shape


def interaction_distortion(
    assignments: Assignments, codes: np.ndarray, tol: float = 1e-12, max_iter: int = 2000
) -> float:
    """Size-weighted KL divergence of each client joint from the pooled joint rescaled to that
    client's own marginals. Zero means that the client keeps the pooled interactions."""
    h, pooled, shape = _client_joints(assignments, codes)
    k, n_dims = len(h), len(shape)
    joint = _normalise(h).reshape((k, *shape))
    others = [tuple(1 + e for e in range(n_dims) if e != d) for d in range(n_dims)]
    margins = [joint.sum(axis=ax, keepdims=True) for ax in others]
    reference = np.broadcast_to(pooled.reshape(shape), joint.shape).copy()
    for _ in range(max_iter):
        for ax, margin in zip(others, margins):
            current = reference.sum(axis=ax, keepdims=True)
            reference *= np.divide(margin, current, out=np.zeros_like(margin), where=current > 0)
        error = max(np.abs(reference.sum(axis=ax, keepdims=True) - margin).max()
                    for ax, margin in zip(others, margins))
        if error < tol:
            break
    divergence = kl_divergence(joint.reshape(k, -1), reference.reshape(k, -1))
    return float(np.average(divergence, weights=h.sum(axis=1)))


def cramers_v(table: np.ndarray) -> float:
    """Cramér's V of a two-way table. NaN if fewer than two levels are present on either side."""
    table = np.asarray(table, dtype=float)
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    smallest = min(table.shape) - 1
    if smallest < 1:
        return float("nan")
    table = table / table.sum()
    expected = np.outer(table.sum(axis=1), table.sum(axis=0))
    return float(np.sqrt(((table - expected) ** 2 / expected).sum() / smallest))


def delta_v(assignments: Assignments, codes: np.ndarray) -> float:
    """Size-weighted |client V - pooled V|, averaged over all pairs of dimensions."""
    h, pooled, shape = _client_joints(assignments, codes)
    size = h.sum(axis=1)
    joint = h.reshape((len(h), *shape))
    pooled = pooled.reshape(shape)
    values = []
    for i, j in combinations(range(len(shape)), 2):
        rest = tuple(d for d in range(len(shape)) if d not in (i, j))
        reference = cramers_v(pooled.sum(axis=rest))
        clients = np.array([cramers_v(t.sum(axis=rest)) for t in joint])
        ok = np.isfinite(clients)
        if np.isfinite(reference) and ok.any():
            values.append(np.average(np.abs(clients[ok] - reference), weights=size[ok]))
    return float(np.mean(values)) if values else float("nan")
