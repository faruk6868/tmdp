"""Comparison partitioners.

per_class_dirichlet  Dirichlet draw over clients for every level of one dimension.
redraw_dirichlet     the same, redrawn until every client holds a minimum number of samples, as in
                     NIID-Bench (Q. Li et al., 2022).
joint_qp             joint quadratic programme and random walk of Xue et al. (2021). Needs the
                     optional dependencies: pip install "tmdp[qp]".

All of them return client id -> sorted row positions, the same format as
PartitionResult.assignments.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence

import numpy as np


def per_class_dirichlet(
    codes: np.ndarray, n_clients: int, alpha: float, seed: int
) -> dict[int, np.ndarray]:
    """Split every level of `codes` (N integer levels of one dimension) with p ~ Dir(alpha 1_K)."""
    codes = np.asarray(codes)
    rng = np.random.default_rng(seed)
    buckets: list[list[np.ndarray]] = [[] for _ in range(n_clients)]
    for level in range(int(codes.max()) + 1):
        rows = np.flatnonzero(codes == level)
        if len(rows) == 0:
            continue
        shares = rng.dirichlet(np.full(n_clients, alpha))
        split = rng.multinomial(len(rows), shares)
        for c, part in enumerate(np.split(rng.permutation(rows), np.cumsum(split)[:-1])):
            buckets[c].append(part)
    return {c: np.sort(np.concatenate(parts)) for c, parts in enumerate(buckets)}


def redraw_dirichlet(
    codes: np.ndarray, n_clients: int, alpha: float, seed: int,
    min_size: int = 10, max_draws: int = 100_000,
) -> tuple[dict[int, np.ndarray], int]:
    """Repeat per_class_dirichlet until every client holds `min_size` samples.

    Returns the partition and the number of draws. Strong skew over few levels can take
    thousands of draws.
    """
    for draw in range(max_draws):
        parts = per_class_dirichlet(codes, n_clients, alpha, seed + draw * 1_000_003)
        if min(len(p) for p in parts.values()) >= min_size:
            return parts, draw + 1
    raise RuntimeError(f"no draw gave every client {min_size} samples within {max_draws} draws")


def joint_qp(
    codes: np.ndarray, active: Sequence[int], n_clients: int, theta: float, seed: int,
    mu: float = 1.0, burn_in: int = 100_000, walk_steps: int = 500_000, step_bound: float = 0.002,
) -> dict[int, np.ndarray]:
    """Joint optimisation approach of Xue, Klabjan and Luo (2021, arXiv:2108.07433).

    codes    (N, D) integer levels.
    active   indices of the dimensions that enter the objective.
    theta    symmetric Dirichlet concentration of the per-client target distributions.
    mu       symmetric Dirichlet concentration of the client sizes. The paper uses 1.

    Client sizes and targets are drawn, the quadratic programme of Eq. (2) is solved with
    Clarabel, and Algorithm 3 then perturbs the solution. The paper leaves two points open:
    `step_bound` is read in samples, and the continuous solution is rounded by largest
    remainders before samples are handed out at random within each configuration.
    """
    codes = np.asarray(codes, dtype=np.int64)
    active = list(active)
    if not active:
        raise ValueError("at least one active dimension is required")
    n = len(codes)
    shares = np.random.default_rng([seed, 2021, 99]).dirichlet(np.full(n_clients, mu))
    levels = [int(codes[:, d].max()) + 1 for d in active]
    targets = [
        np.random.default_rng([seed, 2021, d]).dirichlet(np.full(v, theta), n_clients)
        for d, v in zip(active, levels)]
    configurations, config_of, counts = np.unique(
        codes[:, active], axis=0, return_inverse=True, return_counts=True)
    config_of = config_of.ravel()

    allocation = _solve_qp(shares, targets, configurations, counts, levels)
    offsets = np.cumsum([0, *levels[:-1]])
    goal = np.concatenate([t * shares[:, None] * n for t in targets], axis=1)
    walk_seed = zlib.crc32(repr((seed, tuple(active), theta, mu)).encode())
    allocation = _compiled_walk()(
        np.ascontiguousarray(allocation), configurations + offsets, goal,
        burn_in, walk_steps, step_bound, walk_seed)

    split = _largest_remainder(np.maximum(allocation, 0.0), counts)
    rng = np.random.default_rng([seed, 2021, 7])
    order = np.argsort(config_of, kind="stable")
    owner = np.empty(n, dtype=np.int64)
    start = 0
    for u, count in enumerate(counts):
        owner[rng.permutation(order[start:start + count])] = np.repeat(
            np.arange(n_clients), split[:, u])
        start += count
    return {c: np.flatnonzero(owner == c) for c in range(n_clients)}


def _solve_qp(shares, targets, configurations, counts, levels) -> np.ndarray:
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise ImportError('joint_qp needs cvxpy: pip install "tmdp[qp]"') from exc
    n = counts.sum()
    x = cp.Variable((len(shares), len(counts)), nonneg=True)
    loss = sum(
        cp.sum_squares(x @ np.eye(v)[configurations[:, i]] - target * shares[:, None])
        for i, (v, target) in enumerate(zip(levels, targets)))
    problem = cp.Problem(
        cp.Minimize(loss), [cp.sum(x, axis=1) == shares, cp.sum(x, axis=0) == counts / n])
    problem.solve(solver=cp.CLARABEL)
    if x.value is None:
        raise RuntimeError(f"the quadratic programme failed: {problem.status}")
    residual = max(np.abs(x.value.sum(axis=1) - shares).max(),
                   np.abs(x.value.sum(axis=0) - counts / n).max(), -x.value.min())
    if residual > 1e-6:
        raise RuntimeError(f"the quadratic programme left a constraint error of {residual:.1e}")
    return x.value * n


def _largest_remainder(allocation: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Round every column to integers that sum to `counts`."""
    # Rescaling guards against a column that exceeds its count by solver error.
    allocation = allocation * (counts / allocation.sum(axis=0))
    split = np.floor(allocation).astype(np.int64)
    missing = counts - split.sum(axis=0)
    order = np.argsort(-(allocation - split), axis=0, kind="stable")
    for u, m in enumerate(missing):
        split[order[:m, u], u] += 1
    return split


def _walk(a, level_of, goal, burn_in, steps, bound, seed):
    """Algorithm 3: random exchanges that keep all marginals, keeping the best visited solution."""
    np.random.seed(seed)
    n_clients, n_configs = a.shape
    n_dims = level_of.shape[1]
    current = np.zeros(goal.shape)
    for t in range(n_clients):
        for u in range(n_configs):
            for d in range(n_dims):
                current[t, level_of[u, d]] += a[t, u]
    loss = ((current - goal) ** 2).sum()
    best, best_loss = a.copy(), np.inf
    for it in range(burn_in + steps):
        i, j = np.random.randint(n_clients), np.random.randint(n_configs)
        k, m = np.random.randint(n_clients), np.random.randint(n_configs)
        if i != k and j != m:
            eps = np.random.uniform(0.0, min(a[i, j], a[k, m], bound))
            before = ((current[i] - goal[i]) ** 2).sum() + ((current[k] - goal[k]) ** 2).sum()
            a[i, j] -= eps
            a[k, m] -= eps
            a[i, m] += eps
            a[k, j] += eps
            for d in range(n_dims):
                current[i, level_of[j, d]] -= eps
                current[k, level_of[m, d]] -= eps
                current[i, level_of[m, d]] += eps
                current[k, level_of[j, d]] += eps
            after = ((current[i] - goal[i]) ** 2).sum() + ((current[k] - goal[k]) ** 2).sum()
            loss += after - before
        if it >= burn_in and loss < best_loss:
            best[:, :] = a
            best_loss = loss
    return best


_WALK = None


def _compiled_walk():
    global _WALK
    if _WALK is None:
        try:
            from numba import njit
        except ImportError as exc:
            raise ImportError('joint_qp needs numba: pip install "tmdp[qp]"') from exc
        _WALK = njit(_walk)
    return _WALK
