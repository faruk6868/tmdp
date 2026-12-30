"""Tilted Multi-Dimensional Dirichlet Partitioning (TMDP).

The partitioner turns a table of sample attributes into client index lists in five stages:

    Stage 0  map every attribute to discrete levels and count the joint cells, P(a)
    Stage 1  draw client shares w ~ Dir(alpha_q 1_K) and, for every dimension d and level v,
             client preferences theta_d(., v) ~ Dir(alpha_d K w)
    Stage 2  build the requested allocation
             G0(k, a) proportional to w_k P(a) prod_d (theta_d(k, a_d) / w_k) ** gamma_d
    Stage 3  project G0 onto the allocations with row sums w and column sums P (Sinkhorn / IPF)
    Stage 4  turn the projected allocation G* into sample indices

See docs/algorithm.md for the reasoning behind each stage.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_CATEGORICAL_LEVELS = 64
_SEED_FLOOR = 1e-12


@dataclass(frozen=True)
class DimensionSpec:
    """One heterogeneity dimension.

    column   column of the metadata table that holds the attribute.
    alpha    Dirichlet concentration, > 0. Small values concentrate each level on few clients.
    gamma    tilt strength in [0, 1]. 0 leaves the dimension untilted, 1 applies the sampled
             preference in full.
    n_bins   number of bins for a continuous column. None treats the column as categorical.
    binning  "quantile" or "uniform", used only when n_bins is set.
    """

    column: str
    alpha: float = 1.0
    gamma: float = 1.0
    n_bins: int | None = None
    binning: str = "quantile"

    def __post_init__(self) -> None:
        if not (self.alpha > 0 and math.isfinite(self.alpha)):
            raise ValueError(f"{self.column}: alpha must be positive and finite")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"{self.column}: gamma must be in [0, 1]")
        if self.n_bins is not None and self.n_bins < 2:
            raise ValueError(f"{self.column}: n_bins must be at least 2")
        if self.binning not in ("quantile", "uniform"):
            raise ValueError(f"{self.column}: binning must be 'quantile' or 'uniform'")


@dataclass(frozen=True)
class PartitionResult:
    """A partition together with every intermediate allocation.

    K is the number of clients, N the number of samples and M the number of joint cells.

    assignments         client id -> sorted row positions of the metadata table.
    codes               (N, D) level of every sample on every dimension.
    dim_names           dimension names, in the order they were given.
    dim_levels          per dimension, category labels or bin edges.
    cell_shape          number of levels per dimension. Cells are numbered in C order.
    global_joint        (M,) empirical joint distribution P.
    client_shares       (K,) intended client shares w.
    requested_joint     (K, M) requested allocation G0, scaled to total mass 1.
    projected_joint     (K, M) feasible allocation G*.
    realised_joint      (K, M) allocation of the returned assignment.
    sinkhorn_iterations and sinkhorn_residual describe the Stage 3 projection.
    """

    assignments: dict[int, np.ndarray]
    codes: np.ndarray
    dim_names: list[str]
    dim_levels: list[np.ndarray]
    cell_shape: tuple[int, ...]
    global_joint: np.ndarray
    client_shares: np.ndarray
    requested_joint: np.ndarray
    projected_joint: np.ndarray
    realised_joint: np.ndarray
    sinkhorn_iterations: int
    sinkhorn_residual: float

    @property
    def n_clients(self) -> int:
        return len(self.assignments)

    @property
    def client_sizes(self) -> np.ndarray:
        return np.array([len(self.assignments[k]) for k in range(self.n_clients)])

    def labels(self) -> np.ndarray:
        """Client id of every sample, in the row order of the metadata table."""
        out = np.full(len(self.codes), -1, dtype=np.int64)
        for k, rows in self.assignments.items():
            out[rows] = k
        return out


def sinkhorn_project(
    seed: np.ndarray,
    row_marginal: np.ndarray,
    col_marginal: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 50_000,
) -> tuple[np.ndarray, int, float]:
    """KL projection of a positive (K, M) matrix onto the allocations with the given marginals.

    Returns the projection, the number of iterations and the largest remaining marginal error.
    """
    seed = np.asarray(seed, dtype=float)
    row_marginal = np.asarray(row_marginal, dtype=float)
    col_marginal = np.asarray(col_marginal, dtype=float)
    if seed.ndim != 2 or seed.shape != (len(row_marginal), len(col_marginal)):
        raise ValueError("seed must have shape (len(row_marginal), len(col_marginal))")
    if not np.all(seed > 0):
        raise ValueError("seed must be strictly positive")
    if not (math.isclose(row_marginal.sum(), 1.0, rel_tol=1e-9)
            and math.isclose(col_marginal.sum(), 1.0, rel_tol=1e-9)):
        raise ValueError("both marginals must sum to 1")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")

    g = seed.copy()
    error, iteration = np.inf, 0
    for iteration in range(1, max_iter + 1):  # noqa: B007
        g *= (row_marginal / g.sum(axis=1))[:, None]
        g *= (col_marginal / g.sum(axis=0))[None, :]
        error = max(np.abs(g.sum(axis=1) - row_marginal).max(),
                    np.abs(g.sum(axis=0) - col_marginal).max())
        if error < tol:
            break
    return g, iteration, float(error)


def sample_dirichlet(rng: np.random.Generator, concentration: np.ndarray) -> np.ndarray:
    """Dirichlet draw that stays valid for very small concentrations.

    When every gamma variate underflows to zero, the draw is replaced by its limit: all mass on
    one entry, chosen with probability proportional to the concentration.
    """
    sample = rng.gamma(shape=np.maximum(concentration, 1e-12))
    total = sample.sum()
    if not np.isfinite(total) or total <= 0:
        out = np.zeros_like(concentration)
        out[rng.choice(len(concentration), p=concentration / concentration.sum())] = 1.0
        return out
    return sample / total


class TMDPPartitioner:
    """Partition a metadata table over several controlled dimensions.

    dimensions      one DimensionSpec per controlled attribute.
    n_clients       number of clients K.
    quantity_alpha  Dirichlet concentration of the client shares. numpy.inf gives equal shares.
    unit_column     optional column whose groups must stay on one client (a machine, a patient,
                    a flight). None allocates every row on its own.
    seed            partition seed. The same input, seed and NumPy version give the same partition.
    """

    def __init__(
        self,
        dimensions: Sequence[DimensionSpec],
        n_clients: int,
        quantity_alpha: float = np.inf,
        unit_column: str | None = None,
        seed: int | None = None,
        sinkhorn_tol: float = 1e-12,
        sinkhorn_max_iter: int = 50_000,
    ) -> None:
        self.dimensions = list(dimensions)
        if not self.dimensions:
            raise ValueError("at least one DimensionSpec is required")
        names = [d.column for d in self.dimensions]
        if len(set(names)) != len(names):
            raise ValueError("each column may appear in one DimensionSpec only")
        if n_clients < 2:
            raise ValueError("n_clients must be at least 2")
        if not quantity_alpha > 0:
            raise ValueError("quantity_alpha must be positive (numpy.inf for equal shares)")
        self.n_clients = int(n_clients)
        self.quantity_alpha = float(quantity_alpha)
        self.unit_column = unit_column
        self.seed = seed
        self.sinkhorn_tol = sinkhorn_tol
        self.sinkhorn_max_iter = sinkhorn_max_iter

    def fit(self, meta: pd.DataFrame) -> PartitionResult:
        """Partition the rows of `meta`. Row positions, not index labels, are returned."""
        self._validate(meta)
        rng = np.random.default_rng(self.seed)
        n, k = len(meta), self.n_clients

        # Stage 0: levels and joint cells
        codes, levels = self._discretise(meta)
        shape = tuple(int(c) + 1 for c in codes.max(axis=0))
        n_cells = math.prod(shape)
        cell_of = np.ravel_multi_index(codes.T, shape)
        counts = np.bincount(cell_of, minlength=n_cells)
        p = counts / n
        support = np.flatnonzero(counts)

        # Stage 1: client shares and level preferences
        if np.isinf(self.quantity_alpha):
            w = np.full(k, 1.0 / k)
        else:
            w = np.maximum(sample_dirichlet(rng, np.full(k, self.quantity_alpha)), 1e-9)
            w /= w.sum()
        # Drawn for every dimension, tilted or not, so that changing gamma keeps the draws fixed.
        preferences = [
            np.column_stack([sample_dirichlet(rng, spec.alpha * k * w) for _ in range(n_levels)])
            for spec, n_levels in zip(self.dimensions, shape)
        ]

        # Stage 2: tilted request on the populated cells
        independent = w[:, None] * p[support][None, :]
        request = independent
        support_codes = np.unravel_index(support, shape)
        for spec, theta, level in zip(self.dimensions, preferences, support_codes):
            if spec.gamma > 0:
                request = request * np.power(theta[:, level] / w[:, None], spec.gamma)
        request = np.maximum(request, _SEED_FLOOR * independent)

        # Stage 3: projection onto the feasible allocations
        projected, iterations, residual = sinkhorn_project(
            request, w, p[support], self.sinkhorn_tol, self.sinkhorn_max_iter)
        if residual >= self.sinkhorn_tol:
            warnings.warn(
                f"Sinkhorn stopped after {iterations} iterations with a marginal error of "
                f"{residual:.1e} (tolerance {self.sinkhorn_tol:.1e})", RuntimeWarning, stacklevel=2)
        requested_joint = np.zeros((k, n_cells))
        requested_joint[:, support] = request / request.sum()
        projected_joint = np.zeros((k, n_cells))
        projected_joint[:, support] = projected

        # Stage 4: discrete realisation
        if self.unit_column is None:
            assignments = _assign_samples(rng, cell_of, support, projected_joint, counts)
        else:
            assignments = _assign_units(
                rng, meta[self.unit_column], cell_of, projected_joint, w)
        realised_joint = np.stack(
            [np.bincount(cell_of[assignments[c]], minlength=n_cells) / n for c in range(k)])

        return PartitionResult(
            assignments=assignments, codes=codes, dim_names=[d.column for d in self.dimensions],
            dim_levels=levels, cell_shape=shape, global_joint=p, client_shares=w,
            requested_joint=requested_joint, projected_joint=projected_joint,
            realised_joint=realised_joint, sinkhorn_iterations=iterations,
            sinkhorn_residual=residual)

    def _validate(self, meta: pd.DataFrame) -> None:
        if len(meta) == 0:
            raise ValueError("meta has no rows")
        needed = [d.column for d in self.dimensions]
        if self.unit_column is not None:
            needed.append(self.unit_column)
        for column in needed:
            if column not in meta.columns:
                raise KeyError(f"meta has no column '{column}'")
            if meta[column].isna().any():
                raise ValueError(f"column '{column}' has missing values")

    def _discretise(self, meta: pd.DataFrame) -> tuple[np.ndarray, list[np.ndarray]]:
        codes = np.empty((len(meta), len(self.dimensions)), dtype=np.int64)
        levels: list[np.ndarray] = []
        for j, spec in enumerate(self.dimensions):
            column = meta[spec.column]
            if spec.n_bins is None:
                # Via an array, so that unused categories of a pandas Categorical are dropped.
                categorical = pd.Categorical(np.asarray(column))
                if len(categorical.categories) > MAX_CATEGORICAL_LEVELS:
                    raise ValueError(
                        f"'{spec.column}' has {len(categorical.categories)} distinct values. "
                        "Set n_bins if it is continuous")
                codes[:, j] = categorical.codes
                levels.append(np.asarray(categorical.categories))
                continue
            values = column.to_numpy(dtype=float)
            if spec.binning == "quantile":
                # Repeated quantiles are merged, so there can be fewer than n_bins levels.
                edges = np.unique(np.quantile(values, np.linspace(0, 1, spec.n_bins + 1)))
            else:
                edges = np.linspace(values.min(), values.max(), spec.n_bins + 1)
            codes[:, j] = np.clip(np.digitize(values, edges[1:-1]), 0, max(len(edges) - 2, 0))
            levels.append(edges)
        return codes, levels


def _assign_samples(rng, cell_of, support, projected, counts) -> dict[int, np.ndarray]:
    """Split the samples of every cell with one multinomial draw."""
    k = projected.shape[0]
    buckets: list[list[np.ndarray]] = [[] for _ in range(k)]
    order = np.argsort(cell_of, kind="stable")
    starts = np.searchsorted(cell_of[order], support)
    for start, cell in zip(starts, support):
        rows = rng.permutation(order[start:start + counts[cell]])
        probabilities = projected[:, cell] / projected[:, cell].sum()
        split = rng.multinomial(counts[cell], probabilities)
        for c, part in enumerate(np.split(rows, np.cumsum(split)[:-1])):
            buckets[c].append(part)
    return {c: np.sort(np.concatenate(parts)) for c, parts in enumerate(buckets)}


def _assign_units(rng, units: pd.Series, cell_of, projected, w) -> dict[int, np.ndarray]:
    """Greedy assignment of whole units, largest first.

    A unit goes to the client with the best score: samples that meet unmet cell demand, minus
    samples beyond that demand, minus samples beyond the client's intended size.
    """
    k, n_cells = projected.shape
    n = len(units)
    unit_of, _ = pd.factorize(units, sort=True)
    n_units = unit_of.max() + 1
    unit_cells = np.zeros((n_units, n_cells))
    np.add.at(unit_cells, (unit_of, cell_of), 1.0)
    unit_sizes = unit_cells.sum(axis=1)

    demand = projected * n
    capacity = w * n
    filled = np.zeros((k, n_cells))
    sizes = np.zeros(k)
    owner = np.empty(n_units, dtype=np.int64)
    for u in np.argsort(-unit_sizes + rng.uniform(0, 0.5, n_units)):
        remaining = np.maximum(demand - filled, 0.0)
        met = np.minimum(unit_cells[u], remaining).sum(axis=1)
        excess = np.maximum(unit_cells[u] - remaining, 0.0).sum(axis=1)
        oversize = np.maximum(sizes + unit_sizes[u] - capacity, 0.0)
        tie_break = 1e-6 * (capacity - sizes) / max(capacity.max(), 1.0)
        best = int(np.argmax(met - excess - oversize + tie_break))
        owner[u] = best
        filled[best] += unit_cells[u]
        sizes[best] += unit_sizes[u]
    client_of = owner[unit_of]
    return {c: np.flatnonzero(client_of == c) for c in range(k)}
