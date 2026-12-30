import numpy as np
import pandas as pd
import pytest

from tmdp import DimensionSpec, TMDPPartitioner, control_report, heterogeneity
from tmdp.data.synthetic import make_attributes
from tmdp.metrics import dimension_marginals, kl_divergence
from tmdp.partitioner import sample_dirichlet, sinkhorn_project

COLUMNS = ["condition", "pattern", "stage"]


def specs(alpha=0.5, gamma=1.0, active=COLUMNS):
    return [DimensionSpec(c, alpha, gamma if c in active else 0.0) for c in COLUMNS]


def fit(meta, seed=0, k=8, **kwargs):
    dimensions = kwargs.pop("dimensions", specs())
    kwargs.setdefault("quantity_alpha", 5.0)
    return TMDPPartitioner(dimensions, k, seed=seed, **kwargs).fit(meta)


def random_problem(rng, k=4, m=6):
    return rng.random((k, m)) + 0.05, rng.dirichlet(np.ones(k) * 3), rng.dirichlet(np.ones(m) * 3)


# Whole partition


@pytest.mark.parametrize("seed", range(5))
def test_every_row_is_assigned_exactly_once(attributes, seed):
    result = fit(attributes, seed)
    rows = np.concatenate([result.assignments[k] for k in range(8)])
    assert np.array_equal(np.sort(rows), np.arange(len(attributes)))
    assert result.client_sizes.sum() == len(attributes)
    assert np.array_equal(np.bincount(result.labels(), minlength=8), result.client_sizes)


def test_same_seed_repeats_and_other_seed_differs(attributes):
    first, second, other = fit(attributes, 1), fit(attributes, 1), fit(attributes, 2)
    assert np.array_equal(first.labels(), second.labels())
    assert not np.array_equal(first.labels(), other.labels())


def test_row_positions_are_returned_for_any_index(attributes):
    shifted = attributes.set_axis(np.arange(len(attributes))[::-1] + 500)
    assert np.array_equal(fit(shifted).labels(), fit(attributes).labels())


# Stage 0


def test_joint_cells_match_a_direct_count(attributes):
    result = fit(attributes)
    direct = attributes.groupby(COLUMNS).size() / len(attributes)
    table = result.global_joint.reshape(result.cell_shape)
    for cell, share in direct.items():
        assert table[cell] == pytest.approx(share)
    assert result.global_joint.sum() == pytest.approx(1.0)


def test_continuous_columns_are_binned():
    x = np.random.default_rng(0).normal(size=4_000)
    meta = pd.DataFrame({"x": x})
    quantile = fit(meta, dimensions=[DimensionSpec("x", n_bins=4)])
    assert np.allclose(np.bincount(quantile.codes[:, 0]), 1_000, atol=1)
    uniform = fit(meta, dimensions=[DimensionSpec("x", n_bins=4, binning="uniform")])
    assert np.allclose(np.diff(uniform.dim_levels[0]), np.ptp(x) / 4)


# Stage 1


def test_equal_client_shares(attributes):
    result = fit(attributes, quantity_alpha=np.inf)
    assert np.allclose(result.client_shares, 1 / 8)


def test_preference_draws_have_the_dirichlet_moments():
    w = np.array([0.1, 0.2, 0.3, 0.4])
    concentration = 2.0 * 4 * w
    rng = np.random.default_rng(0)
    draws = np.array([sample_dirichlet(rng, concentration) for _ in range(20_000)])
    variance = w * (1 - w) / (concentration.sum() + 1)
    assert np.allclose(draws.mean(axis=0), w, atol=0.005)
    assert np.allclose(draws.var(axis=0), variance, rtol=0.05)


def test_tiny_concentration_gives_a_valid_draw():
    rng = np.random.default_rng(0)
    for _ in range(200):
        assert sample_dirichlet(rng, np.full(10, 1e-6)).sum() == pytest.approx(1.0)


# Stage 2


def test_zero_gamma_requests_no_skew(attributes):
    result = fit(attributes, dimensions=specs(gamma=0.0))
    neutral = np.outer(result.client_shares, result.global_joint)
    assert np.allclose(result.requested_joint, neutral, atol=1e-15)
    assert np.allclose(result.projected_joint, neutral, atol=1e-12)


def test_full_tilt_of_one_dimension_sets_its_level_shares(attributes):
    # With one tilted dimension the level shares are the sampled preferences, so every level of
    # the request keeps its pooled mass.
    result = fit(attributes, dimensions=specs(active=["pattern"]))
    requested = dimension_marginals(result.requested_joint, result.cell_shape, 1)
    pooled = np.bincount(result.codes[:, 1]) / len(attributes)
    assert np.allclose(requested.sum(axis=0), pooled, atol=1e-6)


def test_gamma_scales_the_requested_skew(attributes):
    skew = [control_report(fit(attributes, 3, dimensions=specs(gamma=g))).requested.to_numpy()
            for g in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert (np.diff(skew, axis=0) > 0).all()


# Stage 3


@pytest.mark.parametrize("seed", range(5))
def test_projection_meets_both_marginals(attributes, seed):
    result = fit(attributes, seed)
    assert np.allclose(result.projected_joint.sum(axis=1), result.client_shares, atol=1e-11)
    assert np.allclose(result.projected_joint.sum(axis=0), result.global_joint, atol=1e-11)


def test_projection_satisfies_the_pythagorean_identity():
    rng = np.random.default_rng(0)
    seed_matrix, row, col = random_problem(rng)
    seed_matrix /= seed_matrix.sum()
    projection, _, _ = sinkhorn_project(seed_matrix, row, col)
    for _ in range(20):
        other, _, _ = sinkhorn_project(rng.random(seed_matrix.shape) + 0.05, row, col)
        left = kl_divergence(other.ravel(), seed_matrix.ravel())
        right = (kl_divergence(other.ravel(), projection.ravel())
                 + kl_divergence(projection.ravel(), seed_matrix.ravel()))
        assert left == pytest.approx(right, abs=1e-10)


def test_projection_keeps_odds_ratios_and_feasible_input():
    seed_matrix, row, col = random_problem(np.random.default_rng(1))
    projection, _, _ = sinkhorn_project(seed_matrix, row, col)

    def odds(g):
        return g[0, 0] * g[1, 1] / (g[0, 1] * g[1, 0])

    assert odds(projection) == pytest.approx(odds(seed_matrix))
    again, iterations, _ = sinkhorn_project(projection, row, col)
    assert np.allclose(again, projection, atol=1e-11) and iterations <= 2


def test_unfinished_projection_is_reported(attributes):
    with pytest.warns(RuntimeWarning, match="Sinkhorn"):
        fit(attributes, sinkhorn_max_iter=1)


# Stage 4


def test_realisation_is_unbiased(attributes):
    # Fixed projected allocation, many multinomial realisations.
    from tmdp.partitioner import _assign_samples

    result = fit(attributes)
    cell_of = np.ravel_multi_index(result.codes.T, result.cell_shape)
    counts = np.bincount(cell_of, minlength=len(result.global_joint))
    support = np.flatnonzero(counts)
    rng = np.random.default_rng(0)
    total = np.zeros_like(result.projected_joint)
    runs = 300
    for _ in range(runs):
        parts = _assign_samples(rng, cell_of, support, result.projected_joint, counts)
        total += np.stack([np.bincount(cell_of[p], minlength=len(counts)) for p in parts.values()])
    share = result.projected_joint[:, support] / result.global_joint[support]
    error = np.sqrt(counts[support] * share * (1 - share) / runs)
    z = (total[:, support] / runs - counts[support] * share) / np.maximum(error, 1e-9)
    assert np.abs(z[share > 1e-3]).max() < 5


def test_units_stay_on_one_client(attributes):
    meta = attributes.assign(unit=np.arange(len(attributes)) // 25)
    result = fit(meta, unit_column="unit")
    assert pd.Series(result.labels()).groupby(meta["unit"]).nunique().eq(1).all()
    assert result.client_sizes.sum() == len(meta)


# Control


def test_only_the_tilted_dimension_becomes_skewed():
    meta = make_attributes(20_000, dependence=0.0)
    values = np.mean([heterogeneity(r.assignments, r.codes).jsd.to_numpy() for r in (
        fit(meta, s, dimensions=specs(0.3, active=["pattern"])) for s in range(5))], axis=0)
    assert values[1] > 0.1
    assert max(values[0], values[2]) < 0.01


def test_smaller_alpha_gives_more_skew(attributes):
    skew = [np.mean([control_report(fit(attributes, s, dimensions=specs(a))).realised.mean()
                     for s in range(10)]) for a in (0.1, 1.0, 10.0)]
    assert skew[0] > skew[1] > skew[2]


# Input checks


@pytest.mark.parametrize("kwargs", [
    {"alpha": 0}, {"alpha": np.inf}, {"gamma": 1.5}, {"gamma": -0.1}, {"n_bins": 1},
    {"binning": "log"}])
def test_invalid_dimension_is_rejected(kwargs):
    with pytest.raises(ValueError):
        DimensionSpec("x", **kwargs)


def test_invalid_partitioner_arguments_are_rejected():
    spec = DimensionSpec("condition")
    for arguments in ([[], 5], [[spec, spec], 5], [[spec], 1], [[spec], 5, 0.0]):
        with pytest.raises(ValueError):
            TMDPPartitioner(*arguments)


def test_bad_metadata_is_rejected(attributes):
    with pytest.raises(KeyError):
        fit(attributes.drop(columns="stage"))
    with pytest.raises(ValueError, match="missing"):
        fit(attributes.assign(stage=attributes["stage"].where(attributes.index > 0)))
    with pytest.raises(ValueError, match="no rows"):
        fit(attributes.iloc[:0])
    with pytest.raises(ValueError, match="n_bins"):
        fit(pd.DataFrame({"x": np.arange(100.0)}), dimensions=[DimensionSpec("x")])
