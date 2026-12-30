import numpy as np
import pytest

from tmdp.baselines import _largest_remainder, joint_qp, per_class_dirichlet, redraw_dirichlet
from tmdp.metrics import client_histograms, mean_pairwise_jsd


def assert_partition(parts, n):
    assert np.array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(n))


def test_per_class_dirichlet(attributes):
    codes = attributes["pattern"].to_numpy()
    parts = per_class_dirichlet(codes, 10, 0.3, seed=0)
    assert_partition(parts, len(codes))
    again = per_class_dirichlet(codes, 10, 0.3, seed=0)
    assert all(np.array_equal(parts[k], again[k]) for k in parts)

    def skew(alpha):
        return np.mean([mean_pairwise_jsd(client_histograms(
            per_class_dirichlet(codes, 10, alpha, s), codes, 3)) for s in range(10)])

    assert skew(0.1) > skew(1.0) > skew(10.0)


def test_redraw_keeps_the_minimum_size(attributes):
    codes = attributes["condition"].to_numpy()
    parts, draws = redraw_dirichlet(codes, 10, 0.1, seed=3, min_size=20)
    assert_partition(parts, len(codes))
    assert min(map(len, parts.values())) >= 20
    assert draws >= 1
    with pytest.raises(RuntimeError):
        redraw_dirichlet(codes, 10, 0.1, seed=0, min_size=len(codes), max_draws=3)


def test_largest_remainder_keeps_column_sums():
    rng = np.random.default_rng(0)
    counts = rng.integers(1, 200, 30)
    allocation = rng.dirichlet(np.ones(7), 30).T * counts
    split = _largest_remainder(allocation, counts)
    assert np.array_equal(split.sum(axis=0), counts)
    assert np.abs(split - allocation).max() < 1


def test_joint_qp(attributes):
    pytest.importorskip("cvxpy")
    pytest.importorskip("numba")
    codes = attributes.to_numpy()

    def run(theta):
        return joint_qp(codes, [0, 1], 6, theta, seed=0, mu=5.0, burn_in=1_000, walk_steps=5_000)

    parts = run(0.5)
    assert_partition(parts, len(codes))
    again = run(0.5)
    assert all(np.array_equal(parts[k], again[k]) for k in parts)
    skewed, mild = (mean_pairwise_jsd(client_histograms(run(t), codes[:, 1], 3))
                    for t in (0.2, 20.0))
    assert skewed > mild
