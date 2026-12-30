import numpy as np
import pytest

from tmdp.baselines import per_class_dirichlet
from tmdp.metrics import client_histograms, mean_pairwise_jsd
from tmdp.stats import holm, match_concentration, paired_variance_test


def test_variance_test_finds_a_large_difference():
    rng = np.random.default_rng(0)
    ratio, p = paired_variance_test(rng.normal(0, 5, 30), rng.normal(0, 1, 30), 5_000)
    assert ratio > 5
    assert p < 0.01


def test_variance_test_ignores_a_level_difference():
    x = np.random.default_rng(1).normal(size=30)
    ratio, p = paired_variance_test(x + 100, x, 1_000)
    assert ratio == pytest.approx(1.0)
    assert p == pytest.approx(1.0)


def test_variance_test_holds_its_level():
    rng = np.random.default_rng(2)
    p = [paired_variance_test(*rng.normal(size=(2, 20)), 500, seed=i)[1] for i in range(300)]
    assert np.mean(np.array(p) < 0.05) < 0.09


def test_variance_test_rejects_bad_input():
    for a, b in (([1, 2], [1, 2]), ([1, 2, 3], [1, 2]), ([1, 1, 1], [1, 2, 3]),
                 ([1, np.nan, 3], [1, 2, 3])):
        with pytest.raises(ValueError):
            paired_variance_test(a, b)


def test_holm_by_hand():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm([0.5, 0.9]), [1.0, 1.0])


def test_match_concentration(attributes):
    codes = attributes["condition"].to_numpy()

    def skew(alpha, seed):
        parts = per_class_dirichlet(codes, 10, alpha, seed)
        return mean_pairwise_jsd(client_histograms(parts, codes, 4))

    grid = np.geomspace(0.05, 20, 10)
    alpha = match_concentration(skew, 0.15, grid, range(100, 130))
    assert np.median([skew(alpha, s) for s in range(100, 130)]) == pytest.approx(0.15, abs=0.03)
    with pytest.raises(ValueError):
        match_concentration(skew, 0.99, grid, range(100, 105))
