import numpy as np
import pytest

from tmdp import DimensionSpec, TMDPPartitioner, control_report, metrics


def test_jensen_shannon_by_hand():
    assert metrics.jensen_shannon([1, 0], [0, 1]) == pytest.approx(1.0)
    assert metrics.jensen_shannon([3, 1], [6, 2]) == pytest.approx(0.0)
    assert metrics.jensen_shannon([1, 0], [1, 1]) == pytest.approx(0.311278, abs=1e-6)


def test_pairwise_means_by_hand():
    # Clients 1 and 2 are identical, client 3 is disjoint from both.
    h = np.array([[10, 0], [30, 0], [0, 60]])
    assert metrics.mean_pairwise_jsd(h) == pytest.approx(2 / 3)
    weighted = (10 * 60 + 30 * 60) / (10 * 30 + 10 * 60 + 30 * 60)
    assert metrics.mean_pairwise_jsd(h, weighted=True) == pytest.approx(weighted)
    share = 0.4
    entropy = -share * np.log2(share) - (1 - share) * np.log2(1 - share)
    assert metrics.generalised_jsd(h) == pytest.approx(entropy)


def test_empty_clients_are_left_out():
    h = np.array([[10, 0], [0, 10], [0, 0]])
    assert metrics.mean_pairwise_jsd(h) == pytest.approx(1.0)
    assert metrics.generalised_jsd(h) == pytest.approx(1.0)


def test_cramers_v_by_hand():
    assert metrics.cramers_v([[10, 0], [0, 10]]) == pytest.approx(1.0)
    assert metrics.cramers_v([[10, 20], [20, 40]]) == pytest.approx(0.0, abs=1e-7)
    assert np.isnan(metrics.cramers_v([[10, 20]]))


def test_interaction_measures_are_zero_for_identical_clients():
    codes = np.array([[0, 0], [0, 1], [1, 1], [1, 1]] * 50)
    parts = {k: np.arange(k * 40, (k + 1) * 40) for k in range(5)}
    assert metrics.interaction_distortion(parts, codes) == pytest.approx(0.0, abs=1e-12)
    assert metrics.delta_v(parts, codes) == pytest.approx(0.0, abs=1e-12)


def test_interaction_measures_detect_a_reversed_association():
    # Both clients have uniform marginals. The pooled data have no association.
    same = np.array([[0, 0], [1, 1]] * 50)
    opposite = np.array([[0, 1], [1, 0]] * 50)
    codes = np.concatenate([same, opposite])
    parts = {0: np.arange(100), 1: np.arange(100, 200)}
    assert metrics.interaction_distortion(parts, codes) == pytest.approx(1.0)
    assert metrics.delta_v(parts, codes) == pytest.approx(1.0)


def test_a_pure_marginal_shift_has_no_interaction_distortion():
    # Client joints are the pooled 2x2 odds ratio of 4 with different margins.
    tables = [np.array([[40, 10], [10, 10]]), np.array([[40, 10], [10, 10]]) * 2]
    codes = np.concatenate([np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], t.ravel(), axis=0)
                            for t in tables])
    parts = {0: np.arange(70), 1: np.arange(70, 210)}
    assert metrics.interaction_distortion(parts, codes) == pytest.approx(0.0, abs=1e-12)


def test_control_report_adds_up(attributes):
    specs = [DimensionSpec(c, 0.3) for c in attributes]
    result = TMDPPartitioner(specs, 10, quantity_alpha=5.0, seed=0).fit(attributes)
    report = control_report(result)
    assert np.allclose(report.control_error, report.projection_change + report.realisation_change)
    realised = metrics.heterogeneity(result.assignments, result.codes, result.dim_names)
    assert np.allclose(report.realised, realised.jsd)
