import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from tmdp import federated as fl  # noqa: E402


@pytest.fixture(scope="module")
def problem():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1_200, 6, 3)).astype(np.float32)
    y = (10 + 3 * x[:, -1, 0]).astype(np.float32)
    units = np.arange(1_200) // 20
    is_test, is_val = fl.split_units(units, n_test=12, n_val=8)
    parts = {k: np.arange(k, 1_200, 5) for k in range(5)}
    return units, is_test, is_val, fl.build_clients(parts, x, y, is_test, is_val)


def test_held_out_units_do_not_overlap(problem):
    units, is_test, is_val, clients = problem
    assert not (is_test & is_val).any()
    for mask in (is_test, is_val):
        assert not set(units[mask]) & set(units[~mask])
    assert sum(len(c.x_train) for c in clients.values()) == (~(is_test | is_val)).sum()


def test_fedavg_by_hand():
    states = [{"w": torch.tensor([0.0])}, {"w": torch.tensor([4.0])}]
    assert fl.fedavg(states, np.array([3, 1]))["w"].item() == pytest.approx(1.0)


def test_fednova_by_hand_and_equal_steps():
    start = {"w": torch.tensor([0.0])}
    states = [{"w": torch.tensor([2.0])}, {"w": torch.tensor([4.0])}]
    sizes = np.array([1, 1])
    # Per-step updates 1 and 1, effective steps 3.
    assert fl.fednova(start, states, sizes, [2, 4])["w"].item() == pytest.approx(3.0)
    equal = fl.fednova(start, states, sizes, [5, 5])["w"].item()
    assert equal == pytest.approx(fl.fedavg(states, sizes)["w"].item())


@pytest.mark.parametrize("rule", fl.RULES)
def test_training_learns_and_repeats(problem, rule):
    clients = problem[3]
    settings = {"rounds": 6, "rule": rule, "lr": 0.02, "hidden": 8, "device": "cpu"}
    history = fl.train_federated(clients, **settings)
    error = history.groupby("round")["test_rmse"].mean()
    assert error.iloc[-1] < 0.6 * error.iloc[0]
    pd.testing.assert_frame_equal(history, fl.train_federated(clients, **settings))


def test_fedprox_penalty_changes_the_model(problem):
    clients = problem[3]
    plain = fl.train_federated(clients, rounds=1, device="cpu")
    prox = fl.train_federated(clients, rounds=1, rule="fedprox", mu=1.0, device="cpu")
    assert not np.allclose(plain["test_rmse"], prox["test_rmse"])
    with pytest.raises(ValueError):
        fl.train_federated(clients, rule="fedsgd")


def test_summary_uses_the_best_validation_round(problem):
    clients = problem[3]
    history = pd.DataFrame({
        "round": np.repeat([1, 2], 5), "client": np.tile(np.arange(5), 2),
        "val_rmse": [1.0] * 5 + [2.0] * 5, "test_rmse": [1, 2, 3, 4, 5, 9, 9, 9, 9, 9.0]})
    summary = fl.summarise(history, clients)
    assert summary["best_round"] == 1
    assert summary["mean_rmse"] == pytest.approx(3.0)
    assert summary["d"] == pytest.approx(np.std([1, 2, 3, 4, 5], ddof=1))
    assert 0 <= summary["d_resid"] <= summary["d"]
