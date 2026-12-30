"""Federated regression on a partition: FedAvg, FedProx and FedNova with a small GRU.

Needs PyTorch: pip install "tmdp[federated]". The protocol is described in
docs/federated_experiment.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
except ImportError as exc:
    raise ImportError('tmdp.federated needs PyTorch: pip install "tmdp[federated]"') from exc

RULES = ("fedavg", "fedprox", "fednova")
State = dict[str, torch.Tensor]


@dataclass(frozen=True)
class ClientData:
    """Windows (n, length, channels) and targets (n,) of one client."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


class GRURegressor(nn.Module):
    """One GRU layer and a linear head on the last hidden state."""

    def __init__(self, n_channels: int, hidden: int = 64) -> None:
        super().__init__()
        self.gru = nn.GRU(n_channels, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(-1)


def split_units(
    unit_ids: np.ndarray, n_test: int = 50, n_val: int = 25,
    test_seed: int = 20261021, val_seed: int = 20261022,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out whole units. Returns boolean sample masks (is_test, is_val).

    The split does not depend on the partition seed, so every partition is tested on the same
    units and no test unit is ever trained on.
    """
    units = np.unique(unit_ids)
    if n_test + n_val >= len(units):
        raise ValueError("the held-out units leave no unit for training")
    test = np.random.default_rng(test_seed).choice(units, n_test, replace=False)
    rest = np.setdiff1d(units, test)
    val = np.random.default_rng(val_seed).choice(rest, n_val, replace=False)
    return np.isin(unit_ids, test), np.isin(unit_ids, val)


def build_clients(
    assignments: Mapping[int, np.ndarray], x: np.ndarray, y: np.ndarray,
    is_test: np.ndarray, is_val: np.ndarray,
) -> dict[int, ClientData]:
    """Split the samples of every client into training, validation and test sets."""
    clients = {}
    for k, rows in assignments.items():
        test, val = rows[is_test[rows]], rows[is_val[rows]]
        train = rows[~(is_test[rows] | is_val[rows])]
        clients[k] = ClientData(x[train], y[train], x[val], y[val], x[test], y[test])
    return clients


def train_federated(
    clients: Mapping[int, ClientData], rounds: int = 100, rule: str = "fedavg",
    local_epochs: int = 2, lr: float = 1e-3, batch_size: int = 64, mu: float = 0.01,
    hidden: int = 64, seed: int = 0, device: str | None = None,
) -> pd.DataFrame:
    """Train one global model and evaluate it on every client after each round.

    Returns one row per round and client: round, client, val_rmse, test_rmse. A client without
    samples in a split gets NaN. Keep `seed` fixed across partitions so that differences between
    runs come from the partition alone. `mu` is the FedProx coefficient.
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    ids = [k for k in sorted(clients) if len(clients[k].x_train)]
    if not ids:
        raise ValueError("no client has training samples")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Channel scaling from the training windows only
    pooled = np.concatenate([clients[k].x_train for k in ids])
    pooled = pooled.reshape(-1, pooled.shape[-1])
    mean, std = pooled.mean(axis=0), pooled.std(axis=0)
    std[std < 1e-6] = 1.0

    def tensor(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(a, dtype=np.float32)).to(device)

    train = {k: (tensor((clients[k].x_train - mean) / std), tensor(clients[k].y_train))
             for k in ids}
    held_out = {k: {split: (tensor((getattr(c, f"x_{split}") - mean) / std),
                            getattr(c, f"y_{split}")) for split in ("val", "test")}
                for k, c in sorted(clients.items())}

    torch.manual_seed(seed)
    model = GRURegressor(pooled.shape[-1], hidden).to(device)
    global_state = _copy_state(model)
    sizes = np.array([len(clients[k].x_train) for k in ids], dtype=float)
    history = []
    for rnd in range(1, rounds + 1):
        states, steps = [], []
        for k in ids:
            state, n_steps = _train_local(
                model, global_state, *train[k], local_epochs, lr, batch_size,
                mu if rule == "fedprox" else 0.0, seed * 1000 + rnd * 10 + k)
            states.append(state)
            steps.append(n_steps)
        if rule == "fednova":
            global_state = fednova(global_state, states, sizes, steps)
        else:
            global_state = fedavg(states, sizes)
        model.load_state_dict(global_state)
        history += [{"round": rnd, "client": k, "val_rmse": _rmse(model, *data["val"]),
                     "test_rmse": _rmse(model, *data["test"])} for k, data in held_out.items()]
    return pd.DataFrame(history)


def summarise(history: pd.DataFrame, clients: Mapping[int, ClientData]) -> dict[str, float]:
    """Outcomes at the round with the lowest mean validation RMSE.

    mean_rmse   mean test RMSE over clients.
    d           standard deviation of the test RMSE over clients.
    d_resid     the same after regressing client RMSE on the mean and standard deviation of the
                client's test targets. NaN with fewer than four usable clients.
    """
    best = int(history.groupby("round")["val_rmse"].mean().idxmin())
    rmse = history[history["round"] == best].set_index("client")["test_rmse"].dropna()
    targets = [clients[k].y_test for k in rmse.index]
    d_resid = float("nan")
    if len(rmse) >= 4:
        design = np.column_stack([np.ones(len(rmse)), [t.mean() for t in targets],
                                  [t.std() for t in targets]]).astype(float)
        coefficients, *_ = np.linalg.lstsq(design, rmse.to_numpy(), rcond=None)
        d_resid = float((rmse.to_numpy() - design @ coefficients).std(ddof=1))
    return {"best_round": best, "mean_rmse": float(rmse.mean()), "d": float(rmse.std(ddof=1)),
            "d_resid": d_resid}


def fedavg(states: list[State], sizes: np.ndarray) -> State:
    """Average of the client models, weighted by sample count (McMahan et al., 2017)."""
    p = np.asarray(sizes, dtype=float) / np.sum(sizes)
    return {name: sum(float(pk) * s[name] for pk, s in zip(p, states)) for name in states[0]}


def fednova(
    global_state: State, states: list[State], sizes: np.ndarray, steps: list[int]
) -> State:
    """Average of the client updates normalised by local steps (J. Wang et al., 2020).

    Equals FedAvg when every client takes the same number of steps.
    """
    p = np.asarray(sizes, dtype=float) / np.sum(sizes)
    effective = float(np.dot(p, steps))
    return {name: g - effective * sum(float(pk) / tau * (g - s[name])
                                      for pk, tau, s in zip(p, steps, states))
            for name, g in global_state.items()}


def _copy_state(model: nn.Module) -> State:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _train_local(model, global_state, x, y, epochs, lr, batch_size, mu, seed):
    """Local Adam training from the global model. Returns the new state and the step count."""
    model.load_state_dict(global_state)
    model.train()
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(seed)
    steps = 0
    for _ in range(epochs):
        order = torch.from_numpy(rng.permutation(len(x))).to(x.device)
        for batch in torch.split(order, batch_size):
            optimiser.zero_grad()
            loss = loss_fn(model(x[batch]), y[batch])
            if mu > 0:
                loss = loss + mu / 2 * sum(((p - global_state[name]) ** 2).sum()
                                           for name, p in model.named_parameters())
            loss.backward()
            optimiser.step()
            steps += 1
    return _copy_state(model), steps


def _rmse(model: nn.Module, x: torch.Tensor, y: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    model.eval()
    with torch.no_grad():
        prediction = torch.cat([model(part) for part in torch.split(x, 4096)]).cpu().numpy()
    return float(np.sqrt(np.mean((prediction - y) ** 2)))
