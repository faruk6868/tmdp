"""The loader is tested on a small file with the layout of train_FD004.txt, not on NASA data."""

import numpy as np
import pytest

from tmdp.data.cmapss import CHANNELS, load_fd004, make_windows

SETTINGS = np.array([[0, 0, 100], [10, 0.25, 100], [20, 0.7, 100], [25, 0.62, 60],
                     [35, 0.84, 100], [42, 0.84, 100]])


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cmapss")
    rng = np.random.default_rng(0)
    rows = []
    for unit in range(1, 21):
        life = int(rng.integers(150, 200))
        direction = np.where(np.arange(21) % 2, 1, -1) * (1 if unit % 3 else -1)
        for cycle in range(1, life + 1):
            setting = SETTINGS[rng.integers(6)]
            sensors = 100 + direction * 5 * (cycle / life) ** 2 + rng.normal(0, 0.1, 21)
            rows.append([unit, cycle, *setting, *sensors])
    np.savetxt(folder / "train_FD004.txt", rows, fmt="%.4f")
    return load_fd004(folder)


def test_attributes(table):
    assert table["rul"].max() == 125
    assert (table.groupby("unit_id")["rul"].min() == 0).all()
    assert table["regime"].nunique() == 6
    assert table.groupby("regime")["setting_1"].nunique().eq(1).all()
    pattern = table.groupby("unit_id")["degradation_pattern"].first()
    minority = {unit for unit in range(1, 21) if unit % 3 == 0}
    assert set(pattern.index[pattern == 1]) == minority


def test_windows(table):
    x, y, meta = make_windows(table, length=30)
    lives = table.groupby("unit_id").size()
    assert x.shape == ((lives - 29).sum(), 30, 24)
    assert len(x) == len(y) == len(meta)
    first = table[table["unit_id"] == 1]
    assert np.allclose(x[0], first[CHANNELS].to_numpy()[:30], rtol=1e-6)
    assert y[lives[1] - 30] == 0


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="federated_experiment"):
        load_fd004(tmp_path)
