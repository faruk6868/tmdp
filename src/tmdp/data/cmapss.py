"""NASA C-MAPSS FD004: loading, attribute derivation and windowing.

The data are not distributed with this package. See docs/federated_experiment.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2

SETTINGS = [f"setting_{i}" for i in range(1, 4)]
SENSORS = [f"sensor_{i}" for i in range(1, 22)]
CHANNELS = SETTINGS + SENSORS
DIMENSIONS = ["regime", "degradation_pattern", "rul_bin"]


def load_fd004(data_dir: str | Path, rul_cap: int = 125, seed: int = 0) -> pd.DataFrame:
    """Read train_FD004.txt and add `rul`, `regime` and `degradation_pattern` to every cycle.

    rul                  cycles to failure, capped at `rul_cap`.
    regime               six operating regimes, from k-means on the operational settings.
    degradation_pattern  two groups of engines, from k-means on the direction in which the
                         sensors move between the first and last 20 cycles. The files do not say
                         which engine has which fault, so this is a proxy and not a fault label.
    """
    path = Path(data_dir) / "train_FD004.txt"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. See docs/federated_experiment.md")
    df = pd.read_csv(path, sep=r"\s+", header=None, names=["unit_id", "cycle", *CHANNELS])
    last = df.groupby("unit_id")["cycle"].transform("max")
    df["rul"] = np.minimum(last - df["cycle"], rul_cap).astype(float)
    df["regime"] = _regimes(df[SETTINGS].to_numpy(dtype=float), seed)
    df["degradation_pattern"] = df["unit_id"].map(_degradation_patterns(df, seed)).astype(int)
    return df


def make_windows(
    df: pd.DataFrame, length: int = 30, rul_quantiles: int = 10
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Cut every engine into sliding windows with stride one.

    Returns x (n, length, 24), the capped RUL y (n,) at the last cycle of each window, and a
    metadata table with `unit_id` and the three partitioning dimensions. Many windows sit at the
    RUL cap, so repeated quantiles merge and `rul_bin` has fewer than `rul_quantiles` levels.
    """
    windows, last_rows = [], []
    for _, engine in df.groupby("unit_id", sort=True):
        engine = engine.sort_values("cycle")
        if len(engine) < length:
            continue
        channels = engine[CHANNELS].to_numpy(dtype=np.float32)
        view = np.lib.stride_tricks.sliding_window_view(channels, length, axis=0)
        windows.append(view.transpose(0, 2, 1))
        last_rows.append(engine.iloc[length - 1:])
    if not windows:
        raise ValueError(f"no engine has {length} cycles")
    ends = pd.concat(last_rows, ignore_index=True)
    y = ends["rul"].to_numpy(dtype=np.float32)
    meta = ends[["unit_id", "regime", "degradation_pattern"]].copy()
    meta["rul_bin"] = pd.qcut(y, rul_quantiles, labels=False, duplicates="drop")
    return np.ascontiguousarray(np.concatenate(windows)), y, meta


def _regimes(settings: np.ndarray, seed: int, k: int = 6) -> np.ndarray:
    scale = settings.std(axis=0)
    scale[scale == 0] = 1.0
    _, labels = kmeans2((settings - settings.mean(axis=0)) / scale, k, minit="++", seed=seed)
    rank = np.empty(k, dtype=int)
    rank[np.argsort(-np.bincount(labels, minlength=k))] = np.arange(k)  # 0 is the largest regime
    return rank[labels]


def _degradation_patterns(df: pd.DataFrame, seed: int, span: int = 20) -> pd.Series:
    by_engine = df.groupby("unit_id", sort=True)[SENSORS]
    drift = (by_engine.tail(span).groupby(df["unit_id"]).mean()
             - by_engine.head(span).groupby(df["unit_id"]).mean())
    x = drift.to_numpy(dtype=float)
    x = x[:, x.std(axis=0) > 1e-6]
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    _, labels = kmeans2(z, 2, minit="++", seed=seed)
    if labels.sum() > len(labels) / 2:  # 0 is the larger group
        labels = 1 - labels
    return pd.Series(labels, index=drift.index)
