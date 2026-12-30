"""Synthetic data with a chosen dependence between attributes."""

from __future__ import annotations

import numpy as np
import pandas as pd

LEVELS = {"condition": 4, "pattern": 3, "stage": 2}


def make_attributes(n: int = 20_000, dependence: float = 0.3, seed: int = 0) -> pd.DataFrame:
    """Three categorical attributes: `condition` (4 levels), `pattern` (3) and `stage` (2).

    With probability `dependence`, `pattern` is determined by `condition`. Otherwise it is drawn
    independently. `stage` is independent of both.
    """
    if not 0.0 <= dependence <= 1.0:
        raise ValueError("dependence must be in [0, 1]")
    rng = np.random.default_rng(seed)
    condition = rng.integers(0, LEVELS["condition"], n)
    pattern = rng.integers(0, LEVELS["pattern"], n)
    linked = rng.random(n) < dependence
    pattern[linked] = condition[linked] % LEVELS["pattern"]
    stage = rng.integers(0, LEVELS["stage"], n)
    return pd.DataFrame({"condition": condition, "pattern": pattern, "stage": stage})
