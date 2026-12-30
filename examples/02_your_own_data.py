"""Use TMDP with your own data: continuous attributes, whole units and saved partitions.

Replace `load_metadata` with your own table. The only requirement is one row per training sample,
in the same order as your feature array.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tmdp import DimensionSpec, TMDPPartitioner, control_report


def load_metadata() -> pd.DataFrame:
    """Stand-in for your data: 200 machines with 50 to 150 samples each."""
    rng = np.random.default_rng(0)
    machine = np.repeat(np.arange(200), rng.integers(50, 151, 200))
    return pd.DataFrame({
        "machine": machine,
        "site": rng.integers(0, 4, 200)[machine],          # one value per machine
        "load": rng.gamma(2.0, 10.0, len(machine)),        # continuous, varies within a machine
        "label": rng.integers(0, 3, len(machine)),
    })


meta = load_metadata()
dimensions = [
    DimensionSpec("site", alpha=0.3),
    DimensionSpec("load", alpha=0.5, gamma=0.5, n_bins=5),
    DimensionSpec("label", gamma=0.0),
]

# Rows are free to go to any client.
by_row = TMDPPartitioner(dimensions, n_clients=8, quantity_alpha=5.0, seed=1).fit(meta)
print("Rows allocated one by one\n", control_report(by_row).round(3).to_string(), sep="")

# All rows of a machine stay together. The request is harder to reach, so read the report.
by_machine = TMDPPartitioner(
    dimensions, n_clients=8, quantity_alpha=5.0, unit_column="machine", seed=1).fit(meta)
print("\nWhole machines\n", control_report(by_machine).round(3).to_string(), sep="")

# Row positions index the feature array directly: x_client = x[assignments[k]]
path = Path("partition.json")
path.write_text(json.dumps({k: rows.tolist() for k, rows in by_machine.assignments.items()}))
print(f"\nPartition saved to {path}")
