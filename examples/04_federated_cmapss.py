"""Train a federated RUL model on a TMDP partition of C-MAPSS FD004.

    python examples/04_federated_cmapss.py --data-dir /path/to/CMAPSSData --rounds 10

The data set must be downloaded first, see docs/federated_experiment.md. The defaults train for
10 rounds, enough to check that everything runs. Use --rounds 100 for the full protocol.
"""

import argparse

import numpy as np

from tmdp import DimensionSpec, TMDPPartitioner, control_report
from tmdp.data.cmapss import DIMENSIONS, load_fd004, make_windows
from tmdp.federated import RULES, build_clients, split_units, summarise, train_federated

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--data-dir", required=True, help="folder that holds train_FD004.txt")
parser.add_argument("--target", choices=DIMENSIONS, default="regime")
parser.add_argument("--alpha", type=float, default=0.1)
parser.add_argument("--clients", type=int, default=10)
parser.add_argument("--rounds", type=int, default=10)
parser.add_argument("--rule", choices=RULES, default="fedavg")
parser.add_argument("--seed", type=int, default=0, help="partition seed")
args = parser.parse_args()

x, y, meta = make_windows(load_fd004(args.data_dir))
specs = [DimensionSpec(d, alpha=args.alpha, gamma=float(d == args.target)) for d in DIMENSIONS]
result = TMDPPartitioner(specs, args.clients, quantity_alpha=5.0, seed=args.seed).fit(meta)
print(control_report(result).round(3).to_string())

is_test, is_val = split_units(meta["unit_id"].to_numpy())
clients = build_clients(result.assignments, x, y, is_test, is_val)
print("\nTraining windows per client:", np.array([len(c.x_train) for c in clients.values()]))

# The training seed stays at its default, so runs with different --seed differ only in partition.
history = train_federated(clients, rounds=args.rounds, rule=args.rule)
for name, value in summarise(history, clients).items():
    print(f"{name:>10}: {value:.3f}")
