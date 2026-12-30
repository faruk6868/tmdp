# Federated experiment on C-MAPSS FD004

This page describes the training protocol in `tmdp.federated` and how to run it. It needs PyTorch:
`pip install -e ".[federated]"`.

## Data

The NASA C-MAPSS data set (Saxena et al., 2008) is not part of this repository. Download
"Turbofan Engine Degradation Simulation" from the
[NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/),
unpack it and note the folder that holds `train_FD004.txt`.

`load_fd004` adds three attributes to every cycle:

| Dimension | How it is obtained |
|---|---|
| `regime` | six operating regimes, from k-means on the three operational settings |
| `degradation_pattern` | two groups of engines, from k-means on the direction of sensor drift over life |
| `rul_bin` | quantile bins of the remaining useful life, capped at 125 cycles |

FD004 contains two fault modes, but the files do not say which engine has which. The degradation
pattern is a proxy taken from the sensors. It is not a confirmed fault label.

## Run

```bash
python examples/04_federated_cmapss.py --data-dir /path/to/CMAPSSData --rounds 10
python examples/04_federated_cmapss.py --data-dir /path/to/CMAPSSData --rounds 100 \
    --target degradation_pattern --alpha 0.1 --rule fednova --seed 3
```

A GPU is used when one is available.

## Protocol

| Item | Setting |
|---|---|
| Input | windows of 30 cycles, 3 settings and 21 sensors |
| Hold-out | 50 test engines and 25 validation engines, fixed before partitioning |
| Scaling | mean and standard deviation of the training windows only |
| Model | one GRU layer with 64 hidden units and a linear head |
| Local training | Adam, learning rate 0.001, batch size 64, two epochs per round |
| Participation | every client in every round |
| Rules | FedAvg, FedProx (μ = 0.01), FedNova |
| Evaluation | the aggregated model, on every client's own test windows after each round |
| Reported round | lowest mean validation RMSE |

The partitioner allocates all windows, including those of held-out engines. A client's test set
therefore follows the same distribution as its training set, while no test engine is ever used for
training.

The training seed is fixed. Only the partition seed changes between runs, so the spread of the
outcomes over seeds comes from the partition.

`summarise` returns the mean test RMSE, `d` (standard deviation of the test RMSE over clients) and
`d_resid`. The last one removes the part of the client differences that is explained by the mean and
standard deviation of each client's test targets.

## Use your own model or data

`build_clients` accepts any float array of shape `(samples, steps, channels)` with one regression
target per sample. For another model or task, use `result.assignments` directly in your training
framework. The partitioner does not depend on `tmdp.federated`.
