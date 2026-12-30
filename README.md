# TMDP

[![tests](https://github.com/faruk6868/tmdp/actions/workflows/tests.yml/badge.svg)](https://github.com/faruk6868/tmdp/actions/workflows/tests.yml)

**Tilted Multi-Dimensional Dirichlet Partitioning** splits a centralised data set into clients for
federated learning experiments. It controls several sources of heterogeneity at once, for example
label, device and operating condition, and it reports how much of the requested heterogeneity the
partition actually has.

- Each attribute has its own concentration `alpha` and tilt strength `gamma`.
- Client sizes are set separately from attribute skew.
- An attribute can be left untilted and still be tracked.
- Whole units, such as machines or patients, can be kept on one client.
- Every partition comes with the requested, projected and realised allocation.

The repository also contains comparison partitioners, heterogeneity metrics, seed-level statistics
and a small federated training loop, so that a new partitioning method can be evaluated in the same
way.

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/faruk6868/tmdp.git
cd tmdp
pip install -e .
```

| Optional part | Command | Adds |
|---|---|---|
| Federated training | `pip install -e ".[federated]"` | PyTorch |
| Joint QP baseline | `pip install -e ".[qp]"` | CVXPY, Clarabel, Numba |
| Tests | `pip install -e ".[dev]"` | pytest, Ruff |

## Quick start

```python
from tmdp import DimensionSpec, TMDPPartitioner, control_report
from tmdp.data.synthetic import make_attributes

meta = make_attributes(20_000, seed=0)          # one row per sample, one column per attribute

result = TMDPPartitioner(
    dimensions=[
        DimensionSpec("condition", alpha=0.5),             # strong skew
        DimensionSpec("pattern", alpha=0.5, gamma=0.5),    # half the tilt
        DimensionSpec("stage", gamma=0.0),                 # tracked, not tilted
    ],
    n_clients=10,
    quantity_alpha=5.0,                         # client sizes, numpy.inf for equal shares
    seed=0,
).fit(meta)

result.assignments[0]                           # row positions of client 0
print(control_report(result))                   # requested, projected and realised skew
```

To use your own data, replace `meta` with your table and index your feature array with the returned
row positions. The [user guide](docs/user_guide.md) goes through this step by step.

## How it works

1. Map the attributes to levels and count the joint cells.
2. Draw client shares and, for each attribute, client preferences from Dirichlet distributions.
3. Tilt the pooled distribution by these preferences to obtain the request.
4. Project the request onto the allocations that the data allow (Sinkhorn scaling).
5. Assign the samples or whole units.

The formulas and the matching variables in the code are in [docs/algorithm.md](docs/algorithm.md).

## Examples

| Script | Shows |
|---|---|
| [`01_quickstart.py`](examples/01_quickstart.py) | A partition over two controlled dimensions |
| [`02_your_own_data.py`](examples/02_your_own_data.py) | Continuous attributes, whole units, saving a partition |
| [`03_compare_partitioners.py`](examples/03_compare_partitioners.py) | Comparison with a baseline at matched skew |
| [`04_federated_cmapss.py`](examples/04_federated_cmapss.py) | Federated training on NASA C-MAPSS FD004 |

The first three run on generated data. The last one needs PyTorch and the
[NASA data set](docs/federated_experiment.md).

## Repository layout

```
src/tmdp/partitioner.py   the method, stage by stage
src/tmdp/metrics.py       JSD, weighted JSD, GJSD, interaction distortion, Cramér's V, control report
src/tmdp/baselines.py     per-class Dirichlet, redraw with a minimum size, joint QP of Xue et al.
src/tmdp/stats.py         paired variance test, Holm adjustment, skew matching
src/tmdp/federated.py     GRU model with FedAvg, FedProx and FedNova
src/tmdp/data/            C-MAPSS FD004 loader and synthetic attributes
tests/                    tests for every module
docs/                     algorithm, user guide, federated experiment
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Tests of optional parts are skipped when their packages are missing. The partitioner is tested one
stage at a time:

| Stage | What is checked |
|---|---|
| 0 | cell shares match a direct count, bins are correct |
| 1 | draws have the Dirichlet mean and variance, also at very small concentrations |
| 2 | `gamma = 0` requests no skew, skew grows with `gamma` |
| 3 | both marginals are met, the Pythagorean identity of the KL projection holds, odds ratios are kept |
| 4 | every sample is assigned once, the realisation is unbiased, units are not split |

Metrics, statistics and aggregation rules are checked against values worked out by hand.

## Reproducibility

The same table, parameters, seed and NumPy version give the same partition. NumPy may change its
random streams between versions, so store the assignments of a published experiment, as
[`02_your_own_data.py`](examples/02_your_own_data.py) does.

## Authors and affiliation

- **Author:** Faruk Ozdemir, Loughborough University
- **Supervisor:** Dr [Mohammed Mabkhot](https://lboro.ac.uk/schools/meme/staff/mohammed-mabkhot/), Loughborough University

This work is carried out at the
[Advanced Virtual Reality Research Centre (AVRRC)](https://www.lboro.ac.uk/research/avrrc),
Loughborough University, United Kingdom.

## Citation

The paper describing the method is in preparation. Until it is available, please cite this
repository with the metadata in [`CITATION.cff`](CITATION.cff).

## References

- Hsu, Qi and Brown (2019). Measuring the effects of non-identical data distribution for federated visual classification. arXiv:1909.06335.
- T. Li et al. (2020). Federated optimization in heterogeneous networks (FedProx). MLSys.
- Q. Li et al. (2022). Federated learning on non-IID data silos: An experimental study. ICDE.
- McMahan et al. (2017). Communication-efficient learning of deep networks from decentralized data (FedAvg). AISTATS.
- Saxena et al. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. PHM.
- J. Wang et al. (2020). Tackling the objective inconsistency problem in heterogeneous federated optimization (FedNova). NeurIPS.
- Xue, Klabjan and Luo (2021). Aggregation delayed federated learning. arXiv:2108.07433.

## License

[MIT](LICENSE). The C-MAPSS data are not included and have their own terms.
