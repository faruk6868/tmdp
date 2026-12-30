# User guide

## 1. Prepare a metadata table

One row per training sample, in the same order as the feature array. Columns are the attributes
that may differ across clients: label, device, operating condition, site, severity and so on.
Missing values are rejected, so fill or drop them first.

```python
meta = pd.DataFrame({"label": y, "device": device_id, "temperature": temperature})
```

## 2. Describe each dimension

```python
from tmdp import DimensionSpec

dimensions = [
    DimensionSpec("label", alpha=0.3),
    DimensionSpec("temperature", alpha=0.5, gamma=0.5, n_bins=5),
    DimensionSpec("device", gamma=0.0),
]
```

| Goal | Setting |
|---|---|
| Strong or mild skew | `alpha` near 0.1 or near 10 |
| Weaken one dimension and keep the same random draw | `gamma` between 0 and 1 |
| Keep a dimension close to the pooled distribution | `gamma=0.0` |
| Continuous attribute | `n_bins`, with `binning="quantile"` or `"uniform"` |

`alpha` sets the spread of a random draw, so the skew differs between seeds at the same `alpha`.
`gamma` moves the skew of one fixed draw. To sweep heterogeneity, vary `gamma` at a fixed seed or
average over seeds at each `alpha`.

Two or three dimensions with up to about ten levels each are a good start. Each further dimension
multiplies the number of cells and leaves fewer samples in each.

## 3. Create the partition

```python
from tmdp import TMDPPartitioner

result = TMDPPartitioner(dimensions, n_clients=10, quantity_alpha=5.0, seed=0).fit(meta)
x_client_0 = x[result.assignments[0]]
```

`quantity_alpha` controls client sizes. Use `numpy.inf` for equal shares and small values for very
unequal ones. If all samples of a machine, patient or flight must stay together, pass
`unit_column="machine"`.

If your samples are overlapping windows from one recording, split training and test data by
recording and not by window. Otherwise the test set contains almost the same data as the training
set. `tmdp.federated.split_units` does this.

## 4. Check the partition

```python
from tmdp import control_report, delta_v, heterogeneity, interaction_distortion

control_report(result)                                    # requested, projected, realised
heterogeneity(result.assignments, result.codes)           # three skew measures
interaction_distortion(result.assignments, result.codes)  # change in attribute interactions
delta_v(result.assignments, result.codes)                 # the same, as Cramér's V
```

| Measure | Definition |
|---|---|
| `jsd` | Mean Jensen-Shannon divergence over client pairs, in bits. Every pair counts equally. |
| `jsd_w` | The same with each pair weighted by the product of its client sizes. Small clients count less. |
| `gjsd` | Size-weighted mean KL divergence of the clients from the pooled distribution, in bits. |
| `interaction_distortion` | KL divergence of each client joint from the pooled joint rescaled to the client's own marginals. 0 means unchanged interactions. |
| `delta_v` | Mean absolute difference between client and pooled Cramér's V over pairs of dimensions. |

Finite clients differ from the pool by chance, so none of these is exactly zero for a random split.

## 5. Compare partitioners

Every function in `tmdp.baselines` returns the same format as `result.assignments`, and all metrics
accept it. A partition from another tool also works once it is a dictionary from client id to row
positions.

For a fair comparison:

1. Match the target skew first. The same `alpha` does not give the same skew under two methods.
   `tmdp.stats.match_concentration` finds the matching value.
2. Do the matching on seeds that are not used in the comparison.
3. Use the same partition seeds for all methods and keep the training seed fixed.
4. Test differences in seed-to-seed variability with `tmdp.stats.paired_variance_test`, and adjust
   a family of tests with `tmdp.stats.holm`.

[`examples/03_compare_partitioners.py`](../examples/03_compare_partitioners.py) shows all steps.

### Methods that are not included

- Equal-size Dirichlet partitioning: `InnerDirichletPartitioner` in
  [Flower Datasets](https://flower.ai/docs/datasets/).
- FedCompass dual Dirichlet partitioning: [APPFL](https://github.com/APPFL/APPFL).

## Common messages

| Message | What to do |
|---|---|
| `has ... distinct values. Set n_bins` | The column is continuous. Give `n_bins`. |
| `has missing values` | Fill or drop the rows before partitioning. |
| `Sinkhorn stopped after ... iterations` | The projection did not reach the tolerance. Raise `sinkhorn_max_iter`, raise `alpha`, or merge rare levels. |
| `no draw gave every client ... samples` | `redraw_dirichlet` cannot meet the minimum size. Raise `alpha` or lower `min_size`. |
