"""Partition a table over two controlled dimensions and check what was realised."""

from tmdp import DimensionSpec, TMDPPartitioner, control_report
from tmdp.data.synthetic import make_attributes

meta = make_attributes(20_000, dependence=0.3, seed=0)

partitioner = TMDPPartitioner(
    dimensions=[
        DimensionSpec("condition", alpha=0.5, gamma=1.0),  # strong skew
        DimensionSpec("pattern", alpha=0.5, gamma=0.5),    # same draw, half the tilt
        DimensionSpec("stage", gamma=0.0),                 # measured, but not tilted
    ],
    n_clients=10,
    quantity_alpha=5.0,
    seed=0,
)
result = partitioner.fit(meta)

print("Client sizes:", result.client_sizes)
print("\nMean pairwise JSD in bits at each stage:")
print(control_report(result).round(3).to_string())
print("\nShare of each condition on the first three clients:")
print(meta.assign(client=result.labels()).query("client < 3")
      .groupby("client")["condition"].value_counts(normalize=True).unstack().round(2))
