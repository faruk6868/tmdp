"""Compare TMDP with one-dimensional Dirichlet partitioning at the same target skew.

Both methods aim at skew in `pattern` only. The concentration of the baseline is first matched on
separate seeds, so that the comparison is made at equal target skew. The other two dimensions
then show how much background heterogeneity each method adds.
"""

import numpy as np
import pandas as pd

from tmdp import DimensionSpec, TMDPPartitioner, heterogeneity, interaction_distortion
from tmdp.baselines import per_class_dirichlet
from tmdp.data.synthetic import make_attributes
from tmdp.stats import match_concentration, paired_variance_test

K, TARGET = 10, "pattern"
meta = make_attributes(20_000, dependence=0.3, seed=0)
columns = list(meta.columns)
codes = meta.to_numpy()


def tmdp(seed: int) -> dict[int, np.ndarray]:
    specs = [DimensionSpec(c, alpha=0.5, gamma=float(c == TARGET)) for c in columns]
    return TMDPPartitioner(specs, K, quantity_alpha=5.0, seed=seed).fit(meta).assignments


def baseline(alpha: float, seed: int) -> dict[int, np.ndarray]:
    return per_class_dirichlet(meta[TARGET].to_numpy(), K, alpha, seed)


def target_skew(parts: dict[int, np.ndarray]) -> float:
    return heterogeneity(parts, codes, columns).loc[TARGET, "jsd"]


matching_seeds, seeds = range(1000, 1020), range(30)
goal = float(np.median([target_skew(tmdp(s)) for s in matching_seeds]))
alpha = match_concentration(
    lambda a, s: target_skew(baseline(a, s)), goal, np.geomspace(0.05, 10, 12), matching_seeds)
print(f"Target JSD {goal:.3f} bits, matched baseline concentration {alpha:.3f}\n")

rows = []
for name, draw in (("tmdp", tmdp), ("per_class", lambda s: baseline(alpha, s))):
    for seed in seeds:
        parts = draw(seed)
        rows.append({"partitioner": name, "seed": seed,
                     **heterogeneity(parts, codes, columns)["jsd"],
                     "interaction_distortion": interaction_distortion(parts, codes),
                     "smallest_client": min(map(len, parts.values()))})
table = pd.DataFrame(rows)
print(table.drop(columns="seed").groupby("partitioner").median().round(4).to_string())

# Is the size of the smallest client less predictable under one of the two?
wide = table.pivot(index="seed", columns="partitioner", values="smallest_client")
ratio, p = paired_variance_test(wide["per_class"], wide["tmdp"])
print(f"\nSmallest client, Var(per_class) / Var(tmdp) = {ratio:.2f}, p = {p:.3f}")
