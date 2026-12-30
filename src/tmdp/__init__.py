"""TMDP: Tilted Multi-Dimensional Dirichlet Partitioning for federated learning experiments."""

from .metrics import control_report, delta_v, heterogeneity, interaction_distortion
from .partitioner import DimensionSpec, PartitionResult, TMDPPartitioner

__all__ = [
    "DimensionSpec",
    "PartitionResult",
    "TMDPPartitioner",
    "control_report",
    "delta_v",
    "heterogeneity",
    "interaction_distortion",
]
__version__ = "0.1.0"
