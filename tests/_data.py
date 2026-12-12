"""Synthetic test data."""

import numpy as np
import pandas as pd

from spellmatch.sparse_graph import SparseGraph


def make_points(
    n: int, seed: int = 0, extent: float = 100.0, ndim: int = 2
) -> pd.DataFrame:
    """Uniformly distributed cell centroids, labeled 1..n."""
    rng = np.random.default_rng(seed)
    points = rng.uniform(-extent / 2, extent / 2, size=(n, ndim))
    return pd.DataFrame(
        points,
        index=pd.Index(np.arange(1, n + 1), name="cell"),
        columns=["x", "y", "z"][:ndim],
    )


def make_graph(
    n: int, seed: int = 0, extent: float = 100.0, adj_radius: float = 25.0
) -> SparseGraph:
    """Spatial cell graph of uniformly distributed cell centroids."""
    return SparseGraph.from_points(
        f"graph{seed}", make_points(n, seed=seed, extent=extent), adj_radius
    )
