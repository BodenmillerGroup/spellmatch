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


def make_intensities(
    n: int, n_markers: int, seed: int = 0, index: pd.Index | None = None
) -> pd.DataFrame:
    """Log-normally distributed mean cell intensities of markers m0..m(n_markers-1)."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.lognormal(size=(n, n_markers)),
        index=index if index is not None else pd.Index(np.arange(1, n + 1)),
        columns=[f"m{i}" for i in range(n_markers)],
    )


def make_point_pair(
    n: int = 60,
    seed: int = 0,
    rotation_deg: float = 3.0,
    translation: tuple[float, float] = (2.0, -1.0),
    noise: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Source and target points of the same cells, related by a rigid transform.

    The target points are the source points under the transform, with noise.
    """
    source_points = make_points(n, seed=seed)
    angle = np.deg2rad(rotation_deg)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    rng = np.random.default_rng(seed + 1)
    target_points = source_points.copy()
    target_points[:] = (
        source_points.to_numpy() @ rotation.T
        + np.asarray(translation)
        + rng.normal(scale=noise, size=source_points.shape)
    )
    return source_points, target_points
