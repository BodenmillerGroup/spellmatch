import logging
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from ....sparse_graph import SparseGraph

logger = logging.getLogger(__name__.rpartition(".")[0])


class _KroneckerProduct:
    """Kronecker product A1 ⊗ A2 of two sparse matrices, applied matrix-free.

    For a vector v of length n1 * n2 with v[a * n2 + x] = V[a, x] (row-major),
    (A1 ⊗ A2) v = vec(A1 V A2^T).
    """

    def __init__(self, matrix1: sparse.csr_array, matrix2: sparse.csr_array) -> None:
        self.matrix1 = matrix1
        self.matrix2 = matrix2

    def __matmul__(self, v: np.ndarray) -> np.ndarray:
        n1, n2 = self.matrix1.shape[0], self.matrix2.shape[0]
        return (self.matrix2 @ (self.matrix1 @ v.reshape(n1, n2)).T).T.ravel()


class _KroneckerDistanceCrossDistance:
    """Distance cross-distance term of the product graph of all cell pairs.

    The distance cross-distance term M = A ⊙ D_distance (Eq. 15) of the product graph
    adjacency A = A1 ⊗ A2: for neighboring cell pairs (a, x) and (b, y),
    M(v, w) = min(Y, 1) with Y = ((E1(a, b) - E2(x, y)) / θ)^2, the spatial cell-cell
    distances E1, E2 of the neighbors (Eqs. 13-14) and θ = distance_cdiff_thres. It is
    applied matrix-free as M u = (A ⊙ Y) u - C u with the correction
    C = A ⊙ max(Y - 1, 0):

    - A ⊙ Y = ((E1^2 ⊗ A2) - 2 (E1 ⊗ E2) + (A1 ⊗ E2^2)) / θ^2 (expansion of Eq. 15a,
      with element-wise squares E1^2, E2^2 on the edges of the cell graphs)
    - C is nonzero only for neighboring cell pairs whose neighbor distances differ by
      more than θ and is stored as a sparse matrix (see build)

    Both are computed in float64, as they are prone to cancellation in float32 (Y can
    be much larger than 1).
    """

    def __init__(
        self,
        graph1: SparseGraph,
        graph2: SparseGraph,
        distance_cdiff_thres: float,
        correction: sparse.csr_array | None,
    ) -> None:
        assert graph1.dists is not None and graph2.dists is not None
        adj1 = graph1.adj.astype(np.float64)
        adj2 = graph2.adj.astype(np.float64)
        dists1 = graph1.dists.astype(np.float64)
        dists2 = graph2.dists.astype(np.float64)
        self.dists1_dists2 = _KroneckerProduct(dists1, dists2)
        self.squared_dists1_adj2 = _KroneckerProduct(dists1.power(2), adj2)
        self.adj1_squared_dists2 = _KroneckerProduct(adj1, dists2.power(2))
        self.distance_cdiff_thres = distance_cdiff_thres
        self.correction = correction

    def __matmul__(self, u: np.ndarray) -> np.ndarray:
        u64 = u.astype(np.float64)
        result = self.squared_dists1_adj2 @ u64
        result -= 2 * (self.dists1_dists2 @ u64)
        result += self.adj1_squared_dists2 @ u64
        result /= self.distance_cdiff_thres**2
        if self.correction is not None:
            # only one triangle of the symmetric correction is stored (see build)
            result -= self.correction @ u64 + self.correction.T @ u64
        return result.astype(u.dtype)

    @staticmethod
    def build(
        graph1: SparseGraph,
        graph2: SparseGraph,
        distance_cdiff_thres: float,
        chunk_size: int = 2**16,
    ) -> "_KroneckerDistanceCrossDistance":
        """Build the distance cross-distance term, including the sparse correction C.

        C is symmetric, so only its entries for the edges (a, b) of graph1 with a <= b
        are stored, and C is applied as C u + C^T u (entries with a == b are in both C
        and C^T, so they are halved). For each such edge (a, b), C is nonzero for the
        edges (x, y) of graph2 with distances E2(x, y) < E1(a, b) - θ or
        E2(x, y) > E1(a, b) + θ, i.e. for a prefix and a suffix of the edges of graph2
        sorted by distance. These are enumerated in chunks of source cells a (see
        RestrictedProductGraph.build), whose rows a * n2 + x are contiguous: each chunk
        is converted to CSR (a counting sort by row) and copied into the arrays of C,
        which are allocated at their final size. This assumes undirected graphs
        (symmetric adjacency and distances).
        """
        assert graph1.dists is not None and graph2.dists is not None
        n1, n2 = len(graph1), len(graph2)
        n_cell_pairs = n1 * n2
        thres = np.float64(distance_cdiff_thres)
        # edges (a, b) of graph1 with a <= b
        edge_rows1 = np.repeat(np.arange(n1), graph1.degrees)
        upper = edge_rows1 <= graph1.adj.indices
        edge_rows1 = edge_rows1[upper]
        edge_cols1 = graph1.adj.indices[upper]
        edge_dists1 = graph1.dists.data[upper].astype(np.float64)
        # edges (x, y) of graph2, sorted by distance
        dist_order = np.argsort(graph2.dists.data, kind="stable")
        edge_rows2 = np.repeat(np.arange(n2), graph2.degrees)[dist_order]
        edge_cols2 = graph2.adj.indices[dist_order]
        edge_dists2 = graph2.dists.data[dist_order].astype(np.float64)
        # the edges (x, y) of each edge (a, b) with a nonzero correction are the sorted
        # edges [0, lo) and [hi, n_edges2) of graph2
        n_edges2 = len(edge_dists2)
        lo = np.searchsorted(edge_dists2, edge_dists1 - thres, side="left")
        hi = np.searchsorted(edge_dists2, edge_dists1 + thres, side="right")
        # number of correction entries of each edge (a, b)
        counts = lo + (n_edges2 - hi)
        n_entries = int(counts.sum())
        correction = None
        if n_entries > 0:
            max_index = max(n_cell_pairs, n_entries)
            index_dtype = np.int32 if max_index < np.iinfo(np.int32).max else np.int64
            indptr = np.zeros(n_cell_pairs + 1, dtype=index_dtype)
            indices = np.empty(n_entries, dtype=index_dtype)
            data = np.empty(n_entries, dtype=np.float64)
            cell_counts = np.bincount(edge_rows1, weights=counts, minlength=n1)
            cell_edge_starts = np.searchsorted(edge_rows1, np.arange(n1 + 1))
            cells_per_chunk = max(chunk_size // max(int(cell_counts.max()), 1), 1)
            chunk_entries_start = 0
            for chunk_start in range(0, n1, cells_per_chunk):
                chunk_stop = min(chunk_start + cells_per_chunk, n1)
                chunk_edges1 = np.arange(
                    cell_edge_starts[chunk_start], cell_edge_starts[chunk_stop]
                )
                chunk_counts = counts[chunk_edges1]
                # enumerate the edges (x, y) of each edge (a, b), as positions in the
                # sorted edges of graph2 ([0, lo) followed by [hi, n_edges2))
                edges1 = np.repeat(chunk_edges1, chunk_counts)
                entry_pos = np.arange(len(edges1)) - np.repeat(
                    np.cumsum(chunk_counts) - chunk_counts, chunk_counts
                )
                edges2 = entry_pos + (hi[edges1] - lo[edges1]) * (
                    entry_pos >= lo[edges1]
                )
                # rows a * n2 + x (relative to the chunk) and columns b * n2 + y
                # (int64: b * n2 may exceed int32)
                rows = (edge_rows1[edges1] - chunk_start).astype(np.int64) * n2
                rows += edge_rows2[edges2]
                cols = edge_cols1[edges1].astype(np.int64) * n2 + edge_cols2[edges2]
                chunk_data = (edge_dists1[edges1] - edge_dists2[edges2]) / thres
                np.square(chunk_data, out=chunk_data)
                chunk_data -= 1
                # rounding errors at the boundary |E1(a, b) - E2(x, y)| = θ
                np.maximum(chunk_data, 0, out=chunk_data)
                # edges with a == b are in both C and C^T
                chunk_data[edge_rows1[edges1] == edge_cols1[edges1]] /= 2
                chunk_correction = sparse.coo_array(
                    (chunk_data, (rows, cols)),
                    shape=((chunk_stop - chunk_start) * n2, n_cell_pairs),
                ).tocsr()
                chunk_entries_stop = chunk_entries_start + chunk_correction.nnz
                chunk_rows = slice(chunk_start * n2 + 1, chunk_stop * n2 + 1)
                indptr[chunk_rows] = chunk_correction.indptr[1:]
                indptr[chunk_rows] += chunk_entries_start
                indices[chunk_entries_start:chunk_entries_stop] = (
                    chunk_correction.indices
                )
                data[chunk_entries_start:chunk_entries_stop] = chunk_correction.data
                chunk_entries_start = chunk_entries_stop
            correction = sparse.csr_array(
                (data, indices, indptr), shape=(n_cell_pairs, n_cell_pairs)
            )
        logger.debug(f"Distance cross-distance correction: {n_entries} entries")
        return _KroneckerDistanceCrossDistance(
            graph1, graph2, distance_cdiff_thres, correction
        )


@dataclass(eq=False)
class KroneckerProductGraph:
    """Product graph of two spatial cell graphs, applied matrix-free.

    For all cell pairs, the adjacency of the product graph is the Kronecker product
    A = A1 ⊗ A2, which is applied without constructing it (see _KroneckerProduct), with
    degrees deg1 ⊗ deg2 (diagonal of the degree matrix D in Eq. 1). This needs memory
    O(n1 n2) instead of O(nnz(A1) nnz(A2)), except for the correction of the distance
    cross-distance term (see _KroneckerDistanceCrossDistance).
    """

    adj: _KroneckerProduct
    degrees: np.ndarray
    distance_cdist: _KroneckerDistanceCrossDistance | None

    def __len__(self) -> int:
        return len(self.degrees)

    @staticmethod
    def build(
        graph1: SparseGraph,
        graph2: SparseGraph,
        precision: type,
        distance_cdiff_thres: float | None,
    ) -> "KroneckerProductGraph":
        """Build the product graph of all cell pairs.

        The distance cross-distance term is only built if distance_cdiff_thres is
        given.
        """
        adj = _KroneckerProduct(
            graph1.adj.astype(precision), graph2.adj.astype(precision)
        )
        degrees = np.multiply.outer(
            graph1.degrees.astype(np.int64), graph2.degrees
        ).ravel()
        distance_cdist = None
        if distance_cdiff_thres is not None:
            distance_cdist = _KroneckerDistanceCrossDistance.build(
                graph1, graph2, distance_cdiff_thres
            )
        return KroneckerProductGraph(
            adj=adj, degrees=degrees, distance_cdist=distance_cdist
        )
