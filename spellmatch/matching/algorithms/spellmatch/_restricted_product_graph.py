import logging
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from ....sparse_graph import SparseGraph

logger = logging.getLogger(__name__.rpartition(".")[0])


@dataclass(eq=False)
class RestrictedProductGraph:
    """Product graph of two spatial cell graphs, restricted to candidate cell pairs.

    The adjacency A = (A1 ⊗ A2)[C, C] of the candidate cell pairs C is constructed
    directly (without the full Kronecker product), together with the distance
    cross-distance term A ⊙ D_distance (Eq. 15, if used) on the same sparsity pattern.
    The degrees (diagonal of the degree matrix D in Eq. 1) are the row sums of A, i.e.
    neighbors are counted within the candidate cell pairs. To save memory, adj and
    distance_cdist share their index arrays (indices, indptr); they must not be
    modified in place (e.g. by sort_indices or eliminate_zeros). ``cell_pairs`` holds
    the sorted flat indices a * n2 + x of the candidate cell pairs.
    """

    cell_pairs: np.ndarray
    adj: sparse.csr_array
    distance_cdist: sparse.csr_array | None

    def __len__(self) -> int:
        return self.adj.shape[0]

    @property
    def degrees(self) -> np.ndarray:
        """Number of adjacent (candidate) cell pairs of each (candidate) cell pair."""
        return np.diff(self.adj.indptr)

    @staticmethod
    def build(
        cell_pairs: np.ndarray,
        graph1: SparseGraph,
        graph2: SparseGraph,
        precision: type,
        distance_cdiff_thres: float | None,
        chunk_size: int = 2**16,
    ) -> "RestrictedProductGraph":
        """Build the product graph for the candidate cell pairs.

        Cell pairs (a, x) and (b, y) are adjacent if a and b are adjacent in graph1 and
        x and y are adjacent in graph2. For each candidate cell pair, all such neighbor
        cell pairs (b, y) are enumerated, and only those that are candidate cell pairs
        are kept. This is done in chunks of at most chunk_size neighbor cell pairs (but
        at least one candidate cell pair per chunk) to bound temporary memory (2**16 was
        fastest in benchmarks, as the temporary arrays fit in the CPU cache).
        """
        n_cell_pairs = len(cell_pairs)
        n2 = len(graph2)
        adj1, adj2 = graph1.adj, graph2.adj
        deg1, deg2 = graph1.degrees, graph2.degrees
        cells1, cells2 = np.divmod(cell_pairs, n2)
        if distance_cdiff_thres is not None:
            assert graph1.dists is not None and graph2.dists is not None
            dists1 = graph1.dists.data.astype(precision)
            dists2 = graph2.dists.data.astype(precision)
        # number of neighbor cell pairs of each candidate cell pair
        counts = deg1[cells1].astype(np.int64) * deg2[cells2]
        max_count = max(int(counts.max()), 1)
        max_index = max(n_cell_pairs, int(counts.sum()))
        index_dtype = np.int32 if max_index < np.iinfo(np.int32).max else np.int64
        cell_pairs_per_chunk = max(chunk_size // max_count, 1)
        indices_chunks = []
        distance_cdist_chunks = []
        degrees = np.zeros(n_cell_pairs, dtype=np.int64)
        for chunk_start in range(0, n_cell_pairs, cell_pairs_per_chunk):
            chunk_stop = min(chunk_start + cell_pairs_per_chunk, n_cell_pairs)
            chunk_counts = counts[chunk_start:chunk_stop]
            # enumerate the neighbor cell pairs (b, y) of each candidate cell pair
            # (a, x), one row per candidate cell pair: the position of a neighbor cell
            # pair within its row is decoded row-major into the edges (a, b) and (x, y)
            # (positions in the CSR arrays of graph1 and graph2), e.g. for neighbors
            # b0, b1 of a and y0, y1, y2 of x into (b0, y0), (b0, y1), (b0, y2),
            # (b1, y0), (b1, y1), (b1, y2)
            rows = np.repeat(np.arange(chunk_start, chunk_stop), chunk_counts)
            pos_in_row = np.arange(len(rows)) - np.repeat(
                np.cumsum(chunk_counts) - chunk_counts, chunk_counts
            )
            row_deg2 = deg2[cells2[rows]]
            edges1 = adj1.indptr[cells1[rows]] + pos_in_row // row_deg2
            edges2 = adj2.indptr[cells2[rows]] + pos_in_row % row_deg2
            # neighbor cell pairs (b, y) as flat indices b * n2 + y (int64: b * n2 may
            # exceed int32)
            neighbor_cell_pairs = (
                adj1.indices[edges1].astype(np.int64) * n2 + adj2.indices[edges2]
            )
            # keep neighbor cell pairs that are candidate cell pairs
            cols = np.searchsorted(cell_pairs, neighbor_cell_pairs)
            np.minimum(cols, n_cell_pairs - 1, out=cols)
            keep = cell_pairs[cols] == neighbor_cell_pairs
            rows, cols, edges1, edges2 = (
                rows[keep],
                cols[keep],
                edges1[keep],
                edges2[keep],
            )
            degrees[chunk_start:chunk_stop] = np.bincount(
                rows - chunk_start, minlength=chunk_stop - chunk_start
            )
            indices_chunks.append(cols.astype(index_dtype))
            if distance_cdiff_thres is not None:
                chunk_distance_cdist = dists1[edges1] - dists2[edges2]
                chunk_distance_cdist /= precision(distance_cdiff_thres)
                np.square(chunk_distance_cdist, out=chunk_distance_cdist)
                np.minimum(chunk_distance_cdist, 1, out=chunk_distance_cdist)
                distance_cdist_chunks.append(chunk_distance_cdist)
        indices = np.concatenate(indices_chunks)
        del indices_chunks
        distance_cdist_data = None
        if distance_cdiff_thres is not None:
            distance_cdist_data = np.concatenate(distance_cdist_chunks)
            del distance_cdist_chunks
        indptr = np.concatenate(([0], np.cumsum(degrees))).astype(index_dtype)
        adj = sparse.csr_array(
            (np.ones(len(indices), dtype=precision), indices, indptr),
            shape=(n_cell_pairs, n_cell_pairs),
        )
        distance_cdist = None
        if distance_cdist_data is not None:
            distance_cdist = sparse.csr_array(
                (distance_cdist_data, indices, indptr),
                shape=(n_cell_pairs, n_cell_pairs),
            )
        logger.debug(
            f"Restricted product graph: {n_cell_pairs} cell pairs, {len(indices)} edges"
        )
        return RestrictedProductGraph(
            cell_pairs=cell_pairs, adj=adj, distance_cdist=distance_cdist
        )
