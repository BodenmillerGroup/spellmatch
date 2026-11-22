import numpy as np

from ._kronecker_product_graph import KroneckerProductGraph
from ._restricted_product_graph import RestrictedProductGraph


class NormalizedSimilarityMatrix:
    """Matrix-free W~ = D^(-1/2) (A - W) D^(-1/2).

    W = A * (c_v + c_v' + w_d * M_vv') / T, where c is the weighted sum of the
    cross-distances of the cell pairs (e.g. degree, intensity), M the distance
    cross-distances between neighboring cell pairs (distance_cdist, on the edges of A)
    with weight w_d, and T = 2 * (sum of the cell pair weights) + w_d the total weight,
    so that the entries of A - W lie in [0, 1]. Since the cell pair terms are separable,
    W~ s = D^(-1/2) (A - W) u with u = D^(-1/2) s and
    (A - W) u = (1 - c / T) * (A u) - A (c * u) / T - w_d / T * (M u).
    """

    def __init__(
        self,
        product_graph: RestrictedProductGraph | KroneckerProductGraph,
        cell_pair_cdists: list[tuple[float, np.ndarray]],
        distance_weight: float,
        precision: type,
    ) -> None:
        """Initialize from the product graph and the cross-distances.

        cell_pair_cdists holds pairs of weights and cross-distances of the cell pairs
        (in the order of the product graph); distance_weight is the weight of the
        distance cross-distances of the product graph (distance_cdist).
        """
        self.product_graph = product_graph
        deg = product_graph.degrees.astype(precision)
        self.deg_inv_sqrt = np.power(deg, -0.5, out=np.zeros_like(deg), where=deg != 0)
        total_weight = 0.0
        cell_pair_cdist = None
        for weight, cdist in cell_pair_cdists:
            weighted_cdist = precision(weight) * cdist.ravel()
            if cell_pair_cdist is None:
                cell_pair_cdist = weighted_cdist
            else:
                cell_pair_cdist += weighted_cdist
            total_weight += 2 * weight
        total_weight += distance_weight
        self.rel_cell_pair_cdist = None
        if cell_pair_cdist is not None:
            cell_pair_cdist /= precision(total_weight)
            self.rel_cell_pair_cdist = cell_pair_cdist
        self.rel_distance_weight = None
        if distance_weight > 0:
            self.rel_distance_weight = precision(distance_weight / total_weight)

    def __matmul__(self, s: np.ndarray) -> np.ndarray:
        u = self.deg_inv_sqrt * s
        result = self.product_graph.adj @ u
        if self.rel_cell_pair_cdist is not None:
            result *= 1 - self.rel_cell_pair_cdist
            result -= self.product_graph.adj @ (self.rel_cell_pair_cdist * u)
        if self.rel_distance_weight is not None:
            result -= self.rel_distance_weight * (self.product_graph.distance_cdist @ u)
        return result * self.deg_inv_sqrt
