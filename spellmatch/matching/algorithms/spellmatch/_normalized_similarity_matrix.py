import numpy as np

from ._kronecker_product_graph import KroneckerProductGraph
from ._restricted_product_graph import RestrictedProductGraph


class NormalizedSimilarityMatrix:
    """Matrix-free W~ = D^(-1/2) W D^(-1/2), the symmetric normalized matrix of W.

    W is the cell pair similarity matrix (Eq. 2) of the product graph with adjacency A
    and degree matrix D (Eq. 1),
    W = A ⊙ (w_degree W_degree + w_intensity W_intensity + w_distance W_distance) / T,
    with the cross-similarities W_x = J - D_x of the cross-distances D_x (Eqs. 7, 12,
    16) and the total weight T = 2 w_degree + 2 w_intensity + w_distance (only the
    weights of the cross-distances used), so that the entries of W lie in [0, 1].
    For cell pairs v = (a, x) and w = (b, y), this is
    W(v, w) = A(v, w) (1 - (c(v) + c(w) + w_distance M(v, w)) / T), where
    c = w_degree D_degree + w_intensity D_intensity is the weighted sum of the
    cross-distances of the cell pairs (Eqs. 6, 11) and M = A ⊙ D_distance the distance
    cross-distance term (distance_cdist, Eq. 15). Since the cell pair terms are
    separable, W~ s = D^(-1/2) W u with u = D^(-1/2) s and
    W u = (1 - c / T) * (A u) - A (c * u) / T - w_distance / T * (M u).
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
        (e.g. w_degree and D_degree, in the order of the product graph); distance_weight
        is the weight w_distance of the distance cross-distance term (distance_cdist).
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
