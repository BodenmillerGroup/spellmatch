import logging
import warnings
from collections.abc import Callable, MutableMapping
from enum import Enum
from timeit import default_timer as timer
from typing import Any, Literal

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import linear_sum_assignment
from scipy.spatial import KDTree, distance
from shapely.geometry import Polygon
from skimage.transform import ProjectiveTransform
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import TruncatedSVD
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import NearestNeighbors

from ...._spellmatch import hookimpl
from ....sparse_graph import SparseGraph
from ....utils import make_unique_names
from .._algorithms import (
    IterativeGraphMatchingAlgorithm,
    MaskMatchingAlgorithm,
    SpellmatchMatchingAlgorithmException,
)
from ._cell_pair_cross_distances import CellPairCrossDistances
from ._kronecker_product_graph import KroneckerProductGraph
from ._normalized_similarity_matrix import NormalizedSimilarityMatrix
from ._restricted_product_graph import RestrictedProductGraph

logger = logging.getLogger(__name__.rpartition(".")[0])


@hookimpl
def spellmatch_get_mask_matching_algorithm(
    name: str | None,
) -> type[MaskMatchingAlgorithm] | None | list[str]:
    algorithms = {
        "spellmatch": Spellmatch,
    }
    if name is not None:
        return algorithms.get(name)
    return list(algorithms.keys())


class Spellmatch(IterativeGraphMatchingAlgorithm):
    """Spellmatch algorithm for matching spatial cell representations.

    Implements Algorithm 1 of the Spellmatch manuscript (Windhager and Bodenmiller, in
    preparation), based on FINAL (Zhang and Tong, 2018). The cells of the two images
    form spatial cell graphs with adjacency matrices A1, A2 (cells at a spatial
    distance of at most adj_radius are adjacent). The cell alignment scores
    s = vec(S), S of shape (n1, n2), with s(v) for the cell pair v = n2 * a + x of a
    source cell a and a target cell x (0-based), minimize the objective (Eq. 3)

        J(s) = alpha * s^T (I - W~) s + (1 - alpha) * ||s - h||^2,

    where W~ = D^(-1/2) W D^(-1/2) is the symmetric normalized cell pair similarity
    matrix W (Eq. 2, see NormalizedSimilarityMatrix) of the product graph with
    adjacency A = A1 ⊗ A2 and degree matrix D, and h is the spatial alignment prior
    (Eqs. 17-19). The objective is minimized by the fixed point iteration
    s <- alpha * W~ s + (1 - alpha) * h. This is embedded in a rigid graph alignment
    scheme (IterativeGraphMatchingAlgorithm): after each iteration i, the spatial
    transform T^(i) is estimated from the top-matched cells, and used for the spatial
    prior, the maximum spatial cross-distance and the intensity cross-distance from
    all markers in the next iteration.

    Deviations from the manuscript:

    - max_spatial_cdist (d_max) is a hard constraint: the optimization is restricted
      to the candidate cell pairs within d_max under T^(i-1) (with the degrees of the
      restricted product graph), and all other cell pairs receive a score of zero;
      in the manuscript, d_max only initializes s
    - s is initialized uniformly (over the candidate cell pairs), and alpha must lie
      in [0, 1)
    - by default, the shared-marker intensity cross-distance compares rank-k_SVD
      reconstructions (as in Zhu et al.), and the all-marker intensity cross-distance
      uses cosine distances (see SharedIntensityMetric and AllIntensityMetric); for
      one- or two-dimensional embeddings, thresholded differences or cosine distances
      are used instead (see _compute_embedding_cdist)
    - W~ is applied matrix-free instead of being stored (see RestrictedProductGraph
      and KroneckerProductGraph)
    - the rigid graph alignment converges on the relative change in S (scores_tol)

    The parameters are described in the documentation (Algorithms > Graph matching).
    """

    class SharedIntensityMetric(Enum):
        """Metric of the shared-marker intensity cross-distance (Eq. 9)."""

        # Pearson correlation distance across the SVD embedding coordinates
        CORRELATION = "correlation"
        # cosine distance between the SVD embeddings (equivalent to the cosine distance
        # between the rank-k SVD reconstructions)
        COSINE = "cosine"
        # Pearson correlation distance across markers between the rank-k SVD
        # reconstructions (as in Zhu et al.)
        RECONSTRUCTED_CORRELATION = "reconstructed_correlation"

    class AllIntensityMetric(Enum):
        """Metric of the all-marker intensity cross-distance (Eq. 10)."""

        # Pearson correlation distance across the CCA embedding coordinates
        CORRELATION = "correlation"
        # cosine distance between the CCA embeddings
        COSINE = "cosine"

    def __init__(
        self,
        *,
        point_feature: str = "centroid",
        intensity_feature: str = "intensity_mean",
        intensity_transform: str | Callable[[np.ndarray], np.ndarray] | None = None,
        transform_type: str = "rigid",
        transform_estim_type: str = "max_score",
        transform_estim_k_best: int = 50,
        max_iter: int = 50,
        scores_tol: float | None = 1e-3,
        transform_tol: float | None = None,
        filter_outliers: bool = True,
        adj_radius: float = 15,
        alpha: float = 0.8,
        spatial_cdist_prior_thres: float | None = None,
        max_spatial_cdist: float | None = None,
        degree_weight: float = 0,
        degree_cdiff_thres: int = 3,
        intensity_weight: float = 0,
        intensity_interp_lmd: int | float = 11,
        intensity_interp_cca_n_components: int = 10,
        intensity_shared_pca_n_components: int = 5,
        intensity_shared_metric: str = "reconstructed_correlation",
        intensity_all_cca_fit_k_closest: int = 500,
        intensity_all_cca_fit_k_most_certain: int = 100,
        intensity_all_cca_n_components: int = 10,
        intensity_all_metric: str = "cosine",
        intensity_1d_cdiff_thres_sd: float = 2.0,
        distance_weight: float = 0,
        distance_cdiff_thres: float = 5,
        cca_max_iter: int = 500,
        cca_tol: float = 1e-6,
        opt_max_iter: int = 200,
        opt_tol: float = 1e-6,
        precision: str = "float32",
    ) -> None:
        super().__init__(
            point_feature=point_feature,
            intensity_feature=intensity_feature,
            intensity_transform=intensity_transform,
            transform_type=transform_type,
            transform_estim_type=transform_estim_type,
            transform_estim_k_best=transform_estim_k_best,
            max_iter=max_iter,
            scores_tol=scores_tol,
            transform_tol=transform_tol,
            filter_outliers=filter_outliers,
            adj_radius=adj_radius,
        )
        self.alpha = alpha
        self.spatial_cdist_prior_thres = spatial_cdist_prior_thres
        self.max_spatial_cdist = max_spatial_cdist
        self.degree_weight = degree_weight
        self.degree_cdiff_thres = degree_cdiff_thres
        self.intensity_weight = intensity_weight
        self.intensity_interp_lmd = intensity_interp_lmd
        self.intensity_interp_cca_n_components = intensity_interp_cca_n_components
        self.intensity_shared_pca_n_components = intensity_shared_pca_n_components
        self.intensity_shared_metric = self.SharedIntensityMetric(
            intensity_shared_metric
        )
        self.intensity_all_cca_fit_k_closest = intensity_all_cca_fit_k_closest
        self.intensity_all_cca_fit_k_most_certain = intensity_all_cca_fit_k_most_certain
        self.intensity_all_cca_n_components = intensity_all_cca_n_components
        self.intensity_all_metric = self.AllIntensityMetric(intensity_all_metric)
        self.intensity_1d_cdiff_thres_sd = intensity_1d_cdiff_thres_sd
        self.distance_weight = distance_weight
        self.distance_cdiff_thres = distance_cdiff_thres
        self.cca_max_iter = cca_max_iter
        self.cca_tol = cca_tol
        self.opt_max_iter = opt_max_iter
        self.opt_tol = opt_tol
        self.precision = np.dtype(precision).type
        self._current_source_points: pd.DataFrame | None = None
        self._current_target_points: pd.DataFrame | None = None
        self._warned: set[str] = set()

    def _warn_once(self, key: str, message: str) -> None:
        """Log a warning once per matching run (e.g., not for every lambda value)."""
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(message)

    def match_points(
        self,
        source_name: str,
        target_name: str,
        source_points: pd.DataFrame,
        target_points: pd.DataFrame,
        source_bbox: Polygon | None = None,
        target_bbox: Polygon | None = None,
        source_intensities: pd.DataFrame | None = None,
        target_intensities: pd.DataFrame | None = None,
        prior_transform: ProjectiveTransform | Literal["estimate"] | None = None,
        cache: MutableMapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], xr.DataArray]:
        """Match point sets (see IterativePointsMatchingAlgorithm.match_points)."""
        self._warned.clear()  # warnings are logged once per matching run
        return super().match_points(
            source_name,
            target_name,
            source_points,
            target_points,
            source_bbox=source_bbox,
            target_bbox=target_bbox,
            source_intensities=source_intensities,
            target_intensities=target_intensities,
            prior_transform=prior_transform,
            cache=cache,
        )

    def _match_graphs_from_points(
        self,
        source_name: str,
        target_name: str,
        source_points: pd.DataFrame,
        target_points: pd.DataFrame,
        source_intensities: pd.DataFrame | None,
        target_intensities: pd.DataFrame | None,
        prior_transform: ProjectiveTransform | None,
        cache: MutableMapping[str, Any] | None,
    ) -> tuple[dict[str, Any], xr.DataArray]:
        """Match the cell graphs constructed from the given points.

        The source points are already transformed by the current spatial transform
        T^(i-1); they are kept for computing spatial cross-distances while matching.
        """
        self._current_source_points = source_points
        self._current_target_points = target_points
        info, scores = super()._match_graphs_from_points(
            source_name,
            target_name,
            source_points,
            target_points,
            source_intensities,
            target_intensities,
            prior_transform,
            cache,
        )
        self._current_source_points = None
        self._current_target_points = None
        return info, scores

    def _match_graphs(
        self,
        source_graph: SparseGraph,
        target_graph: SparseGraph,
        source_intensities: pd.DataFrame | None,
        target_intensities: pd.DataFrame | None,
        prior_transform: ProjectiveTransform | None,
        cache: MutableMapping[str, Any] | None,
    ) -> tuple[dict[str, Any], xr.DataArray]:
        """Match the cell graphs in one iteration i of the rigid graph alignment.

        Finds the candidate cell pairs (within max_spatial_cdist under the current
        spatial transform T^(i-1), or all cell pairs), computes the cross-distances of
        the (candidate) cell pairs (degree: Eq. 6, intensity: Eqs. 9-10) and the
        product graph (restricted to the candidate cell pairs, or applied via Kronecker
        products for all cell pairs), and optimizes the cell alignment scores for the
        given or an automatically selected λ (Eq. 11). Without a spatial transform
        (prior_transform is None, i.e. in the first iteration with
        prior_transform="estimate"), the spatial prior, max_spatial_cdist and the
        intensity cross-distance from all markers are not used. For unchanged cell
        graphs, the shared-marker cell embeddings and the product graph are cached
        across iterations.
        """
        if self.distance_weight > 0 and (
            source_graph.dists is None or target_graph.dists is None
        ):
            raise SpellmatchException(
                "Distances are required for computing their cross-distance"
            )
        cache = cache if cache is not None else {}
        if (
            cache.get("cdist_source_graph") is not source_graph
            or cache.get("cdist_target_graph") is not target_graph
        ):
            cache.pop("product_graph", None)
            cache.pop("intensity_cdist_shared", None)
            cache["cdist_source_graph"] = source_graph
            cache["cdist_target_graph"] = target_graph
        if "intensity_cdist_shared" not in cache:
            cache["intensity_cdist_shared"] = None
            if self.intensity_weight > 0.0 and self.intensity_interp_lmd != 0.0:
                if source_intensities is None or target_intensities is None:
                    raise SpellmatchException(
                        "Intensities are required for computing their cross-distance"
                    )
                logger.debug("Computing intensity cross-distance (shared markers)")
                cache["intensity_cdist_shared"] = self._compute_intensity_cdist_shared(
                    source_intensities, target_intensities
                )
        n1 = len(source_graph)
        n2 = len(target_graph)
        # spatial cross-distances L (Eq. 17) of the candidate cell pairs within d_max
        # (hard constraint) or of all cell pairs (for the spatial prior only)
        spatial_cdist = None
        cell_pairs = None
        if (
            self.alpha != 1.0 and self.spatial_cdist_prior_thres is not None
        ) or self.max_spatial_cdist is not None:
            if (
                self._current_source_points is None
                or self._current_target_points is None
            ):
                raise SpellmatchException(
                    "Computing spatial cross-distance requires running Spellmatch "
                    "in point set registration or mask matching mode"
                )
            source_points = self._current_source_points.to_numpy(self.precision)
            target_points = self._current_target_points.to_numpy(self.precision)
            if prior_transform is None:
                logger.info(
                    "No spatial transform available, not using the spatial prior "
                    "and the maximum spatial cross-distance in this iteration"
                )
            elif self.max_spatial_cdist is not None:
                logger.debug("Finding candidate cell pairs")
                cell_pairs, spatial_cdist = self._find_candidate_cell_pairs(
                    source_points, target_points
                )
            else:
                logger.debug("Computing spatial cross-distance")
                spatial_cdist = np.asarray(
                    distance.cdist(source_points, target_points), dtype=self.precision
                )
        if cell_pairs is not None:
            logger.info(
                f"Restricting to {len(cell_pairs)} of {n1 * n2} candidate cell pairs"
            )
        # cross-distances of the (candidate) cell pairs: degree (Eq. 6), shared-marker
        # intensity (Eq. 9) and all-marker intensity (Eq. 10)
        degree_cdist = None
        if self.degree_weight > 0.0:
            logger.debug("Computing degree cross-distance")
            degree_cdist = self._compute_degree_cdist(
                source_graph.degrees.astype(self.precision),
                target_graph.degrees.astype(self.precision),
                cell_pairs,
            )
        intensity_cdist_shared = None
        if cache["intensity_cdist_shared"] is not None:
            intensity_cdist_shared = cache["intensity_cdist_shared"].compute(cell_pairs)
        intensity_cdist_all = None
        if self.intensity_weight > 0.0 and self.intensity_interp_lmd != 1.0:
            if source_intensities is None or target_intensities is None:
                raise SpellmatchException(
                    "Intensities are required for computing their cross-distance"
                )
            if (
                self._current_source_points is None
                or self._current_target_points is None
            ):
                raise SpellmatchException(
                    "Computing intensity cross-distances on all markers requires "
                    "running Spellmatch in point set registration mode"
                )
            if prior_transform is None:
                logger.info(
                    "No spatial transform available, not using the intensity "
                    "cross-distance from all markers in this iteration"
                )
            else:
                logger.debug("Computing intensity cross-distance (all markers)")
                intensity_cdist_all = self._compute_intensity_cdist_all(
                    self._current_source_points,
                    self._current_target_points,
                    source_intensities,
                    target_intensities,
                ).compute(cell_pairs)
        product_graph = cache.get("product_graph")
        if cell_pairs is not None:
            if not isinstance(
                product_graph, RestrictedProductGraph
            ) or not np.array_equal(product_graph.cell_pairs, cell_pairs):
                logger.debug("Constructing restricted product graph")
                product_graph = RestrictedProductGraph.build(
                    cell_pairs,
                    source_graph,
                    target_graph,
                    self.precision,
                    self.distance_cdiff_thres if self.distance_weight > 0 else None,
                )
        else:
            if not isinstance(product_graph, KroneckerProductGraph):
                logger.debug("Constructing Kronecker product graph")
                product_graph = KroneckerProductGraph.build(
                    source_graph,
                    target_graph,
                    self.precision,
                    self.distance_cdiff_thres if self.distance_weight > 0 else None,
                )
        cache["product_graph"] = product_graph
        if (
            intensity_cdist_shared is None
            or intensity_cdist_all is None
            or 0 <= self.intensity_interp_lmd <= 1
        ):
            # effective lambda (None if intensities are not used)
            if intensity_cdist_shared is not None and intensity_cdist_all is not None:
                lmd = self.intensity_interp_lmd
            elif intensity_cdist_shared is not None:
                lmd = 1.0  # shared markers only
            elif intensity_cdist_all is not None:
                lmd = 0.0  # all markers only
            else:
                lmd = None
            info, scores_data = self._match_graphs_for_lambda(
                n1,
                n2,
                cell_pairs,
                product_graph,
                degree_cdist,
                intensity_cdist_shared,
                intensity_cdist_all,
                spatial_cdist,
                lmd,
            )
        else:
            # automatic λ selection: for n_λ-sel^(try) regularly spaced λ values, match
            # the cells, assign them naively (linear sum assignment), fit a CCA on the
            # assigned cell pairs and select the λ with the largest mean of the top
            # n_λ-sel^(cancor) canonical correlations
            lmd = None
            info = None
            scores_data = None
            cancor_mean = None
            n_components = self.intensity_interp_cca_n_components
            n_source_features = len(source_intensities.columns)
            if n_components > n_source_features:
                self._warn_once(
                    "lambda_cca_source_features",
                    f"Requested number of intensity components for lambda estimation "
                    f"({n_components}) is larger than the number of source intensity "
                    f"features ({n_source_features}), continuing with "
                    f"{n_source_features} intensity components",
                )
                n_components = n_source_features
            n_target_features = len(target_intensities.columns)
            if n_components > n_target_features:
                self._warn_once(
                    "lambda_cca_target_features",
                    f"Requested number of intensity components for lambda estimation "
                    f"({n_components}) is larger than the number of target intensity "
                    f"features ({n_target_features}), continuing with "
                    f"{n_target_features} intensity components",
                )
                n_components = n_target_features
            for current_lmd in np.linspace(0, 1, int(self.intensity_interp_lmd)):
                logger.debug(f"Evaluating lambda={current_lmd:.3g}")
                current_info, current_scores_data = self._match_graphs_for_lambda(
                    n1,
                    n2,
                    cell_pairs,
                    product_graph,
                    degree_cdist,
                    intensity_cdist_shared,
                    intensity_cdist_all,
                    spatial_cdist,
                    current_lmd,
                )
                row_ind, col_ind = linear_sum_assignment(
                    current_scores_data, maximize=True
                )
                nonzero_mask = current_scores_data[row_ind, col_ind] > 0
                row_ind, col_ind = row_ind[nonzero_mask], col_ind[nonzero_mask]
                cca, cca_intensities1, cca_intensities2 = self._fit_cca(
                    n_components,
                    source_intensities.iloc[row_ind, :],
                    target_intensities.iloc[col_ind, :],
                )
                current_cancor_mean = np.mean(
                    np.diagonal(
                        np.corrcoef(cca_intensities1, cca_intensities2, rowvar=False),
                        offset=cca.n_components,
                    )
                )
                logger.debug(f"Canonical correlations mean={current_cancor_mean:.6f}")
                if cancor_mean is None or current_cancor_mean > cancor_mean:
                    lmd = current_lmd
                    info = current_info
                    scores_data = current_scores_data
                    cancor_mean = current_cancor_mean
            logger.info(f"Best lambda={lmd:.3g} (CC mean={cancor_mean:.6f})")
        source_name, target_name = make_unique_names(
            source_graph.name or "source", target_graph.name or "target"
        )
        scores = xr.DataArray(
            data=scores_data,
            coords={source_name: source_graph.labels, target_name: target_graph.labels},
        )
        return info, scores

    def _match_graphs_for_lambda(
        self,
        n1: int,
        n2: int,
        cell_pairs: np.ndarray | None,
        product_graph: RestrictedProductGraph | KroneckerProductGraph,
        degree_cdist: np.ndarray | None,
        intensity_cdist_shared: np.ndarray | None,
        intensity_cdist_all: np.ndarray | None,
        spatial_cdist: np.ndarray | None,
        lmd: float | None,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Optimize the cell alignment scores for a given λ (fixed point iteration).

        The intensity cross-distances are combined as
        D_intensity = λ D_intensity^(shared) + (1 - λ) D_intensity^(all) (Eq. 11). The
        spatial prior is h = vec(H) with H = 1 - min((L / θ_prior)^2, 1) for the spatial
        cross-distances L under the current transform, normalized to sum to one
        (Eqs. 17-19), or uniform without a spatial prior. Starting from uniform scores,
        s <- alpha * W~ s + (1 - alpha) * h is iterated until
        ||s_j - s_(j-1)||_2 < opt_tol (ε_FPI). Returns the scores of all cell pairs as
        an (n1, n2) matrix, with zeros for cell pairs that are not candidates.
        """
        if intensity_cdist_shared is not None and intensity_cdist_all is not None:
            logger.debug("Combining intensity cross-distance matrices")
            intensity_cdist = np.asarray(
                self.precision(lmd) * intensity_cdist_shared
                + self.precision(1 - lmd) * intensity_cdist_all,
                dtype=self.precision,
            )
            assert intensity_cdist.dtype == self.precision
        elif intensity_cdist_shared is not None:
            intensity_cdist = intensity_cdist_shared
        elif intensity_cdist_all is not None:
            intensity_cdist = intensity_cdist_all
        else:
            intensity_cdist = None
        logger.debug("Initializing")
        # cross-distances of the cell pairs (degree, intensity) and their weights;
        # unlike the distance cross-distance (one value per pair of neighboring cell
        # pairs), they are weighted and applied as vector operations by
        # NormalizedSimilarityMatrix
        cell_pair_cdists = []
        if self.degree_weight > 0:
            assert degree_cdist is not None
            cell_pair_cdists.append((self.degree_weight, degree_cdist))
        if self.intensity_weight > 0 and intensity_cdist is not None:
            cell_pair_cdists.append((self.intensity_weight, intensity_cdist))
        if not cell_pair_cdists and self.distance_weight == 0:
            logger.info("No cross-distances used, matching graph topology only")
        w_tilde = NormalizedSimilarityMatrix(
            product_graph, cell_pair_cdists, self.distance_weight, self.precision
        )
        n_cell_pairs = len(product_graph)
        # spatial alignment prior h (Eqs. 17-19)
        if (
            self.alpha != 1.0
            and self.spatial_cdist_prior_thres is not None
            and spatial_cdist is not None
        ):
            h = np.ravel(
                1 - np.clip((spatial_cdist / self.spatial_cdist_prior_thres) ** 2, 0, 1)
            )
            if np.sum(h) == 0:
                raise SpellmatchException(
                    "No candidate cell pairs within the spatial prior threshold"
                )
            h = np.asarray(h / np.sum(h), dtype=self.precision)
        else:
            h = np.ones(n_cell_pairs, dtype=self.precision)
            h /= self.precision(n_cell_pairs)
        assert h.dtype == self.precision
        s = np.ones(n_cell_pairs, dtype=self.precision)
        s /= self.precision(n_cell_pairs)
        assert s.dtype == self.precision
        # fixed point iteration (Algorithm 1)
        logger.debug("Optimizing")
        opt_converged = False
        seconds = 0
        for opt_iteration in range(self.opt_max_iter):
            start = timer()
            s_new: np.ndarray = (
                self.precision(self.alpha) * (w_tilde @ s)
                + self.precision(1.0 - self.alpha) * h
            )
            opt_loss = float(np.linalg.norm(s - s_new))
            assert s_new.dtype == self.precision
            s = s_new
            stop = timer()
            seconds += stop - start
            logger.debug(
                f"Optimizer iteration {opt_iteration:03d}: {opt_loss:.9f} "
                f"({stop - start:.3f} seconds)"
            )
            if opt_loss < self.opt_tol:
                opt_converged = True
                logger.debug(
                    f"Done after {opt_iteration + 1} iterations ({seconds:.3f} seconds)"
                )
                break
        if not opt_converged:
            self._warn_once(
                "opt_not_converged",
                f"Optimization did not converge after {self.opt_max_iter} iterations "
                f"({seconds:.3f} seconds, last loss: {opt_loss:.9f})",
            )
        info = {
            "lambda": lmd,
            "opt_iterations": opt_iteration + 1,
            "opt_converged": opt_converged,
        }
        scores_data = s
        if cell_pairs is not None:
            scores_data = np.zeros(n1 * n2, dtype=self.precision)
            scores_data[cell_pairs] = s
        return info, scores_data.reshape((n1, n2))

    def _find_candidate_cell_pairs(
        self, source_points: np.ndarray, target_points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find the candidate cell pairs within the maximum spatial cross-distance.

        Returns the sorted flat indices a * n2 + x of the candidate cell pairs, i.e. the
        cell pairs with a spatial cross-distance L(a, x) (Eq. 17) of at most d_max
        under the current transform, and their spatial cross-distances. The candidates
        are found using k-d trees instead of computing the spatial cross-distances of
        all cell pairs. As the spatial cross-distances are compared in the algorithm
        precision, the trees are queried with a slightly larger radius.
        """
        assert self.max_spatial_cdist is not None
        radius = self.max_spatial_cdist * (1 + 4 * np.finfo(self.precision).eps)
        pairs = KDTree(source_points).sparse_distance_matrix(
            KDTree(target_points), radius, output_type="ndarray"
        )
        spatial_cdist = pairs["v"].astype(self.precision)
        keep = spatial_cdist <= self.max_spatial_cdist
        cell_pairs = pairs["i"][keep].astype(np.int64) * len(target_points)
        cell_pairs += pairs["j"][keep]
        if len(cell_pairs) == 0:
            raise SpellmatchException(
                "No candidate cell pairs within the maximum spatial cross-distance"
            )
        order = np.argsort(cell_pairs)
        return cell_pairs[order], spatial_cdist[keep][order]

    def _compute_degree_cdist(
        self, deg1: np.ndarray, deg2: np.ndarray, cell_pairs: np.ndarray | None
    ) -> np.ndarray:
        """Cell degree cross-distances D_degree (Eq. 6) of all or the given cell pairs.

        D_degree(a, x) = min(((deg1(a) - deg2(x)) / θ_degree)^2, 1); returns the
        cross-distances of all cell pairs (flattened, row-major) or of the given cell
        pairs (flat indices a * n2 + x).
        """
        if cell_pairs is None:
            degree_cdist = np.subtract.outer(deg1, deg2).ravel()
        else:
            cells1, cells2 = np.divmod(cell_pairs, len(deg2))
            degree_cdist = deg1[cells1] - deg2[cells2]
        degree_cdist = degree_cdist.astype(self.precision, copy=False)
        degree_cdist /= self.precision(self.degree_cdiff_thres)
        np.square(degree_cdist, out=degree_cdist)
        np.clip(degree_cdist, 0, 1, out=degree_cdist)
        assert degree_cdist.dtype == self.precision
        return degree_cdist

    def _compute_intensity_cdist_shared(
        self,
        intensities1: pd.DataFrame,
        intensities2: pd.DataFrame,
    ) -> CellPairCrossDistances:
        """Shared-marker intensity cross-distances D_intensity^(shared) (Eq. 9).

        The intensities of the markers shared by both images (excluding markers without
        variance in either image) are standardized per image and projected into a
        common k_SVD-dimensional space using a truncated SVD fitted on the cells of
        both images. The cross-distances are computed between the SVD embeddings using
        the shared-marker intensity metric, or, for reconstructed_correlation, between
        the rank-k_SVD reconstructions (as in Zhu et al.). With up to two shared
        markers, the standardized intensities are compared directly (see
        _compute_embedding_cdist for one- or two-dimensional embeddings).
        """
        columns = [c for c in intensities1.columns if c in intensities2.columns]
        intensities1 = intensities1[columns].astype(self.precision)
        intensities2 = intensities2[columns].astype(self.precision)
        intensities1_std = intensities1.std()
        intensities2_std = intensities2.std()
        constant_columns = [
            column
            for column in columns
            if not (intensities1_std[column] > 0 and intensities2_std[column] > 0)
        ]
        if len(constant_columns) > 0:
            self._warn_once(
                "constant_shared_markers",
                "Excluding shared markers without variance from computing the "
                f"intensity cross-distance: {', '.join(map(str, constant_columns))}",
            )
            intensities1 = intensities1.drop(columns=constant_columns)
            intensities2 = intensities2.drop(columns=constant_columns)
            intensities1_std = intensities1_std.drop(constant_columns)
            intensities2_std = intensities2_std.drop(constant_columns)
        if len(intensities1.columns) == 0 or len(intensities2.columns) == 0:
            raise SpellmatchException(
                "No shared markers with non-zero variance for computing the intensity "
                "cross-distance"
            )
        intensities1 = (intensities1 - intensities1.mean()) / intensities1_std
        intensities2 = (intensities2 - intensities2.mean()) / intensities2_std
        n_shared_features = len(intensities1.columns)
        metric = self.intensity_shared_metric
        if n_shared_features == 1:
            self._warn_once(
                "one_shared_marker",
                "Only one shared marker, using thresholded differences instead of "
                f"{metric.value} distances for the intensity cross-distance",
            )
        elif n_shared_features == 2 and metric != self.SharedIntensityMetric.COSINE:
            self._warn_once(
                "two_shared_markers",
                "Only two shared markers, using cosine distances instead of "
                f"{metric.value} distances for the intensity cross-distance",
            )
        if n_shared_features <= 2:
            return self._compute_embedding_cdist(
                intensities1.to_numpy(), intensities2.to_numpy(), metric.value
            )
        intensities_shared = pd.concat((intensities1, intensities2), ignore_index=True)
        n_components = self.intensity_shared_pca_n_components
        if n_components > n_shared_features:
            self._warn_once(
                "svd_components",
                "Requested number of intensity components for computing the intensity "
                f"cross-distance from shared markers ({n_components}) is larger than "
                f"the number of shared intensity features ({n_shared_features}), "
                f"continuing with {n_shared_features} intensity components",
            )
            n_components = n_shared_features
        svd = TruncatedSVD(
            n_components=n_components,
            algorithm="arpack"
            if n_components < n_shared_features
            else "randomized",  # ARPACK requires n_components < n_features
            random_state=0,  # reproducibility (randomized solver, ARPACK start vector)
        )
        svd.fit(intensities_shared)
        logger.debug(
            f"SVD: explained variance={np.sum(svd.explained_variance_ratio_):.3f} "
            f"{tuple(np.around(r, decimals=3) for r in svd.explained_variance_ratio_)}"
        )
        svd_intensities1 = svd.transform(intensities1)
        svd_intensities2 = svd.transform(intensities2)
        if n_components == 1:
            self._warn_once(
                "one_svd_component",
                "Only one SVD component, using thresholded differences instead of "
                f"{metric.value} distances for the intensity cross-distance",
            )
        elif n_components == 2 and metric != self.SharedIntensityMetric.COSINE:
            self._warn_once(
                "two_svd_components",
                "Only two SVD components, using cosine distances instead of "
                f"{metric.value} distances for the intensity cross-distance",
            )
        elif (
            n_components > 2
            and metric == self.SharedIntensityMetric.RECONSTRUCTED_CORRELATION
        ):
            return self._compute_embedding_cdist(
                svd.inverse_transform(svd_intensities1),
                svd.inverse_transform(svd_intensities2),
                "correlation",
            )
        return self._compute_embedding_cdist(
            svd_intensities1, svd_intensities2, metric.value
        )

    def _compute_embedding_cdist(
        self, x1: np.ndarray, x2: np.ndarray, metric: str
    ) -> CellPairCrossDistances:
        """Cross-distances between cell embeddings, in [0, 1].

        For one dimension, the Pearson correlation is undefined and the cosine distance
        is binary (sign only); instead, the squared difference relative to
        intensity_1d_cdiff_thres_sd (pooled) standard deviations, clamped to [0, 1], is
        computed. For two dimensions, the Pearson correlation is always +/-1; instead,
        the cosine distance (scaled to [0, 1]) is computed. Otherwise, the specified
        (cosine or correlation) distance, which lies in [0, 2], is scaled to [0, 1]
        (Eqs. 9-10); the correlation distance is the cosine distance between the
        centered embeddings (Eq. 8, with centering).
        """
        if x1.shape[1] == 1:
            # threshold relative to the pooled standard deviation (much less sensitive
            # to outliers than, e.g., the maximum difference)
            thres = self.intensity_1d_cdiff_thres_sd * np.std(
                np.concatenate((x1[:, 0], x2[:, 0]))
            )
            return CellPairCrossDistances(
                x1, x2, "thresholded_difference", self.precision, thres=thres
            )
        if x1.shape[1] == 2:
            # zero vectors (e.g. standardized intensities at the mean) have no
            # direction; assign the uninformative distance of orthogonal vectors
            return CellPairCrossDistances(
                x1, x2, "cosine", self.precision, nan_value=0.5
            )
        return CellPairCrossDistances(x1, x2, metric, self.precision)

    def _fit_cca(
        self, n_components: int, x: pd.DataFrame, y: pd.DataFrame
    ) -> tuple[CCA, np.ndarray, np.ndarray]:
        """Fit a CCA on the given cell pairs and return their CCA embeddings."""
        cca = CCA(
            n_components=n_components, max_iter=self.cca_max_iter, tol=self.cca_tol
        )
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", ConvergenceWarning)
            cca_x, cca_y = cca.fit_transform(x, y)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught_warnings):
            self._warn_once(
                "cca_not_converged",
                f"CCA did not converge after {self.cca_max_iter} iterations; consider "
                "increasing cca_max_iter",
            )
        for w in caught_warnings:
            if not issubclass(w.category, ConvergenceWarning):
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        return cca, cca_x, cca_y

    def _compute_intensity_cdist_all(
        self,
        points1: pd.DataFrame,
        points2: pd.DataFrame,
        intensities1: pd.DataFrame,
        intensities2: pd.DataFrame,
    ) -> CellPairCrossDistances:
        """All-marker intensity cross-distances D_intensity^(all) (Eq. 10).

        A CCA is fitted on the intensities of all markers of preliminarily matched cell
        pairs: each source cell is matched to its nearest target cell under the current
        transform (points1 are transformed), of which the n_CCA^(closest) closest cell
        pairs are kept, and of these the n_CCA^(most certain) cell pairs with the
        largest margins to the second-nearest target cell. The cross-distances are then
        computed between the k_CCA-dimensional CCA embeddings of all cells using the
        all-marker intensity metric (see _compute_embedding_cdist).
        """
        intensities1 = intensities1.astype(self.precision)
        intensities2 = intensities2.astype(self.precision)
        if len(points2.index) < 2:
            raise SpellmatchException(
                "Computing intensity cross-distances on all markers requires at least "
                "two target cells"
            )
        k_closest = self.intensity_all_cca_fit_k_closest
        if k_closest > len(points1.index):
            self._warn_once(
                "cca_k_closest",
                "Requested number of closest cells for fitting the CCA "
                f"({k_closest}) is larger than the number of source cells "
                f"({len(points1.index)}), continuing with {len(points1.index)} cells",
            )
            k_closest = len(points1.index)
        k_most_certain = self.intensity_all_cca_fit_k_most_certain
        if k_most_certain > k_closest:
            self._warn_once(
                "cca_k_most_certain",
                "Requested number of most certain cells for fitting the CCA "
                f"({k_most_certain}) is larger than the number of closest cells "
                f"({k_closest}), continuing with {k_closest} cells",
            )
            k_most_certain = k_closest
        fit_cells1 = np.arange(len(points1.index))
        nearest_neighbors = NearestNeighbors(n_neighbors=2)
        nearest_neighbors.fit(points2)
        nearest_dists, nearest_cells2 = nearest_neighbors.kneighbors(points1)
        closest_ind = np.argpartition(nearest_dists[:, 0], k_closest - 1)[:k_closest]
        fit_cells1 = fit_cells1[closest_ind]
        nearest_cells2 = nearest_cells2[closest_ind, :]
        nearest_dists = nearest_dists[closest_ind, :]
        margins = nearest_dists[:, 1] - nearest_dists[:, 0]
        most_certain_ind = np.argpartition(-margins, k_most_certain - 1)[
            :k_most_certain
        ]
        fit_cells1 = fit_cells1[most_certain_ind]
        nearest_cells2 = nearest_cells2[most_certain_ind, :]
        nearest_dists = nearest_dists[most_certain_ind, :]
        n_components = self.intensity_all_cca_n_components
        n_source_features = len(intensities1.columns)
        if n_components > n_source_features:
            self._warn_once(
                "cca_source_features",
                "Requested number of intensity components for computing the intensity "
                f"cross-distance from all markers ({n_components}) is larger than the "
                f"number of source intensity features ({n_source_features}), "
                f"continuing with {n_source_features} intensity components",
            )
            n_components = n_source_features
        n_target_features = len(intensities2.columns)
        if n_components > n_target_features:
            self._warn_once(
                "cca_target_features",
                "Requested number of intensity components for computing the intensity "
                f"cross-distance from all markers ({n_components}) is larger than the "
                f"number of target intensity features ({n_target_features}), "
                f"continuing with {n_target_features} intensity components",
            )
            n_components = n_target_features
        n_fit_cells = len(fit_cells1)
        if n_components > n_fit_cells:
            self._warn_once(
                "cca_fit_cells",
                "Requested number of intensity components for computing the intensity "
                f"cross-distance from all markers ({n_components}) is larger than the "
                f"number of cells for fitting the CCA ({n_fit_cells}), "
                f"continuing with {n_fit_cells} intensity components",
            )
            n_components = n_fit_cells
        cca, cca_intensities1, cca_intensities2 = self._fit_cca(
            n_components,
            intensities1.iloc[fit_cells1, :],
            intensities2.iloc[nearest_cells2[:, 0], :],
        )
        cca_intensities1 = cca_intensities1.astype(self.precision)
        cca_intensities2 = cca_intensities2.astype(self.precision)
        cancor_mean = np.mean(
            np.diagonal(
                np.corrcoef(cca_intensities1, cca_intensities2, rowvar=False),
                offset=cca.n_components,
            )
        )
        logger.debug(f"CCA: canonical correlations mean={cancor_mean:.6f}")
        cca_intensities1, cca_intensities2 = cca.transform(intensities1, intensities2)
        cca_intensities1 = cca_intensities1.astype(self.precision)
        cca_intensities2 = cca_intensities2.astype(self.precision)
        metric = self.intensity_all_metric
        if n_components == 1:
            self._warn_once(
                "one_cca_component",
                "Only one CCA component, using thresholded differences instead of "
                f"{metric.value} distances for the intensity cross-distance",
            )
        elif n_components == 2 and metric != self.AllIntensityMetric.COSINE:
            self._warn_once(
                "two_cca_components",
                "Only two CCA components, using cosine distances instead of "
                f"{metric.value} distances for the intensity cross-distance",
            )
        return self._compute_embedding_cdist(
            cca_intensities1, cca_intensities2, metric.value
        )


class SpellmatchException(SpellmatchMatchingAlgorithmException):
    """Error raised by the Spellmatch algorithm."""
