import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, MutableMapping
from enum import Enum
from timeit import default_timer as timer
from typing import Any, Literal

import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import Polygon
from skimage.measure import regionprops
from skimage.transform import (
    AffineTransform,
    EuclideanTransform,
    ProjectiveTransform,
    SimilarityTransform,
)

from ...sparse_graph import SparseGraph
from ...utils import (
    compute_intensities,
    compute_max2,
    compute_points,
    create_bounding_box,
    describe_transform,
    filter_outlier_points,
    get_function_by_name,
    make_unique_names,
    restore_outlier_scores,
    transform_bounding_box,
    transform_points,
)
from .. import SpellmatchMatchingException

logger = logging.getLogger(__name__.rpartition(".")[0])


class _MaskMatchingMixin:
    def _init_mask_matching(self) -> None:
        pass

    def match_masks(
        self,
        source_mask: xr.DataArray,
        target_mask: xr.DataArray,
        source_img: xr.DataArray | None = None,
        target_img: xr.DataArray | None = None,
        prior_transform: ProjectiveTransform | Literal["estimate"] | None = None,
        cache: MutableMapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], xr.DataArray]:
        self._pre_match_masks(
            source_mask, target_mask, source_img, target_img, prior_transform, cache
        )
        info, scores = self._match_masks(
            source_mask, target_mask, source_img, target_img, prior_transform, cache
        )
        info, scores = self._post_match_masks(
            source_mask,
            target_mask,
            source_img,
            target_img,
            prior_transform,
            cache,
            info,
            scores,
        )
        return info, scores

    def _pre_match_masks(
        self,
        source_mask: xr.DataArray,
        target_mask: xr.DataArray,
        source_img: xr.DataArray | None,
        target_img: xr.DataArray | None,
        prior_transform: ProjectiveTransform | Literal["estimate"] | None,
        cache: MutableMapping[str, Any] | None,
    ) -> None:
        pass

    @abstractmethod
    def _match_masks(
        self,
        source_mask: xr.DataArray,
        target_mask: xr.DataArray,
        source_img: xr.DataArray | None,
        target_img: xr.DataArray | None,
        prior_transform: ProjectiveTransform | Literal["estimate"] | None,
        cache: MutableMapping[str, Any] | None,
    ) -> tuple[dict[str, Any], xr.DataArray]:
        raise NotImplementedError()

    def _post_match_masks(
        self,
        source_mask: xr.DataArray,
        target_mask: xr.DataArray,
        source_img: xr.DataArray | None,
        target_img: xr.DataArray | None,
        prior_transform: ProjectiveTransform | Literal["estimate"] | None,
        cache: MutableMapping[str, Any] | None,
        info: dict[str, Any],
        scores: xr.DataArray,
    ) -> tuple[dict[str, Any], xr.DataArray]:
        return info, scores


class _PointsMatchingMixin:
    def _init_points_matching(
        self,
        *,
        outlier_dist: float | None,
        point_feature: str,
        intensity_feature: str,
        intensity_transform: str | Callable[[np.ndarray], np.ndarray] | None,
    ) -> None:
        if isinstance(intensity_transform, str):
            try:
                intensity_transform = get_function_by_name(intensity_transform)
            except (ImportError, AttributeError) as e:
                raise SpellmatchMatchingAlgorithmException(
                    f"Failed to import function '{intensity_transform}': {e}"
                )
        self.outlier_dist = outlier_dist
        self.point_feature = point_feature
        self.intensity_feature = intensity_feature
        self.intensity_transform = intensity_transform

    def _match_points_from_masks(
        self,
        source_mask: xr.DataArray,
        target_mask: xr.DataArray,
        source_img: xr.DataArray | None,
        target_img: xr.DataArray | None,
        prior_transform: ProjectiveTransform | Literal["estimate"] | None,
        cache: MutableMapping[str, Any] | None,
    ) -> tuple[dict[str, Any], xr.DataArray]:
        logger.debug("Extracting points from masks")
        source_regions = regionprops(
            source_mask.to_numpy(),
            intensity_image=np.moveaxis(
                source_img.to_numpy(), 1 if source_img.ndim == 4 else 0, -1
            )
            if source_img is not None
            else None,
        )
        target_regions = regionprops(
            target_mask.to_numpy(),
            intensity_image=np.moveaxis(
                target_img.to_numpy(), 1 if target_img.ndim == 4 else 0, -1
            )
            if target_img is not None
            else None,
        )
        source_points = compute_points(
            source_mask, regions=source_regions, point_feature=self.point_feature
        )
        target_points = compute_points(
            target_mask, regions=target_regions, point_feature=self.point_feature
        )
        source_intensities = None
        if source_img is not None:
            source_intensities = compute_intensities(
                source_img,
                source_mask,
                regions=source_regions,
                intensity_feature=self.intensity_feature,
                intensity_transform=self.intensity_transform,
            )
        target_intensities = None
        if target_img is not None:
            target_intensities = compute_intensities(
                target_img,
                target_mask,
                regions=target_regions,
                intensity_feature=self.intensity_feature,
                intensity_transform=self.intensity_transform,
            )
        # TODO add support for 3D bounding boxes
        source_bbox = None
        if source_mask.ndim == 2:
            source_bbox = create_bounding_box(source_mask)
        target_bbox = None
        if target_mask.ndim == 2:
            target_bbox = create_bounding_box(target_mask)
        info, scores = self.match_points(
            source_mask.name or "source",
            target_mask.name or "target",
            source_points,
            target_points,
            source_bbox=source_bbox,
            target_bbox=target_bbox,
            source_intensities=source_intensities,
            target_intensities=target_intensities,
            prior_transform=prior_transform,
            cache=cache,
        )
        return info, scores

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
        source_name, target_name = make_unique_names(source_name, target_name)
        if prior_transform == "estimate":
            prior_transform = None
        transformed_source_points = source_points
        if prior_transform is not None:
            logger.debug("Transforming source points")
            transformed_source_points = transform_points(source_points, prior_transform)
        filtered_transformed_source_points = transformed_source_points
        filtered_target_points = target_points
        filtered_source_intensities = _align_intensities(
            source_intensities, source_points, "source"
        )
        filtered_target_intensities = _align_intensities(
            target_intensities, target_points, "target"
        )
        if self.outlier_dist is not None:
            if source_bbox is None or target_bbox is None:
                raise SpellmatchMatchingAlgorithmException(
                    "Outlier filtering requires bounding box information"
                )
            filtered_transformed_source_points = filter_outlier_points(
                transformed_source_points, target_bbox, self.outlier_dist
            )
            if source_intensities is not None:
                filtered_source_intensities = source_intensities.loc[
                    filtered_transformed_source_points.index, :
                ]
            transformed_source_bbox = source_bbox
            if prior_transform is not None:
                transformed_source_bbox = transform_bounding_box(
                    source_bbox, prior_transform
                )
            filtered_target_points = filter_outlier_points(
                target_points, transformed_source_bbox, self.outlier_dist
            )
            if target_intensities is not None:
                filtered_target_intensities = target_intensities.loc[
                    filtered_target_points.index, :
                ]
            for points, filtered_points in [
                (transformed_source_points, filtered_transformed_source_points),
                (target_points, filtered_target_points),
            ]:
                if len(filtered_points.index) < 0.5 * len(points.index):
                    excluded = 1 - len(filtered_points.index) / len(points.index)
                    logger.warning(
                        f"Outlier filtering excluded {excluded:.0%} of the cells"
                    )
        self._pre_match_points(
            source_name,
            target_name,
            filtered_transformed_source_points,
            filtered_target_points,
            filtered_source_intensities,
            filtered_target_intensities,
            prior_transform,
            cache,
        )
        info, filtered_scores = self._match_points(
            source_name,
            target_name,
            filtered_transformed_source_points,
            filtered_target_points,
            filtered_source_intensities,
            filtered_target_intensities,
            prior_transform,
            cache,
        )
        info, filtered_scores = self._post_match_points(
            source_name,
            target_name,
            filtered_transformed_source_points,
            filtered_target_points,
            filtered_source_intensities,
            filtered_target_intensities,
            prior_transform,
            cache,
            info,
            filtered_scores,
        )
        scores = filtered_scores
        if self.outlier_dist is not None:
            scores = restore_outlier_scores(
                source_points.index.to_numpy(),
                target_points.index.to_numpy(),
                filtered_scores,
            )
        return info, scores

    def _pre_match_points(
        self,
        source_name: str,
        target_name: str,
        source_points: pd.DataFrame,
        target_points: pd.DataFrame,
        source_intensities: pd.DataFrame | None,
        target_intensities: pd.DataFrame | None,
        prior_transform: ProjectiveTransform | None,
        cache: MutableMapping[str, Any] | None,
    ) -> None:
        pass

    @abstractmethod
    def _match_points(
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
        raise NotImplementedError()

    def _post_match_points(
        self,
        source_name: str,
        target_name: str,
        source_points: pd.DataFrame,
        target_points: pd.DataFrame,
        source_intensities: pd.DataFrame | None,
        target_intensities: pd.DataFrame | None,
        prior_transform: ProjectiveTransform | None,
        cache: MutableMapping[str, Any] | None,
        info: dict[str, Any],
        scores: xr.DataArray,
    ) -> tuple[dict[str, Any], xr.DataArray]:
        return info, scores


class _GraphMatchingMixin:
    def _init_graph_matching(self, *, adj_radius: float) -> None:
        self.adj_radius = adj_radius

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
        c = cache if cache is not None else {}
        if (
            "source_graph" not in c
            or not np.array_equal(c["source_graph"].labels, source_points.index)
            or not _preserves_distances(c["source_graph_transform"], prior_transform)
        ):
            logger.debug("Constructing source graph from points")
            c["source_graph"] = SparseGraph.from_points(
                source_name, source_points, self.adj_radius
            )
            c["source_graph_transform"] = prior_transform
        if "target_graph" not in c or not np.array_equal(
            c["target_graph"].labels, target_points.index
        ):
            logger.debug("Constructing target graph from points")
            c["target_graph"] = SparseGraph.from_points(
                target_name, target_points, self.adj_radius
            )
        info, scores = self._match_sparse_graphs(
            c["source_graph"],
            c["target_graph"],
            source_intensities,
            target_intensities,
            prior_transform,
            cache,
        )
        return info, scores

    def match_graphs(
        self,
        source_adj: xr.DataArray | SparseGraph,
        target_adj: xr.DataArray | SparseGraph,
        source_dists: xr.DataArray | None = None,
        target_dists: xr.DataArray | None = None,
        source_intensities: pd.DataFrame | None = None,
        target_intensities: pd.DataFrame | None = None,
        cache: MutableMapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], xr.DataArray]:
        """Match graphs, given as sparse graphs or dense adjacency/distance arrays.

        The graphs are undirected, i.e. the adjacency and distance matrices are
        symmetric.
        """
        source_graph = source_adj
        if not isinstance(source_graph, SparseGraph):
            source_graph = SparseGraph.from_dataarrays(source_adj, source_dists)
        target_graph = target_adj
        if not isinstance(target_graph, SparseGraph):
            target_graph = SparseGraph.from_dataarrays(target_adj, target_dists)
        info, scores = self._match_sparse_graphs(
            source_graph,
            target_graph,
            source_intensities,
            target_intensities,
            None,
            cache,
        )
        return info, scores

    def _match_sparse_graphs(
        self,
        source_graph: SparseGraph,
        target_graph: SparseGraph,
        source_intensities: pd.DataFrame | None,
        target_intensities: pd.DataFrame | None,
        prior_transform: ProjectiveTransform | None,
        cache: MutableMapping[str, Any] | None,
    ) -> tuple[dict[str, Any], xr.DataArray]:
        self._pre_match_graphs(
            source_graph,
            target_graph,
            source_intensities,
            target_intensities,
            prior_transform,
            cache,
        )
        info, scores = self._match_graphs(
            source_graph,
            target_graph,
            source_intensities,
            target_intensities,
            prior_transform,
            cache,
        )
        info, scores = self._post_match_graphs(
            source_graph,
            target_graph,
            source_intensities,
            target_intensities,
            prior_transform,
            cache,
            info,
            scores,
        )
        return info, scores

    def _pre_match_graphs(
        self,
        source_graph: SparseGraph,
        target_graph: SparseGraph,
        source_intensities: pd.DataFrame | None,
        target_intensities: pd.DataFrame | None,
        prior_transform: ProjectiveTransform | None,
        cache: MutableMapping[str, Any] | None,
    ) -> None:
        pass

    @abstractmethod
    def _match_graphs(
        self,
        source_graph: SparseGraph,
        target_graph: SparseGraph,
        source_intensities: pd.DataFrame | None,
        target_intensities: pd.DataFrame | None,
        prior_transform: ProjectiveTransform | None,
        cache: MutableMapping[str, Any] | None,
    ) -> tuple[dict[str, Any], xr.DataArray]:
        raise NotImplementedError()

    def _post_match_graphs(
        self,
        source_graph: SparseGraph,
        target_graph: SparseGraph,
        source_intensities: pd.DataFrame | None,
        target_intensities: pd.DataFrame | None,
        prior_transform: ProjectiveTransform | None,
        cache: MutableMapping[str, Any] | None,
        info: dict[str, Any],
        scores: xr.DataArray,
    ) -> tuple[dict[str, Any], xr.DataArray]:
        return info, scores


class MatchingAlgorithm(ABC):
    pass


class MaskMatchingAlgorithm(MatchingAlgorithm, _MaskMatchingMixin):
    def __init__(self) -> None:
        super().__init__()
        self._init_mask_matching()


class PointsMatchingAlgorithm(MaskMatchingAlgorithm, _PointsMatchingMixin):
    def __init__(
        self,
        *,
        outlier_dist: float | None,
        point_feature: str,
        intensity_feature: str,
        intensity_transform: str | Callable[[np.ndarray], np.ndarray] | None,
    ) -> None:
        super().__init__()
        self._init_points_matching(
            outlier_dist=outlier_dist,
            point_feature=point_feature,
            intensity_feature=intensity_feature,
            intensity_transform=intensity_transform,
        )

    def _match_masks(
        self,
        source_mask: xr.DataArray,
        target_mask: xr.DataArray,
        source_img: xr.DataArray | None,
        target_img: xr.DataArray | None,
        prior_transform: ProjectiveTransform | Literal["estimate"] | None,
        cache: MutableMapping[str, Any] | None,
    ) -> tuple[dict[str, Any], xr.DataArray]:
        return self._match_points_from_masks(
            source_mask,
            target_mask,
            source_img,
            target_img,
            prior_transform,
            cache,
        )


class IterativePointsMatchingAlgorithm(PointsMatchingAlgorithm):
    TRANSFORM_TYPES: dict[str, type[ProjectiveTransform]] = {
        "rigid": EuclideanTransform,
        "similarity": SimilarityTransform,
        "affine": AffineTransform,
    }

    class TransformEstimationType(Enum):
        MAX_SCORE = "max_score"
        MAX_MARGIN = "max_margin"

    def __init__(
        self,
        *,
        outlier_dist: float | None,
        point_feature: str,
        intensity_feature: str,
        intensity_transform: str | Callable[[np.ndarray], np.ndarray] | None,
        transform_type: str | type[ProjectiveTransform],
        transform_estim_type: str | TransformEstimationType,
        transform_estim_k_best: int | None,
        max_iter: int,
        scores_tol: float | None,
        transform_tol: float | None,
    ) -> None:
        if isinstance(transform_type, str):
            transform_type = self.TRANSFORM_TYPES[transform_type]
        if isinstance(transform_estim_type, str):
            transform_estim_type = self.TransformEstimationType(transform_estim_type)
        super().__init__(
            outlier_dist=outlier_dist,
            point_feature=point_feature,
            intensity_feature=intensity_feature,
            intensity_transform=intensity_transform,
        )
        self.transform_type = transform_type
        self.transform_estim_type = transform_estim_type
        self.transform_estim_k_best = transform_estim_k_best
        self.max_iter = max_iter
        self.scores_tol = scores_tol
        self.transform_tol = transform_tol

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
        source_name, target_name = make_unique_names(source_name, target_name)
        if prior_transform is None:
            prior_transform = self.transform_type(dimensionality=source_points.shape[1])
        elif prior_transform == "estimate":
            prior_transform = None
        seconds = 0
        converged = False
        cycle_length = None
        last_scores = None
        current_transform = prior_transform
        # transforms used in the previous iterations, for detecting transform cycles
        previous_transforms: list[ProjectiveTransform] = []
        iteration_cache = dict(cache) if cache is not None else {}
        if prior_transform is not None:
            logger.info(f"Initial transform: {describe_transform(prior_transform)}")
        else:
            logger.info("Initial transform: None (estimated from the matched cells)")
        for iteration in range(self.max_iter):
            start = timer()
            logger.info(f"Iterative algorithm iteration {iteration + 1}")
            info, scores = super().match_points(
                source_name,
                target_name,
                source_points,
                target_points,
                source_bbox=source_bbox,
                target_bbox=target_bbox,
                source_intensities=source_intensities,
                target_intensities=target_intensities,
                prior_transform=current_transform,
                cache=iteration_cache,
            )
            updated_transform = self._update_transform(
                source_points, target_points, scores
            )
            if updated_transform is None:
                break  # reason logged by _update_transform
            logger.info(f"Updated transform: {describe_transform(updated_transform)}")
            stop = timer()
            seconds += stop - start
            if self._check_convergence(
                source_points, last_scores, scores, current_transform, updated_transform
            ):
                converged = True
                logger.info(
                    f"Converged after {iteration + 1} iterations "
                    f"({seconds:.3f} seconds)"
                )
                break
            # the iterations are deterministic: if the updated transform repeats a
            # transform of an earlier iteration, all subsequent iterations repeat, too
            for i, previous_transform in enumerate(reversed(previous_transforms)):
                if np.allclose(
                    updated_transform.params,
                    previous_transform.params,
                    rtol=0,
                    atol=1e-9,
                ):
                    cycle_length = i + 2
                    break
            if cycle_length is not None:
                logger.warning(
                    f"Iterative algorithm entered a cycle of {cycle_length} transforms "
                    f"after {iteration + 1} iterations ({seconds:.3f} seconds), "
                    "stopping"
                )
                break
            if current_transform is not None:
                previous_transforms.append(current_transform)
            last_scores = scores
            current_transform = updated_transform
        if not converged and cycle_length is None:
            logger.warning(
                f"Iterative algorithm did not converge after {iteration + 1} "
                f"iterations ({seconds:.3f} seconds)"
            )
        info["iterations"] = iteration + 1
        info["converged"] = converged
        info["cycle_length"] = cycle_length
        return info, scores

    def _update_transform(
        self,
        source_points: pd.DataFrame,
        target_points: pd.DataFrame,
        scores: xr.DataArray,
    ) -> ProjectiveTransform | None:
        scores_data = scores.to_numpy()
        max_score_ind = np.argmax(scores_data, axis=1)
        max_scores = np.take_along_axis(
            scores_data, np.expand_dims(max_score_ind, axis=1), axis=1
        ).squeeze(axis=1)
        if self.transform_estim_type == self.TransformEstimationType.MAX_SCORE:
            rankings = max_scores
        elif self.transform_estim_type == self.TransformEstimationType.MAX_MARGIN:
            max2_scores = compute_max2(scores_data, axis=1)
            rankings = max2_scores[:, 0] - max2_scores[:, 1]
        else:
            raise NotImplementedError()
        source_ind = np.arange(len(source_points.index))
        k_best = self.transform_estim_k_best
        if k_best is not None and k_best < len(source_ind):
            source_ind = np.argpartition(-rankings, k_best - 1)[:k_best]
        source_ind = source_ind[max_scores[source_ind] > 0]
        target_ind = max_score_ind[source_ind]
        if len(source_ind) == 0:
            logger.warning(
                "Failed to estimate transform: no cells with positive scores"
            )
            return None
        updated_transform = self.transform_type.from_estimate(
            source_points.iloc[source_ind, :].to_numpy(),
            target_points.iloc[target_ind, :].to_numpy(),
        )
        if not updated_transform:
            logger.warning(f"Failed to estimate transform: {updated_transform}")
            return None
        return updated_transform

    def _check_convergence(
        self,
        source_points: pd.DataFrame,
        last_scores: xr.DataArray | None,
        current_scores: xr.DataArray,
        current_transform: ProjectiveTransform | None,
        updated_transform: ProjectiveTransform | None,
    ) -> bool:
        converged = False
        scores_loss = float("inf")
        if last_scores is not None:
            scores_loss = float(np.linalg.norm(current_scores - last_scores))
            current_scores_norm = float(np.linalg.norm(current_scores))
            if current_scores_norm > 0:
                scores_loss /= current_scores_norm
            if self.scores_tol is not None and scores_loss < self.scores_tol:
                converged = True
            logger.info(f"Scores loss (relative): {scores_loss:.9f}")
        transform_loss = float("inf")
        if current_transform is not None and updated_transform is not None:
            points = source_points.to_numpy()
            transform_loss = float(
                np.max(
                    np.linalg.norm(
                        updated_transform(points) - current_transform(points), axis=1
                    )
                )
            )
            if self.transform_tol is not None and transform_loss < self.transform_tol:
                converged = True
            # fixed point: all subsequent iterations are identical
            if np.allclose(
                updated_transform.params, current_transform.params, rtol=0, atol=1e-9
            ):
                converged = True
            logger.info(
                f"Transform loss (max. cell displacement): {transform_loss:.9f}"
            )
        return converged


class GraphMatchingAlgorithm(PointsMatchingAlgorithm, _GraphMatchingMixin):
    def __init__(
        self,
        *,
        point_feature: str,
        intensity_feature: str,
        intensity_transform: str | Callable[[np.ndarray], np.ndarray] | None,
        filter_outliers: bool,
        adj_radius: float,
    ) -> None:
        super().__init__(
            outlier_dist=adj_radius if filter_outliers else None,
            point_feature=point_feature,
            intensity_feature=intensity_feature,
            intensity_transform=intensity_transform,
        )
        self._init_graph_matching(adj_radius=adj_radius)

    def _match_points(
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
        return self._match_graphs_from_points(
            source_name,
            target_name,
            source_points,
            target_points,
            source_intensities,
            target_intensities,
            prior_transform,
            cache,
        )


class IterativeGraphMatchingAlgorithm(
    IterativePointsMatchingAlgorithm, _GraphMatchingMixin
):
    def __init__(
        self,
        *,
        point_feature: str,
        intensity_feature: str,
        intensity_transform: str | Callable[[np.ndarray], np.ndarray] | None,
        transform_type: str | type[ProjectiveTransform],
        transform_estim_type: str
        | IterativePointsMatchingAlgorithm.TransformEstimationType,
        transform_estim_k_best: int | None,
        max_iter: int,
        scores_tol: float | None,
        transform_tol: float | None,
        filter_outliers: bool,
        adj_radius: float,
    ) -> None:
        super().__init__(
            outlier_dist=adj_radius if filter_outliers else None,
            point_feature=point_feature,
            intensity_feature=intensity_feature,
            intensity_transform=intensity_transform,
            transform_type=transform_type,
            transform_estim_type=transform_estim_type,
            transform_estim_k_best=transform_estim_k_best,
            max_iter=max_iter,
            scores_tol=scores_tol,
            transform_tol=transform_tol,
        )
        self._init_graph_matching(adj_radius=adj_radius)

    def _match_points(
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
        return self._match_graphs_from_points(
            source_name,
            target_name,
            source_points,
            target_points,
            source_intensities,
            target_intensities,
            prior_transform,
            cache,
        )


def _align_intensities(
    intensities: pd.DataFrame | None, points: pd.DataFrame, name: str
) -> pd.DataFrame | None:
    if intensities is None:
        return None
    missing_labels = points.index.difference(intensities.index)
    if len(missing_labels) > 0:
        raise SpellmatchMatchingAlgorithmException(
            f"Missing {name} intensities for {len(missing_labels)} cells, e.g. "
            f"{', '.join(map(str, missing_labels[:5]))}"
        )
    return intensities.loc[points.index, :]


def _preserves_distances(
    transform1: ProjectiveTransform | None,
    transform2: ProjectiveTransform | None,
    atol: float = 1e-6,
) -> bool:
    """Check whether pairwise distances are the same under both transforms."""
    if transform1 is transform2:
        return True
    params1 = transform1.params if transform1 is not None else None
    params2 = transform2.params if transform2 is not None else None
    ndim = (params1 if params1 is not None else params2).shape[0] - 1
    if params1 is None:
        params1 = np.eye(ndim + 1)
    if params2 is None:
        params2 = np.eye(ndim + 1)
    if np.allclose(params1, params2, atol=atol):
        return True  # same transform (incl. projective transforms)
    for params in (params1, params2):
        if not np.allclose(params[-1, :], np.eye(ndim + 1)[-1, :], atol=atol):
            return False  # projective
    # pairwise distances under an affine transform with linear part L are determined
    # by the metric tensor L^T L (no inversion needed, also for singular L)
    linear1, linear2 = params1[:-1, :-1], params2[:-1, :-1]
    return np.allclose(linear1.T @ linear1, linear2.T @ linear2, atol=atol)


class SpellmatchMatchingAlgorithmException(SpellmatchMatchingException):
    pass
