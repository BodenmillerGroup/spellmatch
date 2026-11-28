import numpy as np
from scipy.spatial import distance


class CellPairCrossDistances:
    """Cross-distances between cell embeddings, in [0, 1].

    Represents a cell cross-distance matrix such as D_intensity^(shared) (Eq. 9) or
    D_intensity^(all) (Eq. 10) by the cell embeddings, from which the cross-distances
    are computed for all cell pairs or for the given cell pairs only. Cosine and
    correlation distances, which lie in [0, 2], are scaled to [0, 1]. Thresholded
    differences (one-dimensional embeddings) are squared differences relative to a
    threshold, clamped to [0, 1]. If a NaN value is given, undefined distances (e.g. of
    zero vectors) are replaced by it.
    """

    def __init__(
        self,
        x1: np.ndarray,
        x2: np.ndarray,
        metric: str,
        precision: type,
        thres: float | None = None,
        nan_value: float | None = None,
    ) -> None:
        assert metric in ("cosine", "correlation", "thresholded_difference")
        self.x1 = np.asarray(x1)
        self.x2 = np.asarray(x2)
        self.metric = metric
        self.precision = precision
        self.thres = thres
        self.nan_value = nan_value
        # undefined distances are expected (and replaced) only if a NaN value is given
        self._nan_errstate = "ignore" if nan_value is not None else None

    def compute(
        self, cell_pairs: np.ndarray | None = None, chunk_size: int = 2**16
    ) -> np.ndarray:
        """Compute the cross-distances of all cell pairs or of the given cell pairs.

        cell_pairs holds flat indices a * n2 + x; without cell pairs, the
        cross-distances of all cell pairs are returned in this (row-major) order. The
        given cell pairs are computed in chunks of at most chunk_size cell pairs to
        bound temporary memory.
        """
        if cell_pairs is None:
            return self._compute_all().ravel()
        cells1, cells2 = np.divmod(cell_pairs, len(self.x2))
        cdist = np.empty(len(cell_pairs), dtype=self.precision)
        for start in range(0, len(cell_pairs), chunk_size):
            chunk = slice(start, start + chunk_size)
            cdist[chunk] = self._compute_pairs(cells1[chunk], cells2[chunk])
        return cdist

    def _compute_all(self) -> np.ndarray:
        if self.metric == "thresholded_difference":
            cdist = np.subtract.outer(self.x1[:, 0], self.x2[:, 0])
            return self._threshold(cdist.astype(self.precision))
        with np.errstate(invalid=self._nan_errstate, divide=self._nan_errstate):
            cdist = 0.5 * distance.cdist(self.x1, self.x2, metric=self.metric)
        if self.nan_value is not None:
            cdist[np.isnan(cdist)] = self.nan_value
        return np.asarray(cdist, dtype=self.precision)

    def _compute_pairs(self, cells1: np.ndarray, cells2: np.ndarray) -> np.ndarray:
        if self.metric == "thresholded_difference":
            cdist = self.x1[cells1, 0] - self.x2[cells2, 0]
            return self._threshold(cdist.astype(self.precision))
        # as computed by scipy's cdist: 1 - u v / (|u| |v|), with u and v centered for
        # the correlation distance
        u = self.x1[cells1].astype(np.float64)
        v = self.x2[cells2].astype(np.float64)
        if self.metric == "correlation":
            u -= np.mean(u, axis=1, keepdims=True)
            v -= np.mean(v, axis=1, keepdims=True)
        with np.errstate(invalid=self._nan_errstate, divide=self._nan_errstate):
            cdist = 0.5 * (
                1.0
                - np.einsum("ij,ij->i", u, v)
                / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
            )
        if self.nan_value is not None:
            cdist[np.isnan(cdist)] = self.nan_value
        return np.asarray(cdist, dtype=self.precision)

    def _threshold(self, cdist: np.ndarray) -> np.ndarray:
        assert self.thres is not None
        if self.thres > 0:
            cdist /= self.precision(self.thres)
            np.square(cdist, out=cdist)
            np.clip(cdist, 0, 1, out=cdist)
        else:
            cdist[:] = 0  # constant values: no information
        return cdist
