# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Require Python 3.13 or newer
- Update dependencies to current versions (numpy 2, pandas 2.3+, pydantic 2, ...)
- Benchmark configurations (`SemisyntheticBenchmarkConfig`) are validated using
  pydantic 2, which is stricter in type coercion (e.g. numbers are no longer converted
  to strings); hand-written configurations may need to be adapted
- Make napari/Qt (`gui`) an optional dependency; install `spellmatch[all]` for the
  previous set of features
- `spellmatch.utils.preprocess_image` returns a new image (integer images are converted
  to `float32`); the `inplace` parameter is removed
- The point set registration algorithms from probreg (CPD, BCPD, GMMReg, SVR) are now
  included as pure Python code (adapted from probreg 0.3.8); probreg and its
  dependencies (open3d, compiled extensions) are no longer required. Changed defaults:
  BCPD `lmd=50` and new parameter `beta=2` (Gaussian kernel), TPS-SVR `beta=10`, and
  GMMReg/SVR `opt_tol=1e-6` (on the normalized point sets, the optimizer otherwise stops
  before GMMReg improves the transform). GMMReg and SVR anneal the scale `sigma` until
  it reaches the new parameter `min_sigma=10` (in the unit of the cell coordinates),
  with `maxiter=100` as upper bound (previously a single iteration, i.e. no annealing,
  which only aligns the overall shape of the point sets)
- The `cuda` extra installs prebuilt CuPy for CUDA 12 including the CUDA toolkit
  libraries and headers (`cupy-cuda12x[ctk]`), instead of `cupy` (built from source,
  requiring a CUDA toolkit installation)
- Migrate packaging to `pyproject.toml` (hatchling, hatch-vcs) and development tooling
  to uv and ruff
- Publish to PyPI using trusted publishing
- Replace the conda `environment.yml` with the `analysis` uv dependency group
- Replace the unmaintained click-log dependency (no change in CLI behavior)
- Spellmatch: `max_spatial_cdist` (d_max) is now a hard constraint; cell pairs farther
  apart are excluded from the optimization and receive a score of zero (previously,
  it only affected the initialization and had no effect on converged scores)
- Spellmatch: new parameters `intensity_shared_metric` (`reconstructed_correlation`,
  `cosine`, `correlation`) and `intensity_all_metric` (`cosine`, `correlation`) to
  select the intensity cross-distance metrics. **The defaults changed**: shared-marker
  intensities are now compared using the Pearson correlation across markers between
  rank-k SVD reconstructions (previously: across SVD components), and all-marker
  intensities using the cosine distance between CCA embeddings (previously: Pearson
  correlation across CCA components). Set both parameters to `correlation` to restore
  the previous behavior.
- Iterative algorithms: new option `prior_transform="estimate"` (CLI: `--prior-transform
  estimate`) for images without an initial alignment, for which the initial transform
  is estimated from the matched cells: Spellmatch uses the spatial prior
  (`spatial_cdist_prior_thres`), the maximum spatial cross-distance
  (`max_spatial_cdist`) and the intensity cross-distance from all markers (CCA fitted
  on spatially close cells) from the first estimated transform on. Without a prior
  transform, the images are assumed to be aligned (identity transform), as before
- Spellmatch: `alpha` must be smaller than 1; without a spatial prior (`alpha=1`), the
  fixed point iteration is ill-defined (documented, no change in behavior)
- Spellmatch: less verbose log output; per-step and per-λ messages are logged at the
  `DEBUG` level (`--verbosity DEBUG`), and repeated warnings once per matching run
- Iterative algorithms: `scores_tol` is now a tolerance for the *relative* change in
  scores between iterations (previously absolute, which depended on the number of
  cells); Spellmatch now defaults to `scores_tol=1e-3` (previously `None`, i.e., always
  `max_iter` iterations)
- Iterative algorithms: stop when the spatial transform enters a cycle, i.e. repeats a
  transform of an earlier iteration (e.g. alternating between two nearly identical
  transforms, as can happen with `max_spatial_cdist`); such runs are not converged and
  report the number of transforms in the cycle (`cycle_length` in the info); runs
  whose transform no longer changes are converged, regardless of the tolerances
- Iterative algorithms: `transform_tol` is now a tolerance for the largest displacement
  of a source cell between the transforms of consecutive iterations (in the unit of the
  cell coordinates), instead of the Frobenius norm of the change in the transform
  matrix, which mixed rotation and translation
- Points matching: a warning is logged if outlier filtering excludes more than half of
  the source or target cells (e.g. because of a wrong spatial transform)
- Require scikit-image 0.26 or newer (`Transform.from_estimate`), numpy 2.4.2 or newer
  except on macOS (the wheels of numpy 2.3.2–2.4.1 bundle OpenBLAS 0.3.30, which
  deadlocks in linear algebra routines after a fork, e.g. `run_parallel` with the fork
  start method), and versions with wheels for Python 3.14 (numpy 2.3.2, pandas 2.3.3,
  pydantic 2.12, PyYAML 6.0.3, scikit-learn 1.7.2, scipy 1.16.1, shapely 2.1.2); the
  lower bounds are now tested in CI
- Spellmatch performance: the product graph is constructed directly for candidate cell
  pairs (without the full Kronecker product), the normalized similarity matrix is
  applied matrix-free, and the product graph is reused across lambda values (and across
  iterations, unless the graphs or the candidate cell pairs change); spatial graphs are
  constructed using scikit-learn's `radius_neighbors_graph`, and the candidate cell
  pairs within `max_spatial_cdist` are found using k-d trees, for which only the degree
  and intensity cross-distances are computed. Results are unchanged up to floating point
  rounding, which may change near-ties (e.g. cell distances equal to `adj_radius`, or
  nearly equal scores)
- Spellmatch performance: without `max_spatial_cdist`, the product graph is applied
  matrix-free via Kronecker products of the cell graphs (based on #2), so that memory
  grows with the number of cell pairs instead of the number of pairs of neighboring cell
  pairs; this requires undirected cell graphs (symmetric adjacency and distance matrices),
  as is the case for spatial cell graphs
- `match_graphs` also accepts `SparseGraph` objects (see `SparseGraph.from_points`)
- Restored scores (outlier filtering) keep the precision of the algorithm (float32 for
  Spellmatch) instead of float64
- Scores files are written as compressed NETCDF4 (requires h5netcdf/h5py) instead of
  NETCDF3_CLASSIC, which limited score matrices to 2 GiB; NETCDF3 files written by
  previous versions can still be read
- ICP now defaults to `scores_tol=1e-6`, i.e., it stops once the assignments no longer
  change (previously, it always ran `max_iter=200` iterations); results are unchanged

### Removed

- The `nonfree` extra: the OpenCV packages on PyPI (including
  `opencv-contrib-python-headless`) do not include patented algorithms such as SURF,
  which require an OpenCV build with `OPENCV_ENABLE_NONFREE`
- `spellmatch.utils.create_graph` (dense adjacency and distance matrices); use
  `SparseGraph.from_points` instead
- The FilterReg (`rigid_filterreg`, `deformable_kinematic_filterreg`) and GMMTree
  (`gmmtree`) algorithms, which only supported 3D point sets in probreg

### Fixed

- Parallel benchmark runs with the spawn/forkserver multiprocessing start methods
  (default on Windows, macOS and, as of Python 3.14, Linux)
- Spellmatch: shared markers without variance no longer cause NaN errors when computing
  the intensity cross-distance (such markers are excluded with a warning)
- Spellmatch: informative errors instead of NaN scores if no cell pairs lie within
  `spatial_cdist_prior_thres` or `max_spatial_cdist`
- Spellmatch: the degrees of the product graph (used for normalization) no longer
  overflow for cells with many neighbors (8-bit integer products of cell degrees)
- Spellmatch: no crash when the number of SVD components for the shared-marker
  intensity cross-distance equals the number of shared markers
- Spellmatch: the degree cross-distance no longer wraps around when the source cell has
  fewer neighbors than the target cell, or more than 255 neighbors (8-bit integer cell
  degrees). **This changes results** for all runs with `degree_weight > 0`
- Spellmatch: without outlier filtering, the all-marker intensity cross-distance is now
  updated in every iteration, and graphs and graph cross-distances are updated for
  similarity/affine transforms. **This changes results** for such runs with
  `intensity_interp_lmd` < 1 or non-rigid transform models
- Spellmatch: no crash with fewer cells than `intensity_all_cca_fit_k_closest` or
  `intensity_all_cca_n_components`, or with `intensity_all_cca_fit_k_most_certain` >
  `intensity_all_cca_fit_k_closest`
- Spellmatch: no crash for floating point values of `intensity_interp_lmd` larger than 1
  (e.g. `11.0`); the reported `lambda` is the effective λ (`None` if intensities are not
  used; previously, the raw parameter value was reported)
- Spellmatch: no crash with one shared marker, and no degenerate intensity
  cross-distances with two shared markers (the SVD is skipped for up to two shared
  markers)
- Spellmatch: no NaN or degenerate intensity cross-distances with only one or two SVD/CCA
  components; differences thresholded at `intensity_1d_cdiff_thres_sd` (new
  parameter) standard deviations, or cosine distances, are used instead. CCA
  convergence warnings are logged with a hint to increase `cca_max_iter`
- Iterative algorithms: no crash with outlier filtering (default) and no prior transform
- Iterative algorithms: no crash with fewer cells than `transform_estim_k_best`, or with
  `max_margin` transform estimation and a single target cell
- Matching: no crash for source and target masks/point sets with identical names (e.g.
  identically named mask files in different directories); the score dimensions are now
  suffixed with ` (source)`/` (target)` in this case
- Matching: intensities are now aligned to points by cell label instead of row position
  without outlier filtering (Python API)
- Matching: intensity transform functions given by the name of a built-in function
  (e.g. `intensity_transform="abs"`) failed with a `TypeError`
- Matching: single-channel images (without channel dimension) were transposed when
  computing cell intensities, which failed for non-square images and silently yielded
  wrong intensities for square images
- `register features`/`register intensities`: `--source-channel`/`--target-channel`
  selected the first image axis instead of the channel axis for 3D (z-stack) images
- Image preprocessing (median filter, clipping, Gaussian filter) truncated the results
  for integer images (e.g. blurred low-count images became zero)
- Panels: numeric channel names were read as numbers, so that `--source-channel`/
  `--target-channel` selected the channel at that index instead of the channel with
  that name
- Keyword arguments (e.g. `--algorithm-args`): numbers in scientific notation without a
  decimal point (e.g. `1e-6`) and `None` were passed as strings
- `assign`: no crash for `--min-post-scoreQ` if no scores remain after the other
  thresholds
- `register intensities`: no crash for `--transform-type affine` (the default of
  `register_image_intensities` in the Python API)
- `register intensities`: no crash for initial transforms that are not of the registered
  transform type (e.g. homographies from `register features` for rigid registration);
  the closest transform of the registered type is used instead
- `register features`: the RANSAC reprojection threshold was applied in physical units
  instead of pixels, so that the results depended on the pixel size
- Directory mode: directories without matching files (e.g. `.tif` instead of `.tiff`
  files) are reported as an error instead of being silently skipped
- `register features`: exit with an error if registration failed (for any image pair)
- ICP: no division by zero in `min_change` if the distances between matched cells did
  not vary (e.g. for perfectly aligned cells)
- Transforms written to files without `.npy` suffix were saved with an additional `.npy`
  suffix (e.g. `transform.txt.npy`)
- `match --reverse`: the score dimensions were labeled ` (target)`/` (source)` instead of
  ` (source)`/` (target)` for identically named source and target masks
- Directory mode: transforms, scores and assignments created by spellmatch were paired
  with the wrong source/target data if one file name is a prefix of another (e.g.
  `img_1` and `img_10`), as their names sort differently; such files are now matched by
  name (`--prior-transforms`, `--initial-transforms`, `--reverse-scores`,
  `--source-masks`/`--target-masks`, `--validate`)
- probreg algorithms: no crash when cupy is installed without a working CUDA runtime
- `assign`: no crash for maximum assignment in reverse direction (`--max
  --direction=reverse`)
- `assign`: no crash with margin thresholds and a single source or target cell
- `assign`: no crash in directory mode without `--validate`
- `assign --show`: no crash with pandas copy-on-write (read-only arrays); target labels
  that do not fit the data type of the source mask are no longer displayed in the wrong
  color
- `assign --validate`: validation assignments are now matched by column position
  (source, target); previously, they were merged on shared column names, which could
  over-count recovered cell pairs
- CLI: keyword arguments (e.g. `--algorithm-args`) are parsed using the safe YAML loader
- `match --denoise-*/--clip-*/--blur-*`: image filters were also applied across channels
  (signal bled into neighboring channels), and the clipping quantile was pooled across
  channels; filters and clipping are now applied to each channel separately
- Anisotropic pixel sizes were applied in the wrong axis order to cell coordinates (3D:
  x and z swapped) and bounding boxes
- `register features`: keypoints of non-square images were centered using swapped axes
  (spurious translation), `keep_matches_frac` kept arbitrary instead of the best matches,
  the pixel size (`--source-scale`/`--target-scale`) was ignored (transform in pixel
  instead of physical units), failed RANSAC fits silently resulted in an identity
  transform, and the default `ransac_kwargs=None` crashed (Python API)
- `register interactive`: single-channel images were displayed with an offset relative
  to the mask; layers are now displayed in the same (physical) coordinates as cell
  centroids; Save is only enabled with enough cell pairs for the transform type
- `register intensities`: metric sampling (`RANDOM`/`REGULAR` sampling strategies) is now
  reproducible by default (`sampling_seed=42`; set to `0` for wall-clock seeding)
- Semi-synthetic benchmark: `algorithm_is_directed` was ignored when generating run
  configurations, so reverse matching was never performed for directed algorithms
  (e.g. ICP, CPD)
- Semi-synthetic benchmark: `SemisyntheticBenchmark.load` failed (YAML loader, swapped
  arguments, `config.yml` instead of `config.yaml` written by `save`, and tuples in the
  configuration, which are now restored as tuples)
- Semi-synthetic benchmark: missing reverse scores files are detected robustly
- Benchmark metrics: the entropy metric could return NaN, normalizing metrics modified
  the scores in-place (shared with subsequent assignments/metrics), and the margin
  metric failed for a single source or target cell
- `run_parallel`: deadlock when many results were queued, and indefinite blocking when
  worker processes terminated unexpectedly (now raises a `RuntimeError`)
- Point set registration algorithms adapted from probreg: rigid CPD without scale
  estimation (`update_scale=False`) overestimated the variance (registration failed for
  partially overlapping point sets); rigid GMMReg/SVR only supported 3D point sets;
  TPS-SVR diverged for 2D point sets; BCPD failed (NaN) for partially overlapping point
  sets and used incorrect covariance/scale updates; GMMReg/SVR used half of the
  gradient and an incorrect quaternion derivative (3D); GMMReg results were not
  reproducible; GMMReg failed if the target point set had fewer points than GMM
  components; CPD on the GPU (CuPy) failed when transforming the cells; non-rigid CPD
  hardly deformed the point sets, and the convergence of CPD depended on the unit of the
  cell coordinates (CPD now operates on normalized point sets, like BCPD, GMMReg and SVR);
  SVR annealed the kernel scale of its one-class SVM independently of `sigma`
- GUI features (`register interactive`, `--show`) now report that the optional `gui`
  dependencies are missing, instead of failing with a `ModuleNotFoundError`

## [0.1.0] - 2022-05-19

Initial release

[Unreleased]: https://github.com/BodenmillerGroup/spellmatch/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/BodenmillerGroup/spellmatch/releases/tag/v0.1.0
