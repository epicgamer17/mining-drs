from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.spatial import KDTree

from ..domains import _resolve_domain_parameter, _validate_domain_pairing
from ..geometry import is_within_convex_hull, transform_anisotropic_coordinates


def inverse_distance_weighting_block_estimation(
    samples_xyz: np.ndarray,
    sample_grades: np.ndarray,
    block_model: pd.DataFrame,
    power: float = 2.0,
    k_neighbors: int = 16,
    max_radius: Optional[float] = None,
    discretization: Tuple[int, int, int] = (4, 4, 2),
    mask_extrapolation: bool = False,
    domain_col: Optional[str] = None,
    sample_domains: Optional[Sequence[Any]] = None,
    sample_domain_col: Optional[Union[str, Sequence[Any]]] = None,
    anisotropy_ranges: Optional[Union[Sequence[float], Mapping[Any, Any]]] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimates 3D block grades using Inverse Distance Weighting (IDW) with internal volume discretization.

    Supports volume support averaging, geological domain boundaries, and 3D spatial anisotropy
    under international reporting standards (CIM Definition Standards 2014, CIM MRMR Guidelines §6.8/§6.9,
    JORC Code 2012 Table 1, and NI 43-101) (TODO: Manually Verify):
    - Volume Support Discretization: discretizes each 3D SMU block into (nx, ny, nz) internal points,
      evaluates IDW at each internal sub-point, and averages sub-point estimates to represent volume-averaged
      block grade Z*(V) (discretization=(1, 1, 1) evaluates directly at block centroids).
    - Anisotropic Distance Metric: evaluates distances in rotated 3D search ellipsoids when
      `anisotropy_ranges` and/or `anisotropy_angles` are supplied.
    - Domain Segregation: restricts search and estimation strictly within geological domains
      defined by `domain_col` and `sample_domains`.

    Parameters
    ----------
    samples_xyz : np.ndarray
        Sample coordinates of shape (N, 3).
    sample_grades : np.ndarray
        Assay grades of shape (N,).
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates (x, y, z) and dimensions (dx, dy, dz).
    power : float, default 2.0
        Inverse distance weighting exponent p (e.g. 2.0 for IDW2, 3.0 for IDW3).
    k_neighbors : int, default 16
        Maximum number of informing samples queried per block.
    max_radius : float, optional
        Maximum search radius. Blocks with no samples within this distance are set to NaN.
    discretization : tuple of (int, int, int), default (4, 4, 2)
        Number of internal discretization sub-points (nx, ny, nz) per block for volume support averaging.
        Use (1, 1, 1) for centroid-only estimation.
    mask_extrapolation : bool, default False
        If True, blocks whose centroids lie outside the 3D convex hull of samples are set to NaN.
    domain_col : str, optional
        Geological domain column in `block_model`.
    sample_domains : Sequence[Any], optional
        Geological domain identifiers for conditioning samples.
    sample_domain_col : str or Sequence[Any], optional
        Alias for `sample_domains`.
    anisotropy_ranges : Sequence[float] or Mapping, optional
        Directional search ranges (major, semi-major, minor) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to ranges.
    anisotropy_angles : float, Sequence[float], or Mapping, optional
        Rotation angles (azimuth, dip, plunge) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to angles.

    Returns
    -------
    estimated_grades : np.ndarray
        Interpolated block grades of shape (n_blocks,).
    mean_distances : np.ndarray
        Mean physical distance from block centroid to informing samples of shape (n_blocks,).
    """
    n_blocks = len(block_model)
    if n_blocks == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    req_cols = {"x", "y", "z", "dx", "dy", "dz"}
    missing = req_cols - set(block_model.columns)
    if missing:
        raise ValueError(
            f"block_model is missing required columns: {sorted(list(missing))}."
        )

    if power < 0:
        raise ValueError(f"power must be non-negative, got {power}.")

    if k_neighbors < 1:
        raise ValueError(f"k_neighbors must be at least 1, got {k_neighbors}.")

    if max_radius is not None and max_radius <= 0:
        raise ValueError(f"max_radius must be positive, got {max_radius}.")

    if (
        not isinstance(discretization, (tuple, list))
        or len(discretization) != 3
        or any(n <= 0 for n in discretization)
    ):
        raise ValueError(
            f"discretization must be a tuple of 3 positive integers, got {discretization}."
        )

    samples_xyz_arr = np.asarray(samples_xyz, dtype=float)
    sample_grades_arr = np.asarray(sample_grades, dtype=float)

    if len(samples_xyz_arr) != len(sample_grades_arr):
        raise ValueError(
            f"Length of sample_grades ({len(sample_grades_arr)}) must match samples_xyz ({len(samples_xyz_arr)})."
        )

    if samples_xyz_arr.size > 0 and (
        samples_xyz_arr.ndim != 2 or samples_xyz_arr.shape[1] != 3
    ):
        raise ValueError(
            f"samples_xyz must have shape (N, 3), got {samples_xyz_arr.shape}."
        )

    # Handle domain-segregated estimation
    s_dom = sample_domains if sample_domains is not None else sample_domain_col
    if (domain_col is None) != (s_dom is None):
        raise ValueError(
            "Both domain_col and sample_domains must be provided together."
        )

    if domain_col is not None and s_dom is not None:
        if domain_col not in block_model.columns:
            raise ValueError(f"domain_col '{domain_col}' not found in block_model.")
        s_dom_arr = np.asarray(s_dom)
        b_dom_arr = np.asarray(block_model[domain_col])
        if len(s_dom_arr) != len(samples_xyz_arr):
            raise ValueError(
                f"sample_domains length ({len(s_dom_arr)}) must match samples_xyz ({len(samples_xyz_arr)})."
            )

        block_estimates = np.full(n_blocks, np.nan, dtype=float)
        mean_distances = np.full(n_blocks, np.nan, dtype=float)

        for dom in np.unique(b_dom_arr):
            b_mask = b_dom_arr == dom
            s_mask = s_dom_arr == dom
            if not np.any(s_mask):
                continue

            dom_aniso_ranges = (
                anisotropy_ranges[dom]
                if isinstance(anisotropy_ranges, Mapping) and dom in anisotropy_ranges
                else anisotropy_ranges
            )
            dom_aniso_angles = (
                anisotropy_angles[dom]
                if isinstance(anisotropy_angles, Mapping) and dom in anisotropy_angles
                else anisotropy_angles
            )

            sub_bm = block_model[b_mask].copy()
            est_dom, dist_dom = inverse_distance_weighting_block_estimation(
                samples_xyz=samples_xyz_arr[s_mask],
                sample_grades=sample_grades_arr[s_mask],
                block_model=sub_bm,
                power=power,
                k_neighbors=k_neighbors,
                max_radius=max_radius,
                discretization=discretization,
                mask_extrapolation=mask_extrapolation,
                domain_col=None,
                sample_domains=None,
                anisotropy_ranges=dom_aniso_ranges,
                anisotropy_angles=dom_aniso_angles,
            )
            block_estimates[b_mask] = est_dom
            mean_distances[b_mask] = dist_dom

        return block_estimates, mean_distances

    block_coords = block_model[["x", "y", "z"]].to_numpy(dtype=float)
    dx = block_model["dx"].to_numpy(dtype=float)
    dy = block_model["dy"].to_numpy(dtype=float)
    dz = block_model["dz"].to_numpy(dtype=float)

    # If no samples, return all NaNs
    if len(samples_xyz_arr) == 0:
        return np.full(n_blocks, np.nan, dtype=float), np.full(
            n_blocks, np.nan, dtype=float
        )

    # Discretization unit offsets centered at 0 within [-0.5, 0.5]
    nx, ny, nz = discretization
    if nx == 1 and ny == 1 and nz == 1:
        unit_offsets = np.zeros((1, 3), dtype=float)
    else:
        x_offsets = (np.arange(nx) + 0.5) / nx - 0.5
        y_offsets = (np.arange(ny) + 0.5) / ny - 0.5
        z_offsets = (np.arange(nz) + 0.5) / nz - 0.5
        xx, yy, zz = np.meshgrid(x_offsets, y_offsets, z_offsets, indexing="ij")
        unit_offsets = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    uniform_dims = (
        np.allclose(dx, dx[0]) and np.allclose(dy, dy[0]) and np.allclose(dz, dz[0])
    )
    if uniform_dims and not (nx == 1 and ny == 1 and nz == 1):
        base_disc_offsets = unit_offsets * np.array([dx[0], dy[0], dz[0]])
        base_disc_offsets_t, _ = transform_anisotropic_coordinates(
            base_disc_offsets, ranges=anisotropy_ranges, angles=anisotropy_angles
        )

    # Transform coordinates to anisotropic space
    samples_xyz_t, _ = transform_anisotropic_coordinates(
        samples_xyz_arr, ranges=anisotropy_ranges, angles=anisotropy_angles
    )
    block_coords_t, _ = transform_anisotropic_coordinates(
        block_coords, ranges=anisotropy_ranges, angles=anisotropy_angles
    )

    upper_bound = max_radius if max_radius is not None else float("inf")
    tree = KDTree(samples_xyz_t)
    k_query = min(k_neighbors, len(samples_xyz_arr))

    distances_t, indices = tree.query(
        block_coords_t,
        k=k_query,
        distance_upper_bound=upper_bound,
    )

    if k_query == 1:
        distances_t = distances_t[:, None]
        indices = indices[:, None]

    block_estimates = np.full(n_blocks, np.nan, dtype=float)
    mean_distances = np.full(n_blocks, np.nan, dtype=float)

    for b in range(n_blocks):
        valid_mask = np.isfinite(distances_t[b]) & (distances_t[b] <= upper_bound)
        if not np.any(valid_mask):
            continue

        active_indices = indices[b][valid_mask]
        coords_active_t = samples_xyz_t[active_indices]  # shape (k, 3)
        grades_active = sample_grades_arr[active_indices]  # shape (k,)

        # Physical mean distance from block centroid to informing samples
        phys_diffs = samples_xyz_arr[active_indices] - block_coords[b]
        phys_dists = np.linalg.norm(phys_diffs, axis=1)
        mean_distances[b] = float(np.mean(phys_dists))

        if nx == 1 and ny == 1 and nz == 1:
            # Centroid-only IDW in transformed anisotropic space
            d_t = distances_t[b][valid_mask]
            exact_match = d_t < 1e-6
            if np.any(exact_match):
                first_exact = np.argmax(exact_match)
                block_estimates[b] = float(grades_active[first_exact])
            else:
                safe_d = np.maximum(d_t, 1e-12)
                raw_w = 1.0 / np.power(safe_d, power)
                tot_w = np.sum(raw_w)
                if tot_w > 0:
                    block_estimates[b] = float(np.sum((raw_w / tot_w) * grades_active))
        else:
            # Discretized sub-points
            if uniform_dims:
                disc_offsets_t = base_disc_offsets_t
            else:
                block_disc = unit_offsets * np.array([dx[b], dy[b], dz[b]])
                disc_offsets_t, _ = transform_anisotropic_coordinates(
                    block_disc, ranges=anisotropy_ranges, angles=anisotropy_angles
                )

            # Block sub-points in transformed anisotropic space: shape (M, 3)
            sub_points_t = block_coords_t[b] + disc_offsets_t
            # Pairwise distances from active samples to sub-points: shape (k, M)
            diffs = coords_active_t[:, None, :] - sub_points_t[None, :, :]
            sub_dists = np.linalg.norm(diffs, axis=2)

            is_exact = sub_dists < 1e-6
            has_exact = np.any(is_exact, axis=0)  # (M,)

            safe_d = np.maximum(sub_dists, 1e-12)
            raw_w = np.where(~is_exact, 1.0 / np.power(safe_d, power), 0.0)
            tot_w = np.sum(raw_w, axis=0, keepdims=True)

            norm_w = np.divide(
                raw_w, tot_w, out=np.zeros_like(raw_w), where=tot_w > 0.0
            )
            sub_grades = np.sum(norm_w * grades_active[:, None], axis=0)

            if np.any(has_exact):
                first_exact_idx = np.argmax(is_exact[:, has_exact], axis=0)
                sub_grades[has_exact] = grades_active[first_exact_idx]

            block_estimates[b] = float(np.mean(sub_grades))

    if mask_extrapolation:
        if len(samples_xyz_arr) < 4:
            raise ValueError(
                "mask_extrapolation=True requires at least 4 non-coplanar 3D samples to compute a convex hull."
            )
        try:
            inside_hull = is_within_convex_hull(samples_xyz_arr, block_coords)
        except Exception as e:
            raise ValueError(
                f"Failed to compute 3D convex hull for extrapolation masking (samples may be coplanar): {e}"
            ) from e
        block_estimates[~inside_hull] = np.nan
        mean_distances[~inside_hull] = np.nan

    return block_estimates, mean_distances


def nearest_neighbor_block_estimation(
    samples_xyz: np.ndarray,
    sample_grades: np.ndarray,
    block_model: pd.DataFrame,
    max_radius: Optional[float] = None,
    mask_extrapolation: bool = False,
    domain_col: Optional[str] = None,
    sample_domains: Optional[Sequence[Any]] = None,
    sample_domain_col: Optional[Union[str, Sequence[Any]]] = None,
    anisotropy_ranges: Optional[Union[Sequence[float], Mapping[Any, Any]]] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
    return_distances: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Estimates 3D block grades using Nearest Neighbor assignment.

    Assigns each block to the nearest informing sample composite in 3D (or rotated anisotropic 3D space).
    Serves as the mandatory declustered 3D polygonal/Voronoi benchmark proxy for swath plot
    local bias validation (`plot_swath_analysis`) and global grade-tonnage audits (`plot_grade_tonnage_curve`)
    under CIM Definition Standards (2014), CIM MRMR Guidelines §6.8/§6.9, and JORC Code (2012) Table 1
    (TODO: Manually Verify).

    Parameters
    ----------
    samples_xyz : np.ndarray
        Sample coordinates of shape (N, 3).
    sample_grades : np.ndarray
        Assay grades of shape (N,).
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates (x, y, z) and dimensions (dx, dy, dz).
    max_radius : float, optional
        Maximum search radius. Blocks with no samples within this distance are set to NaN.
    mask_extrapolation : bool, default False
        If True, blocks whose centroids lie outside the 3D convex hull of samples are set to NaN.
    domain_col : str, optional
        Geological domain column in `block_model`.
    sample_domains : Sequence[Any], optional
        Geological domain identifiers for conditioning samples.
    sample_domain_col : str or Sequence[Any], optional
        Alias for `sample_domains`.
    anisotropy_ranges : Sequence[float] or Mapping, optional
        Directional search ranges (major, semi-major, minor) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to ranges.
    anisotropy_angles : float, Sequence[float], or Mapping, optional
        Rotation angles (azimuth, dip, plunge) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to angles.
    return_distances : bool, default False
        If True, returns a tuple `(estimated_grades, distances)`.

    Returns
    -------
    estimated_grades : np.ndarray
        Array of estimated block grades of shape (n_blocks,).
        If `return_distances=True`, returns `(estimated_grades, distances)`.
    """
    est_grades, dists = inverse_distance_weighting_block_estimation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=block_model,
        power=1.0,
        k_neighbors=1,
        max_radius=max_radius,
        discretization=(1, 1, 1),
        mask_extrapolation=mask_extrapolation,
        domain_col=domain_col,
        sample_domains=sample_domains,
        sample_domain_col=sample_domain_col,
        anisotropy_ranges=anisotropy_ranges,
        anisotropy_angles=anisotropy_angles,
    )
    if return_distances:
        return est_grades, dists
    return est_grades


def inverse_distance_weighting_grid_estimation(
    samples_xy: np.ndarray,
    sample_grades: np.ndarray,
    grid_points: np.ndarray,
    power: float = 2.0,
    k_neighbors: int = 8,
    max_radius: Optional[float] = None,
    mask_extrapolation: bool = False,
    sample_domains: Optional[Sequence[Any]] = None,
    grid_domains: Optional[Sequence[Any]] = None,
    anisotropy_ranges: Optional[Union[Sequence[float], Mapping[Any, Any]]] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse Distance Weighting (IDW) interpolation using a k-d tree.

    Supports geological domain boundaries and 2D/3D spatial anisotropy (CIM MRMR §6.8/§6.9) (TODO: Manually Verify):
    when `sample_domains` and `grid_domains` are provided, estimation is strictly segregated
    so that grid nodes are only informed by samples sharing the same geological domain.
    When `anisotropy_ranges` and/or `anisotropy_angles` are supplied, search neighborhoods
    and distance weights are computed using an anisotropic search ellipsoid.

    Parameters
    ----------
    samples_xy : np.ndarray
        Sample collar/assay coordinates of shape (N, 2) or (N, 3).
    sample_grades : np.ndarray
        Sample assay values of shape (N,).
    grid_points : np.ndarray
        Target estimation coordinates of shape (M, 2) or (M, 3).
    power : float, default 2.0
        Distance weighting exponent alpha (2.0 = standard IDW^2).
    k_neighbors : int, default 8
        Number of nearest neighbors to query (k=1 gives Nearest Neighbor).
    max_radius : float, optional
        Maximum search radius. Points with no samples within this radius are NaN.
    mask_extrapolation : bool, default False
        If True, blocks outside the drillhole convex hull are set to NaN.
    sample_domains : Sequence[Any], optional
        Geological domain identifiers for conditioning samples of shape (N,).
    grid_domains : Sequence[Any], optional
        Geological domain identifiers for target grid points of shape (M,).
    anisotropy_ranges : Sequence[float] or Mapping, optional
        Directional search ranges (major, minor) in 2D or (major, semi-major, minor) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to ranges.
    anisotropy_angles : float, Sequence[float], or Mapping, optional
        Rotation angles: azimuth in 2D or (azimuth, dip, plunge) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to angles.

    Returns
    -------
    estimated_grades : np.ndarray
        Interpolated grades of shape (M,).
    distances : np.ndarray
        Distances to informing samples. Shape (M,) if k=1, else (M, k).
    """
    s_dom, g_dom = _validate_domain_pairing(
        sample_domains, grid_domains, len(samples_xy), len(grid_points)
    )

    # Handle domain-segregated estimation
    if s_dom is not None and g_dom is not None:
        estimated_grades = np.full(len(grid_points), np.nan)
        dist_shape = (
            (len(grid_points),) if k_neighbors == 1 else (len(grid_points), k_neighbors)
        )
        distances = np.full(dist_shape, np.nan)

        for dom in np.unique(g_dom):
            g_mask = g_dom == dom
            s_mask = s_dom == dom
            if not np.any(s_mask):
                continue
            dom_aniso_ranges = _resolve_domain_parameter(anisotropy_ranges, dom)
            dom_aniso_angles = _resolve_domain_parameter(anisotropy_angles, dom)
            est_dom, dist_dom = inverse_distance_weighting_grid_estimation(
                samples_xy[s_mask],
                sample_grades[s_mask],
                grid_points[g_mask],
                power=power,
                k_neighbors=k_neighbors,
                max_radius=max_radius,
                mask_extrapolation=mask_extrapolation,
                sample_domains=None,
                grid_domains=None,
                anisotropy_ranges=dom_aniso_ranges,
                anisotropy_angles=dom_aniso_angles,
            )
            estimated_grades[g_mask] = est_dom
            distances[g_mask] = dist_dom

        return estimated_grades, distances

    # Step 1: Transform coordinates to anisotropic equivalent space if specified
    samples_t, _ = transform_anisotropic_coordinates(
        samples_xy, ranges=anisotropy_ranges, angles=anisotropy_angles
    )
    grid_t, _ = transform_anisotropic_coordinates(
        grid_points, ranges=anisotropy_ranges, angles=anisotropy_angles
    )

    # Step 2: Build spatial index and query k-nearest neighbors
    tree = KDTree(samples_t)
    upper_bound = max_radius if max_radius is not None else float("inf")
    distances, indices = tree.query(
        grid_t, k=k_neighbors, distance_upper_bound=upper_bound
    )

    # Ensure uniform 2D shape (M, k) even when k_neighbors == 1
    if k_neighbors == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    # Safe indexing: pad sample grades with NaN at index N for out-of-bound neighbors
    padded_grades = np.append(sample_grades, np.nan)
    neighbor_grades = padded_grades[indices]  # Shape (M, k)

    # Step 3: Identify valid neighbors and exact collocations (distance < 1e-6)
    valid_neighbors = distances <= upper_bound
    is_exact_match = distances < 1e-6
    has_any_exact = np.any(is_exact_match, axis=1)

    # Step 4: Calculate inverse distance weights (raw_weights)
    # Use 0.0 for exact matches and out-of-bounds to prevent divide-by-zero
    safe_distances = np.maximum(distances, 1e-12)
    raw_weights = np.where(
        valid_neighbors & ~is_exact_match,
        1.0 / np.power(safe_distances, power),
        0.0,
    )

    # Step 5: Normalize weights across neighbors
    total_weights = np.sum(raw_weights, axis=1, keepdims=True)  # Shape (M, 1)
    has_valid_weights = (total_weights > 0.0).ravel()

    normalized_weights = np.divide(
        raw_weights,
        total_weights,
        out=np.zeros_like(raw_weights),
        where=(total_weights > 0.0),
    )

    # Step 6: Compute weighted grade estimates
    estimated_grades = np.full(len(grid_points), np.nan)
    estimated_grades[has_valid_weights] = np.nansum(
        (normalized_weights * neighbor_grades)[has_valid_weights], axis=1
    )

    # Step 7: Overwrite exact collocations with exact drillhole grade
    if np.any(has_any_exact):
        first_exact_idx = np.argmax(is_exact_match[has_any_exact], axis=1)
        exact_sample_idxs = indices[has_any_exact, first_exact_idx]
        estimated_grades[has_any_exact] = sample_grades[exact_sample_idxs]

    # Step 8: Optionally mask out extrapolation blocks outside convex hull
    if mask_extrapolation:
        inside_hull = is_within_convex_hull(samples_xy, grid_points)
        estimated_grades[~inside_hull] = np.nan

    # Return distances as (M,) if k=1 for convenience, else (M, k)
    dist_out = distances.ravel() if k_neighbors == 1 else distances
    return estimated_grades, dist_out


def nearest_neighbor_grid_estimation(
    samples_xy: np.ndarray,
    sample_grades: np.ndarray,
    grid_points: np.ndarray,
    max_radius: Optional[float] = None,
    mask_extrapolation: bool = False,
    sample_domains: Optional[Sequence[Any]] = None,
    grid_domains: Optional[Sequence[Any]] = None,
    anisotropy_ranges: Optional[Union[Sequence[float], Mapping[Any, Any]]] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest neighbor estimation (IDW with k=1) with optional domain segregation and anisotropy."""
    return inverse_distance_weighting_grid_estimation(
        samples_xy,
        sample_grades,
        grid_points,
        power=1.0,
        k_neighbors=1,
        max_radius=max_radius,
        mask_extrapolation=mask_extrapolation,
        sample_domains=sample_domains,
        grid_domains=grid_domains,
        anisotropy_ranges=anisotropy_ranges,
        anisotropy_angles=anisotropy_angles,
    )
