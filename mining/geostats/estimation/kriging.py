from __future__ import annotations

from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import KDTree, cKDTree

from ..domains import _resolve_domain_parameter, _validate_domain_pairing
from ..geometry import is_within_convex_hull, transform_anisotropic_coordinates
from ..block import _generate_block_discretization_offsets
from ..variograms import _theoretical_covariance


def _solve_ordinary_kriging_system(
    K: np.ndarray,
    k0: np.ndarray,
    clip_negative_weights: bool = False,
) -> Tuple[np.ndarray, float]:
    """Solves the augmented Ordinary Kriging linear system for weights and Lagrange multiplier.

    [ K   1 ] [ lambda ] = [ k0 ]
    [ 1^T 0 ] [   mu   ]   [  1 ]

    Parameters
    ----------
    K : np.ndarray
        Sample-to-sample covariance matrix of shape (k, k).
    k0 : np.ndarray
        Sample-to-target covariance vector of shape (k,).
    clip_negative_weights : bool, default False
        If True, clips any negative weights (screen-effect artifacts) to zero and renormalizes
        positive weights so they sum to 1.0 (Deutsch, 1996; Isaaks & Srivastava, 1989).

    Returns
    -------
    weights : np.ndarray
        Ordinary Kriging weights lambda of shape (k,) summing to 1.0.
    mu : float
        Lagrange multiplier.
    """
    k = len(k0)
    A = np.ones((k + 1, k + 1), dtype=float)
    A[:k, :k] = K
    A[k, k] = 0.0

    rhs = np.ones(k + 1, dtype=float)
    rhs[:k] = k0

    cond = np.linalg.cond(A)
    if cond > 1e4:
        warnings.warn(
            f"Ill-Conditioned Kriging System: Ordinary Kriging matrix condition number is {cond:.1e} (> 1e4). "
            f"This confirms that your sample geometry (e.g. collinear, duplicate, or heavily clustered samples) "
            f"and variogram model are causing numerical instability.",
            UserWarning,
            stacklevel=2,
        )

    solution = np.linalg.solve(A, rhs)
    weights = solution[:k]
    mu = float(solution[k])

    if clip_negative_weights:
        weights, _ = _clip_and_renormalize_weights(weights, target_sum=1.0)

    return weights, mu


def _solve_local_simple_kriging_block(
    block_centroid: np.ndarray,
    disc_offsets: np.ndarray,
    candidate_coords: np.ndarray,
    candidate_values: np.ndarray,
    candidate_distances: np.ndarray,
    candidate_hole_ids: Optional[Sequence[Any]] = None,
    variogram_model: str = "spherical",
    nugget: float = 0.0,
    sill: float = 1.0,
    range_param: float = 100.0,
    c_vv: float = 1.0,
    k_neighbors: int = 16,
    max_per_sector: Optional[int] = None,
    min_sectors: int = 1,
    max_per_drillhole: Optional[int] = None,
    clip_negative_weights: bool = False,
    mean: float = 0.0,
    min_samples: int = 1,
) -> Tuple[float, float]:
    """Solves Simple Kriging for a single 3D mining block given candidate conditioning samples and discretization offsets.

    Parameters
    ----------
    block_centroid : np.ndarray
        Centroid coordinates of the mining block of shape (3,).
    disc_offsets : np.ndarray
        Discretization point offsets from block centroid of shape (M, 3).
    candidate_coords : np.ndarray
        Coordinates of candidate conditioning samples of shape (k_cand, 3).
    candidate_values : np.ndarray
        Values (grades) of candidate samples of shape (k_cand,).
    candidate_distances : np.ndarray
        Distances from block_centroid to candidates of shape (k_cand,).
    candidate_hole_ids : Sequence[Any], optional
        Drillhole trace IDs for candidates.
    variogram_model : str, default "spherical"
        Variogram model name.
    nugget : float, default 0.0
        Nugget variance c0.
    sill : float, default 1.0
        Partial sill variance c.
    range_param : float, default 100.0
        Practical range a.
    c_vv : float, default 1.0
        Within-block covariance C_bar(V, V).
    k_neighbors : int, default 16
        Maximum neighbors to select.
    max_per_sector : int, optional
        Maximum samples per angular sector.
    min_sectors : int, default 1
        Minimum active sectors required.
    max_per_drillhole : int, optional
        Maximum samples per drillhole trace.
    clip_negative_weights : bool, default False
        Whether to clip negative weights and renormalize.
    mean : float, default 0.0
        Known stationary mean.
    min_samples : int, default 1
        Minimum samples required to condition the block.

    Returns
    -------
    est_val : float
        Simple Kriging block estimate Z*(V).
    var_val : float
        Simple Kriging block variance sigma_SK^2(V).
    """
    if len(candidate_coords) < min_samples:
        return float(mean), float(c_vv)

    has_sector_search = (
        (max_per_sector is not None)
        or (max_per_drillhole is not None)
        or (min_sectors > 1)
    )

    if has_sector_search:
        idx_sel, _ = _filter_neighborhood_sectors(
            candidate_coords=candidate_coords,
            candidate_indices=np.arange(len(candidate_coords)),
            candidate_distances=candidate_distances,
            target_coord=block_centroid,
            k_neighbors=k_neighbors,
            max_per_sector=max_per_sector,
            min_sectors=min_sectors,
            max_per_drillhole=max_per_drillhole,
            sample_hole_ids=candidate_hole_ids,
        )
        if len(idx_sel) < min_samples:
            return float(mean), float(c_vv)
        c_coords = candidate_coords[idx_sel]
        c_vals = candidate_values[idx_sel]
    else:
        take = min(k_neighbors, len(candidate_coords))
        c_coords = candidate_coords[:take]
        c_vals = candidate_values[:take]

    # Deduplicate collocated samples (e.g., duplicate drillholes or twin assays)
    coords_m, vals_m, h_matrix, _ = _deduplicate_collocated_samples(
        c_coords, c_vals, target_point=block_centroid
    )
    k_m = len(coords_m)
    if k_m < min_samples:
        return float(mean), float(c_vv)

    # Compute Sample-to-Block covariance vector k0_m of shape (k_m,)
    block_points = block_centroid + disc_offsets  # shape (M, 3)
    sample_to_disc_diffs = coords_m[:, None, :] - block_points[None, :, :]
    sample_to_disc_dists = np.linalg.norm(sample_to_disc_diffs, axis=2)
    sample_to_disc_covs = _theoretical_covariance(
        sample_to_disc_dists, variogram_model, nugget, sill, range_param
    )
    k0_block = np.mean(sample_to_disc_covs, axis=1)

    # Build Sample-to-Sample covariance matrix K_m of shape (k_m, k_m)
    K_m = _theoretical_covariance(h_matrix, variogram_model, nugget, sill, range_param)
    K_m[np.diag_indices(k_m)] += 1e-9

    # Solve linear system K_m * lambda = k0_block
    try:
        weights_m = np.linalg.solve(K_m, k0_block)
    except np.linalg.LinAlgError:
        warnings.warn(
            "Singular covariance matrix encountered during Block Simple Kriging; "
            "falling back to stationary prior mean and within-block variance.",
            UserWarning,
            stacklevel=2,
        )
        return float(mean), float(c_vv)

    if clip_negative_weights:
        weights_m, _ = _clip_and_renormalize_weights(weights_m, preserve_sum=True)
        raw_variance = _compute_quadratic_estimation_variance(
            c_vv, weights_m, K_m, k0_block
        )
    else:
        raw_variance = c_vv - np.sum(weights_m * k0_block)

    residual = vals_m - mean
    est_val = mean + np.sum(weights_m * residual)
    var_val = max(0.0, float(raw_variance))

    return float(est_val), float(var_val)


def ordinary_kriging_block_estimation(
    samples_xyz: np.ndarray,
    sample_grades: np.ndarray,
    block_model: pd.DataFrame,
    sill: Union[float, Mapping[Any, float]],
    range_param: Union[float, Mapping[Any, float]] = 100.0,
    discretization: Tuple[int, int, int] = (4, 4, 2),
    variogram_model: str = "spherical",
    nugget: Union[float, Mapping[Any, float]] = 0.0,
    k_neighbors: int = 16,
    max_radius: Optional[float] = None,
    min_samples: int = 1,
    domain_col: Optional[str] = None,
    sample_domains: Optional[Sequence[Any]] = None,
    sample_domain_col: Optional[Union[str, Sequence[Any]]] = None,
    anisotropy_ranges: Optional[Union[Sequence[float], Mapping[Any, Any]]] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
    max_per_sector: Optional[int] = None,
    min_sectors: int = 1,
    max_per_drillhole: Optional[int] = None,
    sample_hole_ids: Optional[Sequence[Any]] = None,
    max_per_octant: Optional[int] = None,
    max_per_quadrant: Optional[int] = None,
    clip_negative_weights: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Estimates block grades using 3D Ordinary Block Kriging with internal discretization.

    Supports geological domain boundaries, 3D spatial anisotropy, quadrant/octant search limits,
    and drillhole trace caps (SME Handbook §4.5, Rule 6 & Rule 7; CIM MRMR §6.8/§6.9) (TODO: Manually Verify):
    when `anisotropy_ranges` and/or `anisotropy_angles` are supplied, block discretization
    points, sample points, and search ellipsoids are evaluated in the rotated anisotropic metric.

    Parameters
    ----------
    samples_xyz : np.ndarray
        Sample coordinates of shape (N, 3).
    sample_grades : np.ndarray
        Assay grades of shape (N,).
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates (x, y, z) and dimensions (dx, dy, dz).
    sill : float or Mapping
        Partial sill variance (or dict mapping domain to sill).
    range_param : float or Mapping, default 100.0
        Spatial correlation range (or dict mapping domain to range).
    discretization : tuple of (int, int, int), default (4, 4, 2)
        Number of internal discretization points (nx_disc, ny_disc, nz_disc) per block.
    variogram_model : str, default "spherical"
        Variogram model ("spherical", "exponential", "gaussian").
    nugget : float or Mapping, default 0.0
        Nugget variance (or dict mapping domain to nugget).
    k_neighbors : int, default 16
        Maximum number of informing samples queried per block.
    max_radius : float, optional
        Maximum search radius. Samples beyond this distance are excluded.
    min_samples : int, default 1
        Minimum number of samples required within search radius to estimate a block.
    domain_col : str, optional
        Geological domain column in block_model.
    sample_domains : Sequence[Any], optional
        Geological domain identifiers for conditioning samples.
    sample_domain_col : str or Sequence[Any], optional
        Geological domain identifiers or column for conditioning samples.
    anisotropy_ranges : Sequence[float] or Mapping, optional
        Directional ranges (major, semi-major, minor) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to ranges.
    anisotropy_angles : float, Sequence[float], or Mapping, optional
        Rotation angles (azimuth, dip, plunge) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to angles.
    max_per_sector : int, optional
        Maximum conditioning samples allowed per angular sector (quadrant in 2D, octant in 3D).
        Adheres to SME Mining Engineering Handbook §4.5 Rule 7 (TODO: Manually Verify).
    min_sectors : int, default 1
        Minimum number of distinct angular sectors that must contain samples for a block
        to be estimated.
    max_per_drillhole : int, optional
        Maximum conditioning samples allowed per drillhole trace. Adheres to SME Handbook
        §4.5 Rule 6 (TODO: Manually Verify).
    sample_hole_ids : Sequence[Any], optional
        Drillhole identifiers corresponding to conditioning samples.
    max_per_octant : int, optional
        Alias for max_per_sector in 3D.
    max_per_quadrant : int, optional
        Alias for max_per_sector in 2D.
    clip_negative_weights : bool, default False
        If True, clips negative kriging weights to zero and renormalizes positive weights
        so they sum to 1.0 (Deutsch, 1996; Isaaks & Srivastava, 1989). Block estimation
        variance is then computed using the quadratic error variance formulation.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, float, np.ndarray]
        (block_estimates, block_variances, block_dispersion_variance, lagrange_multipliers).
    """
    sec_max = (
        max_per_sector
        if max_per_sector is not None
        else (max_per_octant if max_per_octant is not None else max_per_quadrant)
    )
    if min_sectors < 1:
        raise ValueError(f"min_sectors must be >= 1, got {min_sectors}")
    if sec_max is not None and sec_max <= 0:
        raise ValueError(f"max_per_sector must be positive, got {sec_max}")
    if max_per_drillhole is not None and max_per_drillhole <= 0:
        raise ValueError(f"max_per_drillhole must be positive, got {max_per_drillhole}")
    if sample_hole_ids is not None and len(sample_hole_ids) != len(samples_xyz):
        raise ValueError(
            f"sample_hole_ids length ({len(sample_hole_ids)}) must match samples_xyz ({len(samples_xyz)})."
        )

    n_blocks = len(block_model)
    if n_blocks == 0:
        return np.array([]), np.array([]), 0.0, np.array([])

    # Handle domain-segregated estimation
    s_dom = sample_domains if sample_domains is not None else sample_domain_col
    if (
        domain_col is not None
        and domain_col in block_model.columns
        and s_dom is not None
    ):
        s_dom_arr = np.asarray(s_dom)
        b_dom_arr = np.asarray(block_model[domain_col])
        if len(s_dom_arr) != len(samples_xyz):
            raise ValueError(
                f"sample_domains length ({len(s_dom_arr)}) must match samples_xyz ({len(samples_xyz)})."
            )

        block_estimates = np.full(n_blocks, np.nan, dtype=float)
        block_variances = np.full(n_blocks, np.nan, dtype=float)
        lagrange_multipliers = np.full(n_blocks, np.nan, dtype=float)
        overall_disp_var = 0.0

        for dom in np.unique(b_dom_arr):
            b_mask = b_dom_arr == dom
            s_mask = s_dom_arr == dom
            dom_sill = _resolve_domain_parameter(sill, dom, sill)
            dom_range = _resolve_domain_parameter(range_param, dom, range_param)
            dom_nugget = _resolve_domain_parameter(nugget, dom, nugget)
            dom_aniso_ranges = _resolve_domain_parameter(
                anisotropy_ranges, dom, anisotropy_ranges
            )
            dom_aniso_angles = _resolve_domain_parameter(
                anisotropy_angles, dom, anisotropy_angles
            )

            if not np.any(s_mask):
                continue

            sub_bm = block_model[b_mask].copy()
            sub_hole_ids = (
                np.asarray(sample_hole_ids)[s_mask].tolist()
                if sample_hole_ids is not None
                else None
            )
            est_dom, var_dom, disp_dom, lag_dom = ordinary_kriging_block_estimation(
                samples_xyz=samples_xyz[s_mask],
                sample_grades=sample_grades[s_mask],
                block_model=sub_bm,
                sill=dom_sill,
                range_param=dom_range,
                discretization=discretization,
                variogram_model=variogram_model,
                nugget=dom_nugget,
                k_neighbors=k_neighbors,
                max_radius=max_radius,
                min_samples=min_samples,
                domain_col=None,
                sample_domains=None,
                anisotropy_ranges=dom_aniso_ranges,
                anisotropy_angles=dom_aniso_angles,
                max_per_sector=sec_max,
                min_sectors=min_sectors,
                max_per_drillhole=max_per_drillhole,
                sample_hole_ids=sub_hole_ids,
                clip_negative_weights=clip_negative_weights,
            )
            block_estimates[b_mask] = est_dom
            block_variances[b_mask] = var_dom
            lagrange_multipliers[b_mask] = lag_dom
            overall_disp_var = disp_dom

        return (
            block_estimates,
            block_variances,
            overall_disp_var,
            lagrange_multipliers,
        )

    base_sill = sill if not isinstance(sill, Mapping) else list(sill.values())[0]
    base_nugget = (
        nugget if not isinstance(nugget, Mapping) else list(nugget.values())[0]
    )
    base_range = (
        range_param
        if not isinstance(range_param, Mapping)
        else list(range_param.values())[0]
    )

    # Discretization resolution along each axis
    nx, ny, nz = discretization  # e.g., (4, 4, 2) -> 32 sub-points per block

    # Nominal block dimensions (can be read from block_model columns dx, dy, dz)
    dx = float(block_model["dx"].iloc[0])
    dy = float(block_model["dy"].iloc[0])
    dz = float(block_model["dz"].iloc[0])

    c_vv = compute_block_dispersion_variance(
        block_size=(dx, dy, dz),
        discretization=discretization,
        variogram_model=variogram_model,
        sill=base_sill,
        range_param=base_range,
        nugget=base_nugget,
        anisotropy_ranges=anisotropy_ranges,
        anisotropy_angles=anisotropy_angles,
    )
    block_dispersion_var = c_vv

    disc_offsets = _generate_block_discretization_offsets(discretization, (dx, dy, dz))
    eff_ranges = (
        anisotropy_ranges
        if anisotropy_ranges is not None
        else (
            range_param if isinstance(range_param, (Sequence, Mapping)) else base_range
        )
    )
    disc_offsets_t, eff_range = transform_anisotropic_coordinates(
        disc_offsets, ranges=eff_ranges, angles=anisotropy_angles
    )

    # 5. Neighbor Search Setup & Spatial Query in transformed space
    upper_bound = max_radius if max_radius is not None else float("inf")
    block_coords = block_model[["x", "y", "z"]].to_numpy(dtype=float)

    # Initialize outputs: unestimated blocks remain NaN and receive maximum block uncertainty (c_vv)
    block_estimates = np.full(n_blocks, np.nan, dtype=float)
    block_variances = np.full(n_blocks, c_vv, dtype=float)
    lagrange_multipliers = np.full(n_blocks, np.nan, dtype=float)

    if len(samples_xyz) == 0:
        return (
            block_estimates,
            block_variances,
            block_dispersion_var,
            lagrange_multipliers,
        )

    samples_xyz_t, _ = transform_anisotropic_coordinates(
        samples_xyz, ranges=eff_ranges, angles=anisotropy_angles
    )
    block_coords_t, _ = transform_anisotropic_coordinates(
        block_coords, ranges=eff_ranges, angles=anisotropy_angles
    )

    has_sector_search = (
        (sec_max is not None) or (max_per_drillhole is not None) or (min_sectors > 1)
    )
    if has_sector_search:
        k_query = min(len(samples_xyz), max(k_neighbors * 8, 128))
    else:
        k_query = min(k_neighbors, len(samples_xyz))

    tree = KDTree(samples_xyz_t)
    distances, indices = tree.query(
        block_coords_t,
        k=k_query,
        distance_upper_bound=upper_bound,
    )

    if k_query == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    neg_weight_block_count = 0

    # 6. Point-to-Block Covariance & Ordinary Kriging Solution per Block
    for b in range(n_blocks):
        # a. Filter valid neighbors within upper_bound search radius
        valid_mask = np.isfinite(distances[b]) & (distances[b] <= upper_bound)
        if not np.any(valid_mask) or np.sum(valid_mask) < min_samples:
            continue  # Insufficient sample support: remains NaN and c_vv

        if has_sector_search:
            active_indices, _ = _filter_neighborhood_sectors(
                candidate_coords=samples_xyz_t[indices[b][valid_mask]],
                candidate_indices=indices[b][valid_mask],
                candidate_distances=distances[b][valid_mask],
                target_coord=block_coords_t[b],
                k_neighbors=k_neighbors,
                max_per_sector=sec_max,
                min_sectors=min_sectors,
                max_per_drillhole=max_per_drillhole,
                sample_hole_ids=sample_hole_ids,
            )
            if len(active_indices) < min_samples:
                continue
        else:
            active_indices = indices[b][valid_mask]
        coords_active = samples_xyz_t[active_indices]  # shape (k, 3)
        grades_active = sample_grades[active_indices]  # shape (k,)

        # Deduplicate identical sample coordinates (e.g. twin drillholes or duplicate assays)
        coords_active, grades_active, h_sample_matrix, _ = (
            _deduplicate_collocated_samples(
                coords_active, grades_active, target_point=block_coords_t[b]
            )
        )
        k_active = len(coords_active)
        if k_active < min_samples:
            continue

        # b. Get absolute coordinates of the M discretization points for block b in transformed space
        block_points = block_coords_t[b] + disc_offsets_t  # shape (M, 3)

        # c. Compute Sample-to-Block covariance vector k_0 of shape (k,)
        sample_to_disc_diffs = (
            coords_active[:, None, :] - block_points[None, :, :]
        )  # (k, M, 3)
        sample_to_disc_dists = np.linalg.norm(sample_to_disc_diffs, axis=2)  # (k, M)
        sample_to_disc_covs = _theoretical_covariance(
            sample_to_disc_dists, variogram_model, base_nugget, base_sill, eff_range
        )
        # Average across the M sub-points: C_bar(x_i, V)
        k0_block = np.mean(sample_to_disc_covs, axis=1)  # shape (k,)

        # d. Build Sample-to-Sample covariance matrix K of shape (k, k)
        K_mat = _theoretical_covariance(
            h_sample_matrix, variogram_model, base_nugget, base_sill, eff_range
        )
        # Regularize diagonal to avoid singularity from collocated/close samples
        K_mat[np.diag_indices(k_active)] += 1e-9

        try:
            weights, mu = _solve_ordinary_kriging_system(
                K_mat, k0_block, clip_negative_weights=clip_negative_weights
            )
            if np.any(weights < -0.01):
                neg_weight_block_count += 1
            # Block Grade Estimate: Z*(V) = sum(lambda_i * Z_i)
            block_estimates[b] = float(np.sum(weights * grades_active))
            # Block Kriging Variance:
            if clip_negative_weights:
                # Universal quadratic estimation variance formula for non-optimal linear weights
                raw_variance = _compute_quadratic_estimation_variance(
                    c_vv, weights, K_mat, k0_block
                )
            else:
                # Standard Ordinary Kriging variance: sigma_OK^2 = C_bar(V, V) - sum(lambda_i * C_bar(x_i, V)) - mu
                raw_variance = c_vv - np.sum(weights * k0_block) - mu
            block_variances[b] = max(0.0, float(raw_variance))
            lagrange_multipliers[b] = float(mu)
        except np.linalg.LinAlgError:
            # Fallback for singular matrix
            continue

    # Covariance formulation duality: mu_C = -mu_gamma. Under stable estimation, mu_C <= 0
    # (corresponding to variogram mu_gamma >= 0 and SoR <= 1.0).
    # When mu_C > 1e-6 (variogram mu_gamma < -1e-6), the unbiasedness constraint is active
    # against severe screen effects / clustering, forcing SoR > 1.0.
    unstable_mu_mask = np.isfinite(lagrange_multipliers) & (lagrange_multipliers > 1e-6)
    unstable_mu_count = int(np.sum(unstable_mu_mask))
    if unstable_mu_count > 0:
        warnings.warn(
            f"Kriging Neighborhood Instability: {unstable_mu_count} block(s) exhibit anomalous positive Lagrange "
            f"multipliers in covariance space (maximum mu={float(np.nanmax(lagrange_multipliers)):.4f}), equivalent to a "
            f"negative variogram Lagrange multiplier (mu_gamma < 0). This indicates that the unbiasedness constraint is active "
            f"against severe screen effects or clustered sampling geometries, driving the Slope of Regression above 1.0.",
            UserWarning,
            stacklevel=2,
        )

    if neg_weight_block_count > 0:
        warnings.warn(
            f"Negative Kriging Weights: {neg_weight_block_count} block(s) receive negative kriging weights (lambda < -0.01). "
            f"In Ordinary Kriging, negative weights occur due to the screen effect from clustered or collinear drillhole samples "
            f"and can produce physically unrealistic grade extrapolations.",
            UserWarning,
            stacklevel=2,
        )

    return block_estimates, block_variances, block_dispersion_var, lagrange_multipliers


def simple_kriging_block_estimation(
    samples_xyz: np.ndarray,
    sample_grades: np.ndarray,
    block_model: pd.DataFrame,
    mean: Union[float, Mapping[Any, float]],
    sill: Union[float, Mapping[Any, float]],
    range_param: Union[float, Mapping[Any, float]] = 100.0,
    discretization: Tuple[int, int, int] = (4, 4, 2),
    variogram_model: str = "spherical",
    nugget: Union[float, Mapping[Any, float]] = 0.0,
    k_neighbors: int = 16,
    max_radius: Optional[float] = None,
    min_samples: int = 0,
    domain_col: Optional[str] = None,
    sample_domains: Optional[Sequence[Any]] = None,
    sample_domain_col: Optional[Union[str, Sequence[Any]]] = None,
    anisotropy_ranges: Optional[Union[Sequence[float], Mapping[Any, Any]]] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
    max_per_sector: Optional[int] = None,
    min_sectors: int = 1,
    max_per_drillhole: Optional[int] = None,
    sample_hole_ids: Optional[Sequence[Any]] = None,
    max_per_octant: Optional[int] = None,
    max_per_quadrant: Optional[int] = None,
    clip_negative_weights: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Estimates block grades using 3D Simple Block Kriging with a known stationary mean.

    Supports geological domain boundaries, 3D spatial anisotropy, quadrant/octant search limits,
    and drillhole trace caps (SME Handbook §4.5, Rule 6 & Rule 7; CIM MRMR §6.8/§6.9) (TODO: Manually Verify):
    when `anisotropy_ranges` and/or `anisotropy_angles` are supplied, block discretization
    points, sample points, and search ellipsoids are evaluated in the rotated anisotropic metric.

    Parameters
    ----------
    samples_xyz : np.ndarray
        Sample coordinates of shape (N, 3).
    sample_grades : np.ndarray
        Assay grades of shape (N,).
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates (x, y, z) and dimensions (dx, dy, dz).
    mean : float or Mapping
        Known stationary mean grade m (or dict mapping domain to mean).
    sill : float or Mapping
        Partial sill variance (or dict mapping domain to sill).
    range_param : float or Mapping, default 100.0
        Spatial correlation range (or dict mapping domain to range).
    discretization : tuple of (int, int, int), default (4, 4, 2)
        Number of internal discretization points (nx_disc, ny_disc, nz_disc) per block.
    variogram_model : str, default "spherical"
        Variogram model ("spherical", "exponential", "gaussian").
    nugget : float or Mapping, default 0.0
        Nugget variance (or dict mapping domain to nugget).
    k_neighbors : int, default 16
        Maximum number of informing samples queried per block.
    max_radius : float, optional
        Maximum search radius. Samples beyond this distance are excluded.
    min_samples : int, default 0
        Minimum number of samples required. If 0 and no samples are found, reverts to mean.
    domain_col : str, optional
        Geological domain column in block_model.
    sample_domains : Sequence[Any], optional
        Geological domain identifiers for conditioning samples.
    sample_domain_col : str or Sequence[Any], optional
        Geological domain identifiers or column for conditioning samples.
    anisotropy_ranges : Sequence[float] or Mapping, optional
        Directional ranges (major, semi-major, minor) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to ranges.
    anisotropy_angles : float, Sequence[float], or Mapping, optional
        Rotation angles (azimuth, dip, plunge) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to angles.
    max_per_sector : int, optional
        Maximum conditioning samples allowed per angular sector (quadrant in 2D, octant in 3D).
        Adheres to SME Mining Engineering Handbook §4.5 Rule 7 (TODO: Manually Verify).
    min_sectors : int, default 1
        Minimum number of distinct angular sectors that must contain samples for a block
        to be estimated.
    max_per_drillhole : int, optional
        Maximum conditioning samples allowed per drillhole trace. Adheres to SME Handbook
        §4.5 Rule 6 (TODO: Manually Verify).
    sample_hole_ids : Sequence[Any], optional
        Drillhole identifiers corresponding to conditioning samples.
    max_per_octant : int, optional
        Alias for max_per_sector in 3D.
    max_per_quadrant : int, optional
        Alias for max_per_sector in 2D.
    clip_negative_weights : bool, default False
        Whether to clip negative Simple Kriging weights to 0.0 and renormalize them
        preserving the total sample weight sum, recalculating estimation variance
        via the universal quadratic error variance formula (Deutsch, 1996).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, float]
        (block_estimates, block_variances, block_dispersion_variance).
    """
    sec_max = (
        max_per_sector
        if max_per_sector is not None
        else (max_per_octant if max_per_octant is not None else max_per_quadrant)
    )
    if min_sectors < 1:
        raise ValueError(f"min_sectors must be >= 1, got {min_sectors}")
    if sec_max is not None and sec_max <= 0:
        raise ValueError(f"max_per_sector must be positive, got {sec_max}")
    if max_per_drillhole is not None and max_per_drillhole <= 0:
        raise ValueError(f"max_per_drillhole must be positive, got {max_per_drillhole}")
    if sample_hole_ids is not None and len(sample_hole_ids) != len(samples_xyz):
        raise ValueError(
            f"sample_hole_ids length ({len(sample_hole_ids)}) must match samples_xyz ({len(samples_xyz)})."
        )

    n_blocks = len(block_model)
    if n_blocks == 0:
        return np.array([]), np.array([]), 0.0

    # Handle domain-segregated estimation
    s_dom = sample_domains if sample_domains is not None else sample_domain_col
    if (
        domain_col is not None
        and domain_col in block_model.columns
        and s_dom is not None
    ):
        s_dom_arr = np.asarray(s_dom)
        b_dom_arr = np.asarray(block_model[domain_col])
        if len(s_dom_arr) != len(samples_xyz):
            raise ValueError(
                f"sample_domains length ({len(s_dom_arr)}) must match samples_xyz ({len(samples_xyz)})."
            )

        block_estimates = np.full(n_blocks, np.nan, dtype=float)
        block_variances = np.full(n_blocks, np.nan, dtype=float)
        overall_disp_var = 0.0

        for dom in np.unique(b_dom_arr):
            b_mask = b_dom_arr == dom
            s_mask = s_dom_arr == dom
            dom_mean = _resolve_domain_parameter(mean, dom, mean)
            dom_sill = _resolve_domain_parameter(sill, dom, sill)
            dom_range = _resolve_domain_parameter(range_param, dom, range_param)
            dom_nugget = _resolve_domain_parameter(nugget, dom, nugget)
            dom_aniso_ranges = _resolve_domain_parameter(
                anisotropy_ranges, dom, anisotropy_ranges
            )
            dom_aniso_angles = _resolve_domain_parameter(
                anisotropy_angles, dom, anisotropy_angles
            )

            if not np.any(s_mask):
                continue

            sub_bm = block_model[b_mask].copy()
            sub_hole_ids = (
                np.asarray(sample_hole_ids)[s_mask].tolist()
                if sample_hole_ids is not None
                else None
            )
            est_dom, var_dom, disp_dom = simple_kriging_block_estimation(
                samples_xyz=samples_xyz[s_mask],
                sample_grades=sample_grades[s_mask],
                block_model=sub_bm,
                mean=dom_mean,
                sill=dom_sill,
                range_param=dom_range,
                discretization=discretization,
                variogram_model=variogram_model,
                nugget=dom_nugget,
                k_neighbors=k_neighbors,
                max_radius=max_radius,
                min_samples=min_samples,
                domain_col=None,
                sample_domains=None,
                anisotropy_ranges=dom_aniso_ranges,
                anisotropy_angles=dom_aniso_angles,
                max_per_sector=sec_max,
                min_sectors=min_sectors,
                max_per_drillhole=max_per_drillhole,
                sample_hole_ids=sub_hole_ids,
                clip_negative_weights=clip_negative_weights,
            )
            block_estimates[b_mask] = est_dom
            block_variances[b_mask] = var_dom
            overall_disp_var = disp_dom

        return block_estimates, block_variances, overall_disp_var

    base_mean = mean if not isinstance(mean, Mapping) else list(mean.values())[0]
    base_sill = sill if not isinstance(sill, Mapping) else list(sill.values())[0]
    base_nugget = (
        nugget if not isinstance(nugget, Mapping) else list(nugget.values())[0]
    )
    base_range = (
        range_param
        if not isinstance(range_param, Mapping)
        else list(range_param.values())[0]
    )

    dx = float(block_model["dx"].iloc[0])
    dy = float(block_model["dy"].iloc[0])
    dz = float(block_model["dz"].iloc[0])
    block_size = (dx, dy, dz)

    c_vv = compute_block_dispersion_variance(
        block_size=block_size,
        discretization=discretization,
        variogram_model=variogram_model,
        sill=base_sill,
        range_param=base_range,
        nugget=base_nugget,
        anisotropy_ranges=anisotropy_ranges,
        anisotropy_angles=anisotropy_angles,
    )
    block_dispersion_var = max(0.0, c_vv)

    disc_offsets = _generate_block_discretization_offsets(discretization, block_size)
    eff_ranges = (
        anisotropy_ranges
        if anisotropy_ranges is not None
        else (
            range_param if isinstance(range_param, (Sequence, Mapping)) else base_range
        )
    )
    disc_offsets_t, eff_range = transform_anisotropic_coordinates(
        disc_offsets, ranges=eff_ranges, angles=anisotropy_angles
    )

    upper_bound = max_radius if max_radius is not None else float("inf")
    block_coords = block_model[["x", "y", "z"]].to_numpy(dtype=float)

    # In Simple Kriging, unestimated blocks smoothly revert to the stationary prior mean
    block_estimates = np.full(n_blocks, float(base_mean), dtype=float)
    block_variances = np.full(n_blocks, c_vv, dtype=float)

    if len(samples_xyz) == 0:
        return block_estimates, block_variances, block_dispersion_var

    samples_xyz_t, _ = transform_anisotropic_coordinates(
        samples_xyz, ranges=eff_ranges, angles=anisotropy_angles
    )
    block_coords_t, _ = transform_anisotropic_coordinates(
        block_coords, ranges=eff_ranges, angles=anisotropy_angles
    )

    # 5. Neighbor Search Setup & Spatial Query
    has_sector_search = (
        (sec_max is not None) or (max_per_drillhole is not None) or (min_sectors > 1)
    )
    if has_sector_search:
        k_query = min(len(samples_xyz), max(k_neighbors * 8, 128))
    else:
        k_query = min(k_neighbors, len(samples_xyz))

    tree = KDTree(samples_xyz_t)
    distances, indices = tree.query(
        block_coords_t,
        k=k_query,
        distance_upper_bound=upper_bound,
    )

    if k_query == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    for b in range(n_blocks):
        valid_mask = np.isfinite(distances[b]) & (distances[b] <= upper_bound)
        if not np.any(valid_mask) or np.sum(valid_mask) < min_samples:
            continue

        c_idx = indices[b][valid_mask]
        c_dist = distances[b][valid_mask]
        c_coords = samples_xyz_t[c_idx]
        c_vals = sample_grades[c_idx]
        c_holes = (
            [sample_hole_ids[i] for i in c_idx] if sample_hole_ids is not None else None
        )

        est_val, var_val = _solve_local_simple_kriging_block(
            block_centroid=block_coords_t[b],
            disc_offsets=disc_offsets_t,
            candidate_coords=c_coords,
            candidate_values=c_vals,
            candidate_distances=c_dist,
            candidate_hole_ids=c_holes,
            variogram_model=variogram_model,
            nugget=base_nugget,
            sill=base_sill,
            range_param=eff_range,
            c_vv=c_vv,
            k_neighbors=k_neighbors,
            max_per_sector=sec_max,
            min_sectors=min_sectors,
            max_per_drillhole=max_per_drillhole,
            clip_negative_weights=clip_negative_weights,
            mean=base_mean,
            min_samples=min_samples,
        )
        block_estimates[b] = est_val
        block_variances[b] = var_val

    return block_estimates, block_variances, block_dispersion_var


def _clip_and_renormalize_weights(
    weights: np.ndarray,
    target_sum: Optional[float] = 1.0,
    preserve_sum: bool = False,
) -> Tuple[np.ndarray, bool]:
    """Clips negative kriging weights to zero and optionally renormalizes.

    Adheres to Deutsch (1996) and Isaaks & Srivastava (1989) (TODO: Manually Verify):
    when negative weights occur due to the screen effect, clipping them to zero eliminates
    physically impossible grade extrapolations (e.g. negative grades or extreme spikes).

    For Ordinary Kriging, normalizing to target_sum=1.0 ensures the unbiasedness condition
    sum(weights) == 1.0 is strictly preserved.
    For Simple Kriging, setting preserve_sum=True scales the positive weights so their sum
    matches the original sample weight sum S = sum(weights) (clamped to [0.0, 1.0]),
    preserving the weight assigned to the stationary global mean lambda_0 = 1.0 - sum(weights).

    Parameters
    ----------
    weights : np.ndarray
        Array of kriging weights of shape (k,).
    target_sum : float, optional, default 1.0
        If supplied and preserve_sum is False, positive weights are rescaled to sum to target_sum.
    preserve_sum : bool, default False
        If True, rescales clipped positive weights so their sum matches the original sample
        weight sum S = sum(weights) (clamped to [0.0, 1.0]). If both target_sum is None and
        preserve_sum is False, unconstrained non-negative clipping is performed.

    Returns
    -------
    renorm_weights : np.ndarray
        Array of non-negative weights.
    was_clipped : bool
        True if any weight was negative and modified, False otherwise.
    """
    if not np.any(weights < 0.0):
        return weights, False

    clipped = np.maximum(weights, 0.0)
    pos_sum = float(np.sum(clipped))

    if preserve_sum:
        orig_sum = float(np.sum(weights))
        desired_sum = max(0.0, min(1.0, orig_sum))
        if pos_sum > 0.0 and desired_sum > 0.0:
            renorm = clipped * (desired_sum / pos_sum)
        else:
            renorm = np.zeros_like(weights)
        return renorm, True

    if target_sum is not None:
        if pos_sum > 0.0:
            renorm = clipped * (target_sum / pos_sum)
        else:
            renorm = np.full_like(weights, target_sum / len(weights))
        return renorm, True

    return clipped, True


def _filter_neighborhood_sectors(
    candidate_coords: np.ndarray,
    candidate_indices: np.ndarray,
    candidate_distances: np.ndarray,
    target_coord: np.ndarray,
    k_neighbors: int,
    max_per_sector: Optional[int] = None,
    min_sectors: int = 1,
    max_per_drillhole: Optional[int] = None,
    sample_hole_ids: Optional[Sequence[Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Filters neighbor candidates into spatial sectors (2D quadrants or 3D octants) and drillhole caps.

    Adheres to the SME Mining Engineering Handbook (§4.5, Rule 6 & Rule 7) (TODO: Manually Verify):
    - Rule 6: Restricts the maximum number of samples taken per drillhole trace (`max_per_drillhole`).
    - Rule 7: Partitions the search neighborhood into angular sectors (4 quadrants in 2D, 8 octants in 3D)
      and limits samples per sector (`max_per_sector`) with a minimum active sector threshold (`min_sectors`).

    Parameters
    ----------
    candidate_coords : np.ndarray
        Array of candidate sample coordinates of shape (M, D), where D is 2 or 3.
    candidate_indices : np.ndarray
        Array of candidate sample indices of shape (M,).
    candidate_distances : np.ndarray
        Array of candidate distances from target coordinate of shape (M,).
    target_coord : np.ndarray
        Target coordinate of shape (D,).
    k_neighbors : int
        Maximum total number of neighbors to select.
    max_per_sector : int, optional
        Maximum samples allowed per sector (quadrant in 2D, octant in 3D).
    min_sectors : int, default 1
        Minimum number of distinct sectors that must be populated. If fewer sectors
        are present among accepted samples, empty arrays are returned.
    max_per_drillhole : int, optional
        Maximum samples allowed per drillhole trace.
    sample_hole_ids : Sequence[Any], optional
        Drillhole identifiers corresponding to candidate samples.

    Returns
    -------
    selected_indices : np.ndarray
        Indices of selected samples of shape (k_selected,).
    selected_distances : np.ndarray
        Distances of selected samples of shape (k_selected,).
    """
    if len(candidate_indices) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)

    if max_per_sector is None and max_per_drillhole is None and min_sectors <= 1:
        take = min(k_neighbors, len(candidate_indices))
        return candidate_indices[:take], candidate_distances[:take]

    dim = len(target_coord)
    diffs = candidate_coords - target_coord

    if dim == 2:
        sectors = (diffs[:, 0] >= 0).astype(int) | ((diffs[:, 1] >= 0).astype(int) << 1)
    else:
        sectors = (
            (diffs[:, 0] >= 0).astype(int)
            | ((diffs[:, 1] >= 0).astype(int) << 1)
            | ((diffs[:, 2] >= 0).astype(int) << 2)
        )

    hole_ids_arr = np.asarray(sample_hole_ids) if sample_hole_ids is not None else None

    selected_indices: List[int] = []
    selected_distances: List[float] = []
    sector_counts: Dict[int, int] = {}
    hole_counts: Dict[Any, int] = {}

    for idx, dist, sec in zip(candidate_indices, candidate_distances, sectors):
        if max_per_sector is not None and sector_counts.get(sec, 0) >= max_per_sector:
            continue
        if max_per_drillhole is not None and hole_ids_arr is not None:
            h_id = hole_ids_arr[idx]
            if hole_counts.get(h_id, 0) >= max_per_drillhole:
                continue
            hole_counts[h_id] = hole_counts.get(h_id, 0) + 1

        sector_counts[sec] = sector_counts.get(sec, 0) + 1
        selected_indices.append(int(idx))
        selected_distances.append(float(dist))
        if len(selected_indices) >= k_neighbors:
            break

    if min_sectors > 1 and len(sector_counts) < min_sectors:
        return np.array([], dtype=int), np.array([], dtype=float)

    return np.asarray(selected_indices, dtype=int), np.asarray(
        selected_distances, dtype=float
    )


def _compute_quadratic_estimation_variance(
    c_vv: float,
    weights: np.ndarray,
    K: np.ndarray,
    k0: np.ndarray,
) -> float:
    """Computes the exact quadratic estimation variance for an arbitrary linear estimator.

    sigma_E^2 = C_bar(V, V) + lambda^T * K * lambda - 2 * lambda^T * k0

    Valid for any linear combination of weights (Ordinary Kriging, Simple Kriging, IDW, Polygonal),
    and strictly required whenever weights are modified or clipped away from the unconstrained
    Lagrangian solution.

    Parameters
    ----------
    c_vv : float
        A priori point sill C(0) or block self-covariance C_bar(V, V).
    weights : np.ndarray
        Array of kriging weights of shape (k,).
    K : np.ndarray
        Sample-to-sample covariance matrix of shape (k, k).
    k0 : np.ndarray
        Sample-to-target covariance vector of shape (k,).

    Returns
    -------
    float
        Non-negative estimation variance sigma_E^2 >= 0.0.
    """
    quad = float(weights @ K @ weights)
    cov_term = 2.0 * float(np.sum(weights * k0))
    raw_var = c_vv + quad - cov_term
    return max(0.0, raw_var)


def _deduplicate_collocated_samples(
    coords: np.ndarray,
    grades: np.ndarray,
    target_point: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Deduplicates collocated sample coordinates by averaging grades to avoid singular Kriging matrices.

    Returns
    -------
    coords : np.ndarray
        Unique sample coordinates of shape (k, dim).
    grades : np.ndarray
        Averaged sample grades of shape (k,).
    h_matrix : np.ndarray
        Inter-sample distance matrix of shape (k, k) with 0.0 on diagonal.
    d_target : np.ndarray, optional
        Distances from samples to target_point if provided.
    """
    k = len(coords)
    if k <= 1:
        diff_matrix = coords[:, None, :] - coords[None, :, :]
        h_matrix = np.linalg.norm(diff_matrix, axis=2)
        d_target = (
            np.linalg.norm(coords - target_point, axis=1)
            if target_point is not None
            else None
        )
        return coords, grades, h_matrix, d_target

    diff_matrix = coords[:, None, :] - coords[None, :, :]
    h_matrix = np.linalg.norm(diff_matrix, axis=2)
    np.fill_diagonal(h_matrix, np.inf)
    d_target = (
        np.linalg.norm(coords - target_point, axis=1)
        if target_point is not None
        else None
    )

    if np.any(h_matrix < 1e-6):
        unique_coords, inverse_indices = np.unique(
            coords.round(decimals=5), axis=0, return_inverse=True
        )
        if len(unique_coords) < k:
            new_grades = np.zeros(len(unique_coords), dtype=float)
            for u_idx in range(len(unique_coords)):
                new_grades[u_idx] = grades[inverse_indices == u_idx].mean()
            coords = unique_coords
            grades = new_grades
            if target_point is not None:
                d_target = np.linalg.norm(coords - target_point, axis=1)
            diff_matrix = coords[:, None, :] - coords[None, :, :]
            h_matrix = np.linalg.norm(diff_matrix, axis=2)

    np.fill_diagonal(h_matrix, 0.0)
    return coords, grades, h_matrix, d_target


def _solve_local_simple_kriging_grid(
    target_coord: np.ndarray,
    candidate_coords: np.ndarray,
    candidate_values: np.ndarray,
    candidate_distances: np.ndarray,
    candidate_hole_ids: Optional[Sequence[Any]] = None,
    variogram_model: str = "spherical",
    nugget: float = 0.0,
    sill: float = 1.0,
    range_param: float = 100.0,
    k_neighbors: int = 16,
    max_per_sector: Optional[int] = None,
    min_sectors: int = 1,
    max_per_drillhole: Optional[int] = None,
    clip_negative_weights: bool = False,
    mean: float = 0.0,
) -> Tuple[float, float]:
    """Solves Simple Kriging for a single target grid node given candidate conditioning points.

    Reuses sector filtering (_filter_neighborhood_sectors), collocated sample deduplication
    (_deduplicate_collocated_samples), and theoretical covariance computation (_theoretical_covariance).

    Parameters
    ----------
    target_coord : np.ndarray
        Coordinates of the target point of shape (D,).
    candidate_coords : np.ndarray
        Coordinates of candidate conditioning samples of shape (k_cand, D).
    candidate_values : np.ndarray
        Values (grades or normal scores) of candidate samples of shape (k_cand,).
    candidate_distances : np.ndarray
        Distances from target_coord to candidates of shape (k_cand,).
    candidate_hole_ids : Sequence[Any], optional
        Drillhole trace IDs for candidates.
    variogram_model : str, default "spherical"
        Variogram model name.
    nugget : float, default 0.0
        Nugget variance c0.
    sill : float, default 1.0
        Partial sill variance c.
    range_param : float, default 100.0
        Practical range a.
    k_neighbors : int, default 16
        Maximum neighbors to select.
    max_per_sector : int, optional
        Maximum samples per angular sector (quadrant or octant).
    min_sectors : int, default 1
        Minimum active sectors required.
    max_per_drillhole : int, optional
        Maximum samples per drillhole trace.
    clip_negative_weights : bool, default False
        Whether to clip negative weights and renormalize.
    mean : float, default 0.0
        Known stationary mean.

    Returns
    -------
    Tuple[float, float]
        (estimate, estimation_variance).
    """
    total_sill = float(nugget + sill)
    if len(candidate_coords) == 0:
        return float(mean), float(total_sill)

    has_sector_search = (
        (max_per_sector is not None)
        or (max_per_drillhole is not None)
        or (min_sectors > 1)
    )
    if has_sector_search:
        idx_sel, d_sel = _filter_neighborhood_sectors(
            candidate_coords=candidate_coords,
            candidate_indices=np.arange(len(candidate_coords)),
            candidate_distances=candidate_distances,
            target_coord=target_coord,
            k_neighbors=k_neighbors,
            max_per_sector=max_per_sector,
            min_sectors=min_sectors,
            max_per_drillhole=max_per_drillhole,
            sample_hole_ids=candidate_hole_ids,
        )
        if len(idx_sel) == 0:
            return float(mean), float(total_sill)
        c_coords = candidate_coords[idx_sel]
        c_vals = candidate_values[idx_sel]
        d_m = d_sel
    else:
        take = min(k_neighbors, len(candidate_coords))
        c_coords = candidate_coords[:take]
        c_vals = candidate_values[:take]
        d_m = candidate_distances[:take]

    # Exact collocation check
    if d_m[0] < 1e-6:
        return float(c_vals[0]), 0.0

    # Deduplicate collocated samples (e.g., duplicate drillholes)
    coords_m, vals_m, h_matrix, d_m_new = _deduplicate_collocated_samples(
        c_coords, c_vals, target_point=target_coord
    )
    if d_m_new is not None:
        d_m = d_m_new
    k_m = len(coords_m)

    if d_m[0] < 1e-6:
        return float(vals_m[0]), 0.0

    # Build covariance matrix K_m of shape (k_m, k_m)
    K_m = _theoretical_covariance(h_matrix, variogram_model, nugget, sill, range_param)
    K_m[np.diag_indices(k_m)] += 1e-9

    # Build sample-to-target covariance vector k0_m of shape (k_m,)
    k0_m = _theoretical_covariance(d_m, variogram_model, nugget, sill, range_param)

    # Solve linear system K_m * lambda_m = k0_m
    try:
        weights_m = np.linalg.solve(K_m, k0_m)
    except np.linalg.LinAlgError:
        warnings.warn(
            "Singular covariance matrix encountered during Simple Kriging; "
            "falling back to stationary prior mean and total variance.",
            UserWarning,
            stacklevel=2,
        )
        return float(mean), float(total_sill)

    if clip_negative_weights:
        weights_m, _ = _clip_and_renormalize_weights(weights_m, preserve_sum=True)

    # Estimate: Z*_SK = mean + sum_i lambda_i * (Z_i - mean)
    est_val = mean + np.sum(weights_m * (vals_m - mean))

    # Variance: sigma_SK^2 = C(0) - sum_i lambda_i * k0_i (or quadratic formula if clipped)
    if clip_negative_weights:
        var_val = _compute_quadratic_estimation_variance(
            total_sill, weights_m, K_m, k0_m
        )
    else:
        var_val = total_sill - np.sum(weights_m * k0_m)

    return float(est_val), max(0.0, float(var_val))


def simple_kriging_grid_estimation(
    samples_xy: np.ndarray,
    sample_grades: np.ndarray,
    grid_points: np.ndarray,
    mean: Union[float, Mapping[Any, float]],
    sill: Union[float, Mapping[Any, float]],
    range_param: Union[float, Mapping[Any, float]] = 100.0,
    variogram_model: str = "spherical",
    nugget: Union[float, Mapping[Any, float]] = 0.0,
    k_neighbors: int = 16,
    max_radius: Optional[float] = None,
    mask_extrapolation: bool = False,
    sample_domains: Optional[Sequence[Any]] = None,
    grid_domains: Optional[Sequence[Any]] = None,
    anisotropy_ranges: Optional[Union[Sequence[float], Mapping[Any, Any]]] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
    max_per_sector: Optional[int] = None,
    min_sectors: int = 1,
    max_per_drillhole: Optional[int] = None,
    sample_hole_ids: Optional[Sequence[Any]] = None,
    max_per_octant: Optional[int] = None,
    max_per_quadrant: Optional[int] = None,
    clip_negative_weights: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Simple Kriging (SK) grid interpolation with known stationary mean.

    Supports geological domain boundaries, 2D/3D spatial anisotropy, quadrant/octant
    search limits, and drillhole trace caps (SME Handbook §4.5, Rule 6 & Rule 7) (TODO: Manually Verify):
    when `sample_domains` and `grid_domains` are provided, estimation is strictly segregated
    so that grid nodes are only informed by samples sharing the same geological domain.
    Parameter mappings (mean, sill, range, nugget, anisotropy) can be supplied per-domain.

    Parameters
    ----------
    samples_xy : np.ndarray
        Sample coordinates of shape (N, 2) or (N, 3).
    sample_grades : np.ndarray
        Assay grades of shape (N,).
    grid_points : np.ndarray
        Target estimation coordinates of shape (M, 2) or (M, 3).
    mean : float or Mapping
        Known stationary global mean of the domain (or dict mapping domain to mean).
    sill : float or Mapping, default 1.0
        Partial sill variance c (or dict mapping domain to sill).
    range_param : float or Mapping, default 100.0
        Spatial correlation range a (or dict mapping domain to range).
    variogram_model : str, default "spherical"
        Theoretical variogram model ("spherical", "exponential", "gaussian").
    nugget : float or Mapping, default 0.0
        Nugget variance c0 (or dict mapping domain to nugget).
    k_neighbors : int, default 16
        Maximum conditioning samples to query per target grid node.
    max_radius : float, optional
        Maximum search neighborhood radius.
    mask_extrapolation : bool, default False
        If True, masks blocks outside the drillhole convex hull to NaN.
    sample_domains : Sequence[Any], optional
        Geological domain identifiers for conditioning samples of shape (N,).
    grid_domains : Sequence[Any], optional
        Geological domain identifiers for target grid points of shape (M,).
    anisotropy_ranges : Sequence[float] or Mapping, optional
        Directional ranges (major, minor) in 2D or (major, semi-major, minor) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to ranges.
    anisotropy_angles : float, Sequence[float], or Mapping, optional
        Rotation angles: azimuth in 2D or (azimuth, dip, plunge) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to angles.
    max_per_sector : int, optional
        Maximum conditioning samples allowed per angular sector (quadrant in 2D, octant in 3D).
        Adheres to SME Mining Engineering Handbook §4.5 Rule 7 (TODO: Manually Verify).
    min_sectors : int, default 1
        Minimum number of distinct angular sectors that must contain samples for a grid node
        to be estimated.
    max_per_drillhole : int, optional
        Maximum conditioning samples allowed per drillhole trace. Adheres to SME Handbook
        §4.5 Rule 6 (TODO: Manually Verify).
    sample_hole_ids : Sequence[Any], optional
        Drillhole identifiers corresponding to conditioning samples.
    max_per_octant : int, optional
        Alias for max_per_sector in 3D.
    max_per_quadrant : int, optional
        Alias for max_per_sector in 2D.
    clip_negative_weights : bool, default False
        If True, clips negative kriging weights to zero and rescales positive weights
        to preserve the original sample weight sum (preserving the weight assigned to
        the global mean). Estimation variance is computed via the universal quadratic formula.

    Returns
    -------
    estimated_grades : np.ndarray
        Simple Kriging grade estimates of shape (M,).
    kriging_variance : np.ndarray
        Estimation variance sigma_SK^2 of shape (M,).
    """
    sec_max = (
        max_per_sector
        if max_per_sector is not None
        else (max_per_octant if max_per_octant is not None else max_per_quadrant)
    )
    if min_sectors < 1:
        raise ValueError(f"min_sectors must be >= 1, got {min_sectors}")
    if sec_max is not None and sec_max <= 0:
        raise ValueError(f"max_per_sector must be positive, got {sec_max}")
    if max_per_drillhole is not None and max_per_drillhole <= 0:
        raise ValueError(f"max_per_drillhole must be positive, got {max_per_drillhole}")
    if sample_hole_ids is not None and len(sample_hole_ids) != len(samples_xy):
        raise ValueError(
            f"sample_hole_ids length ({len(sample_hole_ids)}) must match samples_xy ({len(samples_xy)})."
        )

    s_dom, g_dom = _validate_domain_pairing(
        sample_domains, grid_domains, len(samples_xy), len(grid_points)
    )

    # Handle domain-segregated estimation
    if s_dom is not None and g_dom is not None:
        estimates = np.full(len(grid_points), np.nan)
        variances = np.full(len(grid_points), np.nan)

        for dom in np.unique(g_dom):
            g_mask = g_dom == dom
            s_mask = s_dom == dom
            dom_mean = _resolve_domain_parameter(mean, dom)
            dom_sill = _resolve_domain_parameter(sill, dom)
            dom_range = _resolve_domain_parameter(range_param, dom)
            dom_nugget = _resolve_domain_parameter(nugget, dom)
            dom_aniso_ranges = _resolve_domain_parameter(anisotropy_ranges, dom)
            dom_aniso_angles = _resolve_domain_parameter(anisotropy_angles, dom)

            if not np.any(s_mask):
                estimates[g_mask] = dom_mean
                variances[g_mask] = dom_sill + dom_nugget
                continue

            sub_hole_ids = (
                np.asarray(sample_hole_ids)[s_mask].tolist()
                if sample_hole_ids is not None
                else None
            )
            est_dom, var_dom = simple_kriging_grid_estimation(
                samples_xy=samples_xy[s_mask],
                sample_grades=sample_grades[s_mask],
                grid_points=grid_points[g_mask],
                mean=dom_mean,
                sill=dom_sill,
                range_param=dom_range,
                variogram_model=variogram_model,
                nugget=dom_nugget,
                k_neighbors=k_neighbors,
                max_radius=max_radius,
                mask_extrapolation=mask_extrapolation,
                sample_domains=None,
                grid_domains=None,
                anisotropy_ranges=dom_aniso_ranges,
                anisotropy_angles=dom_aniso_angles,
                max_per_sector=sec_max,
                min_sectors=min_sectors,
                max_per_drillhole=max_per_drillhole,
                sample_hole_ids=sub_hole_ids,
                clip_negative_weights=clip_negative_weights,
            )
            estimates[g_mask] = est_dom
            variances[g_mask] = var_dom

        return estimates, variances

    # -------------------------------------------------------------------------
    n_targets = len(grid_points)
    base_mean = mean if not isinstance(mean, Mapping) else list(mean.values())[0]
    base_sill = sill if not isinstance(sill, Mapping) else list(sill.values())[0]
    base_nugget = (
        nugget if not isinstance(nugget, Mapping) else list(nugget.values())[0]
    )
    base_range = (
        range_param
        if not isinstance(range_param, Mapping)
        else list(range_param.values())[0]
    )
    total_sill = base_nugget + base_sill

    # Initialize with the prior mean and maximum uncertainty (total sill)
    estimates = np.full(n_targets, base_mean, dtype=float)
    variances = np.full(n_targets, total_sill, dtype=float)

    if len(samples_xy) == 0 or n_targets == 0:
        return estimates, variances

    # Transform coordinates to anisotropic equivalent space if specified
    eff_ranges = (
        anisotropy_ranges
        if anisotropy_ranges is not None
        else (
            range_param if isinstance(range_param, (Sequence, Mapping)) else base_range
        )
    )
    samples_t, eff_range = transform_anisotropic_coordinates(
        samples_xy, ranges=eff_ranges, angles=anisotropy_angles
    )
    grid_t, _ = transform_anisotropic_coordinates(
        grid_points, ranges=eff_ranges, angles=anisotropy_angles
    )

    # 1. Query k nearest neighbors using KDTree in transformed space
    has_sector_search = (
        (sec_max is not None) or (max_per_drillhole is not None) or (min_sectors > 1)
    )
    if has_sector_search:
        k_query = min(len(samples_xy), max(k_neighbors * 8, 128))
    else:
        k_query = min(k_neighbors, len(samples_xy))

    tree = KDTree(samples_t)
    upper_bound = max_radius if max_radius is not None else float("inf")
    distances, indices = tree.query(grid_t, k=k_query, distance_upper_bound=upper_bound)

    if k_query == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    # 2. Solve Simple Kriging system for each target point via shared kernel
    for m in range(n_targets):
        valid_mask = np.isfinite(distances[m]) & (distances[m] <= upper_bound)
        if not np.any(valid_mask):
            continue  # No samples within range: remains prior mean and total sill

        c_idx = indices[m][valid_mask]
        c_dist = distances[m][valid_mask]
        c_coords = samples_t[c_idx]
        c_vals = sample_grades[c_idx]
        c_holes = (
            [sample_hole_ids[i] for i in c_idx] if sample_hole_ids is not None else None
        )

        est_val, var_val = _solve_local_simple_kriging_grid(
            target_coord=grid_t[m],
            candidate_coords=c_coords,
            candidate_values=c_vals,
            candidate_distances=c_dist,
            candidate_hole_ids=c_holes,
            variogram_model=variogram_model,
            nugget=base_nugget,
            sill=base_sill,
            range_param=eff_range,
            k_neighbors=k_neighbors,
            max_per_sector=sec_max,
            min_sectors=min_sectors,
            max_per_drillhole=max_per_drillhole,
            clip_negative_weights=clip_negative_weights,
            mean=base_mean,
        )
        estimates[m] = est_val
        variances[m] = var_val

    # 3. Handle extrapolation masking
    if mask_extrapolation:
        inside_hull = is_within_convex_hull(samples_xy, grid_points)
        estimates[~inside_hull] = np.nan
        variances[~inside_hull] = np.nan

    return estimates, variances


def ordinary_kriging_grid_estimation(
    samples_xy: np.ndarray,
    sample_grades: np.ndarray,
    grid_points: np.ndarray,
    sill: Union[float, Mapping[Any, float]],
    range_param: Union[float, Mapping[Any, float]] = 100.0,
    variogram_model: str = "spherical",
    nugget: Union[float, Mapping[Any, float]] = 0.0,
    k_neighbors: int = 16,
    max_radius: Optional[float] = None,
    mask_extrapolation: bool = False,
    sample_domains: Optional[Sequence[Any]] = None,
    grid_domains: Optional[Sequence[Any]] = None,
    anisotropy_ranges: Optional[Union[Sequence[float], Mapping[Any, Any]]] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
    max_per_sector: Optional[int] = None,
    min_sectors: int = 1,
    max_per_drillhole: Optional[int] = None,
    sample_hole_ids: Optional[Sequence[Any]] = None,
    max_per_octant: Optional[int] = None,
    max_per_quadrant: Optional[int] = None,
    clip_negative_weights: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Ordinary Kriging (OK) grid interpolation with unknown local mean.

    Supports geological domain boundaries, 2D/3D spatial anisotropy, quadrant/octant
    search limits, and drillhole trace caps (SME Handbook §4.5, Rule 6 & Rule 7) (TODO: Manually Verify):
    when `sample_domains` and `grid_domains` are provided, estimation is strictly segregated
    so that grid nodes are only informed by samples sharing the same geological domain.
    Parameter mappings (sill, range, nugget, anisotropy) can be supplied per-domain.

    Parameters
    ----------
    samples_xy : np.ndarray
        Sample coordinates of shape (N, 2) or (N, 3).
    sample_grades : np.ndarray
        Assay grades of shape (N,).
    grid_points : np.ndarray
        Target estimation coordinates of shape (M, 2) or (M, 3).
    sill : float or Mapping, default 1.0
        Partial sill variance c (or dict mapping domain to sill).
    range_param : float or Mapping, default 100.0
        Spatial correlation range a (or dict mapping domain to range).
    variogram_model : str, default "spherical"
        Theoretical variogram model ("spherical", "exponential", "gaussian").
    nugget : float or Mapping, default 0.0
        Nugget variance c0 (or dict mapping domain to nugget).
    k_neighbors : int, default 16
        Maximum conditioning samples to query per target point.
    max_radius : float, optional
        Maximum search neighborhood radius.
    mask_extrapolation : bool, default False
        If True, masks blocks outside the drillhole convex hull to NaN.
    sample_domains : Sequence[Any], optional
        Geological domain identifiers for conditioning samples of shape (N,).
    grid_domains : Sequence[Any], optional
        Geological domain identifiers for target grid points of shape (M,).
    anisotropy_ranges : Sequence[float] or Mapping, optional
        Directional ranges (major, minor) in 2D or (major, semi-major, minor) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to ranges.
    anisotropy_angles : float, Sequence[float], or Mapping, optional
        Rotation angles: azimuth in 2D or (azimuth, dip, plunge) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to angles.
    max_per_sector : int, optional
        Maximum conditioning samples allowed per angular sector (quadrant in 2D, octant in 3D).
        Adheres to SME Mining Engineering Handbook §4.5 Rule 7 (TODO: Manually Verify).
    min_sectors : int, default 1
        Minimum number of distinct angular sectors that must contain samples for a grid node
        to be estimated.
    max_per_drillhole : int, optional
        Maximum conditioning samples allowed per drillhole trace. Adheres to SME Handbook
        §4.5 Rule 6 (TODO: Manually Verify).
    sample_hole_ids : Sequence[Any], optional
        Drillhole identifiers corresponding to conditioning samples.
    max_per_octant : int, optional
        Alias for max_per_sector in 3D.
    max_per_quadrant : int, optional
        Alias for max_per_sector in 2D.
    clip_negative_weights : bool, default False
        If True, clips negative kriging weights to zero and renormalizes positive weights
        so they sum to 1.0 (Deutsch, 1996; Isaaks & Srivastava, 1989). Grid estimation
        variance is then computed using the quadratic error variance formulation.

    Returns
    -------
    estimated_grades : np.ndarray
        Ordinary Kriging grade estimates of shape (M,).
    kriging_variance : np.ndarray
        Estimation variance sigma_OK^2 of shape (M,).
    """
    sec_max = (
        max_per_sector
        if max_per_sector is not None
        else (max_per_octant if max_per_octant is not None else max_per_quadrant)
    )
    if min_sectors < 1:
        raise ValueError(f"min_sectors must be >= 1, got {min_sectors}")
    if sec_max is not None and sec_max <= 0:
        raise ValueError(f"max_per_sector must be positive, got {sec_max}")
    if max_per_drillhole is not None and max_per_drillhole <= 0:
        raise ValueError(f"max_per_drillhole must be positive, got {max_per_drillhole}")
    if sample_hole_ids is not None and len(sample_hole_ids) != len(samples_xy):
        raise ValueError(
            f"sample_hole_ids length ({len(sample_hole_ids)}) must match samples_xy ({len(samples_xy)})."
        )

    # Handle domain-segregated estimation
    if sample_domains is not None or grid_domains is not None:
        s_dom, g_dom = _validate_domain_pairing(
            sample_domains, grid_domains, len(samples_xy), len(grid_points)
        )

        estimates = np.full(len(grid_points), np.nan)
        variances = np.full(len(grid_points), np.nan)

        for dom in np.unique(g_dom):
            g_mask = g_dom == dom
            s_mask = s_dom == dom
            dom_sill = _resolve_domain_parameter(sill, dom, sill)
            dom_range = _resolve_domain_parameter(range_param, dom, range_param)
            dom_nugget = _resolve_domain_parameter(nugget, dom, nugget)
            dom_aniso_ranges = _resolve_domain_parameter(
                anisotropy_ranges, dom, anisotropy_ranges
            )
            dom_aniso_angles = _resolve_domain_parameter(
                anisotropy_angles, dom, anisotropy_angles
            )

            if not np.any(s_mask):
                continue

            sub_hole_ids = (
                np.asarray(sample_hole_ids)[s_mask].tolist()
                if sample_hole_ids is not None
                else None
            )
            est_dom, var_dom = ordinary_kriging_grid_estimation(
                samples_xy=samples_xy[s_mask],
                sample_grades=sample_grades[s_mask],
                grid_points=grid_points[g_mask],
                sill=dom_sill,
                range_param=dom_range,
                variogram_model=variogram_model,
                nugget=dom_nugget,
                k_neighbors=k_neighbors,
                max_radius=max_radius,
                mask_extrapolation=mask_extrapolation,
                sample_domains=None,
                grid_domains=None,
                anisotropy_ranges=dom_aniso_ranges,
                anisotropy_angles=dom_aniso_angles,
                max_per_sector=sec_max,
                min_sectors=min_sectors,
                max_per_drillhole=max_per_drillhole,
                sample_hole_ids=sub_hole_ids,
                clip_negative_weights=clip_negative_weights,
            )
            estimates[g_mask] = est_dom
            variances[g_mask] = var_dom

        return estimates, variances

    # -------------------------------------------------------------------------
    n_targets = len(grid_points)
    base_sill = sill if not isinstance(sill, Mapping) else list(sill.values())[0]
    base_nugget = (
        nugget if not isinstance(nugget, Mapping) else list(nugget.values())[0]
    )
    base_range = (
        range_param
        if not isinstance(range_param, Mapping)
        else list(range_param.values())[0]
    )
    total_sill = base_nugget + base_sill

    # Initialize with NaN and maximum uncertainty (total sill)
    estimates = np.full(n_targets, np.nan, dtype=float)
    variances = np.full(n_targets, total_sill, dtype=float)

    if len(samples_xy) == 0 or n_targets == 0:
        return estimates, variances

    # Transform coordinates to anisotropic equivalent space if specified
    eff_ranges = (
        anisotropy_ranges
        if anisotropy_ranges is not None
        else (
            range_param if isinstance(range_param, (Sequence, Mapping)) else base_range
        )
    )
    samples_t, eff_range = transform_anisotropic_coordinates(
        samples_xy, ranges=eff_ranges, angles=anisotropy_angles
    )
    grid_t, _ = transform_anisotropic_coordinates(
        grid_points, ranges=eff_ranges, angles=anisotropy_angles
    )

    # 1. Query k nearest neighbors using KDTree in transformed space
    has_sector_search = (
        (sec_max is not None) or (max_per_drillhole is not None) or (min_sectors > 1)
    )
    if has_sector_search:
        k_query = min(len(samples_xy), max(k_neighbors * 8, 128))
    else:
        k_query = min(k_neighbors, len(samples_xy))

    tree = KDTree(samples_t)
    upper_bound = max_radius if max_radius is not None else float("inf")
    distances, indices = tree.query(grid_t, k=k_query, distance_upper_bound=upper_bound)

    if k_query == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    # 2. For each target point m with k active neighbors:
    for m in range(n_targets):
        # Filter to valid neighbors within upper_bound (excluding inf)
        valid_mask = np.isfinite(distances[m]) & (distances[m] <= upper_bound)
        if not np.any(valid_mask):
            continue  # No samples within range: remains NaN and total sill

        if has_sector_search:
            idx_m, d_m = _filter_neighborhood_sectors(
                candidate_coords=samples_t[indices[m][valid_mask]],
                candidate_indices=indices[m][valid_mask],
                candidate_distances=distances[m][valid_mask],
                target_coord=grid_t[m],
                k_neighbors=k_neighbors,
                max_per_sector=sec_max,
                min_sectors=min_sectors,
                max_per_drillhole=max_per_drillhole,
                sample_hole_ids=sample_hole_ids,
            )
            if len(idx_m) == 0:
                continue
        else:
            d_m = distances[m][valid_mask]
            idx_m = indices[m][valid_mask]

        # Exact collocation: if target lies directly on a sample point
        if d_m[0] < 1e-6:
            estimates[m] = sample_grades[idx_m[0]]
            variances[m] = 0.0
            continue

        # Build sample-to-sample covariance matrix K_m of shape (k_m, k_m)
        coords_m = samples_t[idx_m]
        grades_m = sample_grades[idx_m]

        # Deduplicate identical sample coordinates (e.g. twin drillholes or duplicate assays)
        coords_m, grades_m, h_matrix, d_target_m = _deduplicate_collocated_samples(
            coords_m, grades_m, target_point=grid_t[m]
        )
        if d_target_m is not None:
            d_m = d_target_m
        k_m = len(coords_m)

        K_m = _theoretical_covariance(
            h_matrix, variogram_model, base_nugget, base_sill, eff_range
        )
        K_m[np.diag_indices(k_m)] += 1e-9  # Regularizer to guarantee invertibility

        # Build sample-to-target covariance vector k0_m of shape (k_m,)
        k0_m = _theoretical_covariance(
            d_m, variogram_model, base_nugget, base_sill, eff_range
        )

        # Solve linear system: K_aug * [lambda; mu_lagrange] = k0_aug
        weights_m, mu_lagrange = _solve_ordinary_kriging_system(
            K_m, k0_m, clip_negative_weights=clip_negative_weights
        )

        # Ordinary Kriging estimate: Z*_OK = sum_i lambda_i * Z(x_i)
        estimates[m] = np.sum(weights_m * grades_m)

        # Ordinary Kriging variance:
        if clip_negative_weights:
            # Universal quadratic estimation variance formula for non-optimal linear weights
            var_val = _compute_quadratic_estimation_variance(
                total_sill, weights_m, K_m, k0_m
            )
        else:
            # Standard Ordinary Kriging variance: sigma_OK^2 = C(0) - sum_i lambda_i * k0_i - mu_lagrange
            var_val = total_sill - np.sum(weights_m * k0_m) - mu_lagrange
        variances[m] = max(0.0, float(var_val))

    # 3. Handle extrapolation masking
    if mask_extrapolation:
        inside_hull = is_within_convex_hull(samples_xy, grid_points)
        estimates[~inside_hull] = np.nan
        variances[~inside_hull] = np.nan

    return estimates, variances


def kriging_neighborhood_analysis(
    kriging_variances: np.ndarray,
    block_dispersion_variance: float,
    lagrange_multipliers: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Calculates Kriging Efficiency (KE) and Slope of Regression (SoR) for Block Kriging.

    Standard conditional bias diagnostics introduced by Danie Krige (1996) and
    Isobel Clark (1983) for Kriging Neighborhood Analysis (KNA), widely used under
    JORC and SAMREC (TODO: Manually Verify) to optimize search parameters and assess geological confidence:

    1. Kriging Efficiency (KE):
       KE = (BV - sigma_OK^2) / BV
       Measures the relative percentage error reduction of the block estimate compared
       to the block dispersion variance (BV = sigma^2(V|D)).

    2. Slope of Regression (SoR):
       SoR = Cov(Z_V, Z_V*) / Var(Z_V*) = (BV - sigma_OK^2 - mu) / (BV - sigma_OK^2 - 2 * mu)
       Estimates the linear regression slope of true block grades on kriged estimates.
       SoR >= 0.8 is often required for Measured Resources; SoR >= 0.5 for Indicated.
       Note: The minus signs on mu correspond to the augmented matrix system [K 1; 1^T 0]
       where K * lambda + mu * 1 = k0.

    Theoretical Support Constraint (Krige 1996; SME Handbook Section 4.5) (TODO: Manually Verify):
    ----------------------------------------------------------------------
    These metrics evaluate conditional bias for mining blocks of finite volume (V)
    informed by drill core samples of point volume (v). They are strictly invalid for
    Point Kriging (V -> 0), because:
    - Point variance C(0) overstates block dispersion variance BV, distorting KE to negative
      or physically meaningless values.
    - Exact point collocation (sigma^2 = 0) falsely implies 100% confidence for an entire block.
    Therefore, this diagnostic should only be evaluated on Block Kriging estimates
    incorporating block discretization.

    Parameters
    ----------
    kriging_variances : np.ndarray
        Array of block estimation variances (sigma_OK,block^2) from Block Kriging.
    block_dispersion_variance : float
        Block dispersion variance BV = C_bar(D, D) - C_bar(V, V), representing the true
        variance of mining blocks of volume V within the deposit D.
    lagrange_multipliers : np.ndarray, optional
        Array of Lagrange multipliers (mu) from the Ordinary Block Kriging system.

    Returns
    -------
    Tuple[np.ndarray, Optional[np.ndarray]]
        (kriging_efficiency, slope_of_regression). If lagrange_multipliers is None,
        slope_of_regression is None.
    """
    vars_arr = np.asarray(kriging_variances, dtype=float)

    if not isinstance(
        block_dispersion_variance, (int, float, np.floating, np.integer)
    ) or np.isnan(block_dispersion_variance):
        raise ValueError("block_dispersion_variance must be a valid numeric scalar.")
    if block_dispersion_variance <= 0.0:
        raise ValueError(
            f"block_dispersion_variance must be strictly positive (> 0), got {block_dispersion_variance}."
        )

    if vars_arr.size == 0:
        empty_sor = (
            np.array([], dtype=float) if lagrange_multipliers is not None else None
        )
        return np.array([], dtype=float), empty_sor

    kriging_efficiency = (
        block_dispersion_variance - vars_arr
    ) / block_dispersion_variance

    if lagrange_multipliers is None:
        slope_of_regression = None
    else:
        mu_arr = np.asarray(lagrange_multipliers, dtype=float)
        if mu_arr.shape != vars_arr.shape:
            raise ValueError(
                f"Shape mismatch: lagrange_multipliers shape {mu_arr.shape} must match "
                f"kriging_variances shape {vars_arr.shape}."
            )
        # Cov(Z_V, Z_V*) = BV - sigma_OK^2 - mu
        # Var(Z_V*) = BV - sigma_OK^2 - 2*mu
        num = block_dispersion_variance - vars_arr - mu_arr
        den = block_dispersion_variance - vars_arr - 2.0 * mu_arr

        with np.errstate(divide="ignore", invalid="ignore"):
            slope_of_regression = np.where(np.abs(den) > 1e-12, num / den, np.nan)

        unstable_mu_mask = np.isfinite(mu_arr) & (mu_arr > 1e-6)
        unstable_mu_count = int(np.sum(unstable_mu_mask))
        if unstable_mu_count > 0:
            warnings.warn(
                f"Kriging Neighborhood Instability: {unstable_mu_count} block(s) exhibit anomalous positive Lagrange "
                f"multipliers in covariance space (maximum mu={float(np.nanmax(mu_arr)):.4f}), equivalent to a "
                f"negative variogram Lagrange multiplier (mu_gamma < 0). This indicates screen effect or clustered sampling "
                f"geometry that forces the Slope of Regression above 1.0.",
                UserWarning,
                stacklevel=2,
            )

        high_sor_mask = np.isfinite(slope_of_regression) & (slope_of_regression > 1.05)
        high_sor_count = int(np.sum(high_sor_mask))
        if high_sor_count > 0:
            warnings.warn(
                f"Kriging Neighborhood Instability: {high_sor_count} block(s) exhibit Slope of Regression (SoR) "
                f"> 1.05 (maximum SoR={float(np.nanmax(slope_of_regression)):.3f}). In standard geostatistical practice "
                f"(SME Mining Engineering Handbook §4.5.8.2; Armstrong, 1998), an SoR > 1.0 indicates mathematical or geometric "
                f"instability in the kriging system (often caused by excessive sample count, clustering, or the screen effect).",
                UserWarning,
                stacklevel=2,
            )

    return kriging_efficiency, slope_of_regression


def kriging_cross_validation(
    samples_xy: np.ndarray,
    sample_grades: np.ndarray,
    variogram_model: str,
    sill: float,
    range_param: Union[float, Sequence[float], Mapping[str, float]],
    nugget: float = 0.0,
    method: Literal["ordinary", "simple"] = "ordinary",
    simple_kriging_mean: float = 0.0,
    anisotropy_ranges: Optional[Union[Sequence[float], Mapping[Any, Any]]] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
    search_radius: Optional[float] = None,
    min_neighbors: int = 1,
    max_neighbors: int = 16,
    max_per_sector: Optional[int] = None,
    max_per_drillhole: Optional[int] = None,
    sample_hole_ids: Optional[Sequence[Any]] = None,
) -> pd.DataFrame:
    """Performs Leave-One-Out (jackknife) cross-validation for Kriging models.

    In accordance with CIM MRMR Best Practice Guidelines (§6.10) and SME Mining Engineering
    Handbook (§4.5; Rossi & Deutsch 2014, Ch. 8) (TODO: Manually Verify), point cross-validation
    is the mandatory third pillar of model validation (alongside global bias checks and swath plots).
    It tests each conditioning sample against its neighbors to validate the spatial continuity model
    (variogram sill, nugget, range, anisotropy) and neighborhood search parameters.

    Mathematical Formulation:
    -------------------------
    For each sample u_alpha in 1, ..., N:
      1. Remove sample u_alpha from the conditioning dataset.
      2. Estimate grade Z*(u_alpha) and kriging variance sigma^2_K(u_alpha) using surrounding samples.
      3. Compute estimation error: e_alpha = Z(u_alpha) - Z*(u_alpha).
      4. Compute standardized residual: z_alpha = (Z(u_alpha) - Z*(u_alpha)) / sigma_K(u_alpha).

    Regulatory Acceptance Criteria (CIM MRMR §6.10) (TODO: Manually Verify):
    ------------------------------------------------------------------------
    - Mean Error (ME): Close to 0.0 (indicates absence of global systematic bias).
    - Mean Standardized Error (MSE): Close to 0.0.
    - Variance of Standardized Residuals: Approximately 1.0 (confirms sill and nugget are properly scaled).
    - Slope of Regression (Actual vs. Estimated): Close to 1.0 (confirms conditional unbiasedness).

    Parameters
    ----------
    samples_xy : np.ndarray
        Array of shape (N, 2) or (N, 3) containing sample spatial coordinates.
    sample_grades : np.ndarray
        Array of shape (N,) containing raw or transformed continuous assay grades.
    variogram_model : str
        Analytical variogram model ('spherical', 'exponential', 'gaussian', 'cubic').
    sill : float
        Variogram partial sill variance C.
    range_param : float, Sequence[float], or Mapping
        Variogram practical range a.
    nugget : float, default 0.0
        Variogram nugget effect C0.
    method : {"ordinary", "simple"}, default "ordinary"
        Kriging estimation method to validate.
    simple_kriging_mean : float, default 0.0
        Stationary prior mean m if method="simple".
    anisotropy_ranges : Sequence[float] or Mapping, optional
        Ranges along principal axes for geometric anisotropy.
    anisotropy_angles : float, Sequence[float], or Mapping, optional
        Rotation angles for geometric anisotropy.
    search_radius : float, optional
        Maximum search distance. If None, defaults to 1.5 * effective range.
    min_neighbors : int, default 1
        Minimum samples required to compute an estimate.
    max_neighbors : int, default 16
        Maximum conditioning samples used for each local system.
    max_per_sector : int, optional
        Maximum samples allowed per angular sector.
    max_per_drillhole : int, optional
        Maximum samples allowed per drillhole trace.
    sample_hole_ids : Sequence[Any], optional
        Drillhole identifiers corresponding to each sample.

    Returns
    -------
    pd.DataFrame
        Cross-validation audit table containing:
        - 'x', 'y' (and 'z'): Coordinates of the cross-validated sample.
        - 'actual': True measured grade Z(u_alpha).
        - 'estimated': Kriging estimate Z*(u_alpha).
        - 'error': Estimation error e = actual - estimated.
        - 'kriging_variance': Kriging estimation variance sigma^2_K.
        - 'kriging_std': Estimation standard deviation sigma_K.
        - 'standardized_error': Standardized residual z = error / sigma_K.
        - 'num_neighbors': Number of conditioning samples used.
        Attached in `.attrs`:
        - 'mean_error': Global bias metric.
        - 'mean_absolute_error': MAE.
        - 'root_mean_square_error': RMSE.
        - 'mean_standardized_error': MSE.
        - 'variance_standardized_error': Variance of standardized error (target ~ 1.0).
        - 'pearson_correlation': Correlation r between actual and estimated.
        - 'slope_of_regression': Linear regression slope (actual on estimated).
    """
    coords = np.asarray(samples_xy, dtype=float)
    if coords.ndim != 2 or coords.shape[1] not in (2, 3):
        raise ValueError(
            f"samples_xy must be a 2D array of shape (N, 2) or (N, 3), got shape {coords.shape}"
        )
    grades = np.asarray(sample_grades, dtype=float)
    if grades.ndim != 1 or len(grades) != len(coords):
        raise ValueError(
            f"sample_grades must be a 1D array with length matching samples_xy ({len(coords)}), got {grades.shape}"
        )

    n_samples = len(coords)
    if n_samples < 2:
        raise ValueError(
            f"At least 2 samples are required for leave-one-out cross-validation, got {n_samples}"
        )

    if method not in ("ordinary", "simple"):
        raise ValueError(f"method must be 'ordinary' or 'simple', got '{method}'")

    if min_neighbors < 1:
        raise ValueError(f"min_neighbors must be >= 1, got {min_neighbors}")
    if max_neighbors < min_neighbors:
        raise ValueError(
            f"max_neighbors ({max_neighbors}) must be >= min_neighbors ({min_neighbors})"
        )
    if max_per_sector is not None and max_per_sector <= 0:
        raise ValueError(f"max_per_sector must be positive, got {max_per_sector}")
    if max_per_drillhole is not None and max_per_drillhole <= 0:
        raise ValueError(f"max_per_drillhole must be positive, got {max_per_drillhole}")
    if search_radius is not None and search_radius <= 0:
        raise ValueError(f"search_radius must be positive, got {search_radius}")

    if sample_hole_ids is not None and len(sample_hole_ids) != n_samples:
        raise ValueError(
            f"sample_hole_ids length ({len(sample_hole_ids)}) must match samples_xy ({n_samples})"
        )

    base_sill = sill if not isinstance(sill, Mapping) else list(sill.values())[0]
    base_nugget = (
        nugget if not isinstance(nugget, Mapping) else list(nugget.values())[0]
    )
    base_range = (
        range_param
        if not isinstance(range_param, Mapping)
        else list(range_param.values())[0]
    )

    if base_sill <= 0:
        raise ValueError(f"sill must be strictly positive, got {base_sill}")
    if base_nugget < 0:
        raise ValueError(f"nugget must be non-negative, got {base_nugget}")

    total_sill = float(base_nugget + base_sill)

    eff_ranges = (
        anisotropy_ranges
        if anisotropy_ranges is not None
        else (
            range_param if isinstance(range_param, (Sequence, Mapping)) else base_range
        )
    )
    samples_t, eff_range = transform_anisotropic_coordinates(
        coords, ranges=eff_ranges, angles=anisotropy_angles
    )

    effective_radius = (
        float(search_radius) if search_radius is not None else 1.5 * float(eff_range)
    )

    has_sector_search = (max_per_sector is not None) or (max_per_drillhole is not None)
    k_query = (
        min(n_samples, max(max_neighbors * 8, 128))
        if has_sector_search
        else min(n_samples, max_neighbors + 1)
    )

    tree = KDTree(samples_t)

    estimates = np.full(n_samples, np.nan, dtype=float)
    variances = np.full(n_samples, np.nan, dtype=float)
    num_neighbors_used = np.zeros(n_samples, dtype=int)

    for i in range(n_samples):
        target_pt = samples_t[i]
        dists, idxs = tree.query(
            target_pt, k=k_query, distance_upper_bound=effective_radius
        )

        if k_query == 1:
            dists = np.atleast_1d(dists)
            idxs = np.atleast_1d(idxs)

        # Exclude sample i itself (jackknife leave-one-out) and invalid upper-bound indices
        valid_mask = (
            (idxs < n_samples)
            & (idxs != i)
            & np.isfinite(dists)
            & (dists <= effective_radius)
        )
        cand_idxs = idxs[valid_mask]
        cand_dists = dists[valid_mask]

        if len(cand_idxs) == 0:
            continue

        if has_sector_search:
            idx_sel, d_sel = _filter_neighborhood_sectors(
                candidate_coords=samples_t[cand_idxs],
                candidate_indices=cand_idxs,
                candidate_distances=cand_dists,
                target_coord=target_pt,
                k_neighbors=max_neighbors,
                max_per_sector=max_per_sector,
                min_sectors=1,
                max_per_drillhole=max_per_drillhole,
                sample_hole_ids=sample_hole_ids,
            )
        else:
            take = min(max_neighbors, len(cand_idxs))
            idx_sel = cand_idxs[:take]
            d_sel = cand_dists[:take]

        if len(idx_sel) < min_neighbors:
            continue

        c_coords = samples_t[idx_sel]
        c_vals = grades[idx_sel]

        coords_m, vals_m, h_matrix, d_target_m = _deduplicate_collocated_samples(
            c_coords, c_vals, target_point=target_pt
        )
        if d_target_m is not None:
            d_sel = d_target_m
        k_m = len(coords_m)

        if k_m < min_neighbors:
            continue

        K_m = _theoretical_covariance(
            h_matrix, variogram_model, base_nugget, base_sill, eff_range
        )
        K_m[np.diag_indices(k_m)] += 1e-9

        k0_m = _theoretical_covariance(
            d_sel, variogram_model, base_nugget, base_sill, eff_range
        )

        # TODO: later date, is there a better way than this if method check? for when we add more methods? or for arbitrary methods?
        if method == "ordinary":
            weights_m, mu_lagrange = _solve_ordinary_kriging_system(
                K_m, k0_m, clip_negative_weights=False
            )
            est_val = float(np.sum(weights_m * vals_m))
            var_val = float(total_sill - np.sum(weights_m * k0_m) - mu_lagrange)
        else:
            try:
                weights_m = np.linalg.solve(K_m, k0_m)
            except np.linalg.LinAlgError:
                weights_m = np.zeros(k_m)
            est_val = float(
                simple_kriging_mean + np.sum(weights_m * (vals_m - simple_kriging_mean))
            )
            var_val = float(total_sill - np.sum(weights_m * k0_m))

        estimates[i] = est_val
        variances[i] = max(0.0, var_val)
        num_neighbors_used[i] = len(idx_sel)

    errors = grades - estimates
    kriging_stds = np.sqrt(np.maximum(0.0, variances))
    with np.errstate(divide="ignore", invalid="ignore"):
        standardized_errors = np.where(
            kriging_stds > 1e-9, errors / kriging_stds, np.nan
        )

    valid = np.isfinite(estimates)
    n_valid = int(np.sum(valid))

    if n_valid > 0:
        me = float(np.mean(errors[valid]))
        mae = float(np.mean(np.abs(errors[valid])))
        rmse = float(np.sqrt(np.mean(errors[valid] ** 2)))
        valid_std = standardized_errors[valid & np.isfinite(standardized_errors)]
        mse = float(np.mean(valid_std)) if len(valid_std) > 0 else np.nan
        var_se = float(np.var(valid_std, ddof=1)) if len(valid_std) > 1 else np.nan

        std_act = float(np.std(grades[valid]))
        std_est = float(np.std(estimates[valid]))
        if n_valid > 1 and std_act > 1e-9 and std_est > 1e-9:
            pearson_r = float(np.corrcoef(grades[valid], estimates[valid])[0, 1])
        else:
            pearson_r = np.nan

        var_est = float(np.var(estimates[valid], ddof=1)) if n_valid > 1 else 0.0
        cov_act_est = (
            float(np.cov(grades[valid], estimates[valid])[0, 1]) if n_valid > 1 else 0.0
        )
        sor = float(cov_act_est / var_est) if var_est > 1e-12 else np.nan
    else:
        me = mae = rmse = mse = var_se = pearson_r = sor = np.nan

    out_data = {
        "x": coords[:, 0],
        "y": coords[:, 1],
    }
    if coords.shape[1] == 3:
        out_data["z"] = coords[:, 2]

    out_data.update(
        {
            "actual": grades,
            "estimated": estimates,
            "error": errors,
            "kriging_variance": variances,
            "kriging_std": kriging_stds,
            "standardized_error": standardized_errors,
            "num_neighbors": num_neighbors_used,
        }
    )

    df_out = pd.DataFrame(out_data)
    df_out.attrs["mean_error"] = me
    df_out.attrs["mean_absolute_error"] = mae
    df_out.attrs["root_mean_square_error"] = rmse
    df_out.attrs["mean_standardized_error"] = mse
    df_out.attrs["variance_standardized_error"] = var_se
    df_out.attrs["pearson_correlation"] = pearson_r
    df_out.attrs["slope_of_regression"] = sor
    df_out.attrs["method"] = method
    df_out.attrs["total_samples"] = n_samples
    df_out.attrs["estimated_samples"] = n_valid
    df_out.attrs["footnotes"] = [
        "Leave-One-Out (jackknife) cross-validation performed in accordance with "
        "CIM MRMR Best Practice Guidelines (§6.10) and SME Mining Engineering Handbook (§4.5) (TODO: Manually Verify).",
        "Target variance of standardized residuals is ~1.0; values > 1.0 indicate under-estimated sill/nugget, "
        "values < 1.0 indicate over-estimated sill/nugget.",
    ]

    return df_out
