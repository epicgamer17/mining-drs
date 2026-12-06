from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.spatial import KDTree, cKDTree

from ..block import (
    _generate_block_discretization_offsets,
    _upscale_realizations_to_blocks,
)
from ..core import _build_multigrid_levels
from ..eda import normal_score_back_transform, normal_score_transform
from ..estimation.kriging import _solve_local_simple_kriging_grid
from ..geometry import is_within_convex_hull, transform_anisotropic_coordinates


def sequential_gaussian_block_simulation(
    samples_xyz: np.ndarray,
    sample_grades: np.ndarray,
    block_model: pd.DataFrame,
    sill: float,
    range_param: Union[float, Sequence[float], Mapping[str, float]],
    n_realizations: int = 50,
    variogram_model: str = "spherical",
    nugget: float = 0.0,
    discretization: Tuple[int, int, int] = (4, 4, 2),
    sample_weights: Optional[np.ndarray] = None,
    seed: Optional[int] = None,
    anisotropy_ranges: Optional[Union[Sequence[float], Mapping[Any, Any]]] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
    search_radius: Optional[float] = None,
    max_hard_samples: int = 12,
    max_simulated_nodes: int = 12,
    max_per_sector: Optional[int] = None,
    max_per_drillhole: Optional[int] = None,
    sample_hole_ids: Optional[Sequence[Any]] = None,
    assign_data_to_nodes: bool = False,
    n_multigrids: int = 1,
) -> np.ndarray:
    """Generates equiprobable conditional realizations on 3D block support via Sequential Gaussian Simulation.

    Simulates at quasi-point support on discretization sub-points within each block,
    and linearly averages the simulated point grades within each block to preserve
    mass balance and correct block dispersion variance (Goovaerts 1997; Ortiz 2019).

    Parameters
    ----------
    samples_xyz : np.ndarray
        Array of shape (N, 3) with drillhole sample coordinates.
    sample_grades : np.ndarray
        Array of shape (N,) with continuous raw assay grades.
    block_model : pd.DataFrame
        DataFrame with mining block centroids ('x', 'y', 'z') and block dimensions ('dx', 'dy', 'dz').
    sill : float
        Variogram partial sill variance c.
    range_param : float, Sequence[float], or Mapping
        Variogram practical range a.
    n_realizations : int, default 50
        Number of stochastic realizations L to simulate.
    variogram_model : str, default "spherical"
        Analytical variogram model type ('spherical', 'exponential', 'gaussian', 'cubic').
    nugget : float, default 0.0
        Variogram nugget effect c0.
    discretization : Tuple[int, int, int], default (4, 4, 2)
        Discretization resolution (nx, ny, nz) along each axis per block.
    sample_weights : np.ndarray, optional
        Declustering weights of shape (N,) for normal score transformation.
    seed : int, optional
        Random seed for reproducible Monte Carlo draws.
    anisotropy_ranges : Sequence[float] or Mapping, optional
        Ranges along principal axes for 3D geometric anisotropy.
    anisotropy_angles : float, Sequence[float], or Mapping, optional
        Rotation angles (azimuth, dip, plunge) for 3D geometric anisotropy.
    search_radius : float, optional
        Maximum spatial search radius for conditioning data.
    max_hard_samples : int, default 12
        Maximum number of original drillhole samples to condition each node.
    max_simulated_nodes : int, default 12
        Maximum number of previously simulated grid nodes to condition each node.
    max_per_sector : int, optional
        Maximum samples per angular sector.
    max_per_drillhole : int, optional
        Maximum samples per drillhole trace.
    sample_hole_ids : Sequence[Any], optional
        Drillhole trace identifiers for conditioning samples.
    assign_data_to_nodes : bool, default False
        If True, pre-assigns drillhole samples to their closest grid nodes, treating them as
        pre-conditioned nodes and removing them from the simulation path. Replaces the dual
        search with a single grid search, accelerating execution on dense grids (GSLIB sgsim).
    n_multigrids : int, default 1
        Number of dyadic multiple grid levels (Gómez-Hernández & Srivastava 1990; Tran 1994;
        GSLIB nmult). If > 1, simulates coarse sub-grids first to lock in long-range spatial
        correlation structures before progressively refining to finer grids.

    Returns
    -------
    block_realizations : np.ndarray
        Array of shape (n_blocks, n_realizations) containing simulated block grades.
    """
    req_cols = {"x", "y", "z", "dx", "dy", "dz"}
    if not req_cols.issubset(block_model.columns):
        raise ValueError(
            f"block_model must contain columns {req_cols}, got {list(block_model.columns)}."
        )

    n_blocks = len(block_model)
    if n_blocks == 0:
        return np.zeros((0, n_realizations), dtype=float)

    nx, ny, nz = discretization
    dx = float(block_model["dx"].iloc[0])
    dy = float(block_model["dy"].iloc[0])
    dz = float(block_model["dz"].iloc[0])

    disc_offsets = _generate_block_discretization_offsets(
        discretization=discretization, block_size=(dx, dy, dz)
    )
    block_coords = block_model[["x", "y", "z"]].to_numpy(dtype=float)

    # Discretization sub-points for all blocks of shape (n_blocks * M, 3)
    all_disc_points = (block_coords[:, None, :] + disc_offsets[None, :, :]).reshape(
        -1, 3
    )

    # Simulate quasi-point values at all discretization locations
    point_sim = sequential_gaussian_grid_simulation(
        samples_xy=samples_xyz,
        sample_grades=sample_grades,
        grid_points=all_disc_points,
        sill=sill,
        range_param=range_param,
        n_realizations=n_realizations,
        variogram_model=variogram_model,
        nugget=nugget,
        sample_weights=sample_weights,
        seed=seed,
        anisotropy_ranges=anisotropy_ranges,
        anisotropy_angles=anisotropy_angles,
        search_radius=search_radius,
        max_hard_samples=max_hard_samples,
        max_simulated_nodes=max_simulated_nodes,
        max_per_sector=max_per_sector,
        max_per_drillhole=max_per_drillhole,
        sample_hole_ids=sample_hole_ids,
        assign_data_to_nodes=assign_data_to_nodes,
        n_multigrids=n_multigrids,
        mask_extrapolation=False,
    )

    # Linearly upscale simulated point grades to block support
    return _upscale_realizations_to_blocks(
        point_realizations=point_sim,
        n_blocks=n_blocks,
        points_per_block=len(disc_offsets),
    )


def sequential_gaussian_grid_simulation(
    samples_xy: np.ndarray,
    sample_grades: np.ndarray,
    grid_points: np.ndarray,
    sill: float,
    range_param: Union[float, Sequence[float], Mapping[str, float]],
    n_realizations: int = 50,
    variogram_model: str = "spherical",
    nugget: float = 0.0,
    sample_weights: Optional[np.ndarray] = None,
    seed: Optional[int] = None,
    anisotropy_ranges: Optional[Union[Sequence[float], Mapping[Any, Any]]] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
    search_radius: Optional[float] = None,
    max_hard_samples: int = 12,
    max_simulated_nodes: int = 12,
    max_per_sector: Optional[int] = None,
    max_per_drillhole: Optional[int] = None,
    sample_hole_ids: Optional[Sequence[Any]] = None,
    assign_data_to_nodes: bool = False,
    n_multigrids: int = 1,
    mask_extrapolation: bool = False,
) -> np.ndarray:
    """Generates equiprobable conditional realizations via Sequential Gaussian Simulation (SGS).

    Implementation Strategy:
    ------------------------
    Implements Sequential Gaussian Simulation (Gómez-Hernández & Journel 1993; Deutsch &
    Journel 1998, GSLIB sgsim; Rossi & Deutsch 2014) (TODO: Manually Verify).

    Algorithm Workflow:
    -------------------
    1. Transform raw conditioning assay grades Z(x) into standard normal space Y ~ N(0, 1)
       preserving declustered representative distributions (Ortiz 2019; Journel 1983).
    2. Transform coordinates to isotropic equivalent space if 2D/3D anisotropy is specified.
    3. Standardize Gaussian variogram parameters (total sill = 1.0).
    4. Build static spatial search trees for drillhole samples and target grid coordinates.
    5. For each realization l in 1, ..., L:
       (a) Generate a structured multigrid random path visiting unsimulated grid nodes from
           coarsest level to finest level without repetition (Gómez-Hernández & Srivastava 1990; Tran 1994).
       (b) Search for conditioning data: either dual search (original drillholes + previously simulated
           nodes) or single grid search if `assign_data_to_nodes=True`.
       (c) Solve the local Simple Kriging system via the shared `_solve_local_simple_kriging_grid`
           kernel to determine conditional mean y_SK(u) and kriging variance sigma^2_SK(u).
       (d) Draw a simulated Gaussian value Y(u) ~ N(y_SK(u), sigma^2_SK(u)) and record it
           as a simulated conditioning node for subsequent nodes on the path.
    6. Back-transform all simulated values to original grade support.
    7. Mask extrapolation nodes outside the convex hull if requested.

    Parameters
    ----------
    samples_xy : np.ndarray
        Array of shape (N, 2) or (N, 3) with conditioning sample coordinates.
    sample_grades : np.ndarray
        Array of shape (N,) with conditioning assay grades.
    grid_points : np.ndarray
        Array of shape (M, 2) or (M, 3) with target simulation grid coordinates.
    sill : float
        Variogram sill (C) in Gaussian space.
    range_param : float, Sequence[float], or Mapping
        Variogram range (a).
    n_realizations : int, default 50
        Number of equiprobable stochastic realizations to generate.
    variogram_model : str, default "spherical"
        Spatial correlation structure ("spherical", "exponential", "gaussian").
    nugget : float, default 0.0
        Nugget variance (C0).
    sample_weights : np.ndarray, optional
        Declustering weights of shape (N,) to honor representative distribution.
    seed : int, optional
        Random number generator seed for reproducible simulations.
    anisotropy_ranges : Sequence[float] or Mapping, optional
        Directional ranges (major, minor) in 2D or (major, semi-major, minor) in 3D.
    anisotropy_angles : float, Sequence[float], or Mapping, optional
        Rotation angles: azimuth in 2D or (azimuth, dip, plunge) in 3D.
    search_radius : float, optional
        Maximum search distance for conditioning data. If None, uses 1.5 * effective range.
    max_hard_samples : int, default 12
        Maximum number of original drillhole samples to condition upon at each node.
    max_simulated_nodes : int, default 12
        Maximum number of previously simulated nodes to condition upon at each node.
    max_per_sector : int, optional
        Maximum samples per angular sector (quadrant in 2D, octant in 3D).
    max_per_drillhole : int, optional
        Maximum samples allowed per drillhole trace.
    sample_hole_ids : Sequence[Any], optional
        Drillhole trace identifiers for conditioning samples.
    assign_data_to_nodes : bool, default False
        If True, pre-assigns drillhole samples to their closest grid nodes, treating them as
        pre-conditioned nodes and removing them from the simulation path. Replaces the dual
        search with a single grid search, accelerating execution on dense grids (GSLIB sgsim).
    n_multigrids : int, default 1
        Number of dyadic multiple grid levels (Gómez-Hernández & Srivastava 1990; Tran 1994;
        GSLIB nmult). If > 1, simulates coarse sub-grids first to lock in long-range spatial
        correlation structures before progressively refining to finer grids.
    mask_extrapolation : bool, default False
        If True, masks grid nodes outside the sample convex hull to NaN.

    Returns
    -------
    np.ndarray
        Array of shape (M, n_realizations) containing the back-transformed simulated realizations.
    """
    samples = np.asarray(samples_xy, dtype=float)
    grades = np.asarray(sample_grades, dtype=float)
    grid = np.asarray(grid_points, dtype=float)

    if len(samples) != len(grades):
        raise ValueError(
            f"samples_xy length ({len(samples)}) must match sample_grades ({len(grades)})."
        )
    if grid.ndim != 2:
        raise ValueError(f"grid_points must be a 2D array, got shape {grid.shape}.")
    if samples.ndim != 2 or samples.shape[1] != grid.shape[1]:
        raise ValueError(
            f"Spatial dimensions must match: samples {samples.shape}, grid {grid.shape}."
        )
    if n_realizations < 1:
        raise ValueError(f"n_realizations must be >= 1, got {n_realizations}.")
    if len(samples) == 0:
        raise ValueError("Cannot perform conditional simulation with 0 samples.")
    if len(grid) == 0:
        return np.zeros((0, n_realizations), dtype=float)
    if max_hard_samples < 1:
        raise ValueError(f"max_hard_samples must be >= 1, got {max_hard_samples}.")
    if max_simulated_nodes < 0:
        raise ValueError(
            f"max_simulated_nodes must be >= 0, got {max_simulated_nodes}."
        )
    if search_radius is not None and search_radius <= 0:
        raise ValueError(f"search_radius must be positive, got {search_radius}.")

    # 1. Transform raw grades into standard normal space Y ~ N(0, 1)
    y_samples, sorted_z, sorted_y = normal_score_transform(
        grades, weights=sample_weights
    )

    # 2. Transform spatial coordinates to isotropic equivalent space if anisotropic
    eff_ranges = (
        anisotropy_ranges
        if anisotropy_ranges is not None
        else (
            range_param if isinstance(range_param, (Sequence, Mapping)) else range_param
        )
    )
    samples_t, eff_range = transform_anisotropic_coordinates(
        samples, ranges=eff_ranges, angles=anisotropy_angles
    )
    grid_t, _ = transform_anisotropic_coordinates(
        grid, ranges=eff_ranges, angles=anisotropy_angles
    )

    # 3. Covariance parameters in Gaussian space (total sill = 1.0)
    tot_sill = float(nugget + sill)
    if tot_sill <= 0:
        raise ValueError(
            f"Total sill (nugget + sill) must be positive, got {tot_sill}."
        )
    g_nugget = float(nugget) / tot_sill
    g_sill = 1.0 - g_nugget

    radius = search_radius if search_radius is not None else 1.5 * eff_range

    # 4. Spatial Indexing
    tree_hard = cKDTree(samples_t)
    tree_grid = cKDTree(grid_t)

    k_h_query = min(len(samples_t), max_hard_samples * 4)
    k_s_query = min(len(grid_t), max(max_simulated_nodes * 8, 32))
    hole_ids_arr = list(sample_hole_ids) if sample_hole_ids is not None else None

    # Step 4(b) - Pre-assign sample data to closest grid nodes if requested (single grid search mode)
    if assign_data_to_nodes:
        _, snap_nodes = tree_grid.query(samples_t, k=1)
        unique_nodes, inverse_idx = np.unique(snap_nodes, return_inverse=True)
        assigned_values = np.zeros(len(unique_nodes), dtype=float)
        for u_i in range(len(unique_nodes)):
            assigned_values[u_i] = float(np.mean(y_samples[inverse_idx == u_i]))

        pre_simulated_mask = np.zeros(len(grid_t), dtype=bool)
        pre_simulated_mask[unique_nodes] = True
        base_y_sim = np.zeros(len(grid_t), dtype=float)
        base_y_sim[unique_nodes] = assigned_values
        unsimulated_indices = np.where(~pre_simulated_mask)[0]

    rng = np.random.default_rng(seed)
    Y_sim = np.zeros((len(grid), n_realizations), dtype=float)

    # Pre-partition multigrid levels
    multigrid_levels = _build_multigrid_levels(grid, n_multigrids=n_multigrids)

    # 5. Sequential Simulation Loop across Realizations
    for r in range(n_realizations):
        if assign_data_to_nodes:
            # Within each multigrid level, visit unsimulated nodes in randomized order
            path_segments = []
            for lvl in multigrid_levels:
                unsim_lvl = lvl[~pre_simulated_mask[lvl]]
                if len(unsim_lvl) > 0:
                    path_segments.append(rng.permutation(unsim_lvl))
            path = (
                np.concatenate(path_segments)
                if len(path_segments) > 0
                else np.empty(0, dtype=int)
            )
            y_sim_current = base_y_sim.copy()
            is_simulated = pre_simulated_mask.copy()
        else:
            path_segments = [
                rng.permutation(lvl) for lvl in multigrid_levels if len(lvl) > 0
            ]
            path = (
                np.concatenate(path_segments)
                if len(path_segments) > 0
                else np.empty(0, dtype=int)
            )
            y_sim_current = np.zeros(len(grid_t), dtype=float)
            is_simulated = np.zeros(len(grid_t), dtype=bool)

        for node_idx in path:
            u_0 = grid_t[node_idx]

            if assign_data_to_nodes:
                # Single Search: Query already assigned/simulated grid nodes only
                k_s_query_eff = min(
                    len(grid_t), max((max_hard_samples + max_simulated_nodes) * 4, 32)
                )
                d_s, idx_s = tree_grid.query(
                    u_0, k=k_s_query_eff, distance_upper_bound=radius
                )
                if k_s_query_eff == 1:
                    d_s = np.atleast_1d(d_s)
                    idx_s = np.atleast_1d(idx_s)
                in_bounds_s = idx_s < len(grid_t)
                valid_s = np.zeros(len(idx_s), dtype=bool)
                valid_s[in_bounds_s] = (
                    (idx_s[in_bounds_s] != node_idx)
                    & np.isfinite(d_s[in_bounds_s])
                    & is_simulated[idx_s[in_bounds_s]]
                )
                k_total_cap = max_hard_samples + max_simulated_nodes
                idx_s = idx_s[valid_s][:k_total_cap]
                cand_dist = d_s[valid_s][:k_total_cap]
                cand_coords = grid_t[idx_s]
                cand_vals = y_sim_current[idx_s]
                cand_holes = None
            else:
                # Step 5(b) - Query hard samples
                d_h, idx_h = tree_hard.query(
                    u_0, k=k_h_query, distance_upper_bound=radius
                )
                if k_h_query == 1:
                    d_h = np.atleast_1d(d_h)
                    idx_h = np.atleast_1d(idx_h)
                in_bounds_h = idx_h < len(samples_t)
                valid_h = np.zeros(len(idx_h), dtype=bool)
                valid_h[in_bounds_h] = np.isfinite(d_h[in_bounds_h])
                idx_h = idx_h[valid_h][:max_hard_samples]
                d_h = d_h[valid_h][:max_hard_samples]
                coords_h = samples_t[idx_h]
                vals_h = y_samples[idx_h]
                holes_h = (
                    [hole_ids_arr[i] for i in idx_h]
                    if hole_ids_arr is not None
                    else None
                )

                # Query previously simulated nodes
                d_s, idx_s = tree_grid.query(
                    u_0, k=k_s_query, distance_upper_bound=radius
                )
                if k_s_query == 1:
                    d_s = np.atleast_1d(d_s)
                    idx_s = np.atleast_1d(idx_s)
                in_bounds_s = idx_s < len(grid_t)
                valid_s = np.zeros(len(idx_s), dtype=bool)
                valid_s[in_bounds_s] = (
                    (idx_s[in_bounds_s] != node_idx)
                    & np.isfinite(d_s[in_bounds_s])
                    & is_simulated[idx_s[in_bounds_s]]
                )
                idx_s = idx_s[valid_s][:max_simulated_nodes]
                d_s = d_s[valid_s][:max_simulated_nodes]
                coords_s = grid_t[idx_s]
                vals_s = y_sim_current[idx_s]
                holes_s = (
                    [f"sim_{j}" for j in idx_s] if hole_ids_arr is not None else None
                )

                # Combine candidate conditioning data
                if len(coords_h) > 0 and len(coords_s) > 0:
                    cand_coords = np.vstack([coords_h, coords_s])
                    cand_vals = np.concatenate([vals_h, vals_s])
                    cand_dist = np.concatenate([d_h, d_s])
                    s_order = np.argsort(cand_dist)
                    cand_coords = cand_coords[s_order]
                    cand_vals = cand_vals[s_order]
                    cand_dist = cand_dist[s_order]
                    if hole_ids_arr is not None:
                        all_holes = list(holes_h) + list(holes_s)
                        cand_holes = [all_holes[idx] for idx in s_order]
                    else:
                        cand_holes = None
                elif len(coords_h) > 0:
                    cand_coords = coords_h
                    cand_vals = vals_h
                    cand_dist = d_h
                    cand_holes = holes_h
                elif len(coords_s) > 0:
                    cand_coords = coords_s
                    cand_vals = vals_s
                    cand_dist = d_s
                    cand_holes = holes_s
                else:
                    cand_coords = np.empty((0, u_0.shape[0]))
                    cand_vals = np.empty(0)
                    cand_dist = np.empty(0)
                    cand_holes = None

            # Step 5(c) - Solve Local Simple Kriging via shared kernel
            mu_sk, var_sk = _solve_local_simple_kriging_grid(
                target_coord=u_0,
                candidate_coords=cand_coords,
                candidate_values=cand_vals,
                candidate_distances=cand_dist,
                candidate_hole_ids=cand_holes,
                variogram_model=variogram_model,
                nugget=g_nugget,
                sill=g_sill,
                range_param=eff_range,
                k_neighbors=max_hard_samples + max_simulated_nodes,
                max_per_sector=max_per_sector,
                min_sectors=1,
                max_per_drillhole=max_per_drillhole,
                mean=0.0,
            )

            # Step 5(d) - Conditional Gaussian Draw
            std_sk = np.sqrt(max(0.0, var_sk))
            sim_val = mu_sk + std_sk * float(rng.standard_normal())
            y_sim_current[node_idx] = sim_val
            is_simulated[node_idx] = True

        Y_sim[:, r] = y_sim_current

    # 6. Normal Score Back-Transformation
    Z_sim = normal_score_back_transform(Y_sim, sorted_z, sorted_y)

    # 7. Extrapolation Masking
    if mask_extrapolation:
        inside = is_within_convex_hull(samples, grid)
        Z_sim[~inside, :] = np.nan

    return Z_sim
