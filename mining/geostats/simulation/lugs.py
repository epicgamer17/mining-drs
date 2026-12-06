from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from ..block import (
    _generate_block_discretization_offsets,
    _upscale_realizations_to_blocks,
)
from ..eda import normal_score_back_transform, normal_score_transform
from ..estimation.kriging import _deduplicate_collocated_samples
from ..geometry import transform_anisotropic_coordinates
from ..variograms import _theoretical_covariance


def lu_gaussian_block_simulation(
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
    jitter: float = 1e-6,
) -> np.ndarray:
    """Generates equiprobable conditional realizations on 3D block support via LU Gaussian Simulation.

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
    jitter : float, default 1e-6
        Diagonal regularization constant to guarantee positive-definiteness.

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
    point_sim = lu_gaussian_grid_simulation(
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
        mask_extrapolation=False,
        jitter=jitter,
    )

    # Linearly upscale simulated point grades to block support
    return _upscale_realizations_to_blocks(
        point_realizations=point_sim,
        n_blocks=n_blocks,
        points_per_block=len(disc_offsets),
    )


def lu_gaussian_grid_simulation(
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
    mask_extrapolation: bool = False,
    jitter: float = 1e-6,
) -> np.ndarray:
    """Generates equiprobable conditional realizations on grid support via LU Gaussian Simulation.

    Implementation Strategy:
    ------------------------
    Implements conditional Gaussian simulation using the LU decomposition (Cholesky factorization)
    method (Alabert 1987; Davis 1987; Journel & Huijbregts 1978; Goovaerts 1997; GSLIB lusim;
    SME Mining Engineering Handbook §4.4/§4.5) (TODO: Manually Verify).

    Mathematical Formulation of the LU Method:
    -------------------------------------------
    1. Normal-Score Transformation:
       Conditioning assay grades Z(x) are transformed to standard normal space:
       Y(x_i) = Phi^{-1}(F^*(Z(x_i))) ~ N(0, 1)
       Preserves declustered representative distributions (Ortiz 2019; Journel 1983)
       (TODO: Manually Verify).

    2. Joint Covariance Matrix Partitioning:
       The spatial covariance matrix between conditioning data points (1) and
       target simulation grid points (2) is partitioned as:
       C = [[C_11, C_12],
            [C_21, C_22]]
       where:
       - C_11 is (N, N): sample-to-sample covariance.
       - C_12 = C_21^T is (N, M): sample-to-grid cross-covariance.
       - C_22 is (M, M): grid-to-grid covariance.

    3. Simple Kriging Mean Vector:
       The conditional expectation at grid points in Gaussian space (global mean mu = 0):
       y_SK = C_21 @ inv(C_11) @ y_1

    4. Conditional Covariance Matrix (Schur Complement):
       The exact conditional covariance matrix among the grid points given the data is:
       C_cond = C_22 - C_21 @ inv(C_11) @ C_12

    5. LU / Cholesky Factorization:
       Factorize the conditional covariance matrix (with numerical jitter eps * I):
       C_cond + eps * I = L @ L^T
       where L is an (M, M) lower-triangular matrix.

    6. Simultaneous Vectorized Ensemble Generation:
       For L equiprobable realizations, draw an (M, L) matrix of independent standard
       normal variates W ~ N(0, I):
       Y_sim = y_SK[:, None] + L @ W
       Generates all realizations in a single BLAS matrix-matrix multiplication (gemm).

    7. Back-Transformation:
       Simulated values in Gaussian space are transformed back to original grade support:
       Z_sim = F^{*-1}(Phi(Y_sim))

    Parameters
    ----------
    samples_xy : np.ndarray
        Array of shape (N, 2) or (N, 3) with conditioning sample coordinates.
    sample_grades : np.ndarray
        Array of shape (N,) with conditioning assay grades.
    grid_points : np.ndarray
        Array of shape (M, 2) or (M, 3) with target simulation grid coordinates.
    sill : float
        Variogram sill (C) in Gaussian space (or data space).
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
    mask_extrapolation : bool, default False
        If True, masks grid nodes outside the sample convex hull to NaN.
    jitter : float, default 1e-6
        Diagonal regularization added to C_cond to guarantee numerical positive-definiteness.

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
    samples_t, y_samples, _, _ = _deduplicate_collocated_samples(samples_t, y_samples)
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

    # 4. Assembling joint covariance blocks C11, C12, C22
    d11 = cdist(samples_t, samples_t)
    C11 = _theoretical_covariance(
        d11,
        model=variogram_model,
        nugget=g_nugget,
        sill=g_sill,
        range_param=eff_range,
    )
    np.fill_diagonal(C11, C11.diagonal() + 1e-9)

    d12 = cdist(samples_t, grid_t)
    C12 = _theoretical_covariance(
        d12,
        model=variogram_model,
        nugget=g_nugget,
        sill=g_sill,
        range_param=eff_range,
    )

    d22 = cdist(grid_t, grid_t)
    C22 = _theoretical_covariance(
        d22,
        model=variogram_model,
        nugget=g_nugget,
        sill=g_sill,
        range_param=eff_range,
    )

    # 5. Simple Kriging Mean: y_sk = C21 @ inv(C11) @ y_samples
    weights = np.linalg.solve(C11, C12)  # shape (N, M)
    y_sk = weights.T @ y_samples  # shape (M,)

    # 6. Exact Conditional Covariance (Schur Complement): C_cond = C22 - C21 @ weights
    C_cond = C22 - C12.T @ weights
    # Symmetrize
    C_cond = 0.5 * (C_cond + C_cond.T)
    # Diagonal regularization for Cholesky positive-definiteness
    np.fill_diagonal(C_cond, np.maximum(0.0, C_cond.diagonal()) + jitter)

    # 7. Cholesky Factorization
    L = np.linalg.cholesky(C_cond)

    # 8. Vectorized Realization Ensemble Generation: Y_sim = y_sk + L @ W
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(size=(len(grid), n_realizations))
    Y_sim = y_sk[:, None] + L @ w

    # 9. Normal Score Back-Transformation
    Z_sim = normal_score_back_transform(Y_sim, sorted_z, sorted_y)

    # 10. Extrapolation Masking
    if mask_extrapolation:
        inside = is_within_convex_hull(samples, grid)
        Z_sim[~inside, :] = np.nan

    return Z_sim
