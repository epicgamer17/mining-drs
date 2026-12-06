"""Geostatistical block model estimation and simulation routines."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import warnings

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle as MplRectangle
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import KDTree, cKDTree

from .geometry import transform_anisotropic_coordinates
from .variograms import _theoretical_covariance


def _generate_block_discretization_offsets(
    discretization: Tuple[int, int, int],
    block_size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Generates 3D internal discretization sub-points relative to block centroid."""
    nx, ny, nz = discretization
    dx, dy, dz = block_size
    if nx == 1 and ny == 1 and nz == 1:
        return np.zeros((1, 3), dtype=float)
    x_offsets = ((np.arange(nx) + 0.5) / nx - 0.5) * dx
    y_offsets = ((np.arange(ny) + 0.5) / ny - 0.5) * dy
    z_offsets = ((np.arange(nz) + 0.5) / nz - 0.5) * dz
    xx, yy, zz = np.meshgrid(x_offsets, y_offsets, z_offsets, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])


def compute_block_dispersion_variance(
    block_size: Tuple[float, float, float],
    discretization: Tuple[int, int, int],
    variogram_model: str,
    sill: float,
    range_param: Union[float, Sequence[float], Mapping[str, float]],
    nugget: float = 0.0,
    anisotropy_ranges: Optional[Union[Sequence[float], Mapping[Any, Any]]] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
) -> float:
    """Computes block self-covariance / dispersion variance C_bar(V, V) via internal point discretization.

    In accordance with geostatistical support effect principles (CIM MRMR Guidelines §6.9,
    SME Mining Engineering Handbook §4.5, and JORC Code Table 1) (TODO: Manually Verify),
    evaluates average point-to-point covariance within an SMU block:
    C_bar(V, V) = (1 / M^2) * sum_{i=1}^M sum_{j=1}^M C(u_i - u_j).

    Parameters
    ----------
    block_size : tuple of (float, float, float)
        Physical SMU block dimensions (dx, dy, dz).
    discretization : tuple of (int, int, int)
        Internal point discretization grid (nx, ny, nz) per block.
    variogram_model : str
        Spatial covariance model ("spherical", "exponential", "gaussian").
    sill : float
        Partial sill variance.
    range_param : float, Sequence[float], or Mapping
        Spatial correlation range.
    nugget : float, default 0.0
        Nugget variance.
    anisotropy_ranges : Sequence[float] or Mapping, optional
        Directional search/variogram ranges in 3D.
    anisotropy_angles : float, Sequence[float], or Mapping, optional
        Rotation angles (azimuth, dip, plunge) in 3D.

    Returns
    -------
    float
        Block dispersion variance / self-covariance C_bar(V, V).
    """
    disc_offsets = _generate_block_discretization_offsets(discretization, block_size)
    eff_ranges = (
        anisotropy_ranges
        if anisotropy_ranges is not None
        else (
            range_param if isinstance(range_param, (Sequence, Mapping)) else range_param
        )
    )
    disc_offsets_t, eff_range = transform_anisotropic_coordinates(
        disc_offsets, ranges=eff_ranges, angles=anisotropy_angles
    )
    internal_diffs = disc_offsets_t[:, None, :] - disc_offsets_t[None, :, :]
    internal_dists = np.linalg.norm(internal_diffs, axis=2)
    internal_covs = _theoretical_covariance(
        internal_dists, variogram_model, nugget, sill, eff_range
    )
    c_vv = float(np.mean(internal_covs))
    return max(0.0, c_vv)


def create_block_model(
    origin: Tuple[float, float, float],
    block_size: Tuple[float, float, float],
    n_blocks: Tuple[int, int, int],
    default_density: float,
    default_domain: str = "Default",
) -> pd.DataFrame:
    """Constructs a regular 3D Block Model DataFrame for resource estimation.

    Parameters
    ----------
    origin : tuple of (float, float, float)
        (x0, y0, z0) minimum coordinate origin (south-west-bottom corner of first block).
    block_size : tuple of (float, float, float)
        (dx, dy, dz) block dimensions in meters (SMU size).
    n_blocks : tuple of (int, int, int)
        (nx, ny, nz) number of blocks along X, Y, and Z axes.
    default_density : float
        Bulk density / specific gravity (t/m^3).
        Site-specific parameter required without default.
    default_domain : str, default "Default"
        Initial geological domain identifier.

    Returns
    -------
    pd.DataFrame
        DataFrame with block centroids (x, y, z), dimensions (dx, dy, dz),
        volume_m3, density, tonnes, and domain.
    """
    x0, y0, z0 = origin
    dx, dy, dz = block_size
    nx, ny, nz = n_blocks

    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError("Number of blocks in each dimension must be positive.")
    if dx <= 0 or dy <= 0 or dz <= 0:
        raise ValueError("Block dimensions must be positive.")
    if default_density <= 0:
        raise ValueError("default_density must be positive.")

    # Block centroids: origin + (i + 0.5) * d
    xc = x0 + (np.arange(nx) + 0.5) * dx
    yc = y0 + (np.arange(ny) + 0.5) * dy
    zc = z0 + (np.arange(nz) + 0.5) * dz

    # Meshgrid (X fast, Y medium, Z slow)
    grid_x, grid_y, grid_z = np.meshgrid(xc, yc, zc, indexing="ij")

    vol = float(dx * dy * dz)
    tonnes = vol * default_density

    df_blocks = pd.DataFrame(
        {
            "x": grid_x.ravel(),
            "y": grid_y.ravel(),
            "z": grid_z.ravel(),
            "dx": dx,
            "dy": dy,
            "dz": dz,
            "volume_m3": vol,
            "density": default_density,
            "tonnes": tonnes,
            "domain": default_domain,
        }
    )
    df_blocks.attrs["origin"] = origin
    df_blocks.attrs["block_size"] = block_size
    df_blocks.attrs["n_blocks"] = n_blocks
    return df_blocks


def recommend_block_dimensions(
    drillholes: pd.DataFrame,
    bench_height: float,
    x_col: str = "x",
    y_col: str = "y",
    z_col: Optional[str] = "z",
    hole_id_col: Optional[str] = "hole_id",
    ratio: Union[str, float] = "third",
    nugget_ratio: Optional[float] = None,
    round_to_nearest: Optional[float] = 1.0,
    min_smu_size: Optional[Tuple[float, float, float]] = None,
    buffer_factor: float = 0.10,
    isotropic: bool = True,
) -> Dict[str, Any]:
    """Recommends 3D block model grid dimensions (dx, dy, dz) and bounds based on drillhole spacing.

    Implements statutory block sizing best practices in accordance with CIM Estimation Best Practice
    Guidelines (2018), JORC Code (2012), and the SME Mining Engineering Handbook §4.5.3 (TODO: Manually Verify):
    - Horizontal dimensions (dx, dy): Derived from nominal drillhole spacing (median nearest-neighbor
      collar distance) using the established 1/4 to 1/3 (or 1/2) rule of thumb.
    - Sizing Rule Justification (Quarter vs. Third vs. Half):
      * 1/4 rule: Low nugget effect (C0/Sill <= 25%) and strong spatial continuity. Smaller Selective
        Mining Units (SMU) are supported without inducing severe conditional bias or negative kriging weights.
      * 1/3 rule: Moderate nugget effect (C0/Sill in 25%-50%). Standard industry benchmark balancing
        selectivity against kriging variance and Slope of Regression (SoR).
      * 1/2 rule: High nugget effect (C0/Sill > 50%) or erratic mineralization. Requires larger blocks
        to prevent conditional bias and slope of regression collapse (Armstrong 1998; Vann et al. 2003) (TODO: Manually Verify).
    - Vertical dimension (dz): Aligned with the mining bench height (or integer sub-bench / flitch).
    - Grid Origin and Counts: Snapped to integer multiples of (dx, dy, dz) enveloping all data.

    Parameters
    ----------
    drillholes : pd.DataFrame
        DataFrame of drillhole collar locations or downhole assay/composite intervals.
    bench_height : float
        Mining bench height in meters (e.g. 5.0, 10.0, or 12.0) (> 0).
        Site-specific physical parameter required without default (CONTRIBUTING.md).
    x_col : str, default "x"
        Easting coordinate column name.
    y_col : str, default "y"
        Northing coordinate column name.
    z_col : str, optional, default "z"
        Elevation coordinate column name.
    hole_id_col : str, optional, default "hole_id"
        Drillhole borehole identifier column. If present, collapses downhole intervals
        to unique collar coordinates (x, y) to prevent downhole interval clustering bias.
    ratio : {"quarter", "third", "half", "auto"} or float, default "third"
        Fraction of nominal drillhole spacing applied to calculate (dx, dy):
        - "quarter" or 0.25: 1/4 spacing rule (low nugget / high continuity).
        - "third" or 0.333: 1/3 spacing rule (standard industry benchmark).
        - "half" or 0.50: 1/2 spacing rule (high nugget / erratic continuity).
        - "auto": Automatically determines ratio based on `nugget_ratio` (C0/Sill).
        - float: Explicit user-specified ratio in (0, 1.0].
    nugget_ratio : float, optional
        Relative nugget effect (C0 / Sill in [0, 1.0]) from downhole experimental variogram.
        Used to guide or validate the selection between 1/4, 1/3, and 1/2 rules.
    round_to_nearest : float, optional, default 1.0
        Rounds horizontal block dimensions (dx, dy) to practical engineering increments
        (e.g., 1.0m, 2.5m, 5.0m). If None, keeps unrounded continuous dimensions.
    min_smu_size : tuple of (float, float, float), optional
        Minimum physical equipment Selective Mining Unit dimensions (min_dx, min_dy, min_dz)
        constrained by shovel bucket width or haulage dimensions.
    buffer_factor : float, default 0.10
        Fractional boundary buffer (e.g. 0.10 for 10%) padded around data bounds.
    isotropic : bool, default True
        If True, enforces square horizontal blocks (dx = dy) based on the overall median
        nearest-neighbor spacing. If False, computes directional spacings separately.

    Returns
    -------
    dict
        Comprehensive sizing recommendation containing:
        - "recommended_block_size": tuple (dx, dy, dz) ready for `create_block_model`
        - "recommended_origin": tuple (x0, y0, z0)
        - "recommended_n_blocks": tuple (nx, ny, nz)
        - "nominal_drill_spacing": float (median nearest-neighbor distance)
        - "drill_spacing_stats": dict of distribution metrics (min, p10, p25, median, p75, p90, max, mean)
        - "directional_spacing": dict (dx_median, dy_median, is_isotropic)
        - "ratio_applied": float
        - "ratio_name": str
        - "ratio_rationale": str
        - "bench_height": float
        - "data_bounds": dict of min/max coordinates
        - "grid_bounds": dict of bounding box extents
        - "nn_distances": np.ndarray of nearest neighbor distances
        - "collars_xy": np.ndarray of unique collar coordinates
        - "compliance_summary": formatted audit text
    """
    if not isinstance(drillholes, pd.DataFrame):
        raise TypeError(
            f"drillholes must be a pandas DataFrame, got {type(drillholes)}"
        )
    if bench_height <= 0:
        raise ValueError(
            f"bench_height must be strictly positive (> 0), got {bench_height}"
        )
    if x_col not in drillholes.columns or y_col not in drillholes.columns:
        raise ValueError(
            f"Coordinate columns '{x_col}' and '{y_col}' must exist in drillholes DataFrame"
        )

    # 1. Extract unique collar coordinates (x, y)
    if hole_id_col is not None and hole_id_col in drillholes.columns:
        collars_df = (
            drillholes.groupby(hole_id_col)[[x_col, y_col]].first().reset_index()
        )
    else:
        collars_df = drillholes[[x_col, y_col]].drop_duplicates().reset_index(drop=True)

    coords_2d = collars_df[[x_col, y_col]].to_numpy(dtype=float)
    n_collars = len(coords_2d)
    if n_collars < 2:
        raise ValueError(
            f"At least 2 distinct drillhole collar locations are required to analyze spacing, got {n_collars}"
        )

    # 2. Nearest-Neighbor distance calculation
    tree = cKDTree(coords_2d)
    dists, indices = tree.query(coords_2d, k=2)
    nn_dists = dists[:, 1]
    nn_indices = indices[:, 1]

    # Filter out potential coincident holes if any distance is effectively zero
    valid_mask = nn_dists > 1e-4
    if valid_mask.sum() >= 2:
        nn_eval = nn_dists[valid_mask]
        indices_eval = nn_indices[valid_mask]
        coords_eval = coords_2d[valid_mask]
    else:
        nn_eval = nn_dists
        indices_eval = nn_indices
        coords_eval = coords_2d

    median_spacing = float(np.median(nn_eval))
    p10_spacing = float(np.percentile(nn_eval, 10))
    p25_spacing = float(np.percentile(nn_eval, 25))
    p75_spacing = float(np.percentile(nn_eval, 75))
    p90_spacing = float(np.percentile(nn_eval, 90))
    mean_spacing = float(np.mean(nn_eval))
    min_spacing = float(np.min(nn_eval))
    max_spacing = float(np.max(nn_eval))

    # Directional nearest neighbor components
    delta_x = np.abs(coords_eval[:, 0] - coords_2d[indices_eval, 0])
    delta_y = np.abs(coords_eval[:, 1] - coords_2d[indices_eval, 1])
    valid_dx = delta_x[delta_x > 1e-3]
    valid_dy = delta_y[delta_y > 1e-3]
    median_dx = float(np.median(valid_dx)) if len(valid_dx) > 0 else median_spacing
    median_dy = float(np.median(valid_dy)) if len(valid_dy) > 0 else median_spacing

    # 3. Ratio determination and rationale
    if ratio == "auto":
        if nugget_ratio is not None:
            if not (0.0 <= nugget_ratio <= 1.0):
                raise ValueError(
                    f"nugget_ratio must be in [0.0, 1.0], got {nugget_ratio}"
                )
            if nugget_ratio <= 0.25:
                r_val = 0.25
                ratio_name = "quarter (1/4)"
                ratio_rationale = (
                    f"Low relative nugget effect (C0/Sill = {nugget_ratio*100:.1f}% <= 25%). "
                    "Strong spatial continuity permits smaller Selective Mining Units (1/4 drill spacing) "
                    "without inducing severe conditional bias or negative kriging weights (screen effect)."
                )
            elif nugget_ratio <= 0.50:
                r_val = 1.0 / 3.0
                ratio_name = "third (1/3)"
                ratio_rationale = (
                    f"Moderate relative nugget effect (C0/Sill = {nugget_ratio*100:.1f}% in (25%, 50%]). "
                    "Standard industry best practice (1/3 drill spacing) balances SMU selectivity with "
                    "acceptable Kriging Efficiency and Slope of Regression (CIM / SME Handbook §4.5.3) (TODO: Manually Verify)."
                )
            else:
                r_val = 0.50
                ratio_name = "half (1/2)"
                ratio_rationale = (
                    f"High relative nugget effect (C0/Sill = {nugget_ratio*100:.1f}% > 50%). "
                    "Weak micro-scale continuity necessitates larger blocks (1/2 drill spacing) to maintain "
                    "stable kriging weights and prevent severe slope of regression collapse (Armstrong, 1998) (TODO: Manually Verify)."
                )
        else:
            r_val = 1.0 / 3.0
            ratio_name = "third (1/3) [Default]"
            ratio_rationale = (
                "No nugget_ratio provided; applied standard industry benchmark of 1/3 nominal drillhole spacing. "
                "Recommended to verify with Quantitative Kriging Neighborhood Analysis (QKNA) (Vann et al., 2003) (TODO: Manually Verify)."
            )
            warnings.warn(
                "ratio='auto' requested without nugget_ratio. Defaulting to standard 1/3 rule. "
                "Provide downhole nugget_ratio (C0/Sill) for deposit-specific calibration.",
                UserWarning,
                stacklevel=2,
            )
    elif isinstance(ratio, str):
        ratio_lower = ratio.lower().strip()
        if ratio_lower in ("quarter", "1/4", "0.25"):
            r_val = 0.25
            ratio_name = "quarter (1/4)"
            ratio_rationale = "User-specified 1/4 rule (aggressive selectivity for low nugget / high continuity deposits)."
        elif ratio_lower in ("third", "1/3", "0.33", "0.333"):
            r_val = 1.0 / 3.0
            ratio_name = "third (1/3)"
            ratio_rationale = "User-specified 1/3 rule (standard industry benchmark)."
        elif ratio_lower in ("half", "1/2", "0.5", "0.50"):
            r_val = 0.50
            ratio_name = "half (1/2)"
            ratio_rationale = "User-specified 1/2 rule (conservative sizing for moderate to high nugget deposits)."
        else:
            raise ValueError(
                f"Unknown ratio string '{ratio}'. Expected 'quarter', 'third', 'half', 'auto', or a float."
            )
    elif isinstance(ratio, (int, float)):
        r_val = float(ratio)
        if not (0.0 < r_val <= 1.0):
            raise ValueError(f"ratio must be in (0, 1.0], got {r_val}")
        ratio_name = f"custom ({r_val:.3f})"
        ratio_rationale = (
            f"User-specified custom fraction ({r_val:.3f}x nominal spacing)."
        )
    else:
        raise TypeError(f"ratio must be str or float, got {type(ratio)}")

    # 4. Sizing calculation
    if isotropic:
        raw_dx = r_val * median_spacing
        raw_dy = r_val * median_spacing
    else:
        raw_dx = r_val * median_dx
        raw_dy = r_val * median_dy

    # Rounding to operational increments
    if round_to_nearest is not None and round_to_nearest > 0:
        dx = max(round_to_nearest, round(raw_dx / round_to_nearest) * round_to_nearest)
        dy = max(round_to_nearest, round(raw_dy / round_to_nearest) * round_to_nearest)
    else:
        dx = float(raw_dx)
        dy = float(raw_dy)

    dz = float(bench_height)

    # Equipment SMU constraint check
    if min_smu_size is not None:
        min_dx, min_dy, min_dz = min_smu_size
        if dx < min_dx or dy < min_dy or dz < min_dz:
            warnings.warn(
                f"Calculated block dimensions ({dx:.1f}m, {dy:.1f}m, {dz:.1f}m) were smaller than "
                f"minimum equipment SMU size ({min_dx:.1f}m, {min_dy:.1f}m, {min_dz:.1f}m). Clamping to SMU limits.",
                UserWarning,
                stacklevel=2,
            )
            dx = max(dx, min_dx)
            dy = max(dy, min_dy)
            dz = max(dz, min_dz)

    # 5. Grid extents, origin, and block counts
    x_min, x_max = float(drillholes[x_col].min()), float(drillholes[x_col].max())
    y_min, y_max = float(drillholes[y_col].min()), float(drillholes[y_col].max())
    if z_col is not None and z_col in drillholes.columns:
        z_min, z_max = float(drillholes[z_col].min()), float(drillholes[z_col].max())
    else:
        z_min, z_max = 0.0, bench_height * 10.0

    span_x = max(x_max - x_min, dx)
    span_y = max(y_max - y_min, dy)
    span_z = max(z_max - z_min, dz)

    buf_x = max(span_x * buffer_factor, 2.0 * dx)
    buf_y = max(span_y * buffer_factor, 2.0 * dy)
    buf_z = max(span_z * buffer_factor, dz)

    x0 = float(np.floor((x_min - buf_x) / dx) * dx)
    y0 = float(np.floor((y_min - buf_y) / dy) * dy)
    z0 = float(np.floor((z_min - buf_z) / dz) * dz)

    x1 = float(np.ceil((x_max + buf_x) / dx) * dx)
    y1 = float(np.ceil((y_max + buf_y) / dy) * dy)
    z1 = float(np.ceil((z_max + buf_z) / dz) * dz)

    nx = int(np.round((x1 - x0) / dx))
    ny = int(np.round((y1 - y0) / dy))
    nz = int(np.round((z1 - z0) / dz))

    compliance_summary = (
        f"Block Model Grid Sizing Recommendation (CIM MRMR Guidelines / SME Handbook §4.5.3) (TODO: Manually Verify):\n"
        f"  • Informing Drillholes: {n_collars} unique collars analyzed.\n"
        f"  • Nominal Drillhole Spacing: {median_spacing:.1f}m (IQR: [{p25_spacing:.1f}m, {p75_spacing:.1f}m], range [{min_spacing:.1f}m, {max_spacing:.1f}m]).\n"
        f"  • Applied Sizing Rule: {ratio_name} ({r_val*100:.1f}% of nominal spacing).\n"
        f"  • Rationale: {ratio_rationale}\n"
        f"  • Recommended Block Dimensions (dx, dy, dz): ({dx:.1f}m, {dy:.1f}m, {dz:.1f}m) [Bench Height = {bench_height:.1f}m].\n"
        f"  • Recommended Origin (x0, y0, z0): ({x0:.1f}, {y0:.1f}, {z0:.1f}).\n"
        f"  • Recommended Block Counts (nx, ny, nz): ({nx}, {ny}, {nz}) -> Total {nx * ny * nz:,} blocks.\n"
        f"  • Statutory Guidance: The 1/4 to 1/3 spacing rule establishes initial trial block sizes. "
        f"Final block dimensions and search neighborhood parameters should be validated using "
        f"Quantitative Kriging Neighborhood Analysis (QKNA) to confirm Kriging Efficiency (KE) and "
        f"Slope of Regression (SoR) (Vann et al., 2003; CIM 2018) (TODO: Manually Verify)."
    )

    return {
        "recommended_block_size": (dx, dy, dz),
        "recommended_origin": (x0, y0, z0),
        "recommended_n_blocks": (nx, ny, nz),
        "nominal_drill_spacing": median_spacing,
        "drill_spacing_stats": {
            "min": min_spacing,
            "p10": p10_spacing,
            "p25": p25_spacing,
            "median": median_spacing,
            "p75": p75_spacing,
            "p90": p90_spacing,
            "max": max_spacing,
            "mean": mean_spacing,
        },
        "directional_spacing": {
            "dx_median": median_dx,
            "dy_median": median_dy,
            "is_isotropic": isotropic,
        },
        "ratio_applied": r_val,
        "ratio_name": ratio_name,
        "ratio_rationale": ratio_rationale,
        "bench_height": bench_height,
        "data_bounds": {
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max,
            "z_min": z_min,
            "z_max": z_max,
        },
        "grid_bounds": {
            "x_min": x0,
            "x_max": x1,
            "y_min": y0,
            "y_max": y1,
            "z_min": z0,
            "z_max": z1,
        },
        "nn_distances": nn_eval,
        "collars_xy": coords_2d,
        "compliance_summary": compliance_summary,
    }


def _upscale_realizations_to_blocks(
    point_realizations: np.ndarray,
    n_blocks: int,
    points_per_block: int,
) -> np.ndarray:
    """Upscales simulated point realizations to block support via linear arithmetic averaging.

    Parameters
    ----------
    point_realizations : np.ndarray
        Array of simulated point values of shape (n_blocks * points_per_block, n_realizations).
    n_blocks : int
        Number of blocks in the target block model.
    points_per_block : int
        Number of discretization points per block (M = nx * ny * nz).

    Returns
    -------
    block_realizations : np.ndarray
        Array of upscaled block realizations of shape (n_blocks, n_realizations).
    """
    n_points, n_real = point_realizations.shape
    if n_points != n_blocks * points_per_block:
        raise ValueError(
            f"Point realizations count ({n_points}) must match n_blocks ({n_blocks}) * "
            f"points_per_block ({points_per_block}) = {n_blocks * points_per_block}."
        )
    reshaped = point_realizations.reshape(n_blocks, points_per_block, n_real)
    return np.nanmean(reshaped, axis=1)
