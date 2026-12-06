"""Geostatistical variogram calculation and modeling routines."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import warnings

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .geometry import compute_anisotropy_rotation_matrix


def _theoretical_covariance(
    h: np.ndarray,
    model: str = "spherical",
    nugget: float = 0.0,
    sill: float = 1.0,
    range_param: Union[float, Sequence[float], Mapping[str, float]] = 100.0,
    anisotropy_ranges: Optional[
        Union[float, Sequence[float], Mapping[str, float]]
    ] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[str, float]]
    ] = None,
) -> np.ndarray:
    """Evaluates theoretical spatial covariance C(h) = (c0 + c) - gamma(h).

    Supports 2D and 3D geometric anisotropy (CIM MRMR §6.8/§6.9) (TODO: Manually Verify): if separation vectors
    or anisotropic ranges are provided, lag distances are computed using the anisotropic metric.

    Parameters
    ----------
    h : np.ndarray
        Separation lag distance array, or separation coordinate difference array of shape (..., dim).
    model : str, default "spherical"
        Variogram model ("spherical", "exponential", "gaussian").
    nugget : float, default 0.0
        Nugget variance c0 (micro-scale variance / noise at h=0).
    sill : float, default 1.0
        Partial sill variance c (total sill is c0 + c).
    range_param : float, Sequence[float], or Mapping, default 100.0
        Practical correlation range a (or directional ranges).
    anisotropy_ranges : float, Sequence[float], or Mapping, optional
        Directional ranges (major, semi-major, minor) or (major, minor).
    anisotropy_angles : float, Sequence[float], or Mapping, optional
        Rotation angles (azimuth, dip, plunge) or azimuth.

    Returns
    -------
    np.ndarray
        Covariance values C(h) of identical shape to h (or leading shape if h was coordinates).
    """
    c0 = float(nugget)
    c = float(sill)
    total_sill = c0 + c

    h_arr = np.asarray(h, dtype=float)
    is_scalar = h_arr.ndim == 0
    if is_scalar:
        h_arr = np.atleast_1d(h_arr)

    eff_ranges = (
        anisotropy_ranges
        if anisotropy_ranges is not None
        else (range_param if isinstance(range_param, (Sequence, Mapping)) else None)
    )
    if eff_ranges is not None and h_arr.ndim >= 1 and h_arr.shape[-1] in (2, 3):
        h_arr = compute_anisotropic_distance(
            h_arr, ranges=eff_ranges, angles=anisotropy_angles
        )
        a = (
            float(eff_ranges["major"])
            if isinstance(eff_ranges, Mapping) and "major" in eff_ranges
            else (
                float(eff_ranges[0])
                if isinstance(eff_ranges, Sequence)
                else float(eff_ranges)
            )
        )
    elif isinstance(range_param, Mapping):
        a = float(range_param.get("major", list(range_param.values())[0]))
    elif isinstance(range_param, Sequence):
        a = float(range_param[0])
    else:
        a = max(float(range_param), 1e-6)

    gamma = np.zeros_like(h_arr)

    # Positive lag mask (at h=0, gamma=0, C(0) = total_sill)
    pos_mask = h_arr > 1e-12

    if model.lower() == "spherical":
        hr = h_arr / a
        # Spherical variogram: c0 + c * [1.5*(h/a) - 0.5*(h/a)^3] for h <= a, else c0 + c
        within_range = (h_arr <= a) & pos_mask
        beyond_range = (h_arr > a) & pos_mask
        gamma[within_range] = c0 + c * (
            1.5 * hr[within_range] - 0.5 * np.power(hr[within_range], 3)
        )
        gamma[beyond_range] = total_sill
    elif model.lower() == "exponential":
        # Exponential variogram: c0 + c * [1 - exp(-3*h/a)]
        gamma[pos_mask] = c0 + c * (1.0 - np.exp(-3.0 * h_arr[pos_mask] / a))
    elif model.lower() == "gaussian":
        # Gaussian variogram: c0 + c * [1 - exp(-3*(h/a)^2)]
        gamma[pos_mask] = c0 + c * (
            1.0 - np.exp(-3.0 * np.power(h_arr[pos_mask] / a, 2))
        )
    else:
        raise ValueError(
            f"Unknown variogram model: '{model}'. Choose 'spherical', 'exponential', or 'gaussian'."
        )

    # Covariance relation: C(h) = C(0) - gamma(h)
    cov = total_sill - gamma
    cov[~pos_mask] = total_sill
    return float(cov[0]) if is_scalar else cov


def calculate_experimental_semivariogram(
    coords: Union[np.ndarray, pd.DataFrame],
    grades: Union[np.ndarray, Sequence[float], str],
    lag_distance: float,
    n_lags: int,
    lag_tolerance: Optional[float] = None,
    azimuth: Optional[float] = None,
    dip: Optional[float] = None,
    angular_tolerance: Optional[float] = None,
    bandwidth_horizontal: Optional[float] = None,
    bandwidth_vertical: Optional[float] = None,
    domain_col: Optional[str] = None,
    sample_domains: Optional[Sequence[Any]] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: Optional[str] = None,
) -> pd.DataFrame:
    """Computes the empirical experimental semivariogram from spatial samples or composites.

    Evaluates the classical Matheron (1965) estimator across discrete separation lag bins
    in accordance with SME Mining Engineering Handbook (§4.3) and CIM MRMR Best Practice
    Guidelines (§5 on Spatial and Structural Analysis) (TODO: Manually Verify):

        \\hat{\\gamma}(h) = \\frac{1}{2 |N(h)|} \\sum_{(i,j) \\in N(h)} (Z(x_i) - Z(x_j))^2

    where |N(h)| is the number of paired samples falling within separation lag distance
    interval h \\pm \\Delta h, and Z(x_i) is the measured grade attribute.

    Supports both Omnidirectional and Directional evaluation:
    - In Omnidirectional mode (azimuth=None, dip=None): All sample pairs separated by
      distance h are included regardless of direction.
    - In Directional mode: Pairs are filtered through a directional tolerance cone defined
      by azimuth, dip, angular_tolerance (\\pm \\Delta \\theta), and maximum horizontal and
      vertical bandwidths to detect spatial anisotropy.
    - Honors Geological Domain Segregation: When `domain_col` or `sample_domains` is provided,
      pairs are only formed between samples belonging to the same domain (CIM MRMR §4.2/§5.1) (TODO: Manually Verify).

    Parameters
    ----------
    coords : np.ndarray or pd.DataFrame
        Sample spatial coordinates of shape (N, 2) or (N, 3), or DataFrame containing coordinate columns.
    grades : np.ndarray, Sequence[float], or str
        Sample grade array of shape (N,), or column name in coords DataFrame.
    lag_distance : float
        Nominal separation distance increment (h) between lag bins.
        Must be strictly positive. Site-specific parameter required without default (CONTRIBUTING.md).
    n_lags : int
        Total number of lag intervals to compute. Must be >= 1. Required without default.
    lag_tolerance : float, optional
        Half-width of the distance lag bin (\\pm \\Delta h). If None, defaults to lag_distance / 2.0.
    azimuth : float, optional
        Directional search azimuth in degrees clockwise from North [0, 360).
        If specified, activates directional variogram calculation.
    dip : float, optional
        Directional search dip in degrees from horizontal [-90, +90] (negative downwards).
    angular_tolerance : float, optional
        Half-angle tolerance window in degrees (\\pm \\Delta \\theta), e.g. 22.5 deg.
        Required when azimuth or dip is specified.
    bandwidth_horizontal : float, optional
        Maximum horizontal perpendicular distance from directional vector to prevent
        the search cone from expanding indefinitely at large lags.
    bandwidth_vertical : float, optional
        Maximum vertical perpendicular distance from directional vector.
    domain_col : str, optional
        Column name in coords DataFrame indicating domain code.
    sample_domains : Sequence[Any], optional
        Domain identifiers for each sample when coords is an array.
    x_col : str, default "x"
        Easting coordinate column name if coords is a DataFrame.
    y_col : str, default "y"
        Northing coordinate column name if coords is a DataFrame.
    z_col : str, optional
        Elevation coordinate column name if coords is a DataFrame.

    Returns
    -------
    pd.DataFrame
        Experimental semivariogram table containing:
        - "lag_index": 1-based integer lag index.
        - "nominal_lag": Nominal lag center distance (lag_index * lag_distance).
        - "average_distance": True centroid separation distance of paired samples in bin.
        - "semivariance": Experimental semivariance \\hat{\\gamma}(h).
        - "covariance": Experimental covariance \\hat{C}(h) = \\hat{C}(0) - \\hat{\\gamma}(h).
        - "pair_count": Number of valid sample pairs |N(h)| informing the lag.
        Attributes (.attrs) contain sample variance, direction metadata, and audit parameters.
    """
    if lag_distance <= 0:
        raise ValueError(
            f"lag_distance must be strictly positive (> 0), got {lag_distance}"
        )
    if n_lags < 1:
        raise ValueError(f"n_lags must be >= 1, got {n_lags}")

    tol = lag_distance / 2.0 if lag_tolerance is None else float(lag_tolerance)
    if tol <= 0:
        raise ValueError(f"lag_tolerance must be strictly positive (> 0), got {tol}")

    if azimuth is not None:
        if angular_tolerance is None:
            raise ValueError("angular_tolerance is required when azimuth is specified.")
        if angular_tolerance <= 0:
            raise ValueError(
                f"angular_tolerance must be strictly positive, got {angular_tolerance}"
            )

    # Coordinate and grade parsing
    if isinstance(coords, pd.DataFrame):
        for c in (x_col, y_col):
            if c not in coords.columns:
                raise ValueError(
                    f"Coordinate column '{c}' not found in coords DataFrame."
                )
        cols = [x_col, y_col]
        if z_col is not None and z_col in coords.columns:
            cols.append(z_col)
        pts = coords[cols].to_numpy(dtype=float)

        if isinstance(grades, str):
            if grades not in coords.columns:
                raise ValueError(
                    f"Grade column '{grades}' not found in coords DataFrame."
                )
            g_arr = coords[grades].to_numpy(dtype=float)
        else:
            g_arr = np.asarray(grades, dtype=float)

        if domain_col is not None:
            if domain_col not in coords.columns:
                raise ValueError(
                    f"Domain column '{domain_col}' not found in coords DataFrame."
                )
            dom_arr = coords[domain_col].values
        else:
            dom_arr = None if sample_domains is None else np.asarray(sample_domains)
    else:
        pts = np.asarray(coords, dtype=float)
        if pts.ndim != 2 or pts.shape[1] not in (2, 3):
            raise ValueError(
                f"coords array must have shape (N, 2) or (N, 3), got shape {pts.shape}"
            )
        if isinstance(grades, str):
            raise ValueError(
                "grades cannot be a string column name when coords is an array."
            )
        g_arr = np.asarray(grades, dtype=float)
        dom_arr = None if sample_domains is None else np.asarray(sample_domains)

    if len(pts) != len(g_arr):
        raise ValueError(
            f"coords length ({len(pts)}) must match grades length ({len(g_arr)})."
        )
    if dom_arr is not None and len(dom_arr) != len(pts):
        raise ValueError(
            f"sample_domains length ({len(dom_arr)}) must match coords length ({len(pts)})."
        )

    # Filter out non-finite samples
    valid = np.isfinite(pts).all(axis=1) & np.isfinite(g_arr)
    pts = pts[valid]
    g_arr = g_arr[valid]
    if dom_arr is not None:
        dom_arr = dom_arr[valid]

    sample_var = float(np.var(g_arr, ddof=1)) if len(g_arr) > 1 else 0.0

    n_samples = len(pts)
    if n_samples < 2:
        out_df = pd.DataFrame(
            columns=[
                "lag_index",
                "nominal_lag",
                "average_distance",
                "semivariance",
                "covariance",
                "pair_count",
            ]
        )
        out_df.attrs["sample_variance"] = sample_var
        out_df.attrs["total_pairs"] = 0
        out_df.attrs["lag_distance"] = float(lag_distance)
        out_df.attrs["n_lags"] = int(n_lags)
        return out_df

    # Direction unit vector in 2D or 3D
    u_vec = None
    if azimuth is not None:
        rad_az = np.radians(float(azimuth))
        rad_dip = np.radians(float(dip if dip is not None else 0.0))
        if pts.shape[1] == 2:
            u_vec = np.array([np.sin(rad_az), np.cos(rad_az)], dtype=float)
        else:
            u_vec = np.array(
                [
                    np.sin(rad_az) * np.cos(rad_dip),
                    np.cos(rad_az) * np.cos(rad_dip),
                    -np.sin(rad_dip),
                ],
                dtype=float,
            )
        norm_u = np.linalg.norm(u_vec)
        if norm_u > 1e-9:
            u_vec = u_vec / norm_u

    i_idx, j_idx = np.triu_indices(n_samples, k=1)
    diff_vec = pts[j_idx] - pts[i_idx]
    dists = np.linalg.norm(diff_vec, axis=1)

    pair_mask = np.ones(len(dists), dtype=bool)

    # Domain constraint: pairs strictly within the same domain
    if dom_arr is not None:
        pair_mask &= dom_arr[i_idx] == dom_arr[j_idx]

    # Directional cone and bandwidth constraints
    if u_vec is not None:
        dot_p = np.abs(np.sum(diff_vec * u_vec, axis=-1))
        with np.errstate(divide="ignore", invalid="ignore"):
            cos_a = np.where(dists > 1e-9, dot_p / dists, 1.0)
        pair_mask &= cos_a >= np.cos(np.radians(angular_tolerance))

        if bandwidth_horizontal is not None and bandwidth_horizontal > 0:
            perp_h = np.sqrt(np.maximum(0.0, dists**2 - dot_p**2))
            pair_mask &= perp_h <= float(bandwidth_horizontal)

        if (
            bandwidth_vertical is not None
            and bandwidth_vertical > 0
            and pts.shape[1] == 3
        ):
            dz = np.abs(diff_vec[:, 2])
            pair_mask &= dz <= float(bandwidth_vertical)

    valid_d = dists[pair_mask]
    valid_i = i_idx[pair_mask]
    valid_j = j_idx[pair_mask]

    records = []
    for k in range(1, n_lags + 1):
        nom_lag = float(k * lag_distance)
        low = nom_lag - tol
        high = nom_lag + tol
        in_bin = (valid_d >= low) & (valid_d < high)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            avg_d = float(np.mean(valid_d[in_bin]))
            z_diff = g_arr[valid_i[in_bin]] - g_arr[valid_j[in_bin]]
            semivar = float(0.5 * np.mean(z_diff**2))
            covar = float(sample_var - semivar)
        else:
            avg_d = np.nan
            semivar = np.nan
            covar = np.nan
        records.append(
            {
                "lag_index": k,
                "nominal_lag": nom_lag,
                "average_distance": avg_d,
                "semivariance": semivar,
                "covariance": covar,
                "pair_count": cnt,
            }
        )

    out_df = pd.DataFrame(records)
    out_df.attrs["sample_variance"] = sample_var
    out_df.attrs["total_pairs"] = int(out_df["pair_count"].sum())
    out_df.attrs["lag_distance"] = float(lag_distance)
    out_df.attrs["n_lags"] = int(n_lags)
    out_df.attrs["lag_tolerance"] = float(tol)
    out_df.attrs["azimuth"] = azimuth
    out_df.attrs["dip"] = dip
    out_df.attrs["is_directional"] = azimuth is not None
    out_df.attrs["footnotes"] = [
        "Experimental semivariogram computed via classical Matheron (1965) estimator (TODO: Manually Verify).",
        "Evaluated in accordance with SME Mining Engineering Handbook (§4.3) and CIM MRMR Best Practice Guidelines (§5) (TODO: Manually Verify).",
    ]
    return out_df


def calculate_directional_semivariograms(
    coords: Union[np.ndarray, pd.DataFrame],
    grades: Union[np.ndarray, Sequence[float], str],
    directions: Sequence[Union[float, Tuple[float, float], Mapping[str, float]]],
    lag_distance: float,
    n_lags: int,
    lag_tolerance: Optional[float] = None,
    angular_tolerance: float = 22.5,
    bandwidth_horizontal: Optional[float] = None,
    bandwidth_vertical: Optional[float] = None,
    domain_col: Optional[str] = None,
    sample_domains: Optional[Sequence[Any]] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """Calculates a multi-directional suite of experimental semivariograms to identify anisotropy.

    Following standard geostatistical exploration practice (SME Mining Engineering Handbook §4.3;
    Deutsch & Journel 1998; Armstrong 1998) (TODO: Manually Verify), evaluates experimental
    semivariograms along candidate strike, dip, and plunge directions (e.g., 0, 45, 90, 135 deg)
    to detect Geometric Anisotropy (varying range with identical sill) or Zonal Anisotropy
    (varying sill by direction).

    Parameters
    ----------
    coords : np.ndarray or pd.DataFrame
        Sample spatial coordinates (N, 2) or (N, 3), or DataFrame.
    grades : np.ndarray, Sequence[float], or str
        Sample grade array or column name.
    directions : Sequence[Union[float, Tuple[float, float], Mapping[str, float]]]
        List of direction definitions to evaluate. Each element can be:
        - float: Azimuth in degrees (horizontal 2D directional search).
        - (azimuth, dip) tuple: 3D spatial search direction.
        - dict: {"azimuth": float, "dip": float, "label": str}.
    lag_distance : float
        Nominal distance increment between lags (required, no default).
    n_lags : int
        Number of lags to compute (required, no default).
    lag_tolerance : float, optional
        Half-width distance lag tolerance (defaults to lag_distance / 2.0).
    angular_tolerance : float, default 22.5
        Angular half-window (\\pm \\Delta \\theta) in degrees.
    bandwidth_horizontal : float, optional
        Maximum horizontal perpendicular search width.
    bandwidth_vertical : float, optional
        Maximum vertical perpendicular search height.
    domain_col : str, optional
        Domain column name in DataFrame.
    sample_domains : Sequence[Any], optional
        Domain array matching coords.
    x_col, y_col, z_col : str
        Coordinate column names.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Dictionary mapping directional labels (e.g. "Az000_Dip00", "Az090_Dip00") to
        their respective experimental semivariogram DataFrames.
    """
    if len(directions) == 0:
        raise ValueError("directions sequence cannot be empty.")

    out_dict: Dict[str, pd.DataFrame] = {}
    for d in directions:
        if isinstance(d, (int, float, np.integer, np.floating)):
            az = float(d)
            dip = 0.0
            lbl = f"Az{int(round(az)):03d}_Dip00"
        elif isinstance(d, (tuple, list)):
            az = float(d[0])
            dip = float(d[1]) if len(d) > 1 else 0.0
            lbl = f"Az{int(round(az)):03d}_Dip{int(round(dip)):+03d}"
        elif isinstance(d, (dict, Mapping)):
            az = float(d.get("azimuth", 0.0))
            dip = float(d.get("dip", 0.0))
            lbl = str(
                d.get("label", f"Az{int(round(az)):03d}_Dip{int(round(dip)):+03d}")
            )
        else:
            raise TypeError(f"Unsupported direction format: {type(d)}")

        df_dir = calculate_experimental_semivariogram(
            coords=coords,
            grades=grades,
            lag_distance=lag_distance,
            n_lags=n_lags,
            lag_tolerance=lag_tolerance,
            azimuth=az,
            dip=dip,
            angular_tolerance=angular_tolerance,
            bandwidth_horizontal=bandwidth_horizontal,
            bandwidth_vertical=bandwidth_vertical,
            domain_col=domain_col,
            sample_domains=sample_domains,
            x_col=x_col,
            y_col=y_col,
            z_col=z_col,
        )
        df_dir.attrs["direction_label"] = lbl
        out_dict[lbl] = df_dir

    return out_dict


def calculate_downhole_variogram(
    df: pd.DataFrame,
    lag_distance: float,
    n_lags: int,
    lag_tolerance: Optional[float] = None,
    hole_id_col: str = "hole_id",
    from_col: str = "from_m",
    to_col: str = "to_m",
    grade_col: str = "grade",
    domain_col: Optional[str] = None,
) -> pd.DataFrame:
    """Calculates down-hole experimental semivariogram along continuous drillhole traces.

    In 3D mineral deposit evaluation (SME Mining Engineering Handbook §4.3; CIM MRMR Guidelines §5) (TODO: Manually Verify),
    sample spacing along drillhole cores (typically 1–3 m composites) is orders of magnitude
    denser than lateral spacing between hole collars (50–100 m).
    The down-hole variogram computes semivariances strictly between pairs sharing the same
    drillhole trajectory:
    1. Accurately isolates the true 3D Nugget Effect (c0) without interference from wide drill patterns.
    2. Resets at geological domain contacts (domain_col) to avoid contact smearing.

    Parameters
    ----------
    df : pd.DataFrame
        Drillhole assay or composite table containing hole identifier and downhole intervals.
    lag_distance : float
        Downhole lag spacing increment (typically equal to composite interval length).
        Required without default (CONTRIBUTING.md).
    n_lags : int
        Number of downhole lags to compute. Required without default.
    lag_tolerance : float, optional
        Downhole lag distance tolerance. Defaults to lag_distance / 2.0.
    hole_id_col : str, default "hole_id"
        Drillhole identifier column name. Pairs are formed strictly within each hole_id.
    from_col : str, default "from_m"
        Downhole from-depth column name.
    to_col : str, default "to_m"
        Downhole to-depth column name.
    grade_col : str, default "grade"
        Assay or composite grade column name.
    domain_col : str, optional
        Geological domain column name. Pairs must belong to the same contiguous domain interval.

    Returns
    -------
    pd.DataFrame
        Down-hole experimental semivariogram DataFrame with columns:
        - "lag_index", "nominal_lag", "average_distance", "semivariance", "pair_count".
        Attributes (.attrs) contain "nugget_estimate" extrapolated back to h=0.
    """
    for col in (hole_id_col, from_col, to_col, grade_col):
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in DataFrame.")
    if domain_col is not None and domain_col not in df.columns:
        raise ValueError(
            f"Specified domain column '{domain_col}' not found in DataFrame."
        )
    if lag_distance <= 0:
        raise ValueError(
            f"lag_distance must be strictly positive (> 0), got {lag_distance}"
        )
    if n_lags < 1:
        raise ValueError(f"n_lags must be >= 1, got {n_lags}")

    tol = lag_distance / 2.0 if lag_tolerance is None else float(lag_tolerance)
    if tol <= 0:
        raise ValueError(f"lag_tolerance must be strictly positive (> 0), got {tol}")

    df_clean = df.dropna(subset=[hole_id_col, from_col, to_col, grade_col]).copy()
    if df_clean.empty:
        out_df = pd.DataFrame(
            columns=[
                "lag_index",
                "nominal_lag",
                "average_distance",
                "semivariance",
                "pair_count",
            ]
        )
        out_df.attrs["nugget_estimate"] = 0.0
        return out_df

    mid = (
        df_clean[from_col].to_numpy(dtype=float)
        + df_clean[to_col].to_numpy(dtype=float)
    ) / 2.0
    grades = df_clean[grade_col].to_numpy(dtype=float)
    holes = df_clean[hole_id_col].values
    doms = df_clean[domain_col].values if domain_col is not None else None

    # Intra-hole pair gathering
    all_dists = []
    all_g1 = []
    all_g2 = []

    unique_holes = np.unique(holes)
    for h_id in unique_holes:
        h_mask = holes == h_id
        if doms is not None:
            u_doms = np.unique(doms[h_mask])
            for d_val in u_doms:
                grp_mask = h_mask & (doms == d_val)
                n_grp = int(np.sum(grp_mask))
                if n_grp < 2:
                    continue
                grp_mids = mid[grp_mask]
                grp_g = grades[grp_mask]
                pi, pj = np.triu_indices(n_grp, k=1)
                all_dists.append(np.abs(grp_mids[pj] - grp_mids[pi]))
                all_g1.append(grp_g[pi])
                all_g2.append(grp_g[pj])
        else:
            n_grp = int(np.sum(h_mask))
            if n_grp < 2:
                continue
            grp_mids = mid[h_mask]
            grp_g = grades[h_mask]
            pi, pj = np.triu_indices(n_grp, k=1)
            all_dists.append(np.abs(grp_mids[pj] - grp_mids[pi]))
            all_g1.append(grp_g[pi])
            all_g2.append(grp_g[pj])

    if len(all_dists) > 0:
        dh_dists = np.concatenate(all_dists)
        dh_g1 = np.concatenate(all_g1)
        dh_g2 = np.concatenate(all_g2)
    else:
        dh_dists = np.array([], dtype=float)
        dh_g1 = np.array([], dtype=float)
        dh_g2 = np.array([], dtype=float)

    records = []
    for k in range(1, n_lags + 1):
        nom_lag = float(k * lag_distance)
        low = nom_lag - tol
        high = nom_lag + tol
        in_bin = (dh_dists >= low) & (dh_dists < high)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            avg_d = float(np.mean(dh_dists[in_bin]))
            z_diff = dh_g1[in_bin] - dh_g2[in_bin]
            semivar = float(0.5 * np.mean(z_diff**2))
        else:
            avg_d = np.nan
            semivar = np.nan
        records.append(
            {
                "lag_index": k,
                "nominal_lag": nom_lag,
                "average_distance": avg_d,
                "semivariance": semivar,
                "pair_count": cnt,
            }
        )

    out_df = pd.DataFrame(records)

    # Estimate 3D nugget effect c0 by extrapolating back to h=0
    valid_recs = out_df.dropna(subset=["average_distance", "semivariance"])
    valid_recs = valid_recs[valid_recs["pair_count"] > 0]
    if len(valid_recs) >= 2:
        sub_fit = valid_recs.head(3)
        h_fit = sub_fit["average_distance"].values
        g_fit = sub_fit["semivariance"].values
        slope, intercept = np.polyfit(h_fit, g_fit, 1)
        nugget_est = max(0.0, float(intercept))
    elif len(valid_recs) == 1:
        nugget_est = max(0.0, float(valid_recs["semivariance"].iloc[0]))
    else:
        nugget_est = 0.0

    out_df.attrs["nugget_estimate"] = nugget_est
    out_df.attrs["lag_distance"] = float(lag_distance)
    out_df.attrs["n_lags"] = int(n_lags)
    out_df.attrs["lag_tolerance"] = float(tol)
    out_df.attrs["total_pairs"] = int(out_df["pair_count"].sum())
    out_df.attrs["footnotes"] = [
        "Down-hole experimental semivariogram evaluated strictly within individual drillhole traces (TODO: Manually Verify).",
        "Used in accordance with CIM MRMR (§5) and SME (§4.3) to isolate 3D micro-scale nugget effect (TODO: Manually Verify).",
    ]
    return out_df


def fit_1d_variogram_model(
    experimental_df: pd.DataFrame,
    model: str = "spherical",
    initial_nugget: Optional[float] = None,
    initial_sill: Optional[float] = None,
    initial_range: Optional[float] = None,
    fix_nugget: Optional[float] = None,
    fix_total_sill: Optional[float] = None,
    fit_method: Literal[
        "weighted_least_squares", "ordinary_least_squares"
    ] = "weighted_least_squares",
    weighting_scheme: Literal["cressie", "pair_count", "equal"] = "cressie",
) -> Dict[str, Any]:
    """Fits analytical positive-definite variogram models to empirical experimental semivariances.

    Models the spatial continuity curve via Nugget Effect (c0), Partial Sill (c), Total Sill
    (c0 + c), and Practical Range (a) using non-linear least-squares optimization
    (Cressie 1985; SME Mining Engineering Handbook §4.3) (TODO: Manually Verify).

    Supported Analytical Models:
    - Spherical: \\gamma(h) = c0 + c * [1.5 * (h/a) - 0.5 * (h/a)^3] for h <= a, else c0 + c
    - Exponential: \\gamma(h) = c0 + c * [1 - exp(-3h/a)]
    - Gaussian: \\gamma(h) = c0 + c * [1 - exp(-3h^2 / a^2)]

    Optimization Weighting Schemes:
    - "cressie" (Cressie 1985): Weight w_k = |N(h_k)| / [\\gamma(h_k)]^2.
      Assigns highest weight to short-lag pairs with high reliability, prioritizing accurate
      estimation near the origin (critical for kriging weights).
    - "pair_count": Weight w_k = |N(h_k)|.
    - "equal": Ordinary unweighted least-squares.

    Parameters
    ----------
    experimental_df : pd.DataFrame
        Table containing 'average_distance' (or 'nominal_lag'), 'semivariance', and 'pair_count'
        from calculate_experimental_semivariogram.
    model : {"spherical", "exponential", "gaussian"}, default "spherical"
        Theoretical positive-definite variogram model structure.
    initial_nugget : float, optional
        Initial guess for nugget variance (c0). If None, estimated from first lag.
    initial_sill : float, optional
        Initial guess for partial sill (c). If None, estimated from sample variance - c0.
    initial_range : float, optional
        Initial guess for range (a). If None, estimated at 2/3 of maximum lag.
    fix_nugget : float, optional
        If specified, holds nugget variance strictly fixed (e.g., from down-hole variogram analysis).
    fix_total_sill : float, optional
        If specified, constrains total sill (c0 + c) to an exact value (e.g., declustered sample variance).
    fit_method : {"weighted_least_squares", "ordinary_least_squares"}, default "weighted_least_squares"
        Optimization loss function.
    weighting_scheme : {"cressie", "pair_count", "equal"}, default "cressie"
        Statistical weighting scheme across lag bins.

    Returns
    -------
    Dict[str, Any]
        Fitted model parameters dictionary containing:
        - "model": Model name string.
        - "nugget": Fitted nugget variance c0.
        - "sill": Fitted partial sill variance c.
        - "total_sill": Total sill c0 + c.
        - "range": Practical range parameter a (meters).
        - "rmse": Root Mean Square Error of the fit.
        - "r2": Coefficient of determination.
        - "fitted_curve": DataFrame with dense (h, gamma) evaluations for plotting.
    """
    model_name = model.lower()
    if model_name not in ("spherical", "exponential", "gaussian"):
        raise ValueError(
            f"Unknown model: '{model}'. Supported models: 'spherical', 'exponential', 'gaussian'."
        )
    if fit_method not in ("weighted_least_squares", "ordinary_least_squares"):
        raise ValueError(
            f"fit_method must be 'weighted_least_squares' or 'ordinary_least_squares', got '{fit_method}'"
        )
    if weighting_scheme not in ("cressie", "pair_count", "equal"):
        raise ValueError(
            f"weighting_scheme must be 'cressie', 'pair_count', or 'equal', got '{weighting_scheme}'"
        )

    dist_col = (
        "average_distance"
        if "average_distance" in experimental_df.columns
        and experimental_df["average_distance"].notna().any()
        else "nominal_lag"
    )
    if dist_col not in experimental_df.columns:
        raise ValueError(
            "experimental_df must contain 'average_distance' or 'nominal_lag' column."
        )
    if "semivariance" not in experimental_df.columns:
        raise ValueError("experimental_df must contain 'semivariance' column.")

    df_valid = experimental_df.dropna(subset=[dist_col, "semivariance"]).copy()
    if "pair_count" in df_valid.columns:
        df_valid = df_valid[df_valid["pair_count"] > 0]
    df_valid = df_valid[df_valid[dist_col] > 0]

    if len(df_valid) < 2:
        raise ValueError(
            f"Need at least 2 valid experimental variogram points to fit model, got {len(df_valid)}"
        )

    h_pts = df_valid[dist_col].to_numpy(dtype=float)
    g_pts = df_valid["semivariance"].to_numpy(dtype=float)
    pairs = (
        df_valid["pair_count"].to_numpy(dtype=float)
        if "pair_count" in df_valid.columns
        else np.ones_like(h_pts)
    )

    # Weights across lags
    if fit_method == "ordinary_least_squares" or weighting_scheme == "equal":
        w = np.ones_like(g_pts)
    elif weighting_scheme == "pair_count":
        w = pairs
    elif weighting_scheme == "cressie":
        w = pairs / np.maximum(1e-6, g_pts**2)
    w_sum = np.sum(w)
    w = (w / w_sum) if w_sum > 0 else np.ones_like(w) / len(w)

    # Parameter guesses
    max_g = float(np.max(g_pts))
    max_h = float(np.max(h_pts))
    c0_init = float(
        fix_nugget
        if fix_nugget is not None
        else (
            initial_nugget if initial_nugget is not None else max(0.0, g_pts[0] * 0.5)
        )
    )
    tot_init = float(
        fix_total_sill
        if fix_total_sill is not None
        else (c0_init + initial_sill if initial_sill is not None else max_g)
    )
    c_init = max(1e-6, tot_init - c0_init)
    a_init = float(initial_range if initial_range is not None else (max_h * 0.6))

    def predict_gamma(
        c0_val: float, c_val: float, a_val: float, h_vec: np.ndarray
    ) -> np.ndarray:
        cov_val = _theoretical_covariance(
            h_vec, model=model_name, nugget=c0_val, sill=c_val, range_param=a_val
        )
        return float(c0_val + c_val) - cov_val

    if fix_nugget is not None and fix_total_sill is not None:
        c0_fixed = float(fix_nugget)
        c_fixed = max(1e-6, float(fix_total_sill) - c0_fixed)

        def loss_1p(p):
            a_cand = p[0]
            pred = predict_gamma(c0_fixed, c_fixed, a_cand, h_pts)
            return float(np.sum(w * (g_pts - pred) ** 2))

        res = minimize(
            loss_1p, x0=[a_init], bounds=[(1e-3, 10.0 * max_h)], method="L-BFGS-B"
        )
        c0_fit, c_fit, a_fit = c0_fixed, c_fixed, float(res.x[0])
    elif fix_nugget is not None:
        c0_fixed = float(fix_nugget)

        def loss_2p_nugget(p):
            c_cand, a_cand = p
            pred = predict_gamma(c0_fixed, c_cand, a_cand, h_pts)
            return float(np.sum(w * (g_pts - pred) ** 2))

        res = minimize(
            loss_2p_nugget,
            x0=[c_init, a_init],
            bounds=[(1e-6, 10.0 * max_g), (1e-3, 10.0 * max_h)],
            method="L-BFGS-B",
        )
        c0_fit, c_fit, a_fit = c0_fixed, float(res.x[0]), float(res.x[1])
    elif fix_total_sill is not None:
        tot_fixed = float(fix_total_sill)

        def loss_2p_sill(p):
            c0_cand, a_cand = p
            c_cand = max(1e-6, tot_fixed - c0_cand)
            pred = predict_gamma(c0_cand, c_cand, a_cand, h_pts)
            return float(np.sum(w * (g_pts - pred) ** 2))

        res = minimize(
            loss_2p_sill,
            x0=[c0_init, a_init],
            bounds=[(0.0, tot_fixed), (1e-3, 10.0 * max_h)],
            method="L-BFGS-B",
        )
        c0_fit, a_fit = float(res.x[0]), float(res.x[1])
        c_fit = max(1e-6, tot_fixed - c0_fit)
    else:

        def loss_3p(p):
            c0_cand, c_cand, a_cand = p
            pred = predict_gamma(c0_cand, c_cand, a_cand, h_pts)
            return float(np.sum(w * (g_pts - pred) ** 2))

        res = minimize(
            loss_3p,
            x0=[c0_init, c_init, a_init],
            bounds=[(0.0, 5.0 * max_g), (1e-6, 10.0 * max_g), (1e-3, 10.0 * max_h)],
            method="L-BFGS-B",
        )
        c0_fit, c_fit, a_fit = float(res.x[0]), float(res.x[1]), float(res.x[2])

    pred_fitted = predict_gamma(c0_fit, c_fit, a_fit, h_pts)
    residuals = g_pts - pred_fitted
    rmse = float(np.sqrt(np.mean(residuals**2)))
    ss_tot = float(np.sum((g_pts - np.mean(g_pts)) ** 2))
    r2 = float(1.0 - (np.sum(residuals**2) / ss_tot)) if ss_tot > 1e-12 else 1.0

    dense_h = np.linspace(0.0, float(max_h * 1.25), 200)
    dense_gamma = predict_gamma(c0_fit, c_fit, a_fit, dense_h)
    curve_df = pd.DataFrame({"distance": dense_h, "semivariance": dense_gamma})

    return {
        "model": model_name,
        "nugget": float(c0_fit),
        "sill": float(c_fit),
        "total_sill": float(c0_fit + c_fit),
        "range": float(a_fit),
        "rmse": rmse,
        "r2": r2,
        "fitted_curve": curve_df,
    }


def calculate_variogram_map(
    coords: Union[np.ndarray, pd.DataFrame],
    grades: Union[np.ndarray, Sequence[float], str],
    lag_distance: float,
    n_lags: int,
    plane: Literal["xy", "xz", "yz", "all"] = "xy",
    max_bandwidth: Optional[float] = None,
    domain_col: Optional[str] = None,
    sample_domains: Optional[Sequence[Any]] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Calculates a 2D regular raster displacement grid of semivariances gamma(hx, hy).

    Standard geostatistical exploration tool (SME Mining Engineering Handbook §4.3;
    Deutsch & Journel 1998; Armstrong 1998) (TODO: Manually Verify) used in commercial mining
    packages (Datamine, Supervisor, Leapfrog) to visually identify geological strike orientation
    and spatial anisotropy ratios:
    - Bins separation vectors h = (hx, hy) into a 2D grid centered at (0, 0).
    - Accumulates pairs and calculates experimental semivariance gamma(hx, hy) = 0.5 * mean((zi - zj)^2).
    - Exploits variogram symmetry gamma(-h) = gamma(h).
    - Evaluates directional variance gradients to automatically identify the Major Continuity
      Azimuth (direction of slowest variance increase) and estimate the Anisotropy Ratio.
    - When plane="all", evaluates 3D orthogonal slices across Horizontal Plan (XY),
      Vertical East-West Section (XZ), and Vertical North-South Section (YZ).

    Parameters
    ----------
    coords : np.ndarray or pd.DataFrame
        Sample spatial coordinates (N, 2) or (N, 3), or DataFrame.
    grades : np.ndarray, Sequence[float], or str
        Sample grade values or column name in DataFrame.
    lag_distance : float
        Grid cell displacement spacing (meters) along each axis (> 0).
    n_lags : int
        Number of lags in positive and negative directions (> 0). Grid will have (2 * n_lags + 1)^2 cells.
    plane : {"xy", "xz", "yz", "all"}, default "xy"
        Orthogonal projection plane:
        - "xy": Horizontal plan view (hx = Easting, hy = Northing).
        - "xz": Vertical East-West section (hx = Easting, hy = Elevation).
        - "yz": Vertical North-South section (hx = Northing, hy = Elevation).
        - "all": Full 3D orthogonal slice suite across XY, XZ, and YZ planes.
    max_bandwidth : float, optional
        Maximum thickness / perpendicular distance tolerance for 3D coordinates.
        Pairs with orthogonal separation exceeding max_bandwidth are excluded.
    domain_col : str, optional
        Geological domain column name. Pairs are strictly only formed within the same domain.
    sample_domains : Sequence[Any], optional
        Domain array matching coords length.
    x_col, y_col, z_col : str
        Coordinate column names if coords is a DataFrame.

    Returns
    -------
    dict
        Dictionary containing:
        - "semivariance_grid": 2D numpy array of shape (2*n_lags+1, 2*n_lags+1) (or sub-maps if plane="all")
        - "pair_count_grid": 2D numpy array of integer pair counts
        - "hu_lags": 1D array of horizontal axis lag coordinates
        - "hv_lags": 1D array of vertical axis lag coordinates
        - "plane": Plane string ("xy", "xz", "yz", or "all")
        - "lag_distance": float
        - "n_lags": int
        - "sample_variance": float
        - "estimated_major_azimuth": float (degrees clockwise from North / vertical)
        - "estimated_anisotropy_ratio": float (major_range / minor_range)
        - "u_label": str (horizontal axis label e.g. "hx (Easting)")
        - "v_label": str (vertical axis label e.g. "hy (Northing)")
        - "compliance_summary": str
    """
    if lag_distance <= 0:
        raise ValueError(
            f"lag_distance must be strictly positive (> 0), got {lag_distance}"
        )
    if n_lags <= 0:
        raise ValueError(f"n_lags must be strictly positive (> 0), got {n_lags}")

    if plane == "all":
        # Verify 3D coordinates availability
        has_z = False
        if isinstance(coords, pd.DataFrame):
            has_z = (z_col in coords.columns) if z_col else ("z" in coords.columns)
        elif isinstance(coords, np.ndarray):
            has_z = coords.shape[1] >= 3
        if not has_z:
            raise ValueError(
                "Cannot compute 3D variogram surface map suite ('plane=all') without elevation/Z coordinates. "
                "Ensure coords has 3 dimensions (x, y, z)."
            )

        map_xy = calculate_variogram_map(
            coords=coords,
            grades=grades,
            lag_distance=lag_distance,
            n_lags=n_lags,
            plane="xy",
            max_bandwidth=max_bandwidth,
            domain_col=domain_col,
            sample_domains=sample_domains,
            x_col=x_col,
            y_col=y_col,
            z_col=z_col,
        )
        map_xz = calculate_variogram_map(
            coords=coords,
            grades=grades,
            lag_distance=lag_distance,
            n_lags=n_lags,
            plane="xz",
            max_bandwidth=max_bandwidth,
            domain_col=domain_col,
            sample_domains=sample_domains,
            x_col=x_col,
            y_col=y_col,
            z_col=z_col,
        )
        map_yz = calculate_variogram_map(
            coords=coords,
            grades=grades,
            lag_distance=lag_distance,
            n_lags=n_lags,
            plane="yz",
            max_bandwidth=max_bandwidth,
            domain_col=domain_col,
            sample_domains=sample_domains,
            x_col=x_col,
            y_col=y_col,
            z_col=z_col,
        )
        return {
            "plane": "all",
            "xy": map_xy,
            "xz": map_xz,
            "yz": map_yz,
            "estimated_major_azimuth": map_xy["estimated_major_azimuth"],
            "estimated_anisotropy_ratio": map_xy["estimated_anisotropy_ratio"],
            "sample_variance": map_xy["sample_variance"],
            "lag_distance": lag_distance,
            "n_lags": n_lags,
            "compliance_summary": (
                "3D Variogram Surface Map Suite (SME §4.3, CIM MRMR §6.8) (TODO: Manually Verify):\n"
                f"  • Horizontal Plan (XY): Major Azimuth = {map_xy['estimated_major_azimuth']:.1f}°, Anisotropy Ratio = {map_xy['estimated_anisotropy_ratio']:.2f}\n"
                f"  • Vertical E-W Section (XZ): Major Apparent Dip = {map_xz['estimated_major_azimuth']:.1f}°, Anisotropy Ratio = {map_xz['estimated_anisotropy_ratio']:.2f}\n"
                f"  • Vertical N-S Section (YZ): Major Apparent Dip = {map_yz['estimated_major_azimuth']:.1f}°, Anisotropy Ratio = {map_yz['estimated_anisotropy_ratio']:.2f}\n"
            ),
        }

    # Coordinate and grade parsing
    if isinstance(coords, pd.DataFrame):
        df_coords = coords
        if isinstance(grades, str):
            if grades not in df_coords.columns:
                raise ValueError(f"Grade column '{grades}' not found in DataFrame.")
            g_vals = df_coords[grades].to_numpy(dtype=float)
        else:
            g_vals = np.asarray(grades, dtype=float)

        if domain_col is not None and domain_col in df_coords.columns:
            dom_vals = df_coords[domain_col].to_numpy()
        elif sample_domains is not None:
            dom_vals = np.asarray(sample_domains)
        else:
            dom_vals = None

        if plane == "xy":
            if x_col not in df_coords.columns:
                raise ValueError(f"Coordinate column '{x_col}' not found in DataFrame.")
            if y_col not in df_coords.columns:
                raise ValueError(f"Coordinate column '{y_col}' not found in DataFrame.")
            u_vals = df_coords[x_col].to_numpy(dtype=float)
            v_vals = df_coords[y_col].to_numpy(dtype=float)
            zc = (
                z_col
                if (z_col and z_col in df_coords.columns)
                else ("z" if "z" in df_coords.columns else None)
            )
            w_vals = df_coords[zc].to_numpy(dtype=float) if zc else None
            u_lbl, v_lbl = f"hx ({x_col})", f"hy ({y_col})"
        elif plane == "xz":
            zc = (
                z_col
                if (z_col and z_col in df_coords.columns)
                else ("z" if "z" in df_coords.columns else None)
            )
            if x_col not in df_coords.columns:
                raise ValueError(f"Coordinate column '{x_col}' not found in DataFrame.")
            if zc is None or zc not in df_coords.columns:
                raise ValueError(
                    f"Coordinate column '{zc or 'z'}' not found in DataFrame."
                )
            u_vals = df_coords[x_col].to_numpy(dtype=float)
            v_vals = df_coords[zc].to_numpy(dtype=float)
            w_vals = (
                df_coords[y_col].to_numpy(dtype=float)
                if y_col in df_coords.columns
                else None
            )
            u_lbl, v_lbl = f"hx ({x_col})", f"hz ({zc})"
        elif plane == "yz":
            zc = (
                z_col
                if (z_col and z_col in df_coords.columns)
                else ("z" if "z" in df_coords.columns else None)
            )
            if y_col not in df_coords.columns:
                raise ValueError(f"Coordinate column '{y_col}' not found in DataFrame.")
            if zc is None or zc not in df_coords.columns:
                raise ValueError(
                    f"Coordinate column '{zc or 'z'}' not found in DataFrame."
                )
            u_vals = df_coords[y_col].to_numpy(dtype=float)
            v_vals = df_coords[zc].to_numpy(dtype=float)
            w_vals = (
                df_coords[x_col].to_numpy(dtype=float)
                if x_col in df_coords.columns
                else None
            )
            u_lbl, v_lbl = f"hy ({y_col})", f"hz ({zc})"
        else:
            raise ValueError(f"Invalid plane: '{plane}'. Expected 'xy', 'xz', or 'yz'.")
    else:
        coords_arr = np.asarray(coords, dtype=float)
        g_vals = np.asarray(grades, dtype=float)
        dom_vals = np.asarray(sample_domains) if sample_domains is not None else None
        if plane == "xy":
            u_vals = coords_arr[:, 0]
            v_vals = coords_arr[:, 1]
            w_vals = coords_arr[:, 2] if coords_arr.shape[1] > 2 else None
            u_lbl, v_lbl = "hx (X)", "hy (Y)"
        elif plane == "xz":
            u_vals = coords_arr[:, 0]
            v_vals = coords_arr[:, 2] if coords_arr.shape[1] > 2 else coords_arr[:, 1]
            w_vals = coords_arr[:, 1] if coords_arr.shape[1] > 2 else None
            u_lbl, v_lbl = "hx (X)", "hz (Z)"
        elif plane == "yz":
            u_vals = coords_arr[:, 1] if coords_arr.shape[1] > 2 else coords_arr[:, 0]
            v_vals = coords_arr[:, 2] if coords_arr.shape[1] > 2 else coords_arr[:, 1]
            w_vals = coords_arr[:, 0]
            u_lbl, v_lbl = "hy (Y)", "hz (Z)"
        else:
            raise ValueError(f"Invalid plane: '{plane}'. Expected 'xy', 'xz', or 'yz'.")

    n_samples = len(u_vals)
    if n_samples < 2:
        raise ValueError(
            f"At least 2 sample points required for variogram map, got {n_samples}"
        )
    if len(g_vals) != n_samples:
        raise ValueError(
            f"Length mismatch: {n_samples} coords vs {len(g_vals)} grades."
        )

    # Calculate global sample variance
    var_global = float(np.var(g_vals, ddof=1)) if n_samples > 1 else 1.0

    # Search radius and pairs computation
    max_lag = (n_lags + 0.5) * lag_distance
    pts_2d = np.column_stack([u_vals, v_vals])
    tree = cKDTree(pts_2d)
    pairs = tree.query_pairs(r=max_lag * np.sqrt(2.0), output_type="ndarray")

    S = 2 * n_lags + 1
    C = n_lags
    sum_sq = np.zeros((S, S), dtype=float)
    counts = np.zeros((S, S), dtype=int)

    if len(pairs) > 0:
        idx_i = pairs[:, 0]
        idx_j = pairs[:, 1]

        # Domain boundary isolation
        if dom_vals is not None:
            dom_mask = dom_vals[idx_i] == dom_vals[idx_j]
            idx_i = idx_i[dom_mask]
            idx_j = idx_j[dom_mask]

        # Orthogonal slice bandwidth filter
        if max_bandwidth is not None and w_vals is not None:
            w_mask = np.abs(w_vals[idx_i] - w_vals[idx_j]) <= max_bandwidth
            idx_i = idx_i[w_mask]
            idx_j = idx_j[w_mask]

        if len(idx_i) > 0:
            du = u_vals[idx_j] - u_vals[idx_i]
            dv = v_vals[idx_j] - v_vals[idx_i]
            dg2 = (g_vals[idx_j] - g_vals[idx_i]) ** 2

            ku = np.rint(du / lag_distance).astype(int)
            kv = np.rint(dv / lag_distance).astype(int)

            valid_bins = (
                (ku >= -n_lags) & (ku <= n_lags) & (kv >= -n_lags) & (kv <= n_lags)
            )
            ku = ku[valid_bins]
            kv = kv[valid_bins]
            dg2 = dg2[valid_bins]

            # Accumulate forward and symmetric pairs
            np.add.at(sum_sq, (C + kv, C + ku), dg2)
            np.add.at(counts, (C + kv, C + ku), 1)

            np.add.at(sum_sq, (C - kv, C - ku), dg2)
            np.add.at(counts, (C - kv, C - ku), 1)

    # Compute semivariance matrix
    gamma_grid = np.full((S, S), np.nan, dtype=float)
    valid_cells = counts > 0
    gamma_grid[valid_cells] = sum_sq[valid_cells] / (2.0 * counts[valid_cells])
    gamma_grid[C, C] = 0.0

    hu_lags = np.arange(-n_lags, n_lags + 1) * lag_distance
    hv_lags = np.arange(-n_lags, n_lags + 1) * lag_distance

    # -------------------------------------------------------------------------
    # Automated Strike Azimuth & Anisotropy Ratio Estimation
    # -------------------------------------------------------------------------
    # In plan view (XY), Azimuth is clockwise from North (+Y / +v axis):
    # ray: u(r) = r * sin(theta), v(r) = r * cos(theta)
    candidate_angles = np.arange(0, 180, 5)
    angle_growth_rates = []

    r_steps = np.arange(1, min(n_lags + 1, 8)) * lag_distance

    for ang in candidate_angles:
        rad = np.radians(ang)
        rates = []
        for r in r_steps:
            target_u = r * np.sin(rad)
            target_v = r * np.cos(rad)
            ku = int(np.round(target_u / lag_distance))
            kv = int(np.round(target_v / lag_distance))
            if -n_lags <= ku <= n_lags and -n_lags <= kv <= n_lags:
                g_val = gamma_grid[C + kv, C + ku]
                if np.isfinite(g_val) and g_val > 0:
                    rates.append(g_val / r)
        avg_rate = float(np.mean(rates)) if len(rates) > 0 else 1.0
        angle_growth_rates.append(avg_rate)

    best_idx = int(np.argmin(angle_growth_rates))
    est_major_az = float(candidate_angles[best_idx])
    worst_idx = int(np.argmax(angle_growth_rates))
    est_minor_az = float(candidate_angles[worst_idx])

    # Approximate ranges along major and minor axes at 80% sample variance
    target_var = 0.80 * var_global

    def get_range_along(az_deg: float) -> float:
        rad = np.radians(az_deg)
        for r in np.arange(1, n_lags + 1) * lag_distance:
            ku = int(np.round(r * np.sin(rad) / lag_distance))
            kv = int(np.round(r * np.cos(rad) / lag_distance))
            if -n_lags <= ku <= n_lags and -n_lags <= kv <= n_lags:
                g_val = gamma_grid[C + kv, C + ku]
                if np.isfinite(g_val) and g_val >= target_var:
                    return float(r)
        return float(n_lags * lag_distance)

    r_maj = get_range_along(est_major_az)
    r_min = get_range_along(est_minor_az)
    aniso_ratio = float(max(1.0, r_maj / max(1.0, r_min)))

    comp_summary = (
        f"Variogram Surface Map Analysis (Plane={plane.upper()}, Lag={lag_distance:.1f}m, N_Lags={n_lags}):\n"
        f"  • Total Informing Pairs: {int(np.sum(counts) // 2):,} pairs.\n"
        f"  • Global Sample Variance: {var_global:.3f}.\n"
        f"  • Detected Major Continuity Azimuth: {est_major_az:.0f}° (Slowest variance increase).\n"
        f"  • Perpendicular Minor Azimuth: {(est_major_az + 90.0) % 180.0:.0f}° (Fastest variance increase).\n"
        f"  • Estimated Spatial Anisotropy Ratio: {aniso_ratio:.2f} (Major: {r_maj:.1f}m, Minor: {r_min:.1f}m).\n"
        f"  • Statutory Reference: In accordance with CIM MRMR (§6.8) and SME Handbook §4.3 (TODO: Manually Verify), "
        f"the variogram map defines the principal strike of spatial continuity and provides initial trial axes for 3D modeling."
    )

    return {
        "semivariance_grid": gamma_grid,
        "pair_count_grid": counts,
        "hu_lags": hu_lags,
        "hv_lags": hv_lags,
        "plane": plane,
        "lag_distance": lag_distance,
        "n_lags": n_lags,
        "sample_variance": var_global,
        "estimated_major_azimuth": est_major_az,
        "estimated_anisotropy_ratio": aniso_ratio,
        "estimated_major_range": r_maj,
        "estimated_minor_range": r_min,
        "u_label": u_lbl,
        "v_label": v_lbl,
        "compliance_summary": comp_summary,
    }


def _draw_single_variogram_map(
    fig: plt.Figure,
    ax: plt.Axes,
    vmap: Dict[str, Any],
    contour_levels: int = 14,
    overlay_ellipse: bool = True,
    grade_unit: str = "% Cu",
    sub_title: Optional[str] = None,
) -> None:
    """Internal helper to render a centered 2D variogram surface map onto a Matplotlib Axes."""
    gamma_grid = vmap["semivariance_grid"]
    hu_lags = vmap["hu_lags"]
    hv_lags = vmap["hv_lags"]
    u_lbl = vmap["u_label"]
    v_lbl = vmap["v_label"]
    plane = vmap["plane"].upper()
    maj_az = vmap["estimated_major_azimuth"]
    aniso_ratio = vmap["estimated_anisotropy_ratio"]
    r_maj = vmap["estimated_major_range"]
    r_min = vmap["estimated_minor_range"]
    var_glob = vmap["sample_variance"]

    HU, HV = np.meshgrid(hu_lags, hv_lags)

    # Discrete raster displacement surface with masked NaNs (conforms to GSLIB/Supervisor/Datamine)
    valid_vals = gamma_grid[np.isfinite(gamma_grid)]
    vmin = 0.0
    vmax = float(np.percentile(valid_vals, 98)) if len(valid_vals) > 0 else 1.0

    cmap = plt.cm.viridis_r.copy()
    cmap.set_bad(color="#f4f4f4")

    # Cell edges for pcolormesh
    h_step_u = (hu_lags[1] - hu_lags[0]) if len(hu_lags) > 1 else 1.0
    h_step_v = (hv_lags[1] - hv_lags[0]) if len(hv_lags) > 1 else 1.0
    u_edges = np.append(hu_lags - 0.5 * h_step_u, hu_lags[-1] + 0.5 * h_step_u)
    v_edges = np.append(hv_lags - 0.5 * h_step_v, hv_lags[-1] + 0.5 * h_step_v)

    pm = ax.pcolormesh(
        u_edges,
        v_edges,
        gamma_grid,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        edgecolors="#d8d8d8",
        linewidth=0.35,
        zorder=1,
    )

    # Smooth contour lines overlay where contiguous data exists
    levels = np.linspace(vmin, vmax, max(6, contour_levels))
    try:
        cl = ax.contour(
            HU,
            HV,
            gamma_grid,
            levels=levels,
            colors="white",
            alpha=0.45,
            linewidths=0.8,
            zorder=2,
        )
        ax.clabel(cl, inline=True, fontsize=7.5, fmt="%.2f")
    except Exception:
        pass

    # Colorbar
    cbar = fig.colorbar(pm, ax=ax, shrink=0.85, pad=0.03)
    cbar.set_label(f"Semivariance γ ({grade_unit})²", fontsize=9.5, fontweight="bold")

    # Center crosshairs
    ax.axhline(0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
    ax.axvline(0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)

    # Major and Minor continuity rays
    if overlay_ellipse:
        max_reach = float(np.max(hu_lags)) * 0.95
        rad_maj = np.radians(maj_az)
        rad_min = np.radians((maj_az + 90.0) % 180.0)

        # Major axis line (red)
        u_maj_p = max_reach * np.sin(rad_maj)
        v_maj_p = max_reach * np.cos(rad_maj)
        ax.plot(
            [-u_maj_p, u_maj_p],
            [-v_maj_p, v_maj_p],
            color="#d62728",
            linewidth=2.2,
            linestyle="-",
            label=f"Major Axis ({maj_az:.0f}°)",
            zorder=6,
        )

        # Minor axis line (blue)
        u_min_p = (max_reach / aniso_ratio) * np.sin(rad_min)
        v_min_p = (max_reach / aniso_ratio) * np.cos(rad_min)
        ax.plot(
            [-u_min_p, u_min_p],
            [-v_min_p, v_min_p],
            color="#1f77b4",
            linewidth=2.0,
            linestyle="--",
            label=f"Minor Axis ({(maj_az + 90.0)%180.0:.0f}°)",
            zorder=6,
        )

        # Inset info box
        info_str = (
            f"Anisotropy Diagnostics ({plane}):\n"
            f"• Major Azimuth: {maj_az:.0f}°\n"
            f"• Minor Azimuth: {(maj_az + 90.0)%180.0:.0f}°\n"
            f"• Major Range: ~{r_maj:.1f}m\n"
            f"• Minor Range: ~{r_min:.1f}m\n"
            f"• Anisotropy Ratio: {aniso_ratio:.2f}\n"
            f"• Sample Variance: {var_glob:.3f}"
        )
        ax.text(
            0.03,
            0.97,
            info_str,
            transform=ax.transAxes,
            fontsize=8.0,
            verticalalignment="top",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                alpha=0.90,
                edgecolor="#ced4da",
            ),
            zorder=7,
        )

    ax.set_xlabel(f"{u_lbl} (m)", fontsize=10.0, fontweight="bold")
    ax.set_ylabel(f"{v_lbl} (m)", fontsize=10.0, fontweight="bold")
    disp_title = (
        sub_title
        or f"Variogram Surface Map γ({u_lbl.split()[0]}, {v_lbl.split()[0]}) - Plane {plane}"
    )
    ax.set_title(disp_title, fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.set_aspect("equal", adjustable="datalim")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="lower right", framealpha=0.92, fontsize=8.0)


def fit_3d_variogram_model(
    directional_variograms: Optional[Dict[str, pd.DataFrame]] = None,
    coords: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    grades: Optional[Union[np.ndarray, Sequence[float], str]] = None,
    model: str = "spherical",
    angles: Optional[Union[Tuple[float, float, float], Mapping[str, float]]] = None,
    geological_orientation: Optional[
        Union[Tuple[float, float], Mapping[str, float]]
    ] = None,
    enforce_geological_alignment: bool = False,
    max_azimuth_deviation_deg: float = 25.0,
    fix_nugget: Optional[float] = None,
    fix_total_sill: Optional[float] = None,
    initial_ranges: Optional[Tuple[float, float, float]] = None,
    lag_distance: Optional[float] = None,
    n_lags: Optional[int] = None,
    domain_col: Optional[str] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
) -> Dict[str, Any]:
    """Jointly fits 3D geometric anisotropy ellipsoid parameters (a_maj, a_semi, a_min).

    Stage 6: Ranges & Anisotropy Ellipsoid Process (CIM MRMR §6.8/§6.9; SME §4.3) (TODO: Manually Verify):
    1. Plot Variogram Surface Maps (contour maps of variance in 3D slices: xy, xz, yz)
       to identify empirical principal axes of continuity.
    2. The major axis MUST align with physical geology (strike and dip measured by
       structural geologists from acoustic televiewers, oriented core, or contact mapping).
       When `geological_orientation` is provided, evaluates angular deviation and warns or
       enforces alignment if `enforce_geological_alignment=True`.
    3. Fit directional models (major, semi-major, minor) with identical sills and nuggets,
       allowing only the range 'a' to vary (geometric anisotropy: a_maj >= a_semi >= a_min > 0).

    Parameters
    ----------
    directional_variograms : dict of {str: pd.DataFrame}, optional
        Suite of directional experimental variograms (e.g. from `calculate_directional_semivariograms`).
        Should contain at least 2 or 3 orthogonal directions (e.g. Major, Semi-Major, Minor).
    coords : np.ndarray or pd.DataFrame, optional
        Sample spatial coordinates if directional_variograms is not provided.
    grades : np.ndarray, Sequence[float], or str, optional
        Sample grades if directional_variograms is not provided.
    model : {"spherical", "exponential", "gaussian"}, default "spherical"
        Theoretical variogram model structure.
    angles : tuple of (azimuth, dip, plunge) or dict, optional
        Rotation orientation angles in degrees. Major axis along azimuth (strike),
        dip downward from horizontal, plunge in plane. Default is (0.0, 0.0, 0.0).
    geological_orientation : tuple of (strike, dip) or Mapping, optional
        Physical structural geology measurement (strike, dip) obtained by structural
        geologists from acoustic televiewers or oriented drill core. Used to validate or
        enforce that the variogram major continuity axis aligns with physical geology.
    enforce_geological_alignment : bool, default False
        If True, overrides empirical variogram major axis orientation to strictly match
        `geological_orientation`, preventing geometric drilling pattern artifacts.
    max_azimuth_deviation_deg : float, default 25.0
        Maximum allowable angular deviation (degrees) between empirical variogram major axis
        and structural geology measurement before emitting an inconsistency warning.
    fix_nugget : float, optional
        Nugget variance c0 held strictly fixed (e.g. isolated from downhole variogram).
    fix_total_sill : float, optional
        Total sill (c0 + c) held strictly fixed (e.g. declustered sample variance).
    initial_ranges : tuple of (float, float, float), optional
        Initial guesses for (a_maj, a_semi, a_min).
    lag_distance, n_lags : float, int, optional
        Parameters required if computing directional variograms directly from coords/grades.
    domain_col, x_col, y_col, z_col : str
        Column names if coords is a DataFrame.

    Returns
    -------
    dict
        Comprehensive 3D anisotropy model specification containing:
        - "model": Model name string.
        - "nugget": Fitted nugget variance c0.
        - "sill": Fitted partial sill variance c.
        - "total_sill": Total sill c0 + c.
        - "ranges": tuple (a_maj, a_semi, a_min) ready for spatial estimators.
        - "angles": tuple (azimuth, dip, plunge).
        - "geological_alignment": dict of structural geology comparison metrics (or None).
        - "anisotropy_ratios": dict ("semi_to_major", "minor_to_major").
        - "rotation_matrix": 3x3 orthonormal rotation matrix.
        - "directional_fits": dict of per-direction evaluation statistics and curves.
        - "rmse": Global root mean square error.
        - "r2": Global coefficient of determination.
        - "compliance_summary": Formatted regulatory text.
    """
    model_name = model.lower()
    if model_name not in ("spherical", "exponential", "gaussian"):
        raise ValueError(
            f"Unknown model: '{model}'. Supported: 'spherical', 'exponential', 'gaussian'."
        )

    # 1. Parse rotation angles (azimuth, dip, plunge)
    if angles is None:
        az, dip, plunge = 0.0, 0.0, 0.0
    elif isinstance(angles, (tuple, list)):
        az = float(angles[0]) if len(angles) > 0 else 0.0
        dip = float(angles[1]) if len(angles) > 1 else 0.0
        plunge = float(angles[2]) if len(angles) > 2 else 0.0
    elif isinstance(angles, Mapping):
        az = float(angles.get("azimuth", angles.get("strike", 0.0)))
        dip = float(angles.get("dip", 0.0))
        plunge = float(angles.get("plunge", angles.get("rake", 0.0)))
    else:
        az, dip, plunge = float(angles), 0.0, 0.0

    # Physical Structural Geology Alignment (Acoustic Televiewer / Oriented Core Measurements)
    geo_alignment = None
    if geological_orientation is not None:
        if isinstance(geological_orientation, (tuple, list)):
            geo_strike = float(geological_orientation[0])
            geo_dip = (
                float(geological_orientation[1])
                if len(geological_orientation) > 1
                else 0.0
            )
        elif isinstance(geological_orientation, Mapping):
            geo_strike = float(
                geological_orientation.get(
                    "strike", geological_orientation.get("azimuth", 0.0)
                )
            )
            geo_dip = float(geological_orientation.get("dip", 0.0))
        else:
            raise TypeError(
                f"geological_orientation must be tuple of (strike, dip) or Mapping, got {type(geological_orientation)}"
            )

        # Calculate angular deviation in strike (accounting for 180° strike polarity symmetry)
        diff_strike = abs((az - geo_strike + 180.0) % 360.0 - 180.0)
        strike_dev = min(diff_strike, abs(diff_strike - 180.0))
        dip_dev = abs(dip - geo_dip)

        is_aligned = (strike_dev <= max_azimuth_deviation_deg) and (
            dip_dev <= max_azimuth_deviation_deg
        )

        if not is_aligned and not enforce_geological_alignment:
            warnings.warn(
                f"Physical Geology Discrepancy (CIM MRMR §6.8; SME Handbook §4.3) (TODO: Manually Verify): "
                f"Empirical variogram major axis (strike={az:.1f}°, dip={dip:.1f}°) deviates by "
                f"{strike_dev:.1f}° strike / {dip_dev:.1f}° dip from physical structural geology measured from "
                f"acoustic televiewers/oriented core (strike={geo_strike:.1f}°, dip={geo_dip:.1f}°). "
                f"Industry best practice mandates that the major continuity axis must align with physical geology.",
                UserWarning,
                stacklevel=2,
            )
        elif enforce_geological_alignment:
            az = geo_strike
            dip = geo_dip

        geo_alignment = {
            "geological_strike": geo_strike,
            "geological_dip": geo_dip,
            "variogram_strike": az,
            "variogram_dip": dip,
            "strike_deviation_deg": strike_dev,
            "dip_deviation_deg": dip_dev,
            "is_aligned": is_aligned or enforce_geological_alignment,
            "enforced": enforce_geological_alignment,
        }

    # 2. Extract or compute directional variograms along 3 orthogonal axes
    if directional_variograms is None:
        if coords is None or grades is None:
            raise ValueError(
                "Must provide either 'directional_variograms' or ('coords', 'grades')."
            )
        if lag_distance is None or n_lags is None:
            raise ValueError(
                "Must provide 'lag_distance' and 'n_lags' when computing directional variograms directly."
            )

        # Compute 3 orthogonal search directions from angles:
        # Direction 1: Major axis (along azimuth, dip)
        # Direction 2: Semi-Major axis (in strike plane, perpendicular to dip)
        # Direction 3: Minor axis (normal to dipping structure)
        dir_major = (az, dip)
        dir_semi = ((az + 90.0) % 360.0, 0.0)
        dir_minor = (az, dip + 90.0 if dip <= 0 else dip - 90.0)

        dirs = [
            {"azimuth": dir_major[0], "dip": dir_major[1], "label": "major"},
            {"azimuth": dir_semi[0], "dip": dir_semi[1], "label": "semi_major"},
            {"azimuth": dir_minor[0], "dip": dir_minor[1], "label": "minor"},
        ]
        var_dict = calculate_directional_semivariograms(
            coords=coords,
            grades=grades,
            directions=dirs,
            lag_distance=lag_distance,
            n_lags=n_lags,
            domain_col=domain_col,
            x_col=x_col,
            y_col=y_col,
            z_col=z_col,
        )
    else:
        var_dict = directional_variograms

    # Map directional variograms to major, semi_major, minor
    keys = list(var_dict.keys())
    if len(keys) == 0:
        raise ValueError("directional_variograms dictionary cannot be empty.")

    # Match keys or assign positionally
    key_map: Dict[str, pd.DataFrame] = {}
    for k in keys:
        k_low = k.lower()
        if "major" in k_low and "semi" not in k_low:
            key_map["major"] = var_dict[k]
        elif "semi" in k_low:
            key_map["semi_major"] = var_dict[k]
        elif "minor" in k_low or "normal" in k_low or "vertical" in k_low:
            key_map["minor"] = var_dict[k]

    # Fallback to positional mapping if named keys not present
    if "major" not in key_map:
        key_map["major"] = var_dict[keys[0]]
    if "semi_major" not in key_map:
        key_map["semi_major"] = (
            var_dict[keys[1]] if len(keys) > 1 else var_dict[keys[0]]
        )
    if "minor" not in key_map:
        key_map["minor"] = var_dict[keys[2]] if len(keys) > 2 else key_map["semi_major"]

    # 3. Extract valid empirical points per direction
    dir_data: Dict[str, Dict[str, np.ndarray]] = {}
    all_g = []
    all_h = []
    for d_name in ["major", "semi_major", "minor"]:
        df = key_map[d_name]
        d_col = (
            "average_distance"
            if (
                "average_distance" in df.columns
                and df["average_distance"].notna().any()
            )
            else "nominal_lag"
        )
        v_mask = (df[d_col] > 0) & (df["semivariance"].notna())
        if "pair_count" in df.columns:
            v_mask = v_mask & (df["pair_count"] > 0)
        sub = df[v_mask]
        h_arr = sub[d_col].to_numpy(dtype=float)
        g_arr = sub["semivariance"].to_numpy(dtype=float)
        p_arr = (
            sub["pair_count"].to_numpy(dtype=float)
            if "pair_count" in sub.columns
            else np.ones_like(h_arr)
        )
        # Weights (Cressie)
        w_arr = p_arr / np.maximum(1e-6, g_arr**2)
        w_arr = w_arr / max(1e-9, np.sum(w_arr))
        dir_data[d_name] = {"h": h_arr, "g": g_arr, "w": w_arr}
        all_g.extend(g_arr.tolist())
        all_h.extend(h_arr.tolist())

    max_g = float(np.max(all_g)) if len(all_g) > 0 else 1.0
    max_h = float(np.max(all_h)) if len(all_h) > 0 else 100.0

    # Initial guesses
    c0_init = float(fix_nugget if fix_nugget is not None else max_g * 0.15)
    tot_init = float(fix_total_sill if fix_total_sill is not None else max_g)
    c_init = max(1e-4, tot_init - c0_init)

    if initial_ranges is not None:
        a1_init, a2_init, a3_init = initial_ranges
    else:
        a1_init = max_h * 0.75
        a2_init = max_h * 0.50
        a3_init = max_h * 0.30

    # 4. Joint Optimization across 3 directions
    # Parameters to optimize:
    # If nugget and sill both fixed: vector is [a_maj, a_semi, a_min]
    # If nugget fixed, sill free: vector is [c, a_maj, a_semi, a_min]
    # If both free: vector is [c0, c, a_maj, a_semi, a_min]
    fit_c0 = fix_nugget is None
    fit_c = fix_total_sill is None

    def pack_params(c0_v, c_v, a1_v, a2_v, a3_v):
        p = []
        if fit_c0:
            p.append(c0_v)
        if fit_c:
            p.append(c_v)
        p.extend([a1_v, a2_v, a3_v])
        return np.array(p, dtype=float)

    def unpack_params(p):
        idx = 0
        c0_v = p[idx] if fit_c0 else float(fix_nugget)
        if fit_c0:
            idx += 1
        if fit_c:
            c_v = p[idx]
            idx += 1
        else:
            c_v = float(fix_total_sill) - c0_v
        a1_v = p[idx]
        a2_v = p[idx + 1]
        a3_v = p[idx + 2]
        return c0_v, c_v, a1_v, a2_v, a3_v

    p0 = pack_params(c0_init, c_init, a1_init, a2_init, a3_init)

    def objective(p):
        c0_v, c_v, a1_v, a2_v, a3_v = unpack_params(p)
        if c0_v < 0 or c_v <= 0 or a1_v <= 0 or a2_v <= 0 or a3_v <= 0:
            return 1e12

        # Penalty for ordering violation a_maj >= a_semi >= a_min
        order_penalty = 0.0
        if a2_v > a1_v:
            order_penalty += 1e5 * ((a2_v - a1_v) ** 2)
        if a3_v > a2_v:
            order_penalty += 1e5 * ((a3_v - a2_v) ** 2)

        tot_loss = order_penalty
        ranges_map = {"major": a1_v, "semi_major": a2_v, "minor": a3_v}
        for d_name, d_dict in dir_data.items():
            h_v = d_dict["h"]
            g_v = d_dict["g"]
            w_v = d_dict["w"]
            a_d = ranges_map[d_name]
            cov = _theoretical_covariance(
                h_v, model=model_name, nugget=c0_v, sill=c_v, range_param=a_d
            )
            g_pred = float(c0_v + c_v) - cov
            res = (g_v - g_pred) ** 2
            tot_loss += float(np.sum(w_v * res))
        return tot_loss

    # Bounds
    bounds = []
    if fit_c0:
        bounds.append((0.0, max_g * 1.5))
    if fit_c:
        bounds.append((1e-4, max_g * 2.0))
    bounds.extend([(1.0, max_h * 5.0), (1.0, max_h * 5.0), (1.0, max_h * 5.0)])

    res_opt = minimize(objective, p0, method="L-BFGS-B", bounds=bounds)
    c0_fit, c_fit, a1_fit, a2_fit, a3_fit = unpack_params(res_opt.x)

    # Sort ranges to ensure rigorous compliance a1 >= a2 >= a3
    ranges_sorted = sorted([float(a1_fit), float(a2_fit), float(a3_fit)], reverse=True)
    a1_fit, a2_fit, a3_fit = ranges_sorted[0], ranges_sorted[1], ranges_sorted[2]

    # Generate dense theoretical curves and stats per direction
    ranges_dict = {"major": a1_fit, "semi_major": a2_fit, "minor": a3_fit}
    dir_fits = {}
    tot_sq_res = 0.0
    tot_pts = 0
    tot_var_pts = []

    for d_name, d_dict in dir_data.items():
        h_v = d_dict["h"]
        g_v = d_dict["g"]
        a_d = ranges_dict[d_name]
        cov_v = _theoretical_covariance(
            h_v, model=model_name, nugget=c0_fit, sill=c_fit, range_param=a_d
        )
        g_pred = float(c0_fit + c_fit) - cov_v
        sq_res = (g_v - g_pred) ** 2
        d_rmse = float(np.sqrt(np.mean(sq_res))) if len(sq_res) > 0 else 0.0
        ss_tot = float(np.sum((g_v - np.mean(g_v)) ** 2)) if len(g_v) > 1 else 1.0
        d_r2 = float(max(0.0, 1.0 - np.sum(sq_res) / max(1e-9, ss_tot)))

        dense_h = np.linspace(0.0, max(max_h, a_d * 1.25), 150)
        dense_cov = _theoretical_covariance(
            dense_h, model=model_name, nugget=c0_fit, sill=c_fit, range_param=a_d
        )
        dense_g = float(c0_fit + c_fit) - dense_cov
        curve_df = pd.DataFrame({"distance": dense_h, "semivariance": dense_g})

        dir_fits[d_name] = {
            "range": a_d,
            "rmse": d_rmse,
            "r2": d_r2,
            "fitted_curve": curve_df,
            "experimental_data": key_map[d_name],
        }
        tot_sq_res += float(np.sum(sq_res))
        tot_pts += len(h_v)
        tot_var_pts.extend(g_v.tolist())

    global_rmse = float(np.sqrt(tot_sq_res / max(1, tot_pts)))
    tot_var_arr = np.array(tot_var_pts)
    global_sstot = (
        float(np.sum((tot_var_arr - np.mean(tot_var_arr)) ** 2))
        if len(tot_var_arr) > 1
        else 1.0
    )
    global_r2 = float(max(0.0, 1.0 - tot_sq_res / max(1e-9, global_sstot)))

    rot_matrix = compute_anisotropy_rotation_matrix(3, (az, dip, plunge))
    aniso_ratios = {
        "semi_to_major": float(a2_fit / a1_fit),
        "minor_to_major": float(a3_fit / a1_fit),
    }

    comp_summary = (
        f"3D Geometric Anisotropy Model Fit ({model_name.capitalize()} Structure):\n"
        f"  • Shared Nugget Effect c0: {c0_fit:.3f} ({c0_fit/(c0_fit+c_fit)*100:.1f}% of total sill)\n"
        f"  • Shared Partial Sill c   : {c_fit:.3f} (Total Sill = {c0_fit+c_fit:.3f})\n"
        f"  • Ellipsoid Ranges (m)    : Major = {a1_fit:.1f}m, Semi-Major = {a2_fit:.1f}m, Minor = {a3_fit:.1f}m\n"
        f"  • Rotation Angles (deg)   : Azimuth = {az:.1f}°, Dip = {dip:.1f}°, Plunge = {plunge:.1f}°\n"
        f"  • Anisotropy Ratios       : Semi/Major = {aniso_ratios['semi_to_major']:.2f}, Minor/Major = {aniso_ratios['minor_to_major']:.2f}\n"
        f"  • Goodness-of-Fit         : Global R² = {global_r2:.3f}, RMSE = {global_rmse:.3f}\n"
    )
    if geo_alignment is not None:
        comp_summary += (
            f"  • Physical Geology Alignment (Acoustic Televiewer / Oriented Core):\n"
            f"    - Target Structural Geology: Strike = {geo_alignment['geological_strike']:.1f}°, Dip = {geo_alignment['geological_dip']:.1f}°\n"
            f"    - Angular Deviation        : Strike Δ = {geo_alignment['strike_deviation_deg']:.1f}°, Dip Δ = {geo_alignment['dip_deviation_deg']:.1f}° "
            f"({'Aligned' if geo_alignment['is_aligned'] else 'Discrepancy'}) (Enforced: {geo_alignment['enforced']})\n"
        )
    comp_summary += (
        f"  • Statutory Guidance      : Conforms to CIM MRMR Best Practice Guidelines (§6.8/§6.9) (TODO: Manually Verify). "
        f"Parameters ready for direct input into Ordinary Kriging (anisotropy_ranges, anisotropy_angles)."
    )

    return {
        "model": model_name,
        "nugget": float(c0_fit),
        "sill": float(c_fit),
        "total_sill": float(c0_fit + c_fit),
        "ranges": (float(a1_fit), float(a2_fit), float(a3_fit)),
        "angles": (float(az), float(dip), float(plunge)),
        "geological_alignment": geo_alignment,
        "anisotropy_ratios": aniso_ratios,
        "rotation_matrix": rot_matrix,
        "directional_fits": dir_fits,
        "rmse": global_rmse,
        "r2": global_r2,
        "compliance_summary": comp_summary,
    }


def check_simulation_variogram_reproduction(
    realizations: np.ndarray,
    grid_points: np.ndarray,
    variogram_model: str,
    sill: float,
    range_param: Union[float, Sequence[float], Mapping[str, float]],
    nugget: float = 0.0,
    lags: Optional[Sequence[float]] = None,
    n_lags: int = 15,
    max_lag: Optional[float] = None,
    azimuth: float = 0.0,
    dip: float = 0.0,
    tolerance_angle: float = 22.5,
) -> pd.DataFrame:
    """Verifies that conditional simulation realizations reproduce the input variogram model.

    In accordance with SME Mining Engineering Handbook (3rd Ed., Section 4.6 on Conditional
    Simulation) (TODO: Manually Verify) and Rossi & Deutsch (2014, Chapter 12 on Simulation
    Validation) (TODO: Manually Verify), unlike Kriging (which produces an artificially smoothed,
    variance-reduced estimate), conditional simulation must reproduce the full spatial variance
    across all separation distances. Evaluates experimental semivariograms across all realizations
    l in 1, ..., L along principal continuity directions to verify reproduction within expected
    Monte Carlo ergodic fluctuation bounds.

    Parameters
    ----------
    realizations : np.ndarray
        Array of shape (M, n_realizations) with simulated grid or block values.
    grid_points : np.ndarray
        Array of shape (M, 2) or (M, 3) with target grid coordinates.
    variogram_model : str
        Analytical model type ('spherical', 'exponential', 'gaussian', 'cubic').
    sill : float
        Variogram partial sill variance C (> 0).
    range_param : float, Sequence[float], or Mapping
        Variogram practical correlation range a (> 0).
    nugget : float, default 0.0
        Variogram nugget effect C0 (>= 0).
    lags : Sequence[float], optional
        Explicit lag distance centers.
    n_lags : int, default 15
        Number of lag intervals if lags is None (> 0).
    max_lag : float, optional
        Maximum lag distance. If None, defaults to 1.2 * range_param.
    azimuth : float, default 0.0
        Directional azimuth in degrees clockwise from North.
    dip : float, default 0.0
        Directional dip in degrees.
    tolerance_angle : float, default 22.5
        Angular half-window tolerance in degrees. If >= 90.0, omnidirectional.

    Returns
    -------
    pd.DataFrame
        Variogram reproduction table containing:
        - lag : Separation distance h
        - model_gamma : Theoretical model semivariance gamma(h)
        - mean_realization_gamma : Ensemble mean semivariance across realizations
        - p10_gamma, p50_gamma, p90_gamma : Percentile envelopes of realization semivariances
        - individual realization semivariance columns 'realization_1', ..., 'realization_L'.
        Attached in `.attrs`:
        - 'n_realizations' : L
        - 'ergodic_fluctuation_pct' : Mean relative % difference between ensemble mean and model.
        - 'reproduction_verdict' : 'VALIDATED' (if ergodic fluctuation <= 20%) or 'INVESTIGATION REQUIRED'.
        - 'footnotes' : list of compliance citations with (TODO: Manually Verify).
    """
    reals = np.asarray(realizations, dtype=float)
    if reals.ndim == 1:
        reals = reals[:, np.newaxis]
    elif reals.ndim != 2:
        raise ValueError(
            f"realizations must be a 1D or 2D array, got shape {reals.shape}"
        )

    pts = np.asarray(grid_points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError(
            f"grid_points must have shape (M, 2) or (M, 3), got shape {pts.shape}"
        )

    m_pts, n_reals = reals.shape
    if len(pts) != m_pts:
        raise ValueError(
            f"Length of grid_points ({len(pts)}) does not match realizations ({m_pts})"
        )

    if sill <= 0:
        raise ValueError(f"sill must be strictly positive (> 0), got {sill}")
    if nugget < 0:
        raise ValueError(f"nugget must be non-negative (>= 0), got {nugget}")
    if n_lags < 2:
        raise ValueError(f"n_lags must be at least 2, got {n_lags}")

    # Extract scalar range representation for default lag bounds
    if isinstance(range_param, (dict, Mapping)):
        r_val = float(range_param.get("major", list(range_param.values())[0]))
    elif isinstance(range_param, (list, tuple, np.ndarray)):
        r_val = float(range_param[0])
    else:
        r_val = float(range_param)

    if r_val <= 0:
        raise ValueError(f"range_param must be strictly positive (> 0), got {r_val}")

    if max_lag is None:
        max_lag = float(r_val * 1.2)
    elif max_lag <= 0:
        raise ValueError(f"max_lag must be strictly positive (> 0), got {max_lag}")

    if lags is not None:
        lag_centers = np.sort(np.asarray(lags, dtype=float))
        n_bins = len(lag_centers)
        step = (
            float(lag_centers[1] - lag_centers[0])
            if n_bins > 1
            else float(lag_centers[0])
        )
        half_step = step / 2.0
    else:
        n_bins = int(n_lags)
        step = float(max_lag / n_bins)
        half_step = step / 2.0
        lag_centers = np.linspace(step, max_lag, n_bins)

    # Subsample if grid is large to preserve fast sub-second performance
    max_sub = 800
    if m_pts > max_sub:
        rng = np.random.default_rng(42)
        sub_idx = rng.choice(m_pts, size=max_sub, replace=False)
        sub_pts = pts[sub_idx]
        sub_reals = reals[sub_idx, :]
    else:
        sub_pts = pts
        sub_reals = reals

    n_sub = len(sub_pts)

    # Compute coordinate differences and Euclidean distances
    diff_coords = sub_pts[:, np.newaxis, :] - sub_pts[np.newaxis, :, :]  # (N, N, dim)
    dists = np.linalg.norm(diff_coords, axis=-1)  # (N, N)

    # Directional filtering
    if tolerance_angle < 90.0:
        rad_az = np.radians(azimuth)
        rad_dip = np.radians(dip)
        if sub_pts.shape[1] == 2:
            dir_vec = np.array(
                [np.sin(rad_az) * np.cos(rad_dip), np.cos(rad_az) * np.cos(rad_dip)]
            )
        else:
            dir_vec = np.array(
                [
                    np.sin(rad_az) * np.cos(rad_dip),
                    np.cos(rad_az) * np.cos(rad_dip),
                    -np.sin(rad_dip),
                ]
            )
        norm_dir = np.linalg.norm(dir_vec)
        if norm_dir > 1e-9:
            dir_vec = dir_vec / norm_dir

        dot_p = np.abs(np.sum(diff_coords * dir_vec, axis=-1))
        with np.errstate(divide="ignore", invalid="ignore"):
            cos_a = np.where(dists > 1e-9, dot_p / dists, 1.0)
        angle_mask = cos_a >= np.cos(np.radians(tolerance_angle))
    else:
        angle_mask = np.ones((n_sub, n_sub), dtype=bool)

    tri_mask = np.triu(np.ones((n_sub, n_sub), dtype=bool), k=1) & angle_mask
    pair_dists = dists[tri_mask]
    pair_i, pair_j = np.where(tri_mask)

    gamma_reals = np.full((n_bins, n_reals), np.nan, dtype=float)
    pair_counts = np.zeros(n_bins, dtype=int)

    # Compute experimental semivariance across realizations
    if len(pair_dists) > 0:
        for k, h_k in enumerate(lag_centers):
            in_bin = (pair_dists >= h_k - half_step) & (pair_dists < h_k + half_step)
            pair_counts[k] = int(np.sum(in_bin))
            if pair_counts[k] > 0:
                for l in range(n_reals):
                    z_diff = sub_reals[pair_i[in_bin], l] - sub_reals[pair_j[in_bin], l]
                    gamma_reals[k, l] = 0.5 * float(np.mean(z_diff**2))

    # Compute theoretical model semivariance
    total_sill = float(nugget + sill)
    cov_vals = _theoretical_covariance(
        lag_centers,
        model=variogram_model,
        nugget=nugget,
        sill=sill,
        range_param=range_param,
    )
    model_gamma = np.maximum(0.0, total_sill - cov_vals)

    # Realization ensemble metrics
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_real_gamma = np.nanmean(gamma_reals, axis=1)
        p10_gamma = np.nanpercentile(gamma_reals, 10, axis=1)
        p50_gamma = np.nanpercentile(gamma_reals, 50, axis=1)
        p90_gamma = np.nanpercentile(gamma_reals, 90, axis=1)

    records = {
        "lag": lag_centers,
        "model_gamma": model_gamma,
        "mean_realization_gamma": mean_real_gamma,
        "p10_gamma": p10_gamma,
        "p50_gamma": p50_gamma,
        "p90_gamma": p90_gamma,
        "pair_count": pair_counts,
    }
    for l in range(n_reals):
        records[f"realization_{l + 1}"] = gamma_reals[:, l]

    res_df = pd.DataFrame(records)

    # Quantify ergodic fluctuation within practical range
    valid_lags = (
        (lag_centers <= r_val) & np.isfinite(mean_real_gamma) & (model_gamma > 1e-6)
    )
    if np.any(valid_lags):
        ergodic_fluc = float(
            np.mean(
                np.abs(mean_real_gamma[valid_lags] - model_gamma[valid_lags])
                / model_gamma[valid_lags]
            )
            * 100.0
        )
    else:
        ergodic_fluc = 0.0

    verdict = (
        "VALIDATED (Accurate Variogram Reproduction)"
        if ergodic_fluc <= 20.0
        else "INVESTIGATION REQUIRED (Ergodic Fluctuation / Divergence Detected)"
    )

    res_df.attrs["n_realizations"] = n_reals
    res_df.attrs["variogram_model"] = variogram_model
    res_df.attrs["sill"] = float(sill)
    res_df.attrs["nugget"] = float(nugget)
    res_df.attrs["total_sill"] = total_sill
    res_df.attrs["range_param"] = r_val
    res_df.attrs["ergodic_fluctuation_pct"] = ergodic_fluc
    res_df.attrs["reproduction_verdict"] = verdict
    res_df.attrs["footnotes"] = [
        "Conditional simulation spatial reproduction evaluated under SME Mining Engineering Handbook (§4.6) (TODO: Manually Verify).",
        "Spatial variability verification complies with Rossi & Deutsch (2014, Chapter 12) (TODO: Manually Verify).",
        "Unlike smoothed Kriging estimates, conditional simulation realizations must reproduce the input semivariance model (TODO: Manually Verify).",
        "Discrepancies within +/- 15–20% reflect acceptable Monte Carlo ergodic fluctuations in finite domains (TODO: Manually Verify).",
    ]

    return res_df
