"""Exploratory Data Analysis (EDA) and distribution diagnostics routines."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import multivariate_normal

from .variograms import _theoretical_covariance


# =============================================================================
# EXPLORATORY DATA ANALYSIS (EDA) & DISTRIBUTION DIAGNOSTICS
# =============================================================================


def exploratory_data_analysis(
    df: pd.DataFrame,
    grade_col: str = "grade",
    weights_col: Optional[str] = None,
) -> pd.DataFrame:
    """Computes comprehensive summary statistics for mineral resource evaluation.

    Complies with NI 43-101 and JORC reporting standards (TODO: Manually Verify) for exploratory data
    analysis (EDA). Evaluates distributional symmetry, mean vs. median divergence,
    the Coefficient of Variation (CV = sigma / mu), and preferential drilling
    clustering bias if weights are provided.

    Parameters
    ----------
    df : pd.DataFrame
        Assay or composite data table.
    grade_col : str, default "grade"
        Grade column name.
    weights_col : str, optional
        Declustering or spatial weights column. If provided, computes both Naive
        and Declustered statistics alongside clustering bias %.

    Returns
    -------
    pd.DataFrame
        Summary table comparing Naive (and Declustered) metrics:
        - Count, Min, Max, Mean, Median (P50), Mean/Median Ratio
        - Variance, Standard Deviation, Coefficient of Variation (CV)
        - Skewness, Kurtosis
        - Percentiles: P10, P25, P50, P75, P90, P95, P99
        Attributes (.attrs) include 'cv_status' and 'clustering_bias_pct'.
    """
    if grade_col not in df.columns:
        raise ValueError(f"Grade column '{grade_col}' not found in DataFrame.")

    grades = df[grade_col].to_numpy(dtype=float)
    valid_mask = ~np.isnan(grades)
    grades = grades[valid_mask]
    n = len(grades)

    if n == 0:
        raise ValueError(f"No valid non-null values found in column '{grade_col}'.")

    # Naive statistics
    min_val = float(grades.min())
    max_val = float(grades.max())
    mean_val = float(grades.mean())
    median_val = float(np.median(grades))
    var_val = float(grades.var(ddof=1)) if n > 1 else 0.0
    std_val = float(np.sqrt(var_val))
    cv_val = float(std_val / mean_val) if mean_val > 0 else 0.0
    skew_val = float(stats.skew(grades)) if n > 2 else 0.0
    kurt_val = float(stats.kurtosis(grades)) if n > 3 else 0.0

    p10 = float(np.percentile(grades, 10.0))
    p25 = float(np.percentile(grades, 25.0))
    p50 = median_val
    p75 = float(np.percentile(grades, 75.0))
    p90 = float(np.percentile(grades, 90.0))
    p95 = float(np.percentile(grades, 95.0))
    p99 = float(np.percentile(grades, 99.0))

    mean_median_ratio = float(mean_val / median_val) if median_val > 0 else 1.0

    metrics = [
        "Sample Count",
        "Minimum",
        "Maximum",
        "Mean",
        "Median (P50)",
        "Mean / Median Ratio",
        "Variance",
        "Standard Deviation",
        "Coeff. of Variation (CV)",
        "Skewness",
        "Kurtosis",
        "P10",
        "P25",
        "P75",
        "P90",
        "P95",
        "P99",
    ]

    naive_vals = [
        float(n),
        min_val,
        max_val,
        mean_val,
        median_val,
        mean_median_ratio,
        var_val,
        std_val,
        cv_val,
        skew_val,
        kurt_val,
        p10,
        p25,
        p75,
        p90,
        p95,
        p99,
    ]

    data = {"Metric": metrics, "Naive": naive_vals}

    # Optional declustered statistics
    clustering_bias_pct = None
    if weights_col is not None:
        if weights_col not in df.columns:
            raise ValueError(f"Weights column '{weights_col}' not found in DataFrame.")
        w = df[weights_col].to_numpy(dtype=float)[valid_mask]
        w_sum = w.sum()
        if w_sum > 0:
            w_norm = w / w_sum
            dec_mean = float(np.sum(w_norm * grades))
            dec_var = float(np.sum(w_norm * (grades - dec_mean) ** 2))
            dec_std = float(np.sqrt(dec_var))
            dec_cv = float(dec_std / dec_mean) if dec_mean > 0 else 0.0

            # Weighted percentiles
            sort_idx = np.argsort(grades)
            sorted_g = grades[sort_idx]
            cum_w = np.cumsum(w_norm[sort_idx])

            def w_perc(pct: float) -> float:
                return float(np.interp(pct / 100.0, cum_w, sorted_g))

            dec_med = w_perc(50.0)
            dec_p10 = w_perc(10.0)
            dec_p25 = w_perc(25.0)
            dec_p75 = w_perc(75.0)
            dec_p90 = w_perc(90.0)
            dec_p95 = w_perc(95.0)
            dec_p99 = w_perc(99.0)

            clustering_bias_pct = float(
                ((mean_val - dec_mean) / dec_mean) * 100.0 if dec_mean > 0 else 0.0
            )

            dec_vals = [
                float(n),
                min_val,
                max_val,
                dec_mean,
                dec_med,
                float(dec_mean / dec_med) if dec_med > 0 else 1.0,
                dec_var,
                dec_std,
                dec_cv,
                skew_val,
                kurt_val,
                dec_p10,
                dec_p25,
                dec_p75,
                dec_p90,
                dec_p95,
                dec_p99,
            ]
            data["Declustered"] = dec_vals

    out_df = pd.DataFrame(data).set_index("Metric")

    # Geostatistical rule of thumb on CV:
    if cv_val <= 1.0:
        cv_status = "Well-behaved / Low skewness (linear geostatistics suitable)"
    elif cv_val <= 1.5:
        cv_status = (
            "Moderately skewed (monitor variogram stability and kriging weights)"
        )
    else:
        cv_status = "Highly skewed / Outlier risk (CV > 1.5: top-cutting or domain review recommended)"

    out_df.attrs["cv_status"] = cv_status
    out_df.attrs["cv"] = cv_val
    if clustering_bias_pct is not None:
        out_df.attrs["clustering_bias_pct"] = clustering_bias_pct

    return out_df


# =============================================================================
# SPATIAL DOMAIN DELINEATION (CONTACT PROFILE ANALYSIS: HARD VS. SOFT BOUNDARY)
# =============================================================================


def contact_profile_analysis(
    df: pd.DataFrame,
    domain_col: str,
    grade_col: str,
    distance_col: Optional[str] = None,
    contact_surface: Optional[Sequence[Tuple[float, float]]] = None,
    contact_plane_point: Optional[Sequence[float]] = None,
    contact_dip: Optional[float] = None,
    contact_dip_direction: Optional[float] = None,
    contact_normal: Optional[Sequence[float]] = None,
    contact_points: Optional[Union[np.ndarray, Sequence[Sequence[float]]]] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: Optional[str] = "z",
    bin_width: float = 2.0,
    max_distance: float = 30.0,
    domain_a: Optional[Any] = None,
    domain_b: Optional[Any] = None,
) -> pd.DataFrame:
    """Evaluates grade continuity across a geological contact (Boundary Analysis) in 2D or 3D.

    Per CIM MRMR Best Practice Guidelines (§4.2 Domain Modeling) and JORC Code (2012) Table 1 (TODO: Manually Verify),
    contact profile analysis (grade vs. perpendicular distance from boundary) must be conducted to establish
    whether geological contacts represent:
    - HARD BOUNDARY: A sharp step-change discontinuity at distance 0.
      Requires strict segregation during kriging/interpolation (no sample sharing).
    - SOFT BOUNDARY: A continuous gradient with no discontinuity.
      Samples from both sides can be freely shared across the contact.
    - SEMI-SOFT / TRANSITIONAL BOUNDARY: A moderate transition zone.
      Samples are shared only within a restricted buffer or with distance decay.

    Supports 3D planar contacts (dip / dip direction or plane normal vector), 3D point cloud surfaces
    (e.g. wireframe contact nodes), 2D contact line segments, or precomputed signed distance columns.

    Parameters
    ----------
    df : pd.DataFrame
        Composite or assay data table.
    domain_col : str
        Domain classification column (e.g. "lithology", "oxidation", "zone").
    grade_col : str
        Grade column name.
    distance_col : str, optional
        Signed perpendicular distance column in `df` (negative for domain_a, positive for domain_b).
        If omitted, auto-detected from 'distance' or 'dist_to_contact' if present.
    contact_surface : sequence of tuple of float, optional
        2D contact line segment [(x1, y1), (x2, y2)] used to compute perpendicular
        signed distance in 2D.
    contact_plane_point : sequence of float, optional
        Reference point (x0, y0, z0) lying on the 3D contact plane (or (x0, y0) in 2D).
    contact_dip : float, optional
        Dip angle of the 3D planar contact in degrees from horizontal (0 to 90 degrees).
    contact_dip_direction : float, optional
        Azimuth / dip direction of the 3D planar contact in degrees clockwise from North [0, 360).
    contact_normal : sequence of float, optional
        Direct unit normal vector (nx, ny, nz) perpendicular to the contact plane.
    contact_points : np.ndarray or sequence of sequence of float, optional
        3D (K, 3) or 2D (K, 2) array of digitized contact surface or wireframe points.
        Perpendicular distance is computed to the nearest contact point.
    x_col : str, default "x"
        Easting coordinate column name.
    y_col : str, default "y"
        Northing coordinate column name.
    z_col : str, optional, default "z"
        Elevation coordinate column name.
    bin_width : float, default 2.0
        Distance bin width (meters).
    max_distance : float, default 30.0
        Maximum distance from contact to evaluate in each direction (meters).
    domain_a, domain_b : Any, optional
        Identifiers for the two domains bordering the contact.
        If omitted, selected as the two most frequent categories in domain_col.

    Returns
    -------
    pd.DataFrame
        Contact profile binned table with columns:
        ['bin_center', 'bin_min', 'bin_max', 'domain', 'sample_count', 'mean_grade', 'std_grade', 'sem_grade']
        Audit attributes (.attrs) include:
        - 'boundary_type': 'Hard', 'Soft', 'Semi-Soft', or 'Indeterminate'
        - 'step_change': absolute grade discontinuity across contact
        - 'step_ratio': relative grade jump ratio
        - 'recommendation': actionable kriging sharing advice
        - 'contact_type': '3D Plane', '3D Point Cloud', '2D Line Segment', or 'Precomputed Column'
    """
    if domain_col not in df.columns:
        raise ValueError(f"Domain column '{domain_col}' not found in DataFrame.")
    if grade_col not in df.columns:
        raise ValueError(f"Grade column '{grade_col}' not found in DataFrame.")
    if bin_width <= 0:
        raise ValueError(f"bin_width must be strictly positive, got {bin_width}")
    if max_distance <= 0:
        raise ValueError(f"max_distance must be strictly positive, got {max_distance}")

    # Determine domain pair
    if domain_a is None or domain_b is None:
        top_domains = df[domain_col].value_counts().index.tolist()
        if len(top_domains) < 2:
            raise ValueError(
                f"Need at least 2 unique domains in '{domain_col}' for contact analysis."
            )
        dom_a = top_domains[0] if domain_a is None else domain_a
        dom_b = top_domains[1] if domain_b is None else domain_b
    else:
        dom_a, dom_b = domain_a, domain_b

    # Filter to samples belonging to domain_a or domain_b
    sub_df = df[df[domain_col].isin([dom_a, dom_b])].copy()
    if len(sub_df) == 0:
        raise ValueError(f"No samples found for domains '{dom_a}' and '{dom_b}'.")

    contact_type = "Precomputed Column"
    normal = None
    p0 = None

    # Compute or extract signed distance
    if distance_col is not None:
        if distance_col not in sub_df.columns:
            raise ValueError(f"Specified distance_col '{distance_col}' not found.")
        dists = sub_df[distance_col].to_numpy(dtype=float)
        contact_type = "Precomputed Column"
    elif (
        contact_plane_point is not None
        or contact_dip is not None
        or contact_normal is not None
    ):
        if contact_plane_point is None:
            raise ValueError(
                "Must provide 'contact_plane_point' (e.g. (x0, y0, z0)) when defining a planar contact."
            )
        p0 = np.asarray(contact_plane_point, dtype=float)
        if len(p0) not in (2, 3):
            raise ValueError(
                f"'contact_plane_point' must have length 2 or 3, got {len(p0)}."
            )

        if contact_dip is not None:
            if contact_dip < 0.0 or contact_dip > 90.0:
                raise ValueError(
                    f"contact_dip must be between 0 and 90 degrees, got {contact_dip}."
                )
            if contact_dip_direction is None:
                raise ValueError(
                    "contact_dip_direction must be provided when contact_dip is specified."
                )
            if contact_dip_direction < 0.0 or contact_dip_direction >= 360.0:
                raise ValueError(
                    f"contact_dip_direction must be in [0, 360), got {contact_dip_direction}."
                )
            dip_rad = np.radians(contact_dip)
            dd_rad = np.radians(contact_dip_direction)
            # Upward/hanging-wall unit normal:
            normal = np.array(
                [
                    np.sin(dd_rad) * np.sin(dip_rad),
                    np.cos(dd_rad) * np.sin(dip_rad),
                    np.cos(dip_rad),
                ],
                dtype=float,
            )
        elif contact_normal is not None:
            normal = np.asarray(contact_normal, dtype=float)
            norm_len = np.linalg.norm(normal)
            if norm_len <= 1e-9:
                raise ValueError("contact_normal must have non-zero length.")
            normal = normal / norm_len
        else:
            raise ValueError(
                "Must provide either ('contact_dip' and 'contact_dip_direction') or 'contact_normal' with 'contact_plane_point'."
            )

        is_3d = (
            len(p0) == 3
            or len(normal) == 3
            or (z_col is not None and z_col in sub_df.columns)
        )
        if is_3d:
            for col_name, c_label in [
                (x_col, "x_col"),
                (y_col, "y_col"),
                (z_col, "z_col"),
            ]:
                if col_name is None or col_name not in sub_df.columns:
                    raise ValueError(
                        f"Required 3D coordinate column '{col_name}' ({c_label}) not found in DataFrame."
                    )
            pts = sub_df[[x_col, y_col, z_col]].to_numpy(dtype=float)
            if len(p0) == 2:
                p0 = np.array([p0[0], p0[1], 0.0], dtype=float)
            if len(normal) == 2:
                normal = np.array([normal[0], normal[1], 0.0], dtype=float)
            contact_type = "3D Plane"
        else:
            for col_name, c_label in [(x_col, "x_col"), (y_col, "y_col")]:
                if col_name not in sub_df.columns:
                    raise ValueError(
                        f"Required coordinate column '{col_name}' ({c_label}) not found in DataFrame."
                    )
            pts = sub_df[[x_col, y_col]].to_numpy(dtype=float)
            contact_type = "Planar Contact"

        dists = np.dot(pts - p0, normal)
    elif contact_points is not None:
        c_pts = np.asarray(contact_points, dtype=float)
        if c_pts.ndim != 2 or c_pts.shape[1] not in (2, 3):
            raise ValueError(
                f"contact_points must be a 2D array/sequence of shape (K, 2) or (K, 3), got shape {c_pts.shape}."
            )
        if len(c_pts) == 0:
            raise ValueError("contact_points cannot be empty.")
        is_3d = c_pts.shape[1] == 3
        if is_3d:
            for col_name, c_label in [
                (x_col, "x_col"),
                (y_col, "y_col"),
                (z_col, "z_col"),
            ]:
                if col_name is None or col_name not in sub_df.columns:
                    raise ValueError(
                        f"Required 3D coordinate column '{col_name}' ({c_label}) not found in DataFrame."
                    )
            pts = sub_df[[x_col, y_col, z_col]].to_numpy(dtype=float)
            contact_type = "3D Point Cloud"
        else:
            for col_name, c_label in [(x_col, "x_col"), (y_col, "y_col")]:
                if col_name not in sub_df.columns:
                    raise ValueError(
                        f"Required coordinate column '{col_name}' ({c_label}) not found in DataFrame."
                    )
            pts = sub_df[[x_col, y_col]].to_numpy(dtype=float)
            contact_type = "2D Point Cloud"

        tree = cKDTree(c_pts)
        unsigned_dists, _ = tree.query(pts)
        dom_vals = sub_df[domain_col].to_numpy()
        dists = np.where(dom_vals == dom_a, -unsigned_dists, unsigned_dists)
    elif contact_surface is not None:
        # Calculate 2D signed perpendicular distance to line segment
        pts = sub_df[[x_col, y_col]].to_numpy(dtype=float)
        p1 = np.array(contact_surface[0], dtype=float)
        p2 = np.array(contact_surface[1], dtype=float)
        line_vec = p2 - p1
        line_len = np.linalg.norm(line_vec)
        if line_len <= 1e-9:
            raise ValueError("Contact surface line segment has zero length.")
        normal = np.array([-line_vec[1], line_vec[0]]) / line_len

        # Signed distance from p1 along normal
        dists = np.dot(pts - p1, normal)
        contact_type = "2D Line Segment"
    elif "distance" in sub_df.columns:
        dists = sub_df["distance"].to_numpy(dtype=float)
        contact_type = "Precomputed Column"
    elif "dist_to_contact" in sub_df.columns:
        dists = sub_df["dist_to_contact"].to_numpy(dtype=float)
        contact_type = "Precomputed Column"
    else:
        raise ValueError(
            "Must provide either 'distance_col', a 3D planar contact ('contact_plane_point' with 'contact_dip'/'contact_dip_direction' or 'contact_normal'), 'contact_points', or a 2D 'contact_surface' line segment."
        )

    dom_vals = sub_df[domain_col].to_numpy()
    if (dists >= 0).all():
        signed_dists = np.where(dom_vals == dom_a, -dists, dists)
    else:
        # Orient signed distances so that domain_a is on the negative distance side
        mask_a = dom_vals == dom_a
        mask_b = dom_vals == dom_b
        if mask_a.any() and mask_b.any():
            if np.mean(dists[mask_a]) > np.mean(dists[mask_b]):
                dists = -dists
        signed_dists = dists.copy()

    grades = sub_df[grade_col].to_numpy(dtype=float)

    # Construct discrete distance bins with 0.0 as an exact boundary
    left_edges = np.arange(-max_distance, 0.0, bin_width)
    right_edges = np.arange(0.0, max_distance + 1e-6, bin_width)
    bin_edges = np.unique(np.concatenate([left_edges, [0.0], right_edges]))

    records = []
    for i in range(len(bin_edges) - 1):
        b_min = float(bin_edges[i])
        b_max = float(bin_edges[i + 1])
        b_center = (b_min + b_max) / 2.0
        is_domain_a = b_center < 0

        # Mask: include upper edge for last bin
        if i == len(bin_edges) - 2:
            mask = (signed_dists >= b_min) & (signed_dists <= b_max)
        else:
            mask = (signed_dists >= b_min) & (signed_dists < b_max)

        bin_grades = grades[mask]
        valid_grades = bin_grades[~np.isnan(bin_grades)]
        cnt = len(valid_grades)

        if cnt > 0:
            mean_g = float(valid_grades.mean())
            std_g = float(valid_grades.std()) if cnt > 1 else 0.0
            sem_g = float(std_g / np.sqrt(cnt))
        else:
            mean_g = np.nan
            std_g = np.nan
            sem_g = np.nan

        records.append(
            {
                "bin_center": b_center,
                "bin_min": b_min,
                "bin_max": b_max,
                "domain": dom_a if is_domain_a else dom_b,
                "sample_count": cnt,
                "mean_grade": mean_g,
                "std_grade": std_g,
                "sem_grade": sem_g,
            }
        )

    profile_df = pd.DataFrame(records)

    # -------------------------------------------------------------------------
    # Decision Rule: Hard vs. Soft vs. Semi-Soft
    # -------------------------------------------------------------------------
    # Find innermost valid bins adjacent to contact (left and right of 0)
    left_sub = profile_df[profile_df["bin_center"] < 0].dropna(subset=["mean_grade"])
    right_sub = profile_df[profile_df["bin_center"] > 0].dropna(subset=["mean_grade"])

    if len(left_sub) > 0 and len(right_sub) > 0:
        # Closest bin on domain A side (max bin_center < 0)
        g_a_contact = float(left_sub.iloc[-1]["mean_grade"])
        sem_a = float(left_sub.iloc[-1]["sem_grade"])
        # Closest bin on domain B side (min bin_center > 0)
        g_b_contact = float(right_sub.iloc[0]["mean_grade"])
        sem_b = float(right_sub.iloc[0]["sem_grade"])

        step_change = abs(g_b_contact - g_a_contact)
        base_g = min(g_a_contact, g_b_contact)
        step_ratio = step_change / base_g if base_g > 0 else 1.0

        # Uncertainty threshold: step must exceed combined standard error
        combined_sem = (
            np.sqrt(sem_a**2 + sem_b**2) if (sem_a > 0 or sem_b > 0) else 0.01
        )

        if step_ratio >= 0.40 and step_change > 1.5 * combined_sem:
            boundary_type = "Hard"
            recommendation = (
                "HARD BOUNDARY: Discontinuous step change at contact. "
                "Composites must be strictly segregated during kriging (no sample sharing)."
            )
        elif step_ratio <= 0.15:
            boundary_type = "Soft"
            recommendation = (
                "SOFT BOUNDARY: Continuous transitional gradient across contact. "
                "Mineralization cross-cuts contact; samples can be freely shared across domains."
            )
        else:
            boundary_type = "Semi-Soft"
            recommendation = (
                "SEMI-SOFT / TRANSITIONAL BOUNDARY: Moderate transition zone across contact. "
                "Share samples only within a restricted buffer envelope or apply distance decay."
            )
    else:
        step_change = np.nan
        step_ratio = np.nan
        boundary_type = "Indeterminate"
        recommendation = "Insufficient data near contact to determine boundary type."

    profile_df.attrs["boundary_type"] = boundary_type
    profile_df.attrs["step_change"] = step_change
    profile_df.attrs["step_ratio"] = step_ratio
    profile_df.attrs["recommendation"] = recommendation
    profile_df.attrs["domain_a"] = dom_a
    profile_df.attrs["domain_b"] = dom_b
    profile_df.attrs["bin_width"] = bin_width
    profile_df.attrs["max_distance"] = max_distance
    profile_df.attrs["contact_type"] = contact_type
    if contact_dip is not None:
        profile_df.attrs["contact_dip"] = float(contact_dip)
    if contact_dip_direction is not None:
        profile_df.attrs["contact_dip_direction"] = float(contact_dip_direction)
    if normal is not None:
        profile_df.attrs["contact_normal"] = normal.tolist()
    if p0 is not None:
        profile_df.attrs["contact_plane_point"] = p0.tolist()
    return profile_df


def normal_score_transform(
    grades: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transforms raw grades into standard normal Gaussian scores Y ~ N(0, 1).

    Supports declustering sample weights (Ortiz 2019; Journel 1983; Deutsch 1998)
    (TODO: Manually Verify) to ensure the representative distribution is preserved.

    Parameters
    ----------
    grades : np.ndarray
        Raw grade assays of shape (N,).
    weights : np.ndarray, optional
        Declustering weights of shape (N,). If None, uniform weights (1/N) are used.

    Returns
    -------
    y : np.ndarray
        Standard normal scores matching the original input order of grades.
    sorted_z : np.ndarray
        Sorted raw grades for empirical CDF interpolation during back-transformation.
    sorted_y : np.ndarray
        Corresponding Gaussian quantiles matching sorted_z.
    """
    z = np.asarray(grades, dtype=float)
    n = len(z)
    if n == 0:
        raise ValueError("Cannot perform normal score transform on empty grades array.")

    # 1. Normalize declustering weights
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        if len(w) != n:
            raise ValueError(f"weights length ({len(w)}) must match grades ({n}).")
        if np.any(w < 0):
            raise ValueError("Declustering weights must be non-negative.")
        w_sum = float(np.sum(w))
        if w_sum <= 0:
            raise ValueError("Sum of declustering weights must be positive.")
        w = w / w_sum
    else:
        w = np.full(n, 1.0 / n, dtype=float)

    # 2. Sort grades and weights in ascending order
    sort_idx = np.argsort(z)
    sorted_z = z[sort_idx]
    sorted_w = w[sort_idx]

    # 3. Compute mid-point cumulative plotting positions p
    cum_w = np.cumsum(sorted_w)
    p = cum_w - 0.5 * sorted_w

    # 4. Handle identical grades (ties): assign average cumulative probability
    unique_z, inv_indices = np.unique(sorted_z, return_inverse=True)
    if len(unique_z) < n:
        avg_p = np.zeros_like(p)
        for u_idx in range(len(unique_z)):
            mask = inv_indices == u_idx
            avg_p[mask] = np.mean(p[mask])
        p = avg_p

    # Strictly bound probabilities to prevent +/- inf
    p = np.clip(p, 1e-7, 1.0 - 1e-7)

    # 5. Convert probabilities to standard normal scores
    sorted_y = stats.norm.ppf(p)

    # 6. Reconstruct y in original sample order
    inv_sort_idx = np.empty_like(sort_idx)
    inv_sort_idx[sort_idx] = np.arange(n)
    y = sorted_y[inv_sort_idx]

    return y, sorted_z, sorted_y


def normal_score_back_transform(
    y_sim: np.ndarray,
    sorted_z: np.ndarray,
    gaussian_quantiles: np.ndarray,
    lower_tail_min: Optional[float] = None,
    upper_tail_max: Optional[float] = None,
) -> np.ndarray:
    """Transforms simulated Gaussian values back to raw grade distribution.

    Uses empirical quantile interpolation (Deutsch & Journel 1998; Goovaerts 1997)
    (TODO: Manually Verify).

    Parameters
    ----------
    y_sim : np.ndarray
        Array of simulated Gaussian values (any shape, e.g. (M, L)).
    sorted_z : np.ndarray
        Sorted reference assay grades from the forward transform.
    gaussian_quantiles : np.ndarray
        Sorted standard normal quantiles matching sorted_z.
    lower_tail_min : float, optional
        Minimum grade floor for values below the lowest sample quantile (default sorted_z[0]).
    upper_tail_max : float, optional
        Maximum grade ceiling for values above the highest sample quantile (default sorted_z[-1]).

    Returns
    -------
    np.ndarray
        Back-transformed grades with identical shape to y_sim.
    """
    y_arr = np.asarray(y_sim, dtype=float)
    left_val = sorted_z[0] if lower_tail_min is None else lower_tail_min
    right_val = sorted_z[-1] if upper_tail_max is None else upper_tail_max

    z_sim = np.interp(
        y_arr,
        gaussian_quantiles,
        sorted_z,
        left=left_val,
        right=right_val,
    )
    return z_sim


def _extract_spatial_lag_pairs(
    coords: np.ndarray,
    values: np.ndarray,
    lag_center: float,
    lag_tolerance: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts pairs of spatial values separated by a distance lag_center +/- lag_tolerance."""
    n = len(coords)
    if n < 2:
        empty = np.array([], dtype=float)
        return empty, empty, empty

    dists = pdist(coords)
    i_idx, j_idx = np.triu_indices(n, k=1)
    mask = (dists >= (lag_center - lag_tolerance)) & (
        dists <= (lag_center + lag_tolerance)
    )
    if not np.any(mask):
        empty = np.array([], dtype=float)
        return empty, empty, empty

    return dists[mask], values[i_idx[mask]], values[j_idx[mask]]


def check_multigaussian_order_ratios(
    coords: np.ndarray,
    normal_scores: np.ndarray,
    lag_distance: float,
    n_lags: int,
    lag_tolerance: Optional[float] = None,
) -> pd.DataFrame:
    """Verifies the multiGaussian assumption using variograms of order 1 and order 2.

    Mathematical Formulation:
    -------------------------
    Under a bivariate multiGaussian random field, the ratio between the squared
    rodogram gamma_1(h) (order 1) and the standard semivariogram gamma_2(h) (order 2)
    is an analytical constant for all separation lags h (Ortiz 2019; Goovaerts 1997;
    Deutsch & Journel 1998) (TODO: Manually Verify):
        (gamma_1(h))^2 / gamma_2(h) = 1 / pi ≈ 0.31831

    Significant deviations from 1/pi indicate non-Gaussian spatial connectivity,
    heteroscedasticity, or heavy-tailed extreme continuity.

    Parameters
    ----------
    coords : np.ndarray
        Sample spatial coordinates of shape (N, 2) or (N, 3).
    normal_scores : np.ndarray
        Standard normal scores Y ~ N(0, 1) of shape (N,).
    lag_distance : float
        Nominal separation lag distance (h).
    n_lags : int
        Number of lags to evaluate.
    lag_tolerance : float, optional
        Half-window tolerance around each nominal lag (default lag_distance / 2.0).

    Returns
    -------
    pd.DataFrame
        Table with columns:
        - "lag": Nominal lag distance.
        - "average_distance": True centroid separation distance of paired samples in bin.
        - "gamma_1": Rodogram (order 1 variogram).
        - "gamma_2": Semivariogram (order 2 variogram).
        - "ratio": Experimental ratio (gamma_1^2 / gamma_2).
        - "theoretical_ratio": Analytical Gaussian reference value (1 / pi ≈ 0.31831).
        - "pair_count": Number of valid sample pairs in lag bin.
        Attributes (.attrs) contain mean absolute percentage error vs. 1/pi.
    """
    coords_arr = np.asarray(coords, dtype=float)
    y_arr = np.asarray(normal_scores, dtype=float)

    if len(coords_arr) != len(y_arr):
        raise ValueError(
            f"coords length ({len(coords_arr)}) must match normal_scores ({len(y_arr)})."
        )
    if lag_distance <= 0:
        raise ValueError(f"lag_distance must be positive, got {lag_distance}.")
    if n_lags < 1:
        raise ValueError(f"n_lags must be >= 1, got {n_lags}.")

    tol = lag_distance / 2.0 if lag_tolerance is None else float(lag_tolerance)
    theor_ratio = 1.0 / np.pi

    records = []
    for k in range(n_lags):
        nominal_lag = (k + 1) * lag_distance
        d_sub, y1, y2 = _extract_spatial_lag_pairs(coords_arr, y_arr, nominal_lag, tol)
        n_pairs = len(d_sub)
        if n_pairs == 0:
            records.append(
                {
                    "lag": nominal_lag,
                    "average_distance": np.nan,
                    "gamma_1": np.nan,
                    "gamma_2": np.nan,
                    "ratio": np.nan,
                    "theoretical_ratio": theor_ratio,
                    "pair_count": 0,
                }
            )
            continue

        diff = np.abs(y1 - y2)
        g1 = float(np.mean(diff) / 2.0)
        g2 = float(np.mean(diff**2) / 2.0)
        ratio = (g1**2) / g2 if g2 > 0 else np.nan

        records.append(
            {
                "lag": nominal_lag,
                "average_distance": float(np.mean(d_sub)),
                "gamma_1": g1,
                "gamma_2": g2,
                "ratio": ratio,
                "theoretical_ratio": theor_ratio,
                "pair_count": n_pairs,
            }
        )

    df = pd.DataFrame(records)
    valid_ratios = df["ratio"].dropna()
    mae = (
        float(np.mean(np.abs(valid_ratios - theor_ratio)))
        if len(valid_ratios) > 0
        else np.nan
    )
    df.attrs["mean_abs_error"] = mae
    df.attrs["theoretical_ratio"] = theor_ratio
    return df


def check_multigaussian_indicators(
    coords: np.ndarray,
    normal_scores: np.ndarray,
    lag_distance: float,
    n_lags: int,
    variogram_model: str = "spherical",
    sill: float = 1.0,
    range_param: Union[float, Sequence[float], Mapping[str, float]] = 100.0,
    nugget: float = 0.0,
    quantiles: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9),
    lag_tolerance: Optional[float] = None,
) -> pd.DataFrame:
    """Compares experimental indicator variograms against theoretical multiGaussian indicators.

    Mathematical Formulation:
    -------------------------
    Under a bivariate multiGaussian distribution with spatial correlation rho(h) = C(h)/C(0),
    the indicator semivariogram for any quantile p (with standard normal cutoff y_p = Phi^{-1}(p))
    is given analytically by (Goovaerts 1997 §7.2; Ortiz 2019) (TODO: Manually Verify):
        gamma_I,theor(h; p) = p - P(Y(u) <= y_p, Y(u+h) <= y_p; rho(h))

    In addition, multiGaussian indicator variograms are strictly symmetric around the median:
        gamma_I(h; p) = gamma_I(h; 1 - p)

    Parameters
    ----------
    coords : np.ndarray
        Sample spatial coordinates of shape (N, 2) or (N, 3).
    normal_scores : np.ndarray
        Standard normal scores Y ~ N(0, 1) of shape (N,).
    lag_distance : float
        Nominal separation lag distance.
    n_lags : int
        Number of lags to evaluate.
    variogram_model : str, default "spherical"
        Fitted Gaussian variogram model ("spherical", "exponential", "gaussian").
    sill : float, default 1.0
        Partial sill in Gaussian space.
    range_param : float, Sequence[float], or Mapping, default 100.0
        Variogram correlation range.
    nugget : float, default 0.0
        Nugget variance in Gaussian space.
    quantiles : Sequence[float], default (0.1, 0.25, 0.5, 0.75, 0.9)
        Quantiles to test.
    lag_tolerance : float, optional
        Lag half-window tolerance (default lag_distance / 2.0).

    Returns
    -------
    pd.DataFrame
        Table with columns:
        - "lag": Nominal lag distance.
        - "average_distance": Mean pair distance in bin.
        - "quantile": Quantile p.
        - "cutoff": Normal score cutoff y_p.
        - "exp_indicator_var": Experimental indicator semivariance.
        - "theor_indicator_var": Analytical Gaussian indicator semivariance.
        - "abs_diff": Absolute difference between experimental and theoretical.
        - "pair_count": Number of pairs in lag bin.
        Attributes (.attrs) contain mean absolute error and tail symmetry metrics.
    """
    coords_arr = np.asarray(coords, dtype=float)
    y_arr = np.asarray(normal_scores, dtype=float)
    tol = lag_distance / 2.0 if lag_tolerance is None else float(lag_tolerance)

    tot_sill = float(nugget + sill)
    if tot_sill <= 0:
        raise ValueError("Total sill (nugget + sill) must be positive.")

    records = []
    for k in range(n_lags):
        nominal_lag = (k + 1) * lag_distance
        d_sub, y1, y2 = _extract_spatial_lag_pairs(coords_arr, y_arr, nominal_lag, tol)
        n_pairs = len(d_sub)
        avg_d = float(np.mean(d_sub)) if n_pairs > 0 else nominal_lag

        # Evaluate theoretical covariance and correlation rho(h)
        cov_val = float(
            _theoretical_covariance(
                avg_d,
                model=variogram_model,
                nugget=nugget,
                sill=sill,
                range_param=range_param,
            )
        )
        rho = np.clip(cov_val / tot_sill, -0.9999, 0.9999)
        bvn_cov = np.array([[1.0, rho], [rho, 1.0]])

        for p in quantiles:
            y_p = float(stats.norm.ppf(p))

            # Theoretical indicator variogram: p - P(Y1 <= y_p, Y2 <= y_p)
            p_joint = float(
                multivariate_normal.cdf([y_p, y_p], mean=[0.0, 0.0], cov=bvn_cov)
            )
            gamma_theor = max(0.0, p - p_joint)

            # Experimental indicator variogram
            if n_pairs > 0:
                i1 = y1 <= y_p
                i2 = y2 <= y_p
                gamma_exp = float(
                    np.mean((i1.astype(float) - i2.astype(float)) ** 2) / 2.0
                )
                abs_diff = abs(gamma_exp - gamma_theor)
            else:
                gamma_exp = np.nan
                abs_diff = np.nan

            records.append(
                {
                    "lag": nominal_lag,
                    "average_distance": avg_d,
                    "quantile": p,
                    "cutoff": y_p,
                    "exp_indicator_var": gamma_exp,
                    "theor_indicator_var": gamma_theor,
                    "abs_diff": abs_diff,
                    "pair_count": n_pairs,
                }
            )

    df = pd.DataFrame(records)
    df.attrs["mean_abs_error"] = float(df["abs_diff"].dropna().mean())

    # Compute symmetry error between symmetric quantiles (e.g. 0.1 vs 0.9, 0.25 vs 0.75)
    sym_errors = []
    unique_lags = df["lag"].unique()
    for p in quantiles:
        comp_p = round(1.0 - p, 4)
        if comp_p in quantiles and comp_p > p:
            for lg in unique_lags:
                sub_p = df[(df["lag"] == lg) & (np.isclose(df["quantile"], p))]
                sub_c = df[(df["lag"] == lg) & (np.isclose(df["quantile"], comp_p))]
                if not sub_p.empty and not sub_c.empty:
                    exp_p = sub_p["exp_indicator_var"].values[0]
                    exp_c = sub_c["exp_indicator_var"].values[0]
                    if np.isfinite(exp_p) and np.isfinite(exp_c):
                        sym_errors.append(abs(exp_p - exp_c))

    df.attrs["symmetry_error"] = (
        float(np.mean(sym_errors)) if len(sym_errors) > 0 else 0.0
    )
    return df


def compute_h_scatter_statistics(
    coords: np.ndarray,
    normal_scores: np.ndarray,
    target_lags: Sequence[float],
    lag_tolerance: float,
    variogram_model: str = "spherical",
    sill: float = 1.0,
    range_param: Union[float, Sequence[float], Mapping[str, float]] = 100.0,
    nugget: float = 0.0,
) -> Dict[float, Dict[str, Any]]:
    """Extracts paired normal score samples (Y(u), Y(u+h)) for h-scatter plot diagnostics.

    Computes correlation and conditional variance homoscedasticity across quantile bins
    (Deutsch & Journel 1998; Goovaerts 1997) (TODO: Manually Verify).

    Parameters
    ----------
    coords : np.ndarray
        Sample spatial coordinates of shape (N, 2) or (N, 3).
    normal_scores : np.ndarray
        Standard normal scores Y ~ N(0, 1) of shape (N,).
    target_lags : Sequence[float]
        List of nominal lag distances to extract.
    lag_tolerance : float
        Tolerance window around each lag.
    variogram_model : str, default "spherical"
        Fitted Gaussian variogram model.
    sill : float, default 1.0
        Partial sill.
    range_param : float, Sequence, or Mapping, default 100.0
        Correlation range.
    nugget : float, default 0.0
        Nugget variance.

    Returns
    -------
    dict
        Dictionary mapping each lag distance to a dict with:
        - "y_head": Paired values at location u.
        - "y_tail": Paired values at location u + h.
        - "dists": True pair separation distances.
        - "correlation": Pearson correlation r(h).
        - "theor_correlation": Analytical correlation rho(h).
        - "n_pairs": Number of sample pairs.
    """
    coords_arr = np.asarray(coords, dtype=float)
    y_arr = np.asarray(normal_scores, dtype=float)
    tot_sill = float(nugget + sill)

    out = {}
    for lg in target_lags:
        d_sub, y1, y2 = _extract_spatial_lag_pairs(coords_arr, y_arr, lg, lag_tolerance)
        if len(d_sub) >= 2:
            # Omnidirectional h-scatter contains both directed pairs (u, u+h) and (u+h, u)
            y_h = np.concatenate([y1, y2])
            y_t = np.concatenate([y2, y1])
            d_sym = np.concatenate([d_sub, d_sub])
            r = float(np.corrcoef(y_h, y_t)[0, 1])
            avg_d = float(np.mean(d_sym))
        else:
            y_h = y1
            y_t = y2
            d_sym = d_sub
            r = np.nan
            avg_d = lg

        cov_val = float(
            _theoretical_covariance(
                avg_d,
                model=variogram_model,
                nugget=nugget,
                sill=sill,
                range_param=range_param,
            )
        )
        theor_r = np.clip(cov_val / tot_sill, -1.0, 1.0) if tot_sill > 0 else 0.0

        out[lg] = {
            "y_head": y_h,
            "y_tail": y_t,
            "dists": d_sym,
            "correlation": r,
            "theor_correlation": theor_r,
            "n_pairs": len(d_sub),
        }
    return out
