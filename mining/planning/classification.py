"""Mineral resource classification and confidence categorization routines."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree, cKDTree

from ..utils import round_significant_figures
from ..geostats.geometry import transform_anisotropic_coordinates


def classify_resources_by_drill_spacing(
    grid_points: Union[np.ndarray, pd.DataFrame],
    samples_xy: np.ndarray,
    max_radius_measured: float,
    max_radius_indicated: float,
    min_holes_measured: int = 3,
    min_holes_indicated: int = 2,
    max_radius_inferred: Optional[float] = None,
    is_interpolated: Optional[np.ndarray] = None,
    sample_hole_ids: Optional[Sequence[Any]] = None,
    domain_col: Optional[str] = None,
    sample_domains: Optional[Sequence[Any]] = None,
    grid_domains: Optional[Sequence[Any]] = None,
    anisotropy_ranges: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
) -> np.ndarray:
    """Classifies resource blocks into confidence categories based on drillhole spacing and hole counts.

    In accordance with CIM Definition Standards (2014) and JORC Code (2012) principles (TODO: Manually Verify):
    - Measured: Dense drillhole spacing where at least `min_holes_measured` independent informing
      drillholes lie within `max_radius_measured`, demonstrating high geological and grade continuity.
    - Indicated: Moderate drillhole spacing where at least `min_holes_indicated` independent informing
      drillholes lie within `max_radius_indicated`, supporting reasonable assumptions of continuity.
    - Inferred: Wider spacing or extrapolated blocks where geological continuity can be implied
      (within `max_radius_inferred` if specified).
    - Unclassified: Blocks beyond the maximum inferred search radius or lacking sufficient data.

    Multi-Hole Independence & Geological Domain Boundary Rules:
    - Multi-Hole Independence: When `sample_hole_ids` is provided, confidence criteria (Measured/Indicated)
      strictly evaluate the count of UNIQUE boreholes within the search volume. Multiple downhole
      composites along the same borehole are collapsed to a single borehole count, preventing false
      high-confidence classification along isolated drillholes (CIM MRMR Guidelines §6.11) (TODO: Manually Verify).
    - Domain Segregation: When `sample_domains` and `grid_domains` (or `domain_col`) are supplied,
      spacing queries are strictly isolated within each geological domain without smearing across boundaries.

    Supports 2D and 3D geometric anisotropy (CIM MRMR §6.8/§6.9) (TODO: Manually Verify): when `anisotropy_ranges`
    and/or `anisotropy_angles` are supplied, search distances are evaluated along the
    oriented search ellipsoid.

    Parameters
    ----------
    grid_points : np.ndarray or pd.DataFrame
        Array of block centers of shape (M, 2) or (M, 3), or DataFrame containing 'x', 'y' (and optional 'z') columns.
    samples_xy : np.ndarray
        Array of informing drillhole coordinates of shape (N, 2) or (N, 3).
    max_radius_measured : float
        Maximum search radius to qualify for Measured classification.
        Site-specific parameter required without default.
    max_radius_indicated : float
        Maximum search radius to qualify for Indicated classification.
        Site-specific parameter required without default.
    min_holes_measured : int, default 3
        Minimum informing independent drillholes within `max_radius_measured` for Measured.
    min_holes_indicated : int, default 2
        Minimum informing independent drillholes within `max_radius_indicated` for Indicated.
    max_radius_inferred : float, optional
        Maximum search radius to qualify for Inferred classification. If None,
        all blocks not meeting Measured or Indicated default to Inferred.
    is_interpolated : np.ndarray of bool, optional
        Boolean mask of shape (M,) indicating whether each block lies within the
        convex hull / domain interpolation volume. Blocks where `is_interpolated`
        is False cannot be classified as Measured or Indicated (capped at Inferred).
    sample_hole_ids : Sequence[Any], optional
        Identifiers of the drillhole (borehole ID) for each sample in `samples_xy` of shape (N,).
        When provided, counts of informing holes strictly reflect unique borehole IDs.
    domain_col : str, optional
        Geological domain column if `grid_points` is a DataFrame.
    sample_domains : Sequence[Any], optional
        Geological domain identifiers for conditioning samples of shape (N,).
    grid_domains : Sequence[Any], optional
        Geological domain identifiers for target blocks of shape (M,).
    anisotropy_ranges : float, Sequence[float], or Mapping, optional
        Directional ranges (major, minor) in 2D or (major, semi-major, minor) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to ranges.
    anisotropy_angles : float, Sequence[float], or Mapping, optional
        Rotation angles (azimuth in 2D, or azimuth, dip, plunge in 3D).
        Can be supplied per-domain as a dict mapping domain identifier to angles.

    Returns
    -------
    np.ndarray
        Array of category strings ("Measured", "Indicated", "Inferred", or "Unclassified") of shape (M,).
    """
    if isinstance(grid_points, pd.DataFrame):
        if "z" in grid_points.columns:
            pts = grid_points[["x", "y", "z"]].to_numpy(dtype=float)
        elif "x" in grid_points.columns and "y" in grid_points.columns:
            pts = grid_points[["x", "y"]].to_numpy(dtype=float)
        else:
            raise ValueError(
                "grid_points DataFrame must contain 'x', 'y' (and optional 'z') columns."
            )
        if domain_col is not None and domain_col in grid_points.columns:
            g_dom = grid_points[domain_col].to_numpy()
        elif grid_domains is not None:
            g_dom = np.asarray(grid_domains)
        else:
            g_dom = None
    else:
        pts = np.asarray(grid_points, dtype=float)
        g_dom = np.asarray(grid_domains) if grid_domains is not None else None

    if pts.size == 0:
        return np.empty(0, dtype=object)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError(
            f"grid_points must have shape (M, 2) or (M, 3), got shape {pts.shape}."
        )

    samples = np.asarray(samples_xy, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != pts.shape[1]:
        raise ValueError(
            f"samples_xy must have shape (N, {pts.shape[1]}) matching grid_points, got shape {samples.shape}."
        )

    if max_radius_measured <= 0.0 or max_radius_indicated <= 0.0:
        raise ValueError("Search radii must be strictly positive.")
    if max_radius_measured > max_radius_indicated:
        raise ValueError(
            f"max_radius_measured ({max_radius_measured}) must be <= max_radius_indicated ({max_radius_indicated})."
        )
    if max_radius_inferred is not None and max_radius_inferred < max_radius_indicated:
        raise ValueError(
            f"max_radius_inferred ({max_radius_inferred}) must be >= max_radius_indicated ({max_radius_indicated})."
        )
    if min_holes_measured < 1 or min_holes_indicated < 1:
        raise ValueError("min_holes_measured and min_holes_indicated must be >= 1.")
    if min_holes_measured < min_holes_indicated:
        raise ValueError(
            f"min_holes_measured ({min_holes_measured}) must be >= min_holes_indicated ({min_holes_indicated})."
        )

    M = len(pts)
    N = len(samples)

    if is_interpolated is not None:
        interp_mask = np.asarray(is_interpolated, dtype=bool)
        if len(interp_mask) != M:
            raise ValueError(
                f"is_interpolated length ({len(interp_mask)}) must match grid_points length ({M})."
            )
    else:
        interp_mask = None

    if sample_hole_ids is not None:
        hole_ids_arr = np.asarray(sample_hole_ids)
        if len(hole_ids_arr) != N:
            raise ValueError(
                f"sample_hole_ids length ({len(hole_ids_arr)}) must match samples_xy length ({N})."
            )
    else:
        hole_ids_arr = None

    # Handle domain-segregated classification
    if (sample_domains is None) != (g_dom is None):
        raise ValueError(
            "Both sample_domains and grid_domains (or domain_col in grid_points) must be provided together."
        )

    if sample_domains is not None and g_dom is not None:
        s_dom = np.asarray(sample_domains)
        if len(s_dom) != N:
            raise ValueError(
                f"sample_domains length ({len(s_dom)}) must match samples_xy length ({N})."
            )
        if len(g_dom) != M:
            raise ValueError(
                f"grid_domains length ({len(g_dom)}) must match grid_points length ({M})."
            )

        categories = np.full(M, "Unclassified", dtype=object)

        for dom in np.unique(g_dom):
            g_mask = g_dom == dom
            s_mask = s_dom == dom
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

            interp_sub = interp_mask[g_mask] if interp_mask is not None else None
            hole_sub = hole_ids_arr[s_mask] if hole_ids_arr is not None else None

            categories[g_mask] = classify_resources_by_drill_spacing(
                grid_points=pts[g_mask],
                samples_xy=samples[s_mask],
                max_radius_measured=max_radius_measured,
                max_radius_indicated=max_radius_indicated,
                min_holes_measured=min_holes_measured,
                min_holes_indicated=min_holes_indicated,
                max_radius_inferred=max_radius_inferred,
                is_interpolated=interp_sub,
                sample_hole_ids=hole_sub,
                domain_col=None,
                sample_domains=None,
                grid_domains=None,
                anisotropy_ranges=dom_aniso_ranges,
                anisotropy_angles=dom_aniso_angles,
            )

        return categories

    if N == 0:
        return np.full(M, "Unclassified", dtype=object)

    samples_t, _ = transform_anisotropic_coordinates(
        samples, ranges=anisotropy_ranges, angles=anisotropy_angles
    )
    pts_t, _ = transform_anisotropic_coordinates(
        pts, ranges=anisotropy_ranges, angles=anisotropy_angles
    )

    tree = KDTree(samples_t)

    if hole_ids_arr is not None:
        # Multi-hole independence: query ball point and count unique hole IDs
        meas_balls = tree.query_ball_point(pts_t, r=max_radius_measured)
        meas_counts = np.array(
            [len(set(hole_ids_arr[b])) for b in meas_balls], dtype=int
        )
        has_measured = meas_counts >= min_holes_measured

        ind_balls = tree.query_ball_point(pts_t, r=max_radius_indicated)
        ind_counts = np.array([len(set(hole_ids_arr[b])) for b in ind_balls], dtype=int)
        has_indicated = ind_counts >= min_holes_indicated

        if max_radius_inferred is not None:
            inf_balls = tree.query_ball_point(pts_t, r=max_radius_inferred)
            has_inferred = np.array([len(b) > 0 for b in inf_balls], dtype=bool)
        else:
            has_inferred = np.ones(M, dtype=bool)
    else:
        # Standard sample point count query
        if N >= min_holes_measured:
            d_meas, _ = tree.query(pts_t, k=min_holes_measured)
            dist_meas = d_meas if min_holes_measured == 1 else d_meas[:, -1]
            has_measured = dist_meas <= max_radius_measured
        else:
            has_measured = np.zeros(M, dtype=bool)

        if N >= min_holes_indicated:
            d_ind, _ = tree.query(pts_t, k=min_holes_indicated)
            dist_ind = d_ind if min_holes_indicated == 1 else d_ind[:, -1]
            has_indicated = dist_ind <= max_radius_indicated
        else:
            has_indicated = np.zeros(M, dtype=bool)

        if max_radius_inferred is not None:
            d_inf, _ = tree.query(pts_t, k=1)
            has_inferred = d_inf <= max_radius_inferred
        else:
            has_inferred = np.ones(M, dtype=bool)

    categories = np.full(M, "Unclassified", dtype=object)

    if interp_mask is not None:
        categories[interp_mask & has_measured] = "Measured"
        categories[interp_mask & (~has_measured) & has_indicated] = "Indicated"
        categories[interp_mask & (~has_measured) & (~has_indicated) & has_inferred] = (
            "Inferred"
        )
        categories[(~interp_mask) & has_inferred] = "Inferred"
    else:
        categories[has_measured] = "Measured"
        categories[(~has_measured) & has_indicated] = "Indicated"
        categories[(~has_measured) & (~has_indicated) & has_inferred] = "Inferred"

    return categories


def classify_resources_by_sor(
    slopes_of_regression: np.ndarray,
    threshold_measured: float,
    threshold_indicated: float,
    kriging_efficiencies: Optional[np.ndarray] = None,
    max_slope_measured: Optional[float] = None,
    min_kriging_efficiency: Optional[float] = 0.0,
) -> np.ndarray:
    """Classifies resource blocks based on Kriging Neighborhood Analysis (KNA) Slope of Regression (SoR).

    In geostatistical best practice (Vann et al., 2003; Armstrong, 1998) (TODO: Manually Verify):
    - Slope of Regression (SoR) gauges conditional unbiasedness of block estimates.
    - Measured: High conditional unbiasedness (typically SoR >= 0.80, with positive KE).
    - Indicated: Moderate conditional unbiasedness (typically 0.50 <= SoR < 0.80, with positive KE).
    - Inferred: Low conditional unbiasedness (SoR < 0.50) or negative efficiency.
    - Unclassified: Non-finite or unestimated blocks (NaN / Inf).

    Parameters
    ----------
    slopes_of_regression : np.ndarray
        Array of Slope of Regression values of shape (M,).
    threshold_measured : float
        Minimum Slope of Regression for Measured classification.
        Site-specific parameter required without default.
    threshold_indicated : float
        Minimum Slope of Regression for Indicated classification.
        Site-specific parameter required without default.
    kriging_efficiencies : np.ndarray, optional
        Array of Kriging Efficiency values of shape (M,). If provided, blocks
        with KE < min_kriging_efficiency are disqualified from Measured/Indicated.
    max_slope_measured : float, optional, default None
        Optional maximum Slope of Regression for Measured classification.
        If None, no upper bound is enforced on Measured classification, but
        a warning is issued if slopes exceed 1.05.
    min_kriging_efficiency : float, optional, default 0.0
        Minimum Kriging Efficiency required for Measured and Indicated.
        If None, Kriging Efficiency is not evaluated.

    Returns
    -------
    np.ndarray
        Array of category strings ("Measured", "Indicated", "Inferred", or "Unclassified") of shape (M,).
    """
    sor = np.asarray(slopes_of_regression, dtype=float)
    if sor.size == 0:
        return np.empty(0, dtype=object)

    if threshold_measured <= threshold_indicated:
        raise ValueError(
            f"threshold_measured ({threshold_measured}) must be > threshold_indicated ({threshold_indicated})."
        )
    if max_slope_measured is not None and max_slope_measured < threshold_measured:
        raise ValueError(
            f"max_slope_measured ({max_slope_measured}) must be >= threshold_measured ({threshold_measured})."
        )

    if kriging_efficiencies is not None:
        ke = np.asarray(kriging_efficiencies, dtype=float)
        if ke.shape != sor.shape:
            raise ValueError(
                f"Shape mismatch: kriging_efficiencies shape {ke.shape} must match slopes_of_regression shape {sor.shape}."
            )
        if min_kriging_efficiency is not None:
            ke_ok = np.isfinite(ke) & (ke >= min_kriging_efficiency)
        else:
            ke_ok = np.isfinite(ke)
    else:
        ke_ok = np.ones(len(sor), dtype=bool)

    valid_sor = np.isfinite(sor)
    categories = np.full(len(sor), "Unclassified", dtype=object)

    # 1. Diagnostic warning for SoR slope exceeding 1.05 (or max_slope_measured if set)
    warn_threshold = max_slope_measured if max_slope_measured is not None else 1.05
    high_sor_mask = valid_sor & (sor > warn_threshold)
    high_sor_count = int(np.sum(high_sor_mask))
    if high_sor_count > 0:
        warnings.warn(
            f"Kriging Neighborhood Instability: {high_sor_count} block(s) exhibit Slope of Regression (SoR) "
            f"> {warn_threshold:.2f} (maximum SoR={float(np.nanmax(sor)):.3f}). In standard geostatistical practice "
            f"(SME Mining Engineering Handbook §4.5.8.2; Armstrong, 1998), an SoR > 1.0 indicates mathematical or geometric "
            f"instability in the kriging system (often caused by severe sample clustering, the string/screen effect, or an "
            f"excessive search neighborhood). Consider reducing k_neighbors, restricting composites per drillhole, or applying "
            f"spatial smoothing (smooth_resource_categories).",
            UserWarning,
            stacklevel=2,
        )

    if max_slope_measured is not None:
        is_meas = (
            valid_sor
            & (sor >= threshold_measured)
            & (sor <= max_slope_measured)
            & ke_ok
        )
    else:
        is_meas = valid_sor & (sor >= threshold_measured) & ke_ok

    is_ind = (
        valid_sor & (sor >= threshold_indicated) & (sor < threshold_measured) & ke_ok
    )
    is_inf = valid_sor & (~is_meas) & (~is_ind)

    categories[is_meas] = "Measured"
    categories[is_ind] = "Indicated"
    categories[is_inf] = "Inferred"

    return categories


def smooth_resource_categories(
    grid_points: Union[np.ndarray, pd.DataFrame],
    categories: Sequence[str] | np.ndarray,
    smoothing_radius: Optional[float] = None,
    k_neighbors: Optional[int] = None,
    min_cluster_size: int = 1,
    downgrade_isolated: bool = True,
    domain_col: Optional[str] = None,
    grid_domains: Optional[Sequence[Any]] = None,
) -> np.ndarray:
    """Eliminates the 'spotted dog' artifact by spatially smoothing block classifications.

    Regulatory & Geostatistical Context (CIM MRMR Guidelines §6.11) (TODO: Manually Verify):
    ----------------------------------------------------------------
    Automated numeric classification criteria (such as Kriging estimation variance or
    drill spacing cut-offs) frequently produce isolated, disjointed blocks of high confidence
    surrounded by lower confidence (the 'spotted dog' effect, Stephenson et al., 2006).
    Under CIM MRMR Best Practice Guidelines (§6.11, pp. 25–26) (TODO: Manually Verify), numeric cut-offs must only be
    an initial guide; computer-based 'categorization smoothers' or wireframe envelopes must be
    applied to ensure resource categories form coherent, operationally mineable zones.

    This function applies:
    1. Spatial Majority / Mode Filtering:
       For each block, queries neighbors within `smoothing_radius` (or `k_neighbors`).
       Replaces isolated classifications with the majority class of its neighborhood.
       Under the Conservative Downgrade Principle (`downgrade_isolated=True`), isolated
       high-confidence blocks ('Measured') surrounded by lower confidence are downgraded
       to 'Indicated', but low-confidence blocks are not artificially upgraded into Measured
       without supporting drill data.
    2. Minimum Contiguous Volume / Cluster Filtering:
       If `min_cluster_size > 1`, connected components of blocks belonging to 'Measured'
       or 'Indicated' with fewer than `min_cluster_size` contiguous blocks are downgraded
       to the next lower category, ensuring that reported resources meet minimum selective
       mining unit (SMU) or stope panel volume requirements.
    3. Geological Domain Isolation:
       When `grid_domains` or `domain_col` is supplied, smoothing operations are strictly
       confined within each geological domain, preventing category smearing across lithological
       contacts, faults, or structural boundaries.

    Parameters
    ----------
    grid_points : np.ndarray or pd.DataFrame
        Coordinates of block centers of shape (M, 2) or (M, 3), or DataFrame containing 'x', 'y' (and optional 'z') columns.
    categories : Sequence[str] or np.ndarray
        Array of category strings ("Measured", "Indicated", "Inferred", or "Unclassified") of shape (M,).
    smoothing_radius : float, optional
        Spatial search radius for neighborhood majority voting. If None and `k_neighbors` is None,
        only `min_cluster_size` filtering is performed.
    k_neighbors : int, optional
        Number of nearest neighbors to evaluate if `smoothing_radius` is not specified.
    min_cluster_size : int, default 1
        Minimum number of contiguous blocks required to sustain a confidence category.
        Clusters smaller than this threshold are downgraded.
    downgrade_isolated : bool, default True
        If True (conservative principle), isolated high-confidence blocks are downgraded,
        preventing un-drilled areas from being upgraded. If False, standard majority vote is applied.
    domain_col : str, optional
        Geological domain column if `grid_points` is a DataFrame.
    grid_domains : Sequence[Any], optional
        Geological domain identifiers for target blocks of shape (M,).

    Returns
    -------
    np.ndarray
        Smoothed category array of shape (M,).
    """
    if isinstance(grid_points, pd.DataFrame):
        if "z" in grid_points.columns:
            pts = grid_points[["x", "y", "z"]].to_numpy(dtype=float)
        elif "x" in grid_points.columns and "y" in grid_points.columns:
            pts = grid_points[["x", "y"]].to_numpy(dtype=float)
        else:
            raise ValueError(
                "grid_points DataFrame must contain 'x', 'y' (and optional 'z') columns."
            )
        if domain_col is not None and domain_col in grid_points.columns:
            g_dom = grid_points[domain_col].to_numpy()
        elif grid_domains is not None:
            g_dom = np.asarray(grid_domains)
        else:
            g_dom = None
    else:
        pts = np.asarray(grid_points, dtype=float)
        g_dom = np.asarray(grid_domains) if grid_domains is not None else None

    cats = np.asarray(categories, dtype=object).copy()
    M = len(pts)
    if M == 0:
        return np.empty(0, dtype=object)
    if len(cats) != M:
        raise ValueError(
            f"Shape mismatch: grid_points length ({M}) does not match categories length ({len(cats)})."
        )

    if g_dom is not None:
        if len(g_dom) != M:
            raise ValueError(
                f"grid_domains length ({len(g_dom)}) must match grid_points length ({M})."
            )
        out_cats = np.full(M, "Unclassified", dtype=object)
        for dom in np.unique(g_dom):
            mask = g_dom == dom
            out_cats[mask] = smooth_resource_categories(
                grid_points=pts[mask],
                categories=cats[mask],
                smoothing_radius=smoothing_radius,
                k_neighbors=k_neighbors,
                min_cluster_size=min_cluster_size,
                downgrade_isolated=downgrade_isolated,
                domain_col=None,
                grid_domains=None,
            )
        return out_cats

    if smoothing_radius is not None and smoothing_radius <= 0.0:
        raise ValueError(
            f"smoothing_radius must be strictly positive, got {smoothing_radius}"
        )
    if k_neighbors is not None and k_neighbors <= 0:
        raise ValueError(f"k_neighbors must be strictly positive, got {k_neighbors}")
    if min_cluster_size < 1:
        raise ValueError(f"min_cluster_size must be >= 1, got {min_cluster_size}")

    if smoothing_radius is None and k_neighbors is None and min_cluster_size <= 1:
        return cats

    inv_ranks = {0: "Unclassified", 1: "Inferred", 2: "Indicated", 3: "Measured"}

    numeric_ranks = np.zeros(M, dtype=int)
    for i, c in enumerate(cats):
        norm_c = str(c).strip().capitalize()
        if norm_c.startswith("Meas"):
            numeric_ranks[i] = 3
        elif norm_c.startswith("Ind"):
            numeric_ranks[i] = 2
        elif norm_c.startswith("Infer"):
            numeric_ranks[i] = 1
        else:
            numeric_ranks[i] = 0

    tree = cKDTree(pts)

    # 1. Spatial majority filter
    if smoothing_radius is not None or k_neighbors is not None:
        smoothed_ranks = numeric_ranks.copy()
        for i in range(M):
            if smoothing_radius is not None:
                nbr_indices = tree.query_ball_point(pts[i], r=smoothing_radius)
            else:
                _, nbr_indices = tree.query(pts[i], k=min(M, k_neighbors or 5))
                if isinstance(nbr_indices, (int, np.integer)):
                    nbr_indices = [int(nbr_indices)]
                else:
                    nbr_indices = list(nbr_indices)

            if len(nbr_indices) == 0:
                continue

            nbr_ranks = numeric_ranks[nbr_indices]
            counts = np.bincount(nbr_ranks, minlength=4)
            max_c = np.max(counts)
            candidates = np.where(counts == max_c)[0]
            # Conservative tie-breaking: choose lower rank when downgrade_isolated=True
            mode_rank = (
                int(np.min(candidates))
                if downgrade_isolated
                else int(np.max(candidates))
            )

            if downgrade_isolated:
                smoothed_ranks[i] = min(numeric_ranks[i], mode_rank)
            else:
                smoothed_ranks[i] = mode_rank

        numeric_ranks = smoothed_ranks

    # 2. Minimum cluster size filter (connected components)
    if min_cluster_size > 1:
        if smoothing_radius is not None:
            r_conn = smoothing_radius
        else:
            dists, _ = tree.query(pts, k=min(2, M))
            if dists.ndim == 2 and dists.shape[1] > 1:
                r_conn = 1.5 * float(np.median(dists[:, 1]))
            else:
                r_conn = 1.0

        for cat_rank, downgrade_to in [(3, 2), (2, 1)]:
            mask = numeric_ranks == cat_rank
            indices = np.where(mask)[0]
            if len(indices) > 0:
                if len(indices) < min_cluster_size:
                    numeric_ranks[indices] = downgrade_to
                else:
                    sub_pts = pts[indices]
                    sub_tree = cKDTree(sub_pts)
                    pairs = sub_tree.query_pairs(r=r_conn)
                    adj = lil_matrix((len(indices), len(indices)), dtype=bool)
                    for u, v in pairs:
                        adj[u, v] = True
                        adj[v, u] = True
                    n_comp, labels = connected_components(adj, directed=False)
                    comp_sizes = np.bincount(labels)
                    small_comp_labels = np.where(comp_sizes < min_cluster_size)[0]
                    to_downgrade = indices[np.isin(labels, small_comp_labels)]
                    numeric_ranks[to_downgrade] = downgrade_to

    return np.array(
        [inv_ranks.get(r, "Unclassified") for r in numeric_ranks], dtype=object
    )


def classify_resources_by_kriging_variance(
    kriging_variances: np.ndarray,
    variance_threshold_measured: float,
    variance_threshold_indicated: float,
    variance_threshold_inferred: Optional[float] = None,
    grid_points: Optional[np.ndarray] = None,
    smoothing_radius: Optional[float] = None,
    k_neighbors: Optional[int] = None,
    min_cluster_size: int = 1,
    downgrade_isolated: bool = True,
    warn_standalone: bool = True,
) -> np.ndarray:
    """Classifies resource blocks based on Kriging estimation variance thresholds.

    Regulatory & Geostatistical Best Practice Warning (CIM MRMR Guidelines §6.11) (TODO: Manually Verify):
    ------------------------------------------------------------------------------
    Kriging estimation variance is a purely geometric metric reflecting data spacing and
    variogram structure, independent of actual grade values or geological complexity.
    Under CIM MRMR Best Practice Guidelines (§6.11, pp. 25–26) (TODO: Manually Verify), relying solely on Kriging
    variance produces the 'spotted dog' artifact (isolated high-confidence blocks surrounded
    by lower confidence). Standalone numeric variance classification must be post-processed
    using spatial smoothing (`grid_points` + `smoothing_radius`) or embedded in multi-criteria
    classification (`classify_mineral_resources`).

    Parameters
    ----------
    kriging_variances : np.ndarray
        Array of Kriging estimation variances of shape (M,).
    variance_threshold_measured : float
        Maximum Kriging variance allowed for Measured classification.
    variance_threshold_indicated : float
        Maximum Kriging variance allowed for Indicated classification.
    variance_threshold_inferred : float, optional
        Maximum Kriging variance allowed for Inferred classification.
        Variances exceeding this threshold are assigned "Unclassified".
    grid_points : np.ndarray, optional
        Block coordinates of shape (M, 2) or (M, 3) for spatial smoothing.
    smoothing_radius : float, optional
        Spatial search radius for neighborhood majority smoothing to eliminate spotted dog artifacts.
    k_neighbors : int, optional
        Number of nearest neighbors for smoothing if smoothing_radius is not specified.
    min_cluster_size : int, default 1
        Minimum contiguous cluster size required to sustain Measured/Indicated confidence.
    downgrade_isolated : bool, default True
        If True, applies conservative downgrade to isolated high-confidence blocks.
    warn_standalone : bool, default True
        If True and no spatial smoothing is applied, issues a regulatory warning under CIM MRMR §6.11 (TODO: Manually Verify).

    Returns
    -------
    np.ndarray
        Array of category strings ("Measured", "Indicated", "Inferred", or "Unclassified") of shape (M,).
    """
    vars_arr = np.asarray(kriging_variances, dtype=float)
    if vars_arr.size == 0:
        return np.empty(0, dtype=object)

    if variance_threshold_measured <= 0.0 or variance_threshold_indicated <= 0.0:
        raise ValueError("Variance thresholds must be strictly positive.")
    if variance_threshold_measured >= variance_threshold_indicated:
        raise ValueError(
            f"variance_threshold_measured ({variance_threshold_measured}) must be < variance_threshold_indicated ({variance_threshold_indicated})."
        )
    if (
        variance_threshold_inferred is not None
        and variance_threshold_inferred <= variance_threshold_indicated
    ):
        raise ValueError(
            f"variance_threshold_inferred ({variance_threshold_inferred}) must be > variance_threshold_indicated ({variance_threshold_indicated})."
        )

    # Issue regulatory compliance warning if used as an unsmoothed standalone metric
    if warn_standalone and (
        grid_points is None
        or (smoothing_radius is None and k_neighbors is None and min_cluster_size <= 1)
    ):
        warnings.warn(
            "CIM MRMR Best Practice Guidelines (§6.11) (TODO: Manually Verify) explicitly caution against classifying "
            "mineral resources based solely on Kriging estimation variance. Kriging variance is a purely "
            "geometric measure independent of grade values and produces isolated, unmineable 'spotted dog' "
            "artifacts. Best practice requires multi-criteria classification (via 'classify_mineral_resources') "
            "or applying spatial smoothing (via 'smooth_resource_categories').",
            UserWarning,
            stacklevel=2,
        )

    valid_var = np.isfinite(vars_arr) & (vars_arr >= 0.0)
    categories = np.full(len(vars_arr), "Unclassified", dtype=object)

    is_meas = valid_var & (vars_arr <= variance_threshold_measured)
    is_ind = (
        valid_var
        & (vars_arr > variance_threshold_measured)
        & (vars_arr <= variance_threshold_indicated)
    )
    if variance_threshold_inferred is not None:
        is_inf = (
            valid_var
            & (vars_arr > variance_threshold_indicated)
            & (vars_arr <= variance_threshold_inferred)
        )
    else:
        is_inf = valid_var & (vars_arr > variance_threshold_indicated)

    categories[is_meas] = "Measured"
    categories[is_ind] = "Indicated"
    categories[is_inf] = "Inferred"

    if grid_points is not None and (
        smoothing_radius is not None or k_neighbors is not None or min_cluster_size > 1
    ):
        categories = smooth_resource_categories(
            grid_points=grid_points,
            categories=categories,
            smoothing_radius=smoothing_radius,
            k_neighbors=k_neighbors,
            min_cluster_size=min_cluster_size,
            downgrade_isolated=downgrade_isolated,
        )

    return categories


def classify_mineral_resources(
    grid_points: Union[np.ndarray, pd.DataFrame],
    samples_xy: Optional[np.ndarray] = None,
    kriging_variances: Optional[np.ndarray] = None,
    max_radius_measured: Optional[float] = None,
    max_radius_indicated: Optional[float] = None,
    min_holes_measured: int = 3,
    min_holes_indicated: int = 2,
    variance_threshold_measured: Optional[float] = None,
    variance_threshold_indicated: Optional[float] = None,
    variance_threshold_inferred: Optional[float] = None,
    slopes_of_regression: Optional[np.ndarray] = None,
    kriging_efficiencies: Optional[np.ndarray] = None,
    sor_threshold_measured: Optional[float] = None,
    sor_threshold_indicated: Optional[float] = None,
    max_slope_measured: Optional[float] = None,
    min_kriging_efficiency: Optional[float] = 0.0,
    max_radius_inferred: Optional[float] = None,
    is_interpolated: Optional[np.ndarray] = None,
    sample_hole_ids: Optional[Sequence[Any]] = None,
    domain_col: Optional[str] = None,
    sample_domains: Optional[Sequence[Any]] = None,
    grid_domains: Optional[Sequence[Any]] = None,
    smoothing_radius: Optional[float] = None,
    k_neighbors_smoothing: Optional[int] = None,
    min_cluster_size: int = 1,
    downgrade_isolated: bool = True,
    anisotropy_ranges: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
    anisotropy_angles: Optional[
        Union[float, Sequence[float], Mapping[Any, Any]]
    ] = None,
) -> np.ndarray:
    """Classifies mineral resources into Measured, Indicated, and Inferred using multi-criteria standard practice.

    CIM Definition Standards (2014) and JORC Code (Clause 20-24) Regulatory Framework (TODO: Manually Verify):
    ----------------------------------------------------------------------------------
    Mineral Resource classification categorizes estimates based on geological confidence:
    - Measured: High geological confidence; dense drilling; verified continuous geology/grades.
    - Indicated: Reasonable confidence; sufficient drilling to assume geological/grade continuity.
    - Inferred: Low confidence; limited geological evidence; continuity implied but not verified.

    Multi-Criteria Best Practice & The Conservative Downgrade Principle:
    -------------------------------------------------------------------
    Rather than relying on a single simplistic metric, this function integrates:
    1. Drill spacing and informing hole count (`classify_resources_by_drill_spacing`),
    2. Kriging estimation variance thresholds (`classify_resources_by_kriging_variance`),
    3. Kriging Neighborhood Analysis Slope of Regression / Efficiency (`classify_resources_by_sor`),
    4. Categorization Smoothing (`smooth_resource_categories`) to eliminate spotted dog artifacts.

    When multiple criteria are provided, classification follows the conservative
    minimum-confidence principle: a block only attains "Measured" status if it satisfies
    all active criteria (spacing, estimation variance, and slope of regression). If any
    criterion is not met, the block is downgraded accordingly.

    Parameters
    ----------
    grid_points : np.ndarray or pd.DataFrame
        Array of block centers of shape (M, 2) or (M, 3), or DataFrame containing 'x', 'y' (and optional 'z') columns.
    samples_xy : np.ndarray, optional
        Array of informing drillhole coordinates of shape (N, 2) or (N, 3).
        If provided, drillhole spacing and hole count criteria are evaluated.
    kriging_variances : np.ndarray, optional
        Array of Kriging estimation variances of shape (M,).
    max_radius_measured : float, optional
        Nominal drillhole spacing radius for Measured classification. Required if samples_xy is provided.
    max_radius_indicated : float, optional
        Nominal drillhole spacing radius for Indicated classification. Required if samples_xy is provided.
    min_holes_measured : int, default 3
        Minimum informing independent drillholes within search radius for Measured.
    min_holes_indicated : int, default 2
        Minimum informing independent drillholes within search radius for Indicated.
    variance_threshold_measured : float, optional
        Maximum Kriging variance allowed for Measured classification.
    variance_threshold_indicated : float, optional
        Maximum Kriging variance allowed for Indicated classification.
    variance_threshold_inferred : float, optional
        Maximum Kriging variance allowed for Inferred classification.
    slopes_of_regression : np.ndarray, optional
        Array of Slope of Regression values of shape (M,).
    kriging_efficiencies : np.ndarray, optional
        Array of Kriging Efficiency values of shape (M,).
    sor_threshold_measured : float, optional
        Minimum Slope of Regression for Measured classification. Required if slopes_of_regression is provided.
    sor_threshold_indicated : float, optional
        Minimum Slope of Regression for Indicated classification. Required if slopes_of_regression is provided.
    max_slope_measured : float, optional, default None
        Optional maximum Slope of Regression for Measured classification.
        If None, no upper bound is enforced on Measured classification, but
        a warning is issued if slopes exceed 1.05.
    min_kriging_efficiency : float, optional, default 0.0
        Minimum Kriging Efficiency required for Measured/Indicated.
    max_radius_inferred : float, optional
        Maximum search radius for Inferred classification.
    is_interpolated : np.ndarray of bool, optional
        Boolean mask indicating whether each block lies within the interpolation hull.
        Blocks outside the hull are restricted to Inferred or Unclassified.
    sample_hole_ids : Sequence[Any], optional
        Identifiers of the drillhole (borehole ID) for each sample in `samples_xy` of shape (N,).
        When provided, counts of informing holes strictly reflect unique borehole IDs.
    domain_col : str, optional
        Geological domain column if `grid_points` is a DataFrame.
    sample_domains : Sequence[Any], optional
        Geological domain identifiers for conditioning samples of shape (N,).
    grid_domains : Sequence[Any], optional
        Geological domain identifiers for target blocks of shape (M,).
    smoothing_radius : float, optional
        Search radius for spatial majority smoothing to remove isolated 'spotted dog' blocks.
    k_neighbors_smoothing : int, optional
        Number of nearest neighbors for spatial smoothing if smoothing_radius is not set.
    min_cluster_size : int, default 1
        Minimum contiguous cluster size required to sustain Measured/Indicated confidence.
    downgrade_isolated : bool, default True
        Conservative principle: isolated high-confidence blocks are downgraded.
    anisotropy_ranges : float, Sequence[float], or Mapping, optional
        Directional ranges (major, minor) in 2D or (major, semi-major, minor) in 3D.
        Can be supplied per-domain as a dict mapping domain identifier to ranges.
    anisotropy_angles : float, Sequence[float], or Mapping, optional
        Rotation angles (azimuth in 2D, or azimuth, dip, plunge in 3D).
        Can be supplied per-domain as a dict mapping domain identifier to angles.

    Returns
    -------
    np.ndarray
        Array of category strings ("Measured", "Indicated", "Inferred", or "Unclassified") of shape (M,).
    """
    if isinstance(grid_points, pd.DataFrame):
        if "z" in grid_points.columns:
            pts = grid_points[["x", "y", "z"]].to_numpy(dtype=float)
        elif "x" in grid_points.columns and "y" in grid_points.columns:
            pts = grid_points[["x", "y"]].to_numpy(dtype=float)
        else:
            raise ValueError(
                "grid_points DataFrame must contain 'x', 'y' (and optional 'z') columns."
            )
    else:
        pts = np.asarray(grid_points, dtype=float)

    if pts.size == 0:
        return np.empty(0, dtype=object)

    M = len(pts)
    criteria_results = []

    # 1. Drill spacing criterion
    if samples_xy is not None:
        if max_radius_measured is None or max_radius_indicated is None:
            raise ValueError(
                "When classifying by drillhole spacing (samples_xy provided), "
                "max_radius_measured and max_radius_indicated must be explicitly specified."
            )
        cats_spacing = classify_resources_by_drill_spacing(
            grid_points=grid_points,
            samples_xy=samples_xy,
            max_radius_measured=max_radius_measured,
            max_radius_indicated=max_radius_indicated,
            min_holes_measured=min_holes_measured,
            min_holes_indicated=min_holes_indicated,
            max_radius_inferred=max_radius_inferred,
            is_interpolated=is_interpolated,
            sample_hole_ids=sample_hole_ids,
            domain_col=domain_col,
            sample_domains=sample_domains,
            grid_domains=grid_domains,
            anisotropy_ranges=anisotropy_ranges,
            anisotropy_angles=anisotropy_angles,
        )
        criteria_results.append(cats_spacing)

    # 2. Kriging variance criterion
    if kriging_variances is not None:
        if len(kriging_variances) != M:
            raise ValueError(
                f"Shape mismatch: kriging_variances length ({len(kriging_variances)}) must match grid_points length ({M})."
            )
        if variance_threshold_measured is None or variance_threshold_indicated is None:
            raise ValueError(
                "variance_threshold_measured and variance_threshold_indicated must be specified when passing kriging_variances."
            )
        # Check standalone variance usage in classify_mineral_resources
        if samples_xy is None and slopes_of_regression is None:
            warnings.warn(
                "CIM MRMR Best Practice Guidelines (§6.11) (TODO: Manually Verify) caution against classifying mineral resources "
                "based solely on Kriging estimation variance. Kriging variance is a geometric measure "
                "independent of actual grades and produces unmineable 'spotted dog' artifacts. Multi-criteria "
                "classification with drillhole spacing ('samples_xy') and spatial smoothing ('smoothing_radius') "
                "is strongly recommended.",
                UserWarning,
                stacklevel=2,
            )
        cats_var = classify_resources_by_kriging_variance(
            kriging_variances=kriging_variances,
            variance_threshold_measured=variance_threshold_measured,
            variance_threshold_indicated=variance_threshold_indicated,
            variance_threshold_inferred=variance_threshold_inferred,
            warn_standalone=False,
        )
        criteria_results.append(cats_var)
    elif (
        variance_threshold_measured is not None
        or variance_threshold_indicated is not None
    ):
        raise ValueError(
            "kriging_variances must be provided when variance thresholds are passed."
        )

    # 3. Slope of regression criterion
    if slopes_of_regression is not None:
        if sor_threshold_measured is None or sor_threshold_indicated is None:
            raise ValueError(
                "When classifying by Slope of Regression (slopes_of_regression provided), "
                "sor_threshold_measured and sor_threshold_indicated must be explicitly specified."
            )
        if len(slopes_of_regression) != M:
            raise ValueError(
                f"Shape mismatch: slopes_of_regression length ({len(slopes_of_regression)}) must match grid_points length ({M})."
            )
        cats_sor = classify_resources_by_sor(
            slopes_of_regression=slopes_of_regression,
            threshold_measured=sor_threshold_measured,
            threshold_indicated=sor_threshold_indicated,
            kriging_efficiencies=kriging_efficiencies,
            max_slope_measured=max_slope_measured,
            min_kriging_efficiency=min_kriging_efficiency,
        )
        criteria_results.append(cats_sor)

    if len(criteria_results) == 0:
        raise ValueError(
            "At least one classification criterion must be provided "
            "(e.g. samples_xy for drill spacing, kriging_variances with thresholds, or slopes_of_regression)."
        )

    category_ranks = {
        "Unclassified": 0,
        "Inferred": 1,
        "Indicated": 2,
        "Measured": 3,
    }
    rank_to_category = {0: "Unclassified", 1: "Inferred", 2: "Indicated", 3: "Measured"}

    ranks_matrix = np.zeros((len(criteria_results), M), dtype=int)
    for idx, cats in enumerate(criteria_results):
        ranks_matrix[idx] = [category_ranks.get(c, 0) for c in cats]

    combined_ranks = np.min(ranks_matrix, axis=0)

    if is_interpolated is not None:
        interp_mask = np.asarray(is_interpolated, dtype=bool)
        if len(interp_mask) != M:
            raise ValueError(
                f"is_interpolated length ({len(interp_mask)}) must match grid_points length ({M})."
            )
        combined_ranks = np.where(
            interp_mask, combined_ranks, np.minimum(combined_ranks, 1)
        )

    final_cats = np.array([rank_to_category[r] for r in combined_ranks], dtype=object)

    # 4. Apply Spatial Categorization Smoothing (CIM MRMR §6.11) (TODO: Manually Verify)
    if (
        smoothing_radius is not None
        or k_neighbors_smoothing is not None
        or min_cluster_size > 1
    ):
        final_cats = smooth_resource_categories(
            grid_points=grid_points,
            categories=final_cats,
            smoothing_radius=smoothing_radius,
            k_neighbors=k_neighbors_smoothing,
            min_cluster_size=min_cluster_size,
            downgrade_isolated=downgrade_isolated,
            domain_col=domain_col,
            grid_domains=grid_domains,
        )

    return final_cats


def format_resource_statement(
    block_df: pd.DataFrame,
    category_col: str = "category",
    grade_col: str = "grade",
    tonnes_col: str = "tonnes",
    cutoff_grade: float = 0.0,
    grade_unit: str = "% Cu",
    tonnage_unit: str = "Mt",
    metal_unit: str = "kt",
    metal_factor: float = 0.01,
    commodity_price: Optional[str] = None,
    metallurgical_recovery: Optional[float] = None,
    rpeee_constraint: str = "Constrained within an optimized pit shell",
    reporting_basis: str = "exclusive",
    point_of_reference: str = "In situ",
) -> pd.DataFrame:
    """Formats an official Mineral Resource Statement adhering to significant figures rules.

    In accordance with CIM Definition Standards (2014), JORC Code (2012), and
    SEC S-K 1300 standards (TODO: Manually Verify):
    - Avoid False Precision: Tonnages, grades, and contained metal must be rounded
      to reflect the relative uncertainty of each classification tier:
        * Measured: 3 significant figures (or nearest deposit-scale precision)
        * Indicated: 2-3 significant figures
        * Measured + Indicated (M&I): Reported as subtotal (raw sum rounded to 3 sig figs)
        * Inferred: 1-2 significant figures, reported strictly separately from M&I.
    - Mandatory Footnote: Clarifies rounding and non-additivity.
    - RPEEE Condition: Requires reporting base-case economic cut-off, commodity price,
      metallurgical recovery, and spatial constraint (pit shell or stope shapes).
    - Inclusive vs. Exclusive Declaration: Declares whether Mineral Resources are reported
      exclusive of (additional to) or inclusive of Mineral Reserves as mandated by
      SEC Regulation S-K 1300 (§229.1303(b)(2)(ii)), JORC Code (2012, Clauses on Resource/Reserve Reporting), and CRIRSCO Template (Clause 39) (TODO: Manually Verify).
    - Point of Reference: Mandatory declaration under SEC Regulation S-K 1300
      (§229.1303(b)(1) / §229.1304(d)(1)), JORC Code (Clause 35), and CRIRSCO Template (Clause 38) (TODO: Manually Verify)
      specifying the reference point (e.g., "In situ", "Run-of-Mine", "Plant feed").

    Parameters
    ----------
    block_df : pd.DataFrame
        Block model DataFrame with category, grade, and tonnage columns.
    category_col : str, default "category"
        Column containing classification ("Measured", "Indicated", "Inferred").
    grade_col : str, default "grade"
        Column containing block grades.
    tonnes_col : str, default "tonnes"
        Column containing block tonnages.
    cutoff_grade : float, default 0.0
        Economic cutoff grade to apply (blocks below this are excluded).
    grade_unit : str, default "% Cu"
        Unit of the mineral grade.
    tonnage_unit : str, default "Mt"
        Reporting unit for ore tonnage ("Mt" or "kt").
    metal_unit : str, default "kt"
        Reporting unit for contained metal ("kt", "t", "koz").
    metal_factor : float, default 0.01
        Multiplier to convert (grade * tonnes) to raw metal tonnes. Default 0.01 for %.
    commodity_price : str, optional
        Economic commodity price assumption (e.g. "$3.80/lb Cu").
    metallurgical_recovery : float, optional
        Assumed metallurgical recovery percentage (e.g. 88.0%).
    rpeee_constraint : str, default "Constrained within an optimized pit shell"
        Spatial constraint applied to demonstrate RPEEE.
    reporting_basis : {"exclusive", "inclusive"}, default "exclusive"
        Mandatory statutory declaration under SEC S-K 1300 (§229.1303(b)(2)(ii)),
        JORC Code (2012, Clauses on Resource/Reserve Reporting), and CRIRSCO Template (Clause 39) (TODO: Manually Verify).
        - "exclusive": Mineral Resources are reported exclusive of (additional to) Mineral Reserves.
        - "inclusive": Mineral Resources are reported inclusive of Mineral Reserves.
    point_of_reference : str, default "In situ"
        Mandatory reference point under SEC S-K 1300 (§229.1303(b)(1)) and
        CRIRSCO Template (Clause 38) / JORC Code (Clause 35) (TODO: Manually Verify). Defaults to "In situ".

    Returns
    -------
    pd.DataFrame
        Formatted summary table compliant with international reporting disclosure,
        with metadata and mandatory footnotes accessible via `df.attrs["footnotes"]`.
    """
    if block_df.empty:
        raise ValueError("block_df cannot be empty.")

    basis = str(reporting_basis).strip().lower()
    if basis not in ("exclusive", "inclusive"):
        raise ValueError(
            f"Invalid reporting_basis '{reporting_basis}'. Must be either 'exclusive' or 'inclusive' "
            "under SEC S-K 1300 (§229.1303(b)(2)(ii)), JORC (Clause 19/38), and CRIRSCO (Clause 39)."
        )

    if not isinstance(point_of_reference, str) or not point_of_reference.strip():
        raise ValueError(
            "point_of_reference must be a non-empty string specifying the reference point "
            "(e.g., 'In situ', 'Run-of-Mine', or 'Plant feed') in compliance with "
            "SEC Regulation S-K 1300 (§229.1303(b)(1)) and CRIRSCO / JORC standards."
        )
    ref_point = point_of_reference.strip()

    # Filter by economic cutoff
    valid_blocks = block_df[block_df[grade_col] >= cutoff_grade].copy()

    # Define unit scaling factors
    t_scale = (
        1e6
        if tonnage_unit.upper() == "MT"
        else (1e3 if tonnage_unit.upper() == "KT" else 1.0)
    )
    m_unit = metal_unit.lower().strip()
    if m_unit == "kt":
        m_scale = 1e3
    elif m_unit == "mt":
        m_scale = 1e6
    elif m_unit == "t":
        m_scale = 1.0
    elif "koz" in m_unit:
        m_scale = 0.0311034768  # 1 koz = 0.0311034768 tonnes
    elif "moz" in m_unit:
        m_scale = 31.1034768  # 1 Moz = 31.1034768 tonnes
    elif "oz" in m_unit:
        m_scale = 31.1034768e-6
    else:
        m_scale = 1.0

    # Standard category groupings
    cat_names = {
        "measured": "Measured",
        "indicated": "Indicated",
        "inferred": "Inferred",
    }

    # Configuration of sig figs per category [tonnage_sigfigs, grade_sigfigs, metal_sigfigs]
    sigfig_rules = {
        "Measured": (3, 3, 3),
        "Indicated": (2, 2, 2),
        "Measured + Indicated": (3, 3, 3),
        "Inferred": (2, 2, 2),
    }

    # Extract raw data by standardized category
    raw_stats: Dict[str, Dict[str, float]] = {}
    standardized_cats = valid_blocks[category_col].astype(str).str.strip().str.lower()

    for key, formal_name in cat_names.items():
        sub = valid_blocks[standardized_cats == key]
        if len(sub) > 0:
            tonnes = float(sub[tonnes_col].sum())
            metal_raw = float((sub[tonnes_col] * sub[grade_col] * metal_factor).sum())
            grade = float(metal_raw / (tonnes * metal_factor)) if tonnes > 0 else 0.0
            raw_stats[formal_name] = {
                "tonnes": tonnes,
                "grade": grade,
                "metal": metal_raw,
            }
        else:
            raw_stats[formal_name] = {"tonnes": 0.0, "grade": 0.0, "metal": 0.0}

    # Calculate raw Measured + Indicated subtotal
    mi_tonnes = raw_stats["Measured"]["tonnes"] + raw_stats["Indicated"]["tonnes"]
    mi_metal = raw_stats["Measured"]["metal"] + raw_stats["Indicated"]["metal"]
    mi_grade = float(mi_metal / (mi_tonnes * metal_factor)) if mi_tonnes > 0 else 0.0
    raw_stats["Measured + Indicated"] = {
        "tonnes": mi_tonnes,
        "grade": mi_grade,
        "metal": mi_metal,
    }

    # Assemble formatted rows adhering to significant figures
    rows = []
    display_order = ["Measured", "Indicated", "Measured + Indicated", "Inferred"]

    for cat in display_order:
        stats = raw_stats[cat]
        t_sf, g_sf, m_sf = sigfig_rules[cat]

        t_val = stats["tonnes"] / t_scale
        g_val = stats["grade"]
        m_val = stats["metal"] / m_scale

        t_rnd = round_significant_figures(t_val, t_sf)
        g_rnd = round_significant_figures(g_val, g_sf)
        m_rnd = round_significant_figures(m_val, m_sf)

        rows.append(
            {
                "Classification": cat,
                f"Cutoff ({grade_unit})": f"{cutoff_grade:.2f}",
                f"Tonnage ({tonnage_unit})": f"{t_rnd:,.3g}",
                f"Grade ({grade_unit})": f"{g_rnd:.3g}",
                f"Contained Metal ({metal_unit})": f"{m_rnd:,.3g}",
            }
        )

    statement_df = pd.DataFrame(rows)

    # Mandatory Disclosure Footnotes
    basis_fn = (
        "6. Mineral Resources are reported exclusive of Mineral Reserves in accordance with "
        "SEC Regulation S-K 1300 (§229.1303(b)(2)(ii)) and JORC Code (2012, Clauses on Resource/Reserve Reporting) (TODO: Manually Verify)."
        if basis == "exclusive"
        else "6. Mineral Resources are reported inclusive of Mineral Reserves (Measured and Indicated "
        "resources include material modified to produce reserves)."
    )

    footnotes = [
        "1. Mineral Resources are reported in accordance with CIM Definition Standards (2014) / JORC Code (2012) (TODO: Manually Verify).",
        "2. Tonnages, grades, and contained metal are rounded to reflect relative estimation uncertainty. Totals may not sum due to rounding.",
        "3. Mineral Resources that are not Mineral Reserves do not have demonstrated economic viability.",
        "4. Inferred Mineral Resources have greater uncertainty and cannot be combined with Measured and Indicated Resources.",
        f"5. Reasonable Prospects for Eventual Economic Extraction (RPEEE): {rpeee_constraint}, "
        f"Cutoff Grade = {cutoff_grade:.2f}{grade_unit}"
        + (f", Commodity Price = {commodity_price}" if commodity_price else "")
        + (
            f", Metallurgical Recovery = {metallurgical_recovery:.1f}%"
            if metallurgical_recovery is not None
            else ""
        )
        + ".",
        basis_fn,
        f"7. Point of Reference: {ref_point} in compliance with SEC Regulation S-K 1300 (§229.1303(b)(1)) and CRIRSCO / JORC standards (TODO: Manually Verify).",
    ]
    statement_df.attrs["footnotes"] = footnotes
    statement_df.attrs["reporting_basis"] = basis
    statement_df.attrs["point_of_reference"] = ref_point

    return statement_df
