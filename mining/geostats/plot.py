"""Geostatistical visualizations and exploratory spatial data analysis plots."""

from __future__ import annotations

import warnings
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon, Rectangle as MplRectangle
from matplotlib.widgets import Button, CheckButtons, Slider
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

from ..exploration.capping import analyze_capping_thresholds
from ..exploration.compositing import analyze_sample_lengths
from .variograms import _draw_single_variogram_map


def _filter_bench_slice(
    block_model: pd.DataFrame,
    bench_z: Optional[float] = None,
    elevation_tolerance: float = 5.0,
    z_col: str = "z",
) -> pd.DataFrame:
    """Filters a block model DataFrame to a horizontal elevation bench slice."""
    if bench_z is None:
        return block_model
    if z_col not in block_model.columns:
        raise ValueError(
            f"z_col '{z_col}' not found in block_model for bench filtering."
        )
    df_plot = block_model[
        (block_model[z_col] >= bench_z - elevation_tolerance)
        & (block_model[z_col] <= bench_z + elevation_tolerance)
    ].copy()
    if len(df_plot) == 0:
        raise ValueError(
            f"No blocks found within elevation {bench_z} ± {elevation_tolerance} m."
        )
    return df_plot


def _validate_orthogonal_views(
    cross_section_view: str, long_section_view: str
) -> Tuple[str, str]:
    """Validates and standardizes viewing directions for orthogonal cross- and long-sections."""
    csv = cross_section_view.lower()
    if csv not in ["north", "south"]:
        raise ValueError("cross_section_view must be 'north' or 'south'.")
    lsv = long_section_view.lower()
    if lsv not in ["west", "east"]:
        raise ValueError("long_section_view must be 'west' or 'east'.")
    return csv, lsv


def _find_nearest_slice_coords(
    block_model: pd.DataFrame,
    bench_z: Optional[float] = None,
    section_y: Optional[float] = None,
    section_x: Optional[float] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
) -> Tuple[float, float, float]:
    """Finds exact nearest centroid coordinate values for orthogonal slices (bench_z, section_y, section_x)."""
    unique_z = np.sort(block_model[z_col].unique())
    unique_y = np.sort(block_model[y_col].unique())
    unique_x = np.sort(block_model[x_col].unique())

    target_z = (
        float(unique_z[np.argmin(np.abs(unique_z - bench_z))])
        if bench_z is not None
        else float(unique_z[len(unique_z) // 2])
    )
    target_y = (
        float(unique_y[np.argmin(np.abs(unique_y - section_y))])
        if section_y is not None
        else float(unique_y[len(unique_y) // 2])
    )
    target_x = (
        float(unique_x[np.argmin(np.abs(unique_x - section_x))])
        if section_x is not None
        else float(unique_x[len(unique_x) // 2])
    )
    return target_z, target_y, target_x


def plot_block_dimension_recommendation(
    recommendation: Dict[str, Any],
    drillholes: Optional[pd.DataFrame] = None,
    x_col: str = "x",
    y_col: str = "y",
    hole_id_col: Optional[str] = "hole_id",
    title: str = "Drillhole Spacing Analysis & Recommended Block Model Grid Dimensions",
    figsize: Tuple[float, float] = (15.0, 5.5),
) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]:
    """Generates dual-panel drillhole spacing and block model dimension justification plot.

    Standard CIM / NI 43-101 Item 14 and JORC Section 3 audit graphic supporting the Qualified
    Person's selection of block model grid dimensions (SME Handbook §4.5.3) (TODO: Manually Verify):
    - Panel 1: Drillhole collar plan map with nearest-neighbor spacing links, data bounding envelope,
      and recommended block model grid boundary with an SMU dimension callout.
    - Panel 2: Nearest-neighbor drillhole spacing distribution (histogram & KDE) with statutory
      reference thresholds (1/4, 1/3, and 1/2 nominal spacing) and selected block size marker.

    Parameters
    ----------
    recommendation : dict
        Output from `recommend_block_dimensions`.
    drillholes : pd.DataFrame, optional
        Original drillhole table. If None, uses collar coordinates cached in recommendation.
    x_col : str, default "x"
        Easting column name.
    y_col : str, default "y"
        Northing column name.
    hole_id_col : str, optional, default "hole_id"
        Borehole identifier column name.
    title : str, default "Drillhole Spacing Analysis & Recommended Block Model Grid Dimensions"
        Figure super title.
    figsize : tuple of (float, float), default (15.0, 5.5)
        Figure size in inches.

    Returns
    -------
    tuple of (plt.Figure, (plt.Axes, plt.Axes))
        Matplotlib figure and axes pair (ax_map, ax_dist).
    """
    if drillholes is not None and isinstance(drillholes, pd.DataFrame):
        if hole_id_col is not None and hole_id_col in drillholes.columns:
            collars_df = (
                drillholes.groupby(hole_id_col)[[x_col, y_col]].first().reset_index()
            )
        else:
            collars_df = (
                drillholes[[x_col, y_col]].drop_duplicates().reset_index(drop=True)
            )
        collars_xy = collars_df[[x_col, y_col]].to_numpy(dtype=float)
    else:
        collars_xy = recommendation.get("collars_xy")
        if collars_xy is None:
            raise ValueError(
                "Collar coordinates not found in recommendation and drillholes DataFrame not provided."
            )

    nn_dists = recommendation["nn_distances"]
    nom_spacing = recommendation["nominal_drill_spacing"]
    dx, dy, dz = recommendation["recommended_block_size"]
    x0, y0, _ = recommendation["recommended_origin"]
    gb = recommendation["grid_bounds"]
    db = recommendation["data_bounds"]
    nx, ny, nz = recommendation["recommended_n_blocks"]
    ratio_name = recommendation["ratio_name"]

    fig, (ax_map, ax_dist) = plt.subplots(1, 2, figsize=figsize)

    # -------------------------------------------------------------------------
    # Panel 1: Collar Plan & Block Model Extents
    # -------------------------------------------------------------------------
    # Draw nearest-neighbor connections
    tree = cKDTree(collars_xy)
    _, indices = tree.query(collars_xy, k=2)
    for i in range(len(collars_xy)):
        j = indices[i, 1]
        ax_map.plot(
            [collars_xy[i, 0], collars_xy[j, 0]],
            [collars_xy[i, 1], collars_xy[j, 1]],
            color="#9e9e9e",
            linestyle=":",
            linewidth=0.8,
            alpha=0.6,
            zorder=2,
        )

    # Drillhole collars
    ax_map.scatter(
        collars_xy[:, 0],
        collars_xy[:, 1],
        c="#1f77b4",
        s=45,
        edgecolors="black",
        linewidths=0.7,
        alpha=0.9,
        zorder=4,
        label=f"Drillhole Collars (N={len(collars_xy)})",
    )

    # Data bounding box
    ax_map.plot(
        [db["x_min"], db["x_max"], db["x_max"], db["x_min"], db["x_min"]],
        [db["y_min"], db["y_min"], db["y_max"], db["y_max"], db["y_min"]],
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.3,
        label="Data Envelope",
        zorder=3,
    )

    # Recommended block model grid boundary
    grid_rect = MplRectangle(
        (gb["x_min"], gb["y_min"]),
        gb["x_max"] - gb["x_min"],
        gb["y_max"] - gb["y_min"],
        linewidth=2.0,
        edgecolor="#2ca02c",
        facecolor="#2ca02c",
        alpha=0.08,
        label=f"Block Model Grid ({nx}x{ny}x{nz})",
        zorder=1,
    )
    ax_map.add_patch(grid_rect)
    ax_map.plot(
        [gb["x_min"], gb["x_max"], gb["x_max"], gb["x_min"], gb["x_min"]],
        [gb["y_min"], gb["y_min"], gb["y_max"], gb["y_max"], gb["y_min"]],
        color="#2ca02c",
        linewidth=1.8,
        zorder=3,
    )

    # SMU icon in bottom-left corner
    smu_x = gb["x_min"] + 0.05 * (gb["x_max"] - gb["x_min"])
    smu_y = gb["y_min"] + 0.05 * (gb["y_max"] - gb["y_min"])
    smu_rect = MplRectangle(
        (smu_x, smu_y),
        dx,
        dy,
        linewidth=1.5,
        edgecolor="#d62728",
        facecolor="#d62728",
        alpha=0.35,
        zorder=5,
    )
    ax_map.add_patch(smu_rect)
    ax_map.text(
        smu_x + dx * 1.2,
        smu_y + dy * 0.3,
        f"SMU Cell: {dx:.1f}m x {dy:.1f}m x {dz:.1f}m",
        fontsize=8.5,
        fontweight="bold",
        color="#d62728",
        zorder=6,
        bbox=dict(
            boxstyle="round,pad=0.2", facecolor="white", alpha=0.85, edgecolor="#d62728"
        ),
    )

    ax_map.set_xlabel("Easting (m)", fontsize=11, fontweight="bold")
    ax_map.set_ylabel("Northing (m)", fontsize=11, fontweight="bold")
    ax_map.set_title(
        f"Drillhole Collar Pattern & Recommended Grid Footprint\n(Nominal Spacing: {nom_spacing:.1f}m)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax_map.grid(True, linestyle=":", alpha=0.55)
    ax_map.set_aspect("equal", adjustable="datalim")
    ax_map.legend(loc="upper right", framealpha=0.92, fontsize=8.5)

    # -------------------------------------------------------------------------
    # Panel 2: Spacing Distribution & Sizing Rules
    # -------------------------------------------------------------------------
    d_min = float(np.min(nn_dists))
    d_max = float(np.max(nn_dists))
    if np.isclose(d_min, d_max) or (d_max - d_min < 1e-4):
        # Perfectly regular drill grid (all holes have identical nearest-neighbor spacing)
        hist_range = (max(0.0, d_min - 0.5 * d_min), d_max + 0.5 * d_max)
        bins = 15
    else:
        hist_range = None
        bins = min(30, max(8, len(nn_dists) // 3))

    counts, bin_edges, _ = ax_dist.hist(
        nn_dists,
        bins=bins,
        range=hist_range,
        color="#1f77b4",
        edgecolor="black",
        alpha=0.65,
        density=False,
        label="NN Spacing Frequency",
    )
    max_count = max(counts) if len(counts) > 0 else 1.0

    # Rule reference lines
    ax_dist.axvline(
        nom_spacing,
        color="#1f77b4",
        linestyle="-",
        linewidth=2.0,
        label=f"Nominal Spacing: {nom_spacing:.1f}m (Median)",
    )
    ax_dist.axvline(
        nom_spacing * 0.50,
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.8,
        label=f"1/2 Spacing: {nom_spacing*0.50:.1f}m (High Nugget / Conservative)",
    )
    ax_dist.axvline(
        nom_spacing * (1.0 / 3.0),
        color="#2ca02c",
        linestyle="--",
        linewidth=1.8,
        label=f"1/3 Spacing: {nom_spacing*(1.0/3.0):.1f}m (Standard Benchmark)",
    )
    ax_dist.axvline(
        nom_spacing * 0.25,
        color="#9467bd",
        linestyle="--",
        linewidth=1.8,
        label=f"1/4 Spacing: {nom_spacing*0.25:.1f}m (Low Nugget / High Continuity)",
    )

    # Highlight selected block size
    ax_dist.axvline(
        dx,
        color="#d62728",
        linestyle="-.",
        linewidth=2.5,
        label=f"Selected Block dx: {dx:.1f}m ({ratio_name})",
    )

    # Annotation callout box
    stats = recommendation["drill_spacing_stats"]
    info_text = (
        f"Sizing Decision Rationale:\n"
        f"• Nominal Spacing: {nom_spacing:.1f}m\n"
        f"• Spacing IQR: [{stats['p25']:.1f}m, {stats['p75']:.1f}m]\n"
        f"• Sizing Rule: {ratio_name}\n"
        f"• Block SMU (dx, dy, dz): {dx:.1f}m x {dy:.1f}m x {dz:.1f}m\n"
        f"• Mining Bench Height: {dz:.1f}m\n"
        f"• Total Blocks: {nx * ny * nz:,}"
    )
    ax_dist.text(
        0.97,
        0.58,
        info_text,
        transform=ax_dist.transAxes,
        fontsize=8.5,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="#f8f9fa",
            edgecolor="#ced4da",
            alpha=0.92,
        ),
    )

    ax_dist.set_xlabel(
        "Nearest-Neighbor Drillhole Distance (m)", fontsize=11, fontweight="bold"
    )
    ax_dist.set_ylabel("Count of Drillholes", fontsize=11, fontweight="bold")
    ax_dist.set_title(
        "Drillhole Spacing Distribution & Rule Thresholds (CIM / SME §4.5.3)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax_dist.grid(True, linestyle=":", alpha=0.55)
    ax_dist.legend(loc="upper right", framealpha=0.92, fontsize=8.2)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    return fig, (ax_map, ax_dist)


def plot_1d_variogram_model(
    experimental_data: Union[pd.DataFrame, Mapping[str, pd.DataFrame]],
    fitted_model: Optional[
        Union[Mapping[str, Any], Sequence[Mapping[str, Any]]]
    ] = None,
    grade_unit: str = "% Cu",
    distance_unit: str = "m",
    title: str = "Experimental Semivariogram and Fitted Model",
    show_pair_counts: bool = True,
    figsize: Tuple[float, float] = (9.0, 6.0),
    ax: Optional[plt.Axes] = None,
) -> Tuple[plt.Figure, Union[plt.Axes, Sequence[plt.Axes]]]:
    r"""Plots experimental semivariogram points against the fitted continuous theoretical curve.

    Standard publication-quality variogram diagnostic chart conforming to NI 43-101 and JORC
    reporting standards (TODO: Manually Verify):
    1. Upper panel: Experimental semivariance points \hat{\gamma}(h) with marker sizes
       proportional to pair counts, fitted continuous model curve, total sill line, and practical range indicator.
    2. Lower panel: Bar chart of sample pair counts |N(h)| informing each lag interval.
    3. Multi-directional overlay: Supports comparing multiple directional curves simultaneously.

    Parameters
    ----------
    experimental_data : pd.DataFrame or Mapping[str, pd.DataFrame]
        Experimental semivariogram table, or dictionary mapping directional labels to tables.
    fitted_model : dict or Sequence[dict], optional
        Output from fit_1d_variogram_model containing fitted parameters and curve coordinates.
    grade_unit : str, default "% Cu"
        Unit of mineral grade (used for variance axis label: e.g. "(% Cu)^2").
    distance_unit : str, default "m"
        Spatial separation distance unit (default "m").
    title : str, default "Experimental Semivariogram and Fitted Model"
        Figure title.
    show_pair_counts : bool, default True
        If True, displays lower sub-panel with pair counts per lag bin.
    figsize : Tuple[float, float], default (9.0, 6.0)
        Matplotlib figure dimensions.
    ax : plt.Axes, optional
        Existing Axes to draw on (only if show_pair_counts=False).

    Returns
    -------
    Tuple[plt.Figure, Union[plt.Axes, Sequence[plt.Axes]]]
        Figure and axes (or tuple of upper/lower axes).
    """
    if show_pair_counts and ax is None:
        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [3, 1]}
        )
    elif ax is not None:
        fig = ax.figure
        ax_top = ax
        ax_bot = None
    else:
        fig, ax_top = plt.subplots(1, 1, figsize=figsize)
        ax_bot = None

    is_multi = isinstance(experimental_data, Mapping)
    exp_dict = experimental_data if is_multi else {"Omnidirectional": experimental_data}

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    max_dist = 0.0
    for idx, (label, df_exp) in enumerate(exp_dict.items()):
        col = colors[idx % len(colors)]
        d_col = (
            "average_distance"
            if "average_distance" in df_exp.columns
            and df_exp["average_distance"].notna().any()
            else "nominal_lag"
        )
        sub_df = df_exp.dropna(subset=[d_col, "semivariance"])
        if sub_df.empty:
            continue
        h_vals = sub_df[d_col].to_numpy(dtype=float)
        g_vals = sub_df["semivariance"].to_numpy(dtype=float)
        pairs = (
            sub_df["pair_count"].to_numpy(dtype=float)
            if "pair_count" in sub_df.columns
            else np.full_like(h_vals, 20)
        )
        max_dist = max(max_dist, float(np.max(h_vals)))

        min_p, max_p = np.min(pairs), np.max(pairs)
        denom_p = max_p - min_p if max_p > min_p else 1.0
        pt_sizes = 35.0 + 70.0 * ((pairs - min_p) / denom_p)

        ax_top.scatter(
            h_vals,
            g_vals,
            s=pt_sizes,
            color=col,
            alpha=0.85,
            edgecolors="k",
            linewidths=0.7,
            label=f"{label} (Exp)",
            zorder=4,
        )

        if ax_bot is not None and "pair_count" in sub_df.columns:
            nom_lags = (
                sub_df["nominal_lag"].to_numpy(dtype=float)
                if "nominal_lag" in sub_df.columns
                else h_vals
            )
            lag_step = (
                float(nom_lags[1] - nom_lags[0])
                if len(nom_lags) > 1
                else (float(nom_lags[0]) if len(nom_lags) > 0 else 10.0)
            )
            total_group_w = lag_step * 0.75
            single_bar_w = total_group_w / max(1, len(exp_dict))
            shift = (idx - (len(exp_dict) - 1) / 2.0) * single_bar_w
            ax_bot.bar(
                nom_lags + shift,
                pairs,
                width=single_bar_w * 0.92,
                color=col,
                alpha=0.75,
                label=label,
                edgecolor="k",
                linewidth=0.4,
            )

    # Plot fitted model curve if provided
    if fitted_model is not None:
        models = [fitted_model] if isinstance(fitted_model, Mapping) else fitted_model
        for m_idx, m_dict in enumerate(models):
            c_curve = m_dict.get("fitted_curve")
            m_col = colors[m_idx % len(colors)]
            if c_curve is not None and isinstance(c_curve, pd.DataFrame):
                ax_top.plot(
                    c_curve["distance"],
                    c_curve["semivariance"],
                    color=m_col,
                    linestyle="-",
                    linewidth=2.0,
                    zorder=5,
                    label=f"Fitted {m_dict.get('model', 'Model').capitalize()} (c0={m_dict.get('nugget', 0):.2f}, c={m_dict.get('sill', 0):.2f}, a={m_dict.get('range', 0):.0f}{distance_unit})",
                )
            tot_sill = m_dict.get("total_sill")
            if tot_sill is not None:
                ax_top.axhline(
                    tot_sill,
                    color=m_col,
                    linestyle="--",
                    alpha=0.6,
                    label=f"Total Sill ({tot_sill:.2f})",
                )
            a_val = m_dict.get("range")
            if a_val is not None:
                ax_top.axvline(
                    a_val,
                    color=m_col,
                    linestyle=":",
                    alpha=0.6,
                    label=f"Range ({a_val:.0f}{distance_unit})",
                )

    ax_top.set_ylabel(
        f"Semivariance γ(h) ({grade_unit})²", fontsize=10, fontweight="bold"
    )
    ax_top.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax_top.grid(True, linestyle=":", alpha=0.5)
    ax_top.legend(loc="lower right", framealpha=0.9, fontsize=8)
    ax_top.set_ylim(bottom=0.0)

    if ax_bot is not None:
        ax_bot.set_xlabel(
            f"Separation Distance h ({distance_unit})", fontsize=10, fontweight="bold"
        )
        ax_bot.set_ylabel("Pairs |N(h)|", fontsize=9, fontweight="bold")
        ax_bot.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    return fig, ((ax_top, ax_bot) if ax_bot is not None else ax_top)


def plot_3d_variogram_model(
    anisotropy_model: Dict[str, Any],
    grade_unit: str = "% Cu",
    distance_unit: str = "m",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (16.0, 5.0),
) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes, plt.Axes]]:
    """Generates 3-panel publication-grade audit plot for 3D Geometric Anisotropy models.

    Conforms to CIM / JORC reporting standards for Section 3 Resource Estimation (TODO: Manually Verify):
    Displays experimental variogram points and continuous fitted theoretical curves for
    Major, Semi-Major, and Minor spatial axes, highlighting shared sill and nugget consistency.

    Parameters
    ----------
    anisotropy_model : dict
        Output from `fit_3d_variogram_model`.
    grade_unit : str, default "% Cu"
        Unit of mineral grade.
    distance_unit : str, default "m"
        Distance separation unit.
    title : str, optional
        Figure super title.
    figsize : tuple of (float, float), default (16.0, 5.0)
        Figure size in inches.

    Returns
    -------
    tuple of (plt.Figure, (plt.Axes, plt.Axes, plt.Axes))
        Matplotlib figure and 3-axes tuple.
    """
    model_name = anisotropy_model.get("model", "Spherical").capitalize()
    c0 = anisotropy_model["nugget"]
    c = anisotropy_model["sill"]
    tot_sill = anisotropy_model["total_sill"]
    a1, a2, a3 = anisotropy_model["ranges"]
    az, dip, plunge = anisotropy_model["angles"]
    dir_fits = anisotropy_model["directional_fits"]

    fig, (ax_maj, ax_semi, ax_min) = plt.subplots(1, 3, figsize=figsize, sharey=True)
    axes_list = [ax_maj, ax_semi, ax_min]
    names = ["major", "semi_major", "minor"]
    labels = [
        f"1. Major Axis (Range={a1:.1f}{distance_unit})",
        f"2. Semi-Major Axis (Range={a2:.1f}{distance_unit})",
        f"3. Minor Axis (Range={a3:.1f}{distance_unit})",
    ]
    colors = ["#d62728", "#ff7f0e", "#1f77b4"]

    for ax_d, d_name, d_lbl, d_col in zip(axes_list, names, labels, colors):
        d_dict = dir_fits[d_name]
        exp_df = d_dict["experimental_data"]
        curve_df = d_dict["fitted_curve"]
        d_range = d_dict["range"]
        d_r2 = d_dict["r2"]

        # Dist col
        dist_col = (
            "average_distance"
            if (
                "average_distance" in exp_df.columns
                and exp_df["average_distance"].notna().any()
            )
            else "nominal_lag"
        )
        v_mask = (exp_df[dist_col] > 0) & (exp_df["semivariance"].notna())
        sub = exp_df[v_mask]

        # Experimental points
        ax_d.scatter(
            sub[dist_col],
            sub["semivariance"],
            color=d_col,
            s=45,
            edgecolors="black",
            linewidths=0.7,
            alpha=0.85,
            zorder=4,
            label="Experimental γ(h)",
        )

        # Theoretical curve
        ax_d.plot(
            curve_df["distance"],
            curve_df["semivariance"],
            color=d_col,
            linewidth=2.2,
            zorder=3,
            label=f"{model_name} (a={d_range:.0f}{distance_unit}, R²={d_r2:.2f})",
        )

        # Shared total sill
        ax_d.axhline(
            tot_sill,
            color="black",
            linestyle="--",
            linewidth=1.2,
            alpha=0.6,
            label=f"Total Sill ({tot_sill:.2f})",
        )

        # Shared nugget
        ax_d.axhline(
            c0,
            color="gray",
            linestyle=":",
            linewidth=1.0,
            alpha=0.6,
            label=f"Nugget c0 ({c0:.2f})",
        )

        # Range marker
        ax_d.axvline(
            d_range,
            color=d_col,
            linestyle="-.",
            linewidth=1.3,
            alpha=0.75,
            label=f"Range a ({d_range:.0f}{distance_unit})",
        )

        ax_d.set_xlabel(
            f"Distance h ({distance_unit})", fontsize=10.5, fontweight="bold"
        )
        ax_d.set_title(d_lbl, fontsize=11, fontweight="bold", pad=8)
        ax_d.grid(True, linestyle=":", alpha=0.5)
        ax_d.legend(loc="lower right", framealpha=0.90, fontsize=8)
        ax_d.set_ylim(
            bottom=0.0,
            top=max(tot_sill * 1.35, float(exp_df["semivariance"].max()) * 1.15),
        )

    ax_maj.set_ylabel(
        f"Semivariance γ(h) ({grade_unit})²", fontsize=11, fontweight="bold"
    )

    sup_title = title or (
        f"3D Geometric Anisotropy Model ({model_name}) | "
        f"Ranges: ({a1:.0f}m, {a2:.0f}m, {a3:.0f}m) | "
        f"Angles: (Az {az:.0f}°, Dip {dip:.0f}°, Plunge {plunge:.0f}°)"
    )
    fig.suptitle(sup_title, fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    return fig, (ax_maj, ax_semi, ax_min)


def plot_variogram_map(
    variogram_map: Dict[str, Any],
    contour_levels: int = 14,
    overlay_ellipse: bool = True,
    grade_unit: str = "% Cu",
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Tuple[plt.Figure, Any]:
    """Plots centered 2D contour heatmap of gamma(hx, hy) with strike azimuth rays and ellipse.

    Standard commercial mining software diagnostic graphic (Supervisor / Datamine / Leapfrog)
    conforming to CIM / JORC exploration standards (TODO: Manually Verify).
    When variogram_map contains 3D slices (plane="all"), creates a 3-panel figure
    displaying Horizontal Plan (XY), Vertical E-W (XZ), and Vertical N-S (YZ) slices.

    Parameters
    ----------
    variogram_map : dict
        Output from `calculate_variogram_map`.
    contour_levels : int, default 14
        Number of continuous filled contour intervals.
    overlay_ellipse : bool, default True
        If True, draws detected Major Continuity Axis (red) and Minor Axis (blue).
    grade_unit : str, default "% Cu"
        Unit of mineral grade.
    title : str, optional
        Figure title.
    figsize : tuple of (float, float), optional
        Matplotlib figure dimensions.

    Returns
    -------
    tuple of (plt.Figure, Any)
        Matplotlib figure and axes handle (single Axes or array of 3 Axes if plane="all").
    """
    if variogram_map.get("plane") == "all":
        fig_dims = figsize if figsize is not None else (22.0, 7.0)
        fig, axes = plt.subplots(1, 3, figsize=fig_dims)
        plane_configs = [
            ("xy", "Horizontal Plan (XY)", axes[0]),
            ("xz", "Vertical E-W Section (XZ)", axes[1]),
            ("yz", "Vertical N-S Section (YZ)", axes[2]),
        ]
        for p_key, p_desc, p_ax in plane_configs:
            _draw_single_variogram_map(
                fig=fig,
                ax=p_ax,
                vmap=variogram_map[p_key],
                contour_levels=contour_levels,
                overlay_ellipse=overlay_ellipse,
                grade_unit=grade_unit,
                sub_title=f"{p_desc}\nMajor Orientation: {variogram_map[p_key]['estimated_major_azimuth']:.0f}°",
            )
        main_title = (
            title
            or "3D Orthogonal Variogram Surface Map Suite (SME §4.3, Leapfrog/Supervisor Equivalent)"
        )
        fig.suptitle(main_title, fontsize=12.5, fontweight="bold", y=1.02)
        fig.tight_layout()
        return fig, axes

    fig_dims = figsize if figsize is not None else (8.5, 7.5)
    fig, ax = plt.subplots(figsize=fig_dims)
    _draw_single_variogram_map(
        fig=fig,
        ax=ax,
        vmap=variogram_map,
        contour_levels=contour_levels,
        overlay_ellipse=overlay_ellipse,
        grade_unit=grade_unit,
        sub_title=title,
    )
    fig.tight_layout()
    return fig, ax


def plot_simulation_grade_tonnage_envelopes(
    envelopes_results: pd.DataFrame,
    grade_unit: str = "% Cu",
    tonnage_unit: str = "Mt",
    metal_unit: str = "kt",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (14, 6),
) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]:
    """Renders dual-panel Grade-Tonnage uncertainty envelope charts (Tonnage & Grade).

    Parameters
    ----------
    envelopes_results : pd.DataFrame
        DataFrame produced by compute_simulation_grade_tonnage_envelopes.
    grade_unit : str, default "% Cu"
        Grade display unit.
    tonnage_unit : str, default "Mt"
        Tonnage scale unit.
    metal_unit : str, default "kt"
        Contained metal scale unit.
    title : str, optional
        Figure title.
    figsize : Tuple[float, float], default (14, 6)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]
        Matplotlib figure and pair of axes (tonnage_ax, grade_ax).
    """
    if not isinstance(envelopes_results, pd.DataFrame):
        raise TypeError(
            f"envelopes_results must be a DataFrame, got {type(envelopes_results)}"
        )
    if "cutoff_grade" not in envelopes_results.columns:
        raise ValueError("envelopes_results must contain 'cutoff_grade' column")

    df = envelopes_results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    cogs = df["cutoff_grade"].values

    # Determine automatic scaling factor for tonnages if expressed in raw tonnes
    raw_max_t = df["tonnage_p10"].max()
    t_scale = (
        1e-6
        if raw_max_t > 1e5 and tonnage_unit == "Mt"
        else (1e-3 if raw_max_t > 1e4 and tonnage_unit == "kt" else 1.0)
    )

    t_p10 = df["tonnage_p10"].values * t_scale
    t_p50 = df["tonnage_p50"].values * t_scale
    t_p90 = df["tonnage_p90"].values * t_scale
    t_mean = df["tonnage_mean"].values * t_scale

    g_p10 = df["grade_p10"].values
    g_p50 = df["grade_p50"].values
    g_p90 = df["grade_p90"].values
    g_mean = df["grade_mean"].values

    # Left Panel: Ore Tonnage Risk Envelope vs Cut-off Grade
    ax1.plot(
        cogs,
        t_p50,
        color="#1565c0",
        linestyle="-",
        linewidth=2.2,
        label="P50 Expected Tonnage",
        zorder=3,
    )
    ax1.plot(
        cogs,
        t_p10,
        color="#0d47a1",
        linestyle="--",
        linewidth=1.4,
        label="P10 High / P90 Low Case",
        zorder=2,
    )
    ax1.plot(cogs, t_p90, color="#0d47a1", linestyle="--", linewidth=1.4, zorder=2)
    ax1.fill_between(
        cogs,
        t_p90,
        t_p10,
        color="#bbdefb",
        alpha=0.5,
        label="P10–P90 Uncertainty Envelope",
        zorder=1,
    )
    ax1.plot(
        cogs,
        t_mean,
        color="#757575",
        linestyle=":",
        linewidth=1.5,
        label="Mean Tonnage",
        zorder=2,
    )

    ax1.set_xlabel(f"Cut-off Grade ({grade_unit})", fontsize=11, fontweight="bold")
    ax1.set_ylabel(f"Ore Tonnage ({tonnage_unit})", fontsize=11, fontweight="bold")
    ax1.set_title(
        "Ore Tonnage Risk Envelope vs. Cut-off", fontsize=11, fontweight="bold"
    )
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", framealpha=0.95, fontsize=8)

    # Right Panel: Average Ore Grade Risk Envelope vs Cut-off Grade
    ax2.plot(
        cogs,
        g_p50,
        color="#2e7d32",
        linestyle="-",
        linewidth=2.2,
        label="P50 Expected Grade",
        zorder=3,
    )
    ax2.plot(
        cogs,
        g_p10,
        color="#1b5e20",
        linestyle="--",
        linewidth=1.4,
        label="P10 High / P90 Low Case",
        zorder=2,
    )
    ax2.plot(cogs, g_p90, color="#1b5e20", linestyle="--", linewidth=1.4, zorder=2)
    ax2.fill_between(
        cogs,
        g_p90,
        g_p10,
        color="#c8e6c9",
        alpha=0.5,
        label="P10–P90 Uncertainty Envelope",
        zorder=1,
    )
    ax2.plot(
        cogs,
        g_mean,
        color="#757575",
        linestyle=":",
        linewidth=1.5,
        label="Mean Grade",
        zorder=2,
    )

    ax2.set_xlabel(f"Cut-off Grade ({grade_unit})", fontsize=11, fontweight="bold")
    ax2.set_ylabel(f"Average Ore Grade ({grade_unit})", fontsize=11, fontweight="bold")
    ax2.set_title(
        "Average Ore Grade Risk Envelope vs. Cut-off", fontsize=11, fontweight="bold"
    )
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", framealpha=0.95, fontsize=8)

    sup_title = (
        title
        or "Conditional Simulation Grade–Tonnage Risk Envelopes (SME §4.6 / Rossi & Deutsch Ch. 12)"
    )
    fig.suptitle(sup_title, fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    return fig, (ax1, ax2)


def plot_declustering_methods_comparison(
    drillholes: pd.DataFrame,
    cell_sizes: Optional[Sequence[float]] = None,
    grade_col: str = "grade",
    x_col: str = "x",
    y_col: str = "y",
    z_col: Optional[str] = None,
    grade_unit: str = "% Cu",
    title: str = "Comparison of Declustering Approaches (Weighted vs Random vs Nearest)",
    figsize: Tuple[float, float] = (14.0, 5.5),
) -> Tuple[plt.Figure, Any]:
    """Plots comparative sensitivity curves and weight distributions across the three declustering methods.

    Contrasts Cell-Weighted Declustering, Random Sample Declustering, and Nearest-to-Center Declustering
    as presented in Navarra (2026, Section 4.1, Slides 64-67) (TODO: Manually Verify):
    - Left Panel: Sensitivity curves (Declustered Mean vs. Cell Size) for all 3 methods compared against naive mean.
    - Right Panel: Sample retention & weight histograms (showing 100% sample retention in Weighted vs subsampling in Random/Nearest).

    Parameters
    ----------
    drillholes : pd.DataFrame
        Table of drillholes containing spatial coordinates and grades.
    cell_sizes : Sequence[float], optional
        Sequence of cell sizes to evaluate.
    grade_col : str, default "grade"
        Grade column name.
    x_col, y_col, z_col : str
        Coordinate column names.
    grade_unit : str, default "% Cu"
        Grade unit label.
    title : str
        Figure title.
    figsize : Tuple[float, float], default (14.0, 5.5)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Any]
        Matplotlib Figure and Axes array.
    """
    # TODO: Implement plot_declustering_methods_comparison (Navarra 2026, Slides 64-67) (TODO: Manually Verify):
    # 1. Run weighted_cell_declustering, random_cell_declustering, and nearest_neighbour_cell_declustering across shared cell_sizes.
    # 2. Plot 2-panel figure:
    #    - Panel 1: Declustered Mean vs Cell Size for all three methods, with horizontal dashed line for naive sample mean.
    #    - Panel 2: Weight distribution or variance curves across methods.
    # 3. Format legends, axis labels, and title. Return (fig, axes).
    raise NotImplementedError(
        "plot_declustering_methods_comparison is planned for implementation."
    )


def plot_cell_declustering_curve(
    sensitivity_df: pd.DataFrame,
    naive_mean: float,
    optimal_cell_size: Optional[float] = None,
    grade_unit: str = "% Cu",
    title: str = "Cell Declustering Sensitivity Curve",
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (8.5, 4.8),
) -> Tuple[plt.Figure, plt.Axes]:
    """Plots the Declustered Mean vs. Cell Size optimization curve.

    Standard NI 43-101 and JORC reporting chart (TODO: Manually Verify) justifying the selected
    declustering cell size and displaying the removal of high-grade spatial bias.

    Parameters
    ----------
    sensitivity_df : pd.DataFrame
        DataFrame with 'cell_size' and 'declustered_mean' columns from cell_declustering.
    naive_mean : float
        Unweighted arithmetic mean of sample assays for reference.
    optimal_cell_size : float, optional
        Selected optimal cell dimension. If None, chosen at minimum mean.
    grade_unit : str, default "% Cu"
        Unit label for mineral grade.
    title : str, default "Cell Declustering Sensitivity Curve"
        Plot title.
    ax : plt.Axes, optional
        Primary Matplotlib Axes if embedding in existing figure.
    figsize : Tuple[float, float], default (8.5, 4.8)
        Dimensions of figure if created.

    Returns
    -------
    Tuple[plt.Figure, plt.Axes]
        Matplotlib Figure and primary Axes.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    cell_sizes = sensitivity_df["cell_size"].to_numpy()
    means = sensitivity_df["declustered_mean"].to_numpy()

    if optimal_cell_size is None:
        opt_idx = int(sensitivity_df["declustered_mean"].idxmin())
        optimal_cell_size = float(cell_sizes[opt_idx])
        optimal_mean = float(means[opt_idx])
    else:
        opt_matches = sensitivity_df[
            np.isclose(sensitivity_df["cell_size"], optimal_cell_size)
        ]
        if len(opt_matches) > 0:
            optimal_mean = float(opt_matches["declustered_mean"].iloc[0])
        else:
            optimal_mean = float(np.interp(optimal_cell_size, cell_sizes, means))

    ax.plot(
        cell_sizes,
        means,
        color="#1f77b4",
        linewidth=2.2,
        marker="o",
        markersize=5,
        label="Declustered Mean",
    )

    ax.axhline(
        naive_mean,
        color="#d62728",
        linestyle="--",
        linewidth=1.8,
        label=f"Naive Sample Mean ({naive_mean:.3f}{grade_unit})",
    )

    ax.axvline(
        optimal_cell_size,
        color="#2ca02c",
        linestyle=":",
        linewidth=2.0,
        label=f"Selected Cell Size ({optimal_cell_size:.1f} m)",
    )

    ax.scatter(
        [optimal_cell_size],
        [optimal_mean],
        color="#2ca02c",
        s=140,
        marker="*",
        zorder=6,
        label=f"Optimal Mean ({optimal_mean:.3f}{grade_unit})",
    )

    bias_pct = (
        ((naive_mean - optimal_mean) / naive_mean) * 100.0 if naive_mean != 0 else 0.0
    )
    ax.annotate(
        f"Selected: {optimal_cell_size:.1f}m\nBias Removed: {bias_pct:+.1f}%",
        xy=(optimal_cell_size, optimal_mean),
        xytext=(15, -20),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.5),
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eafaf1", ec="#2ca02c", lw=1.2),
    )

    ax.set_xlabel("Declustering Cell Size (m)", fontsize=11, fontweight="bold")
    ax.set_ylabel(
        f"Declustered Mean Grade ({grade_unit})", fontsize=11, fontweight="bold"
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", framealpha=0.9, fontsize=9)
    fig.tight_layout()

    return fig, ax


def plot_grade_tonnage_curve(
    gt_data: Union[pd.DataFrame, Mapping[str, pd.DataFrame]],
    grade_unit: str = "% Cu",
    tonnage_unit: str = "Mt",
    title: str = "Grade–Tonnage Sensitivity Curve",
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (8.5, 5.0),
    show_metal: bool = False,
    realization_tables: Optional[Sequence[pd.DataFrame]] = None,
) -> Union[Tuple[plt.Figure, plt.Axes], Dict[str, Tuple[plt.Figure, plt.Axes]]]:
    """Plots standard dual-axis Grade–Tonnage sensitivity curves.

    Conforms to NI 43-101 (Item 14) and JORC Table 1 mineral reporting standards (TODO: Manually Verify):
    - Primary Y-axis (left): Ore Tonnage above cutoff (monotonically decreasing).
    - Secondary Y-axis (right): Average Grade above cutoff (monotonically increasing).
    - If a dictionary of models is provided, generates an individual, clean dual-axis
      plot for each model (avoiding multi-line overlapping clutter).
    - If `realization_tables` is provided, plots individual simulation realization trajectories
      and shaded P10–P90 uncertainty envelopes for both tonnage and grade.

    Parameters
    ----------
    gt_data : pd.DataFrame or Mapping[str, pd.DataFrame]
        Output of `grade_tonnage_table` with cutoff index, or a dictionary mapping
        model names to their respective grade-tonnage DataFrames.
    grade_unit : str, default "% Cu"
        Unit label for cutoff and average grades.
    tonnage_unit : str, default "Mt"
        Unit for ore tonnage: "Mt" (1e6 tonnes), "kt" (1e3 tonnes), or "tonnes" (1:1).
    title : str, default "Grade–Tonnage Sensitivity Curve"
        Plot title.
    ax : plt.Axes, optional
        Primary Matplotlib Axes for the plot (only applicable when gt_data is a single DataFrame).
    figsize : Tuple[float, float], default (8.5, 5.0)
        Figure dimensions if created.
    show_metal : bool, default False
        If True, plots metal recovery percentage.
    realization_tables : Sequence[pd.DataFrame], optional
        List of Grade-Tonnage DataFrames for individual conditional realizations,
        used to visualize joint grade-tonnage uncertainty.

    Returns
    -------
    Tuple[plt.Figure, plt.Axes] or Dict[str, Tuple[plt.Figure, plt.Axes]]
        If gt_data is a single DataFrame: (Figure, primary Axes).
        If gt_data is a dictionary: dict mapping model_name -> (Figure, primary Axes).
    """
    # Case A: Dictionary of Models -> Generate individual clean dual-axis plot per model
    if isinstance(gt_data, Mapping):
        figures = {}
        for model_name, df_m in gt_data.items():
            fig_m, ax_m = plot_grade_tonnage_curve(
                df_m,
                grade_unit=grade_unit,
                tonnage_unit=tonnage_unit,
                title=f"{title} - {model_name}",
                figsize=figsize,
                show_metal=show_metal,
                realization_tables=realization_tables,
            )
            figures[model_name] = (fig_m, ax_m)
        return figures

    # Case B: Single Model Dual-Axis Plot
    unit_divisors = {"mt": 1e6, "kt": 1e3, "tonnes": 1.0, "t": 1.0}
    t_divisor = unit_divisors.get(tonnage_unit.lower(), 1.0)

    if ax is None:
        fig, ax1 = plt.subplots(figsize=figsize)
    else:
        ax1 = ax
        fig = ax1.figure

    ax2 = ax1.twinx()

    cutoffs = np.asarray(gt_data.index, dtype=float)
    tonnes = gt_data["ore_tonnes"].to_numpy() / t_divisor
    grades = gt_data["ore_grade"].to_numpy()

    has_realizations = realization_tables is not None and len(realization_tables) > 0
    extra_handles = []
    extra_labels = []

    if has_realizations:
        r_tonnes = []
        r_grades = []
        for df_r in realization_tables:
            r_t = df_r.loc[cutoffs, "ore_tonnes"].to_numpy() / t_divisor
            r_g = df_r.loc[cutoffs, "ore_grade"].to_numpy()
            r_tonnes.append(r_t)
            r_grades.append(r_g)
            ax1.plot(cutoffs, r_t, color="#1f77b4", alpha=0.15, linewidth=0.8)
            ax2.plot(cutoffs, r_g, color="#d62728", alpha=0.15, linewidth=0.8)

        t_p10 = np.percentile(r_tonnes, 10, axis=0)
        t_p90 = np.percentile(r_tonnes, 90, axis=0)
        g_p10 = np.percentile(r_grades, 10, axis=0)
        g_p90 = np.percentile(r_grades, 90, axis=0)

        poly_t = ax1.fill_between(
            cutoffs,
            t_p10,
            t_p90,
            color="#1f77b4",
            alpha=0.20,
            label="Tonnage P10–P90 Range",
        )
        poly_g = ax2.fill_between(
            cutoffs,
            g_p10,
            g_p90,
            color="#d62728",
            alpha=0.20,
            label="Grade P10–P90 Range",
        )
        extra_handles.extend([poly_t, poly_g])
        extra_labels.extend(["Tonnage P10–P90 Range", "Grade P10–P90 Range"])

    t_label = (
        f"Expected Ore Tonnage ({tonnage_unit})"
        if has_realizations
        else f"Ore Tonnage ({tonnage_unit})"
    )
    g_label = (
        f"Expected Average Grade ({grade_unit})"
        if has_realizations
        else f"Average Grade ({grade_unit})"
    )

    line1 = ax1.plot(
        cutoffs,
        tonnes,
        color="#1f77b4",
        linewidth=2.5,
        marker="o",
        markersize=5,
        label=t_label,
    )
    line2 = ax2.plot(
        cutoffs,
        grades,
        color="#d62728",
        linewidth=2.5,
        marker="s",
        markersize=5,
        label=g_label,
    )

    if has_realizations:
        lines = [line1[0], extra_handles[0], line2[0], extra_handles[1]]
        labels = [t_label, extra_labels[0], g_label, extra_labels[1]]
    else:
        lines = line1 + line2
        labels = [l.get_label() for l in lines]

    if show_metal and "metal_recovery_pct" in gt_data.columns:
        metal_rec = gt_data["metal_recovery_pct"].to_numpy()
        line3 = ax1.plot(
            cutoffs,
            metal_rec * (tonnes.max() / 100.0) if tonnes.max() > 0 else metal_rec,
            color="#2ca02c",
            linewidth=1.8,
            linestyle="--",
            label="Metal Recovery (%)",
        )
        lines.append(line3[0])
        labels.append("Metal Recovery (%)")

    ax1.set_xlabel(f"Cutoff Grade ({grade_unit})", fontsize=11, fontweight="bold")
    ax1.set_ylabel(
        f"Ore Tonnage ({tonnage_unit})", fontsize=11, fontweight="bold", color="#1f77b4"
    )
    ax2.set_ylabel(
        f"Average Ore Grade ({grade_unit})",
        fontsize=11,
        fontweight="bold",
        color="#d62728",
    )
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(lines, labels, loc="center left", framealpha=0.9)

    ax1.set_title(title, fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig, ax1


def plot_polygonal_map(
    df: pd.DataFrame,
    boundary: Optional[Sequence[Tuple[float, float]]] = None,
    grade_col: str = "grade",
    vertices_col: str = "vertices",
    x_col: str = "x",
    y_col: str = "y",
    hole_id_col: str = "hole_id",
    title: str = "Polygonal Mineral Reserve Estimation",
    cmap: str = "viridis",
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plots 2D plan map of polygons of influence colored by grade with sample collars.

    Parameters
    ----------
    df : pd.DataFrame
        Estimated polygon table containing vertices and drillhole coordinates.
    boundary : Sequence[Tuple[float, float]], optional
        Closed polygon [(x, y), ...] representing the concession or pit boundary.
    grade_col : str, default "grade"
        Grade column name used for colormap shading.
    vertices_col : str, default "vertices"
        Column containing polygon vertex coordinate sequences.
    x_col : str, default "x"
        Easting coordinate column name.
    y_col : str, default "y"
        Northing coordinate column name.
    hole_id_col : str, default "hole_id"
        Drill hole label column name.
    title : str, default "Polygonal Mineral Reserve Estimation"
        Plot title.
    cmap : str, default "viridis"
        Matplotlib colormap name.
    ax : plt.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    plt.Axes
        Matplotlib axes with rendered polygonal map.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    grades = df[grade_col].values if not df.empty else np.array([0.0])
    norm = mcolors.Normalize(vmin=float(grades.min()), vmax=float(grades.max()))
    colormap = plt.get_cmap(cmap)

    patches = []
    colors = []

    if vertices_col in df.columns:
        for _, row in df.iterrows():
            verts = row[vertices_col]
            if verts is not None and len(verts) >= 3:
                poly = MplPolygon(verts, closed=True)
                patches.append(poly)
                colors.append(colormap(norm(row[grade_col])))

    if patches:
        p_coll = PatchCollection(
            patches,
            facecolors=colors,
            edgecolors="black",
            linewidths=0.75,
            alpha=0.85,
        )
        ax.add_collection(p_coll)

    # Plot sample collar points
    if x_col in df.columns and y_col in df.columns:
        ax.scatter(
            df[x_col],
            df[y_col],
            color="black",
            s=30,
            zorder=5,
            label="Drillhole Collars",
        )
        if hole_id_col in df.columns:
            for _, row in df.iterrows():
                label = f"{row[hole_id_col]}\n({row[grade_col]:.2f})"
                ax.annotate(
                    label,
                    (row[x_col], row[y_col]),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=8,
                    fontweight="bold",
                    color="#212121",
                    zorder=6,
                )

    # Plot outer boundary if provided
    if boundary is not None and len(boundary) >= 3:
        b_poly = np.array(list(boundary) + [boundary[0]])
        ax.plot(
            b_poly[:, 0],
            b_poly[:, 1],
            color="red",
            linestyle="--",
            linewidth=2.0,
            label="Deposit Boundary",
            zorder=7,
        )

    # Colorbar
    sm = cm.ScalarMappable(cmap=colormap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"Assay Grade ({grade_col})", fontsize=11)

    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel("Easting (m)", fontsize=11)
    ax.set_ylabel("Northing (m)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right")
    ax.autoscale()
    ax.set_aspect("equal", adjustable="datalim")

    return ax


def plot_simulation_variogram_reproduction(
    variogram_reproduction_results: pd.DataFrame,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (12, 6),
) -> Tuple[plt.Figure, Any]:
    """Renders the variogram reproduction validation chart for conditional simulations.

    Displays:
    - Theoretical input variogram model curve (thick solid dark red line).
    - Individual realization semivariograms (thin semi-transparent blue lines).
    - Realization ensemble mean curve (dashed navy line) and P10-P90 uncertainty band.

    Parameters
    ----------
    variogram_reproduction_results : pd.DataFrame
        DataFrame produced by check_simulation_variogram_reproduction.
    title : str, optional
        Plot title.
    figsize : Tuple[float, float], default (12, 6)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Any]
        Matplotlib figure and axes.
    """
    if not isinstance(variogram_reproduction_results, pd.DataFrame):
        raise TypeError(
            f"variogram_reproduction_results must be a DataFrame, got {type(variogram_reproduction_results)}"
        )
    if "lag" not in variogram_reproduction_results.columns:
        raise ValueError("variogram_reproduction_results must contain 'lag' column")

    df = variogram_reproduction_results
    fig, ax = plt.subplots(figsize=figsize)

    lags = df["lag"].values
    model_g = df["model_gamma"].values
    mean_g = df["mean_realization_gamma"].values
    p10_g = df["p10_gamma"].values
    p90_g = df["p90_gamma"].values

    # Plot individual realization curves
    real_cols = [c for c in df.columns if c.startswith("realization_")]
    first_real = True
    for c in real_cols:
        lbl = f"Realizations (N={len(real_cols)})" if first_real else None
        ax.plot(
            lags,
            df[c].values,
            color="#90caf9",
            alpha=0.35,
            linewidth=1.0,
            label=lbl,
            zorder=2,
        )
        first_real = False

    # Shaded P10-P90 uncertainty envelope
    ax.fill_between(
        lags,
        p10_g,
        p90_g,
        color="#bbdefb",
        alpha=0.45,
        label="P10–P90 Simulation Envelope",
        zorder=3,
    )

    # Realization ensemble mean curve
    ax.plot(
        lags,
        mean_g,
        color="#0d47a1",
        linestyle="--",
        linewidth=2.0,
        label="Simulation Ensemble Mean",
        zorder=4,
    )

    # Theoretical model curve
    ax.plot(
        lags,
        model_g,
        color="#b71c1c",
        linestyle="-",
        linewidth=2.5,
        label="Theoretical Variogram Model γ(h)",
        zorder=5,
    )

    # Total Sill line
    total_sill = float(df.attrs.get("total_sill", np.nanmax(model_g)))
    ax.axhline(
        total_sill,
        color="#424242",
        linestyle=":",
        linewidth=1.5,
        label=f"Total Sill ($C_0 + C$) = {total_sill:.3f}",
        zorder=1,
    )

    # Practical Range vertical line
    r_val = float(df.attrs.get("range_param", np.nan))
    if np.isfinite(r_val) and r_val > 0:
        ax.axvline(
            r_val,
            color="#ef6c00",
            linestyle="--",
            linewidth=1.2,
            label=f"Practical Range $a$ = {r_val:.1f} m",
            zorder=1,
        )

    # Summary callout box
    fluc = float(df.attrs.get("ergodic_fluctuation_pct", 0.0))
    verdict = df.attrs.get("reproduction_verdict", "N/A")
    v_model = df.attrs.get("variogram_model", "spherical")

    callout_text = (
        f"Simulation Spatial Validation\n"
        f"Realizations: {len(real_cols)}\n"
        f"Variogram Model: {v_model.capitalize()}\n"
        f"Total Sill: {total_sill:.3f}\n"
        f"Practical Range: {r_val:.1f} m\n"
        f"Ergodic Fluctuation: {fluc:.1f}%\n"
        f"Status: {verdict}"
    )
    ax.text(
        0.02,
        0.95,
        callout_text,
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=9,
        fontfamily="monospace",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="#ffffff",
            edgecolor="#b0bec5",
            alpha=0.9,
        ),
        zorder=10,
    )

    ax.set_xlabel("Separation Distance $h$ (m)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Semivariance $\\gamma(h)$", fontsize=11, fontweight="bold")
    chart_title = (
        title
        or "Conditional Simulation Variogram Reproduction & Ergodic Fluctuation (SME §4.6)"
    )
    ax.set_title(chart_title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlim(0, float(np.max(lags) * 1.02))
    ax.set_ylim(
        0,
        max(
            total_sill * 1.25,
            float(np.nanmax(p90_g) * 1.15) if len(p90_g) > 0 else total_sill * 1.25,
        ),
    )
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", framealpha=0.95, fontsize=8)

    plt.tight_layout()
    return fig, ax


def plot_duplicate_analysis(
    duplicate_results: pd.DataFrame,
    grade_unit: str = "% Cu",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (14, 6),
) -> Tuple[plt.Figure, Any]:
    """Generates dual-panel duplicate precision plots (Scatter + Cumulative HARD Curve).

    In accordance with NI 43-101 Form 43-101F1 Item 11 and JORC Code Table 1 (TODO: Manually Verify):
    - Left Panel: Original vs. Duplicate Scatter Plot with 1:1 line, RMA regression,
      and +/- 10% / 20% / 30% error envelopes.
    - Right Panel: Cumulative Frequency Plot of HARD values with the 90th percentile target line.

    Parameters
    ----------
    duplicate_results : pd.DataFrame
        DataFrame generated by analyze_assay_duplicates.
    grade_unit : str, default "% Cu"
        Grade display unit.
    title : str, optional
        Plot title.
    figsize : Tuple[float, float], default (14, 6)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Any]
        Matplotlib figure and pair of axes.
    """
    if not isinstance(duplicate_results, pd.DataFrame):
        raise TypeError(
            f"duplicate_results must be a DataFrame, got {type(duplicate_results)}"
        )
    if len(duplicate_results) == 0:
        raise ValueError("duplicate_results DataFrame is empty")

    pair_type = duplicate_results.attrs.get("pair_type", "pulp")
    hard_thresh = float(duplicate_results.attrs.get("hard_threshold_pct", 10.0))
    pct_meet = float(duplicate_results.attrs.get("pct_meeting_hard_threshold", 90.0))
    rma_slope = float(duplicate_results.attrs.get("rma_slope", 1.0))
    rma_icept = float(duplicate_results.attrs.get("rma_intercept", 0.0))
    r_corr = float(duplicate_results.attrs.get("pearson_correlation", 1.0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    orig = duplicate_results["original"].values
    dup = duplicate_results["duplicate"].values
    meets = duplicate_results["meets_hard_threshold"].values

    # Left Panel: Original vs Duplicate Scatter
    max_val = max(np.max(orig), np.max(dup)) * 1.08
    axis_line = np.linspace(0, max_val, 100)

    # 1:1 line
    ax1.plot(
        axis_line,
        axis_line,
        color="#212121",
        linestyle="--",
        linewidth=1.5,
        label="1:1 Equality",
        zorder=1,
    )

    # Error envelope (+/- HARD threshold)
    env_upper = axis_line * (
        1.0 + 2.0 * (hard_thresh / 100.0) / (1.0 - (hard_thresh / 100.0))
    )
    env_lower = axis_line * max(
        0.0, 1.0 - 2.0 * (hard_thresh / 100.0) / (1.0 + (hard_thresh / 100.0))
    )
    ax1.plot(
        axis_line,
        env_upper,
        color="#ef6c00",
        linestyle=":",
        linewidth=1.2,
        label=f"+{hard_thresh:.0f}% HARD Envelope",
        zorder=1,
    )
    ax1.plot(
        axis_line,
        env_lower,
        color="#ef6c00",
        linestyle=":",
        linewidth=1.2,
        label=f"-{hard_thresh:.0f}% HARD Envelope",
        zorder=1,
    )
    ax1.fill_between(
        axis_line, env_lower, env_upper, color="#fff3e0", alpha=0.3, zorder=0
    )

    # RMA regression line
    rma_y = rma_slope * axis_line + rma_icept
    ax1.plot(
        axis_line,
        rma_y,
        color="#1565c0",
        linestyle="-",
        linewidth=2.0,
        label=f"RMA: y = {rma_slope:.3f}x + {rma_icept:.3f}",
        zorder=2,
    )

    # Scatter points
    ax1.scatter(
        orig[meets],
        dup[meets],
        color="#2e7d32",
        alpha=0.6,
        s=35,
        zorder=3,
        label=f"Within HARD ({np.sum(meets)})",
    )
    if np.sum(~meets) > 0:
        ax1.scatter(
            orig[~meets],
            dup[~meets],
            color="#c62828",
            alpha=0.7,
            s=45,
            marker="^",
            zorder=4,
            label=f"Exceeding HARD ({np.sum(~meets)})",
        )

    ax1.set_xlim(0, max_val)
    ax1.set_ylim(0, max_val)
    ax1.set_xlabel(f"Original Assay ({grade_unit})", fontsize=11, fontweight="bold")
    ax1.set_ylabel(f"Duplicate Assay ({grade_unit})", fontsize=11, fontweight="bold")
    ax1.set_title(
        f"{pair_type.capitalize()} Duplicates: Original vs. Duplicate Scatter",
        fontsize=11,
        fontweight="bold",
    )
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", framealpha=0.95, fontsize=8)

    # Right Panel: Cumulative Frequency of HARD (%)
    hard_vals = np.sort(duplicate_results["hard_pct"].values)
    cum_freq = np.linspace(0.0, 100.0, len(hard_vals))

    ax2.plot(
        hard_vals,
        cum_freq,
        color="#303f9f",
        linewidth=2.2,
        label="Empirical HARD Distribution",
        zorder=2,
    )

    # 90% horizontal target line
    ax2.axhline(
        90.0,
        color="#c62828",
        linestyle="--",
        linewidth=1.8,
        label="90% Regulatory Threshold",
        zorder=1,
    )
    # Target HARD vertical line
    ax2.axvline(
        hard_thresh,
        color="#ef6c00",
        linestyle="--",
        linewidth=1.8,
        label=f"{hard_thresh:.0f}% Target HARD",
        zorder=1,
    )

    # Highlight intersection
    ax2.scatter([hard_thresh], [pct_meet], color="#c62828", s=90, zorder=5)
    ax2.annotate(
        f"  {pct_meet:.1f}% ≤ {hard_thresh:.0f}% HARD",
        xy=(hard_thresh, pct_meet),
        xytext=(hard_thresh + 2, pct_meet - 8),
        fontsize=9,
        fontweight="bold",
        color="#c62828",
        arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.2),
        zorder=6,
    )

    x_max = max(50.0, float(np.percentile(hard_vals, 98)))
    ax2.set_xlim(0, x_max)
    ax2.set_ylim(0, 105)
    ax2.set_xlabel(
        "Half Absolute Relative Difference - HARD (%)", fontsize=11, fontweight="bold"
    )
    ax2.set_ylabel("Cumulative Frequency (%)", fontsize=11, fontweight="bold")
    ax2.set_title(
        f"Cumulative Frequency of HARD ({pair_type.capitalize()} Precision)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", framealpha=0.95, fontsize=8)

    # Summary callout box on right panel
    callout_text = (
        f"{pair_type.capitalize()} Duplicate Precision\n"
        f"Total Pairs (N): {len(duplicate_results)}\n"
        f"Pearson Correlation (r): {r_corr:.3f}\n"
        f"RMA Slope: {rma_slope:.3f}\n"
        f"HARD Threshold: ≤ {hard_thresh:.0f}%\n"
        f"Pairs Meeting: {pct_meet:.1f}% (Target: ≥ 90%)\n"
        f"Verdict: {'PASSED' if pct_meet >= 90.0 else 'ACTION REQUIRED'}"
    )
    ax2.text(
        0.03,
        0.95,
        callout_text,
        transform=ax2.transAxes,
        verticalalignment="top",
        fontsize=9,
        fontfamily="monospace",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="#ffffff",
            edgecolor="#b0bec5",
            alpha=0.9,
        ),
        zorder=10,
    )

    sup_title = (
        title
        or f"Drillhole Assay Duplicate Precision Assessment ({pair_type.capitalize()} Splits - NI 43-101 / JORC)"
    )
    fig.suptitle(sup_title, fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    return fig, (ax1, ax2)


def plot_blanks_performance(
    blanks_analysis_results: pd.DataFrame,
    grade_unit: str = "% Cu",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (14, 6),
) -> Tuple[plt.Figure, Any]:
    """Generates the chronological blank contamination scatter plot for NI 43-101 / JORC reports.

    Parameters
    ----------
    blanks_analysis_results : pd.DataFrame
        DataFrame generated by analyze_analytical_blanks.
    grade_unit : str, default "% Cu"
        Grade display unit.
    title : str, optional
        Plot title.
    figsize : Tuple[float, float], default (14, 6)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Any]
        Matplotlib figure and axes.
    """
    if not isinstance(blanks_analysis_results, pd.DataFrame):
        raise TypeError(
            f"blanks_analysis_results must be a DataFrame, got {type(blanks_analysis_results)}"
        )
    if len(blanks_analysis_results) == 0:
        raise ValueError("blanks_analysis_results DataFrame is empty")

    fig, ax = plt.subplots(figsize=figsize)

    df = blanks_analysis_results
    x = np.arange(1, len(df) + 1)
    y = df["measured_grade"].values

    lld = (
        float(df["detection_limit"].iloc[0])
        if "detection_limit" in df.columns
        else float(df.attrs.get("detection_limit", 0.001))
    )
    warn_thresh = (
        float(df["warning_threshold"].iloc[0])
        if "warning_threshold" in df.columns
        else lld * 3.0
    )
    fail_thresh = (
        float(df["failure_threshold"].iloc[0])
        if "failure_threshold" in df.columns
        else lld * 5.0
    )

    # Horizontal guide lines
    ax.axhline(
        lld,
        color="#546e7a",
        linestyle=":",
        linewidth=1.5,
        label=f"Detection Limit (LLD): {lld:.4f} {grade_unit}",
        zorder=1,
    )
    ax.axhline(
        warn_thresh,
        color="#ef6c00",
        linestyle="--",
        linewidth=1.5,
        label=f"Warning Threshold (3x LLD): {warn_thresh:.4f} {grade_unit}",
        zorder=1,
    )
    ax.axhline(
        fail_thresh,
        color="#c62828",
        linestyle="-",
        linewidth=2.0,
        label=f"Failure Threshold (5x LLD): {fail_thresh:.4f} {grade_unit}",
        zorder=1,
    )

    # Shaded acceptable zone
    x_span = [0.5, len(df) + 0.5]
    ax.fill_between(
        x_span,
        0,
        warn_thresh,
        color="#e8f5e9",
        alpha=0.4,
        label="Acceptable (≤ 3x LLD)",
    )
    ax.fill_between(
        x_span,
        warn_thresh,
        fail_thresh,
        color="#fff3e0",
        alpha=0.5,
        label="Warning (3x to 5x LLD)",
    )
    y_top = max(np.max(y) * 1.15, fail_thresh * 1.3)
    ax.fill_between(
        x_span,
        fail_thresh,
        y_top,
        color="#ffebee",
        alpha=0.4,
        label="Failure (> 5x LLD)",
    )

    # Scatter points by status
    pass_mask = df["is_pass"] if "is_pass" in df.columns else (y <= warn_thresh)
    warn_mask = (
        df["is_contamination_warning"]
        if "is_contamination_warning" in df.columns
        else ((y > warn_thresh) & (y <= fail_thresh))
    )
    fail_mask = (
        df["is_contamination_failure"]
        if "is_contamination_failure" in df.columns
        else (y > fail_thresh)
    )

    if pass_mask.any():
        ax.scatter(
            x[pass_mask],
            y[pass_mask],
            color="#2e7d32",
            marker="o",
            s=45,
            zorder=3,
            label=f"Compliant Blanks ({pass_mask.sum()})",
        )
    if warn_mask.any():
        ax.scatter(
            x[warn_mask],
            y[warn_mask],
            color="#ef6c00",
            marker="s",
            s=65,
            zorder=4,
            edgecolor="black",
            label=f"Warnings ({warn_mask.sum()})",
        )
    if fail_mask.any():
        ax.scatter(
            x[fail_mask],
            y[fail_mask],
            color="#c62828",
            marker="X",
            s=90,
            zorder=5,
            edgecolor="black",
            label=f"Failures ({fail_mask.sum()})",
        )

    ax.set_xlim(0.5, len(df) + 0.5)
    ax.set_ylim(0, y_top)

    # Statistics callout box
    n_tot = len(df)
    n_pass = int(pass_mask.sum())
    n_fail = int(fail_mask.sum())
    pass_pct = (n_pass / n_tot) * 100.0 if n_tot > 0 else 0.0
    max_val = float(np.max(y))

    callout_text = (
        f"Analytical Blanks Control\n"
        f"Total Blanks Inserted (N): {n_tot}\n"
        f"Detection Limit (LLD): {lld:.4f} {grade_unit}\n"
        f"Warning (3x LLD): {warn_thresh:.4f} {grade_unit}\n"
        f"Failure (5x LLD): {fail_thresh:.4f} {grade_unit}\n"
        f"Pass Rate: {pass_pct:.1f}%\n"
        f"Contamination Failures: {n_fail}\n"
        f"Max Blank Assay: {max_val:.4f} {grade_unit}\n"
        f"Compliance: {'PASSED (No Carryover)' if n_fail == 0 else 'ACTION REQUIRED (Contamination Detected)'}"
    )
    ax.text(
        0.02,
        0.95,
        callout_text,
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=9,
        fontfamily="monospace",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="#ffffff",
            edgecolor="#b0bec5",
            alpha=0.9,
        ),
        zorder=10,
    )

    ax.set_xlabel("Blank Sample Insertion Sequence", fontsize=11, fontweight="bold")
    ax.set_ylabel(f"Assayed Grade ({grade_unit})", fontsize=11, fontweight="bold")
    plot_title = (
        title or "Analytical Blank Performance - Cross-Contamination & Carryover Audit"
    )
    ax.set_title(plot_title, fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=8)

    plt.tight_layout()
    return fig, ax


def plot_crm_control_chart(
    crm_analysis_results: pd.DataFrame,
    standard_name: str,
    grade_unit: str = "% Cu",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (14, 6),
) -> Tuple[plt.Figure, Any]:
    """Renders an official Shewhart Quality Control Chart for a Certified Reference Material.

    Mandated by NI 43-101 Form 43-101F1 Item 11 and JORC Table 1 Section 1 (TODO: Manually Verify),
    displays chronological assay measurements against certified mean, warning (+/- 2*sigma), and
    failure (+/- 3*sigma) control thresholds. Color-codes compliant assays, warning flags, and
    critical failures.

    Parameters
    ----------
    crm_analysis_results : pd.DataFrame
        Audited table produced by analyze_crm_standards.
    standard_name : str
        Name of the specific standard to plot.
    grade_unit : str, default "% Cu"
        Grade display unit.
    title : str, optional
        Plot title. If None, automatically formatted with standard name.
    figsize : Tuple[float, float], default (14, 6)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Any]
        Matplotlib figure and axes.
    """
    if not isinstance(crm_analysis_results, pd.DataFrame):
        raise TypeError(
            f"crm_analysis_results must be a DataFrame, got {type(crm_analysis_results)}"
        )
    if "standard_id" not in crm_analysis_results.columns:
        raise ValueError("crm_analysis_results must contain 'standard_id' column")

    std_df = crm_analysis_results[
        crm_analysis_results["standard_id"] == standard_name
    ].copy()
    if len(std_df) == 0:
        available = (
            list(crm_analysis_results["standard_id"].unique())
            if len(crm_analysis_results) > 0
            else []
        )
        raise ValueError(
            f"Standard '{standard_name}' not found in crm_analysis_results. Available standards: {available}"
        )

    fig, ax = plt.subplots(figsize=figsize)

    c_mean = float(std_df["certified_mean"].iloc[0])
    c_std = float(std_df["certified_std"].iloc[0])
    x = np.arange(1, len(std_df) + 1)
    y = std_df["measured_grade"].values

    # Control Limits
    plus_2s = c_mean + 2.0 * c_std
    minus_2s = c_mean - 2.0 * c_std
    plus_3s = c_mean + 3.0 * c_std
    minus_3s = c_mean - 3.0 * c_std

    # Plot sequence line connecting points
    ax.plot(x, y, color="#9e9e9e", linestyle="-", linewidth=1.2, alpha=0.7, zorder=2)

    # Plot horizontal control lines
    ax.axhline(
        c_mean,
        color="#2e7d32",
        linestyle="-",
        linewidth=2.0,
        label=f"Certified Mean: {c_mean:.3f} {grade_unit}",
        zorder=1,
    )
    ax.axhline(
        plus_2s,
        color="#ef6c00",
        linestyle="--",
        linewidth=1.5,
        label="±2σ Warning Limit",
        zorder=1,
    )
    ax.axhline(minus_2s, color="#ef6c00", linestyle="--", linewidth=1.5, zorder=1)
    ax.axhline(
        plus_3s,
        color="#c62828",
        linestyle="-",
        linewidth=1.8,
        label="±3σ Failure Limit",
        zorder=1,
    )
    ax.axhline(minus_3s, color="#c62828", linestyle="-", linewidth=1.8, zorder=1)

    # Shaded control zones
    x_span = [0.5, len(std_df) + 0.5]
    ax.fill_between(
        x_span, minus_2s, plus_2s, color="#e8f5e9", alpha=0.4, label="Acceptable (±2σ)"
    )
    ax.fill_between(
        x_span, plus_2s, plus_3s, color="#fff3e0", alpha=0.6, label="Warning (2σ to 3σ)"
    )
    ax.fill_between(x_span, minus_3s, minus_2s, color="#fff3e0", alpha=0.6)
    y_top = max(np.max(y) * 1.05, plus_3s + c_std)
    y_bot = min(np.min(y) * 0.95, minus_3s - c_std)
    ax.fill_between(
        x_span, plus_3s, y_top, color="#ffebee", alpha=0.5, label="Failure (>3σ)"
    )
    ax.fill_between(x_span, y_bot, minus_3s, color="#ffebee", alpha=0.5)

    # Plot points by status
    pass_mask = std_df["status"] == "Pass"
    warn_mask = std_df["status"].str.startswith("Warning")
    fail_mask = std_df["status"].str.startswith("Failure")

    if pass_mask.any():
        ax.scatter(
            x[pass_mask],
            y[pass_mask],
            color="#2e7d32",
            marker="o",
            s=45,
            zorder=4,
            label=f"Pass ({pass_mask.sum()})",
        )
    if warn_mask.any():
        ax.scatter(
            x[warn_mask],
            y[warn_mask],
            color="#ef6c00",
            marker="s",
            s=65,
            zorder=5,
            edgecolor="black",
            label=f"Warning ({warn_mask.sum()})",
        )
    if fail_mask.any():
        ax.scatter(
            x[fail_mask],
            y[fail_mask],
            color="#c62828",
            marker="X",
            s=90,
            zorder=6,
            edgecolor="black",
            label=f"Failure ({fail_mask.sum()})",
        )

    ax.set_xlim(0.5, len(std_df) + 0.5)
    ax.set_ylim(y_bot, y_top)

    # Summary callout box
    n_tot = len(std_df)
    n_pass = int(pass_mask.sum())
    n_fail = int(fail_mask.sum())
    pass_pct = (n_pass / n_tot) * 100.0 if n_tot > 0 else 0.0
    m_mean = float(np.mean(y))
    m_std = float(np.std(y, ddof=1)) if n_tot > 1 else 0.0
    bias_pct = ((m_mean - c_mean) / c_mean) * 100.0 if c_mean > 0 else 0.0

    callout_text = (
        f"CRM Standard: {standard_name}\n"
        f"Total Samples (N): {n_tot}\n"
        f"Certified: {c_mean:.3f} ± {c_std:.3f} {grade_unit}\n"
        f"Measured: {m_mean:.3f} ± {m_std:.3f} {grade_unit}\n"
        f"Mean Bias: {bias_pct:+.2f}%\n"
        f"Pass Rate: {pass_pct:.1f}%\n"
        f"Critical Failures: {n_fail}\n"
        f"Status: {'COMPLIANT' if pass_pct >= 95.0 and n_fail == 0 else 'ACTION REQUIRED'}"
    )
    ax.text(
        0.02,
        0.95,
        callout_text,
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=9,
        fontfamily="monospace",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="#ffffff",
            edgecolor="#b0bec5",
            alpha=0.9,
        ),
        zorder=10,
    )

    ax.set_xlabel(
        "Assay Submission / Insertion Sequence", fontsize=11, fontweight="bold"
    )
    ax.set_ylabel(f"Assayed Grade ({grade_unit})", fontsize=11, fontweight="bold")
    chart_title = (
        title
        or f"Shewhart Control Chart - CRM Standard {standard_name} (NI 43-101 / JORC Compliance)"
    )
    ax.set_title(chart_title, fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=8)

    plt.tight_layout()
    return fig, ax


def plot_cross_validation_diagnostics(
    cv_results: pd.DataFrame,
    grade_unit: str = "% Cu",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (14, 11),
) -> Tuple[plt.Figure, Any]:
    """Generates the four-panel regulatory cross-validation diagnostic dashboard.

    In accordance with CIM MRMR §6.10 and SME Mining Engineering Handbook (§4.5)
    (TODO: Manually Verify), renders:
    1. Actual vs. Estimated Grade Scatter Plot:
       - Displays 1:1 line of perfect agreement and linear regression line.
       - Discloses Pearson correlation r, slope of regression, and RMSE.
    2. Residual Error vs. Estimated Grade Scatter Plot:
       - Tests for conditional bias / heteroscedasticity across the grade range.
    3. Standardized Residuals Q-Q Plot:
       - Checks whether standardized errors (e / sigma_K) follow theoretical standard normal N(0, 1).
    4. Estimation Error Distribution Histogram:
       - Shows error distribution with zero-error reference line and Normal curve fit.

    Parameters
    ----------
    cv_results : pd.DataFrame
        DataFrame generated by kriging_cross_validation containing 'actual', 'estimated',
        'error', and 'standardized_error'.
    grade_unit : str, default "% Cu"
        Grade display unit for axis labeling.
    title : str, optional
        Overall dashboard title.
    figsize : Tuple[float, float], default (14, 11)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Any]
        Matplotlib figure and array of 4 subplot axes.
    """
    req_cols = {"actual", "estimated", "error", "standardized_error"}
    missing = req_cols - set(cv_results.columns)
    if missing:
        raise ValueError(
            f"cv_results is missing required columns: {sorted(missing)}. "
            f"Must be generated by kriging_cross_validation."
        )

    valid_mask = (
        cv_results["actual"].notna()
        & cv_results["estimated"].notna()
        & cv_results["error"].notna()
    )
    if not np.any(valid_mask):
        raise ValueError(
            "cv_results does not contain any valid (non-NaN) estimated samples to plot."
        )

    df_valid = cv_results.loc[valid_mask].copy()
    actual = df_valid["actual"].to_numpy()
    estimated = df_valid["estimated"].to_numpy()
    error = df_valid["error"].to_numpy()

    std_err_valid = df_valid["standardized_error"].dropna().to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # -------------------------------------------------------------------------
    # Panel (0, 0): Actual vs. Estimated Grade Scatter Plot
    # -------------------------------------------------------------------------
    ax00 = axes[0, 0]
    ax00.scatter(
        estimated,
        actual,
        color="#2b5c8f",
        alpha=0.75,
        edgecolors="white",
        s=45,
        zorder=3,
        label="Cross-Validated Samples",
    )

    min_val = min(float(np.min(estimated)), float(np.min(actual)))
    max_val = max(float(np.max(estimated)), float(np.max(actual)))
    span = max_val - min_val
    plot_min = max(0.0, min_val - 0.05 * span)
    plot_max = max_val + 0.05 * span

    ax00.plot(
        [plot_min, plot_max],
        [plot_min, plot_max],
        color="#333333",
        linestyle="--",
        linewidth=1.5,
        label="1:1 Identity Line",
        zorder=2,
    )

    if len(estimated) >= 2 and np.var(estimated) > 1e-12:
        slope, intercept, r_val, _, _ = stats.linregress(estimated, actual)
        x_fit = np.linspace(plot_min, plot_max, 100)
        y_fit = slope * x_fit + intercept
        ax00.plot(
            x_fit,
            y_fit,
            color="#d9381e",
            linestyle="-",
            linewidth=1.8,
            label=f"Regression Fit (y = {slope:.2f}x + {intercept:.2f})",
            zorder=2,
        )
    else:
        slope, intercept, r_val = np.nan, np.nan, np.nan

    rmse = float(np.sqrt(np.mean(error**2)))
    me = float(np.mean(error))
    sor = cv_results.attrs.get("slope_of_regression", slope)
    sor_disp = sor if sor is not None and np.isfinite(sor) else slope

    text_00 = (
        f"N Samples: {len(estimated)}\n"
        f"Pearson r: {r_val:.3f}\n"
        f"Slope of Regr: {sor_disp:.3f}\n"
        f"RMSE: {rmse:.3f} {grade_unit}\n"
        f"Mean Error: {me:+.3f} {grade_unit}"
    )
    ax00.text(
        0.04,
        0.96,
        text_00,
        transform=ax00.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.5", facecolor="white", alpha=0.85, edgecolor="#cccccc"
        ),
    )

    ax00.set_xlim(plot_min, plot_max)
    ax00.set_ylim(plot_min, plot_max)
    ax00.set_xlabel(f"Estimated Grade [{grade_unit}]", fontsize=10, fontweight="bold")
    ax00.set_ylabel(f"Actual Grade [{grade_unit}]", fontsize=10, fontweight="bold")
    ax00.set_title(
        "Actual vs. Estimated Grade (Conditional Unbiasedness)",
        fontsize=11,
        fontweight="bold",
    )
    ax00.grid(True, linestyle=":", alpha=0.6)
    ax00.legend(loc="lower right", fontsize=8.5)

    # -------------------------------------------------------------------------
    # Panel (0, 1): Residual Error vs. Estimated Grade (Heteroscedasticity Check)
    # -------------------------------------------------------------------------
    ax01 = axes[0, 1]
    ax01.scatter(
        estimated,
        error,
        color="#4a7c59",
        alpha=0.75,
        edgecolors="white",
        s=45,
        zorder=3,
    )
    ax01.axhline(0.0, color="#333333", linestyle="--", linewidth=1.5, zorder=2)

    if len(estimated) >= 2 and np.var(estimated) > 1e-12:
        slope_err, intercept_err, r_err, _, _ = stats.linregress(estimated, error)
        x_err_fit = np.linspace(plot_min, plot_max, 100)
        y_err_fit = slope_err * x_err_fit + intercept_err
        ax01.plot(
            x_err_fit,
            y_err_fit,
            color="#d9381e",
            linestyle="-",
            linewidth=1.6,
            label=f"Drift Fit (slope = {slope_err:+.3f})",
        )
        ax01.legend(loc="upper right", fontsize=8.5)

    text_01 = (
        f"Mean Error: {me:+.3f} {grade_unit}\n"
        f"Error Std Dev: {float(np.std(error)):.3f} {grade_unit}\n"
        f"Zero-Bias Target: 0.0"
    )
    ax01.text(
        0.04,
        0.96,
        text_01,
        transform=ax01.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.5", facecolor="white", alpha=0.85, edgecolor="#cccccc"
        ),
    )

    ax01.set_xlim(plot_min, plot_max)
    ax01.set_xlabel(f"Estimated Grade [{grade_unit}]", fontsize=10, fontweight="bold")
    ax01.set_ylabel(
        f"Estimation Error (Actual - Estimated) [{grade_unit}]",
        fontsize=10,
        fontweight="bold",
    )
    ax01.set_title(
        "Residual Error vs. Estimated Grade (Conditional Bias)",
        fontsize=11,
        fontweight="bold",
    )
    ax01.grid(True, linestyle=":", alpha=0.6)

    # -------------------------------------------------------------------------
    # Panel (1, 0): Standardized Residuals Q-Q Plot
    # -------------------------------------------------------------------------
    ax10 = axes[1, 0]
    if len(std_err_valid) >= 3:
        (osm, osr), (slope_qq, intercept_qq, r_qq) = stats.probplot(
            std_err_valid, dist="norm"
        )
        ax10.scatter(
            osm,
            osr,
            color="#6b4c9a",
            alpha=0.8,
            edgecolors="white",
            s=45,
            zorder=3,
            label="Sample Quantiles",
        )
        x_qq = np.linspace(float(np.min(osm)), float(np.max(osm)), 100)
        ax10.plot(
            x_qq,
            slope_qq * x_qq + intercept_qq,
            color="#d9381e",
            linestyle="--",
            linewidth=1.8,
            label="Theoretical Fit",
            zorder=2,
        )

        mse = float(np.mean(std_err_valid))
        var_se = float(np.var(std_err_valid, ddof=1))
        text_10 = (
            f"Mean Std Error (MSE): {mse:+.3f} (Target ~ 0.0)\n"
            f"Var Std Error (Var(SE)): {var_se:.3f} (Target ~ 1.0)\n"
            f"Normal Correlation: {r_qq:.3f}"
        )
        ax10.text(
            0.04,
            0.96,
            text_10,
            transform=ax10.transAxes,
            fontsize=9,
            verticalalignment="top",
            bbox=dict(
                boxstyle="round,pad=0.5",
                facecolor="white",
                alpha=0.85,
                edgecolor="#cccccc",
            ),
        )
        ax10.legend(loc="lower right", fontsize=8.5)
    else:
        ax10.text(
            0.5, 0.5, "Insufficient samples for Q-Q plot", ha="center", va="center"
        )

    ax10.set_xlabel(
        "Theoretical Normal Quantiles N(0, 1)", fontsize=10, fontweight="bold"
    )
    ax10.set_ylabel(
        "Ordered Standardized Residuals (e / sigma_K)", fontsize=10, fontweight="bold"
    )
    ax10.set_title(
        "Standardized Residuals Q-Q Plot (Variogram Scaling Check)",
        fontsize=11,
        fontweight="bold",
    )
    ax10.grid(True, linestyle=":", alpha=0.6)

    # -------------------------------------------------------------------------
    # Panel (1, 1): Estimation Error Distribution Histogram
    # -------------------------------------------------------------------------
    ax11 = axes[1, 1]
    n_bins = max(5, min(30, int(len(error) / 3)))
    count, bins_hist, _ = ax11.hist(
        error,
        bins=n_bins,
        density=True,
        color="#457b9d",
        alpha=0.65,
        edgecolor="#1d3557",
        zorder=2,
        label="Error Histogram",
    )

    err_mean = float(np.mean(error))
    err_std = float(np.std(error))
    if err_std > 1e-9:
        x_norm = np.linspace(bins_hist[0], bins_hist[-1], 200)
        y_norm = stats.norm.pdf(x_norm, err_mean, err_std)
        ax11.plot(
            x_norm,
            y_norm,
            color="#e63946",
            linewidth=2.0,
            label=f"Normal Fit (mu={err_mean:.2f}, sigma={err_std:.2f})",
            zorder=3,
        )

    ax11.axvline(
        0.0, color="#333333", linestyle="--", linewidth=1.5, label="Zero Bias", zorder=4
    )
    ax11.axvline(
        err_mean,
        color="#e63946",
        linestyle=":",
        linewidth=1.8,
        label="Mean Error",
        zorder=4,
    )

    skewness = float(stats.skew(error)) if len(error) >= 3 else 0.0
    kurt = float(stats.kurtosis(error)) if len(error) >= 4 else 0.0
    text_11 = (
        f"Mean Error: {err_mean:+.3f} {grade_unit}\n"
        f"Std Dev: {err_std:.3f} {grade_unit}\n"
        f"Skewness: {skewness:+.2f}\n"
        f"Kurtosis: {kurt:+.2f}"
    )
    ax11.text(
        0.04,
        0.96,
        text_11,
        transform=ax11.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.5", facecolor="white", alpha=0.85, edgecolor="#cccccc"
        ),
    )

    ax11.set_xlabel(
        f"Estimation Error (Actual - Estimated) [{grade_unit}]",
        fontsize=10,
        fontweight="bold",
    )
    ax11.set_ylabel("Probability Density", fontsize=10, fontweight="bold")
    ax11.set_title("Estimation Error Distribution", fontsize=11, fontweight="bold")
    ax11.grid(True, linestyle=":", alpha=0.6)
    ax11.legend(loc="upper right", fontsize=8.5)

    dashboard_title = (
        title
        or "Kriging Model Cross-Validation Diagnostics (CIM MRMR §6.10, SME Ch. 4.5)"
    )
    fig.suptitle(dashboard_title, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])

    return fig, axes


def plot_block_model_grade_uncertainty(
    block_model: pd.DataFrame,
    grade_col: str = "estimated_grade",
    var_col: str = "kriging_variance",
    slice_axis: str = "z",
    slice_coord: Optional[float] = None,
    samples_xyz: Optional[np.ndarray] = None,
    sample_grades: Optional[np.ndarray] = None,
    grade_bins: Optional[Sequence[float]] = None,
    vmax_var: Optional[float] = None,
    vmin_var: float = 0.0,
    grade_cmap: str = "viridis",
    var_cmap: str = "magma_r",
    grade_unit: str = "% Cu",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (15.0, 6.0),
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Plots side-by-side audit comparing Estimated Grade vs. Kriging Estimation Variance.

    Parameters
    ----------
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates, block dimensions, grade, and variance.
    grade_col : str, default "estimated_grade"
        Column name for estimated block grade.
    var_col : str, default "kriging_variance"
        Column name for block kriging estimation variance.
    slice_axis : str, default "z"
        Axis orthogonal to slice plane ('x', 'y', or 'z').
    slice_coord : float, optional
        Target coordinate along slice_axis. Defaults to median coordinate.
    samples_xyz : np.ndarray, optional
        Sample composite coordinates for pierce-point overlay.
    sample_grades : np.ndarray, optional
        Sample composite grades for pierce-point overlay.
    grade_bins : Sequence[float], optional
        Discrete cutoff bins for grade coloring.
    vmax_var : float, optional
        Upper bound for kriging variance normalization. Setting vmax_var = total_sill (or C(0))
        anchors the variance scale to theoretical maximum uncertainty, preventing misleading
        color stretches across well-informed slices.
    vmin_var : float, default 0.0
        Lower bound for kriging variance normalization (collocated samples have theoretical variance 0).
    grade_cmap : str, default "viridis"
        Colormap name for estimated grade panel.
    var_cmap : str, default "magma_r"
        Colormap name for kriging variance panel.
    grade_unit : str, default "% Cu"
        Unit label for grade colorbar.
    title : str, optional
        Overall figure title.
    figsize : tuple of float, default (15.0, 6.0)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Sequence[plt.Axes]]
        Matplotlib figure and sequence of 2 axes (grade and variance).
    """
    slice_axis = slice_axis.lower()
    if slice_axis not in ["x", "y", "z"]:
        raise ValueError("slice_axis must be 'x', 'y', or 'z'.")
    for req in ["x", "y", "z", "dx", "dy", "dz", grade_col, var_col]:
        if req not in block_model.columns:
            raise ValueError(f"block_model is missing required column '{req}'.")

    u_col, v_col = [c for c in ["x", "y", "z"] if c != slice_axis]
    du_col, dv_col = f"d{u_col}", f"d{v_col}"

    unique_s = np.sort(block_model[slice_axis].unique())
    target_coord = (
        unique_s[np.argmin(np.abs(unique_s - slice_coord))]
        if slice_coord is not None
        else unique_s[len(unique_s) // 2]
    )
    df_slice = block_model[np.isclose(block_model[slice_axis], target_coord)]
    d_slice = float(df_slice[f"d{slice_axis}"].iloc[0]) if len(df_slice) > 0 else 5.0

    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)

    # 1. Grade Panel
    norm_grade, cmap_grade = _get_block_grade_norm_and_cmap(
        block_grades=block_model[grade_col].to_numpy(),
        sample_grades=sample_grades,
        grade_bins=grade_bins,
        cmap_name=grade_cmap,
    )
    pc_grade = _render_2d_block_patches(
        axes[0],
        df_slice,
        u_col,
        v_col,
        du_col,
        dv_col,
        grade_col,
        norm_grade,
        cmap_grade,
    )
    axes[0].set_title(
        f"Estimated Grade Z*(V) [{slice_axis.upper()} = {target_coord:.1f} m]",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_xlabel(f"{u_col.upper()} Coordinate [m]")
    axes[0].set_ylabel(f"{v_col.upper()} Coordinate [m]")
    axes[0].set_aspect("equal")
    axes[0].grid(True, linestyle=":", alpha=0.5, zorder=1)
    cb_g = fig.colorbar(
        pc_grade, ax=axes[0], orientation="vertical", shrink=0.85, pad=0.02
    )
    cb_g.set_label(f"Grade ({grade_unit})", fontsize=10, fontweight="bold")

    # 2. Variance Panel with theoretical scale anchoring
    valid_var = df_slice[var_col][np.isfinite(df_slice[var_col])]
    v_min_eff = float(vmin_var)
    if vmax_var is not None:
        v_max_eff = float(vmax_var)
    else:
        v_max_eff = float(np.max(valid_var)) if len(valid_var) > 0 else 1.0
    norm_var = mcolors.Normalize(vmin=v_min_eff, vmax=max(v_min_eff + 1e-6, v_max_eff))
    cmap_v = plt.get_cmap(var_cmap).copy()
    cmap_v.set_bad(color="#e0e0e0")

    pc_var = _render_2d_block_patches(
        axes[1], df_slice, u_col, v_col, du_col, dv_col, var_col, norm_var, cmap_v
    )
    axes[1].set_title(
        f"Kriging Estimation Variance σ_OK^2 [{slice_axis.upper()} = {target_coord:.1f} m]",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_xlabel(f"{u_col.upper()} Coordinate [m]")
    axes[1].set_ylabel(f"{v_col.upper()} Coordinate [m]")
    axes[1].set_aspect("equal")
    axes[1].grid(True, linestyle=":", alpha=0.5, zorder=1)
    cb_v = fig.colorbar(
        pc_var, ax=axes[1], orientation="vertical", shrink=0.85, pad=0.02
    )
    cb_v.set_label("Estimation Variance (σ²)", fontsize=10, fontweight="bold")

    # Drillhole pierce point overlay
    if samples_xyz is not None:
        axis_idx = {"x": 0, "y": 1, "z": 2}[slice_axis]
        u_idx = {"x": 0, "y": 1, "z": 2}[u_col]
        v_idx = {"x": 0, "y": 1, "z": 2}[v_col]
        mask_s = np.abs(samples_xyz[:, axis_idx] - target_coord) <= 0.5 * d_slice
        if np.any(mask_s):
            # Left: grade colormap
            c_g = sample_grades[mask_s] if sample_grades is not None else "black"
            axes[0].scatter(
                samples_xyz[mask_s, u_idx],
                samples_xyz[mask_s, v_idx],
                c=c_g,
                cmap=cmap_grade if sample_grades is not None else None,
                norm=norm_grade if sample_grades is not None else None,
                edgecolor="black",
                linewidth=0.8,
                s=35,
                zorder=4,
                label=f"Composites (±{0.5 * d_slice:.1f}m)",
            )
            axes[0].legend(loc="upper right", framealpha=0.8, fontsize=8)

            # Right: black markers indicating sampling locations
            axes[1].scatter(
                samples_xyz[mask_s, u_idx],
                samples_xyz[mask_s, v_idx],
                color="cyan",
                edgecolor="black",
                linewidth=0.8,
                s=35,
                zorder=4,
                label=f"Drillholes (±{0.5 * d_slice:.1f}m)",
            )
            axes[1].legend(loc="upper right", framealpha=0.8, fontsize=8)

    fig_title = (
        title
        or f"Block Model Grade vs. Geostatistical Estimation Uncertainty [{slice_axis.upper()} Slice]"
    )
    fig.suptitle(fig_title, fontsize=13, fontweight="bold")
    return fig, axes


def plot_block_model_3d_interactive(
    block_model: pd.DataFrame,
    grade_col: str = "estimated_grade",
    initial_cutoff: Optional[float] = None,
    samples_xyz: Optional[np.ndarray] = None,
    sample_grades: Optional[np.ndarray] = None,
    grade_bins: Optional[Sequence[float]] = None,
    tonnes_col: Optional[str] = "tonnes",
    cmap: str = "viridis",
    grade_unit: str = "% Cu",
    title: Optional[str] = None,
    elev: float = 28.0,
    azim: float = -55.0,
    figsize: Tuple[float, float] = (11.0, 9.0),
) -> Tuple[plt.Figure, Axes3D, Dict[str, Any]]:
    """Interactive 3D Block Model explorer with real-time sliders and metrics.

    Provides a live desktop exploration interface with:
    - 3D physical 1:1:1 aspect scaling, click-and-drag 360° rotation, and scroll zoom.
    - Interactive Cut-off Grade Slider to dynamically peel away waste blocks.
    - Interactive Max Elevation Slider to slice downward through benches / strip overburden.
    - Dynamic mining reconciliation HUD showing visible ore count, mean grade, and tonnage.
    - Reset View button to restore initial parameters.

    Parameters
    ----------
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates (x, y, z) and estimated grade.
    grade_col : str, default "estimated_grade"
        Grade column to visualize.
    initial_cutoff : float, optional
        Starting cut-off grade for the slider. Defaults to 25th percentile of ore grades.
    samples_xyz : np.ndarray, optional
        Exploration drillhole coordinates of shape (N, 3).
    sample_grades : np.ndarray, optional
        Drillhole composite grades for overlay.
    grade_bins : Sequence[float], optional
        Discrete cutoff thresholds for discrete color intervals.
    tonnes_col : str, optional, default "tonnes"
        Tonnage column for real-time mass calculations.
    cmap : str, default "viridis"
        Colormap name.
    grade_unit : str, default "% Cu"
        Unit label for grades and colorbars.
    title : str, optional
        Window and plot title.
    elev : float, default 28.0
        Initial camera elevation angle in degrees.
    azim : float, default -55.0
        Initial camera azimuth angle in degrees.
    figsize : tuple of float, default (11.0, 9.0)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Axes3D, Dict[str, Any]]
        Matplotlib Figure, 3D Axes, and dictionary containing references to interactive
        controls ('slider_cutoff', 'slider_elev', 'button_reset', 'update_func') to prevent
        garbage collection of widget callbacks.
    """
    for req in ["x", "y", "z", grade_col]:
        if req not in block_model.columns:
            raise ValueError(f"block_model is missing required column '{req}'.")

    x_all = block_model["x"].to_numpy()
    y_all = block_model["y"].to_numpy()
    z_all = block_model["z"].to_numpy()
    grades_all = block_model[grade_col].to_numpy()
    tonnes_all = (
        block_model[tonnes_col].to_numpy()
        if (tonnes_col and tonnes_col in block_model.columns)
        else None
    )
    valid_finite = np.isfinite(grades_all)

    valid_grades = grades_all[valid_finite]
    min_g = float(np.min(valid_grades)) if len(valid_grades) > 0 else 0.0
    max_g = float(np.max(valid_grades)) if len(valid_grades) > 0 else 1.0
    if initial_cutoff is None:
        init_c = (
            float(np.percentile(valid_grades, 25)) if len(valid_grades) > 0 else min_g
        )
    else:
        init_c = float(initial_cutoff)

    min_z = float(np.min(z_all))
    max_z = float(np.max(z_all))

    norm, color_map = _get_block_grade_norm_and_cmap(
        block_grades=valid_grades,
        sample_grades=sample_grades,
        grade_bins=grade_bins,
        cmap_name=cmap,
    )

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(bottom=0.20, top=0.93, left=0.05, right=0.88)

    init_mask = valid_finite & (grades_all >= init_c) & (z_all <= max_z)
    p = ax.scatter(
        x_all[init_mask],
        y_all[init_mask],
        z_all[init_mask],
        c=grades_all[init_mask],
        cmap=color_map,
        norm=norm,
        marker="s",
        s=45,
        alpha=0.75,
        edgecolors="none",
        label="Ore Blocks",
    )

    if samples_xyz is not None:
        c_dh = sample_grades if sample_grades is not None else "red"
        ax.scatter(
            samples_xyz[:, 0],
            samples_xyz[:, 1],
            samples_xyz[:, 2],
            c=c_dh,
            cmap=color_map if sample_grades is not None else None,
            norm=norm if sample_grades is not None else None,
            s=20,
            edgecolor="black",
            linewidth=0.6,
            zorder=5,
            label="Drillholes",
        )

    # Physical aspect ratio scaling
    span_x = max(1.0, float(np.ptp(x_all)))
    span_y = max(1.0, float(np.ptp(y_all)))
    span_z = max(1.0, float(np.ptp(z_all)))
    ax.set_box_aspect((span_x, span_y, span_z))
    ax.set_xlabel("Easting (X) [m]", labelpad=8)
    ax.set_ylabel("Northing (Y) [m]", labelpad=8)
    ax.set_zlabel("Elevation (Z) [m]", labelpad=8)
    ax.view_init(elev=elev, azim=azim)

    fig_title = title or "Interactive 3D Block Model Exploration"
    ax.set_title(fig_title, fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="upper left", framealpha=0.8)

    cbar_ax = fig.add_axes([0.90, 0.28, 0.025, 0.58])
    cbar = fig.colorbar(p, cax=cbar_ax)
    cbar.set_label(f"Block Grade ({grade_unit})", fontsize=10, fontweight="bold")

    info_box = ax.text2D(
        0.02,
        0.95,
        "",
        transform=ax.transAxes,
        fontsize=9,
        fontfamily="monospace",
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white",
            edgecolor="#cccccc",
            alpha=0.9,
        ),
    )

    escaped_unit = grade_unit.replace("%", "%%")
    ax_slider_c = fig.add_axes([0.18, 0.09, 0.52, 0.035])
    slider_cutoff = Slider(
        ax=ax_slider_c,
        label="Cut-off Grade",
        valmin=min_g,
        valmax=max_g,
        valinit=init_c,
        valfmt=f"%.2f {escaped_unit}",
        color="#2b5c8f",
    )

    ax_slider_z = fig.add_axes([0.18, 0.03, 0.52, 0.035])
    slider_elev = Slider(
        ax=ax_slider_z,
        label="Max Elevation",
        valmin=min_z,
        valmax=max_z,
        valinit=max_z,
        valfmt="%.1f m",
        color="#4a7c59",
    )

    ax_btn = fig.add_axes([0.76, 0.03, 0.12, 0.095])
    btn_reset = Button(ax_btn, "Reset\nControls", hovercolor="#e0e0e0")

    def update_plot(val=None):
        c_val = slider_cutoff.val
        z_val = slider_elev.val
        mask = valid_finite & (grades_all >= c_val) & (z_all <= z_val)
        n_vis = int(np.sum(mask))
        n_tot = int(np.sum(valid_finite))
        pct = (n_vis / n_tot * 100.0) if n_tot > 0 else 0.0

        if n_vis > 0:
            p._offsets3d = (x_all[mask], y_all[mask], z_all[mask])
            p.set_array(grades_all[mask])
            mean_g = float(np.mean(grades_all[mask]))
            tonnes_str = ""
            if tonnes_all is not None:
                t_vis = float(np.sum(tonnes_all[mask])) / 1e6
                tonnes_str = f"\nTonnage:    {t_vis:.2f} Mt"
            info_box.set_text(
                f"Visible:    {n_vis:,} / {n_tot:,} ({pct:.1f}%)\n"
                f"Mean Grade: {mean_g:.2f} {grade_unit}"
                f"{tonnes_str}"
            )
        else:
            p._offsets3d = (np.array([]), np.array([]), np.array([]))
            p.set_array(np.array([]))
            info_box.set_text(
                f"Visible: 0 / {n_tot:,} (0.0%)\n[No blocks above cut-off]"
            )

        fig.canvas.draw_idle()

    slider_cutoff.on_changed(update_plot)
    slider_elev.on_changed(update_plot)

    def reset_controls(event):
        slider_cutoff.reset()
        slider_elev.reset()
        ax.view_init(elev=elev, azim=azim)

    btn_reset.on_clicked(reset_controls)
    update_plot()

    controls = {
        "slider_cutoff": slider_cutoff,
        "slider_elev": slider_elev,
        "button_reset": btn_reset,
        "update_func": update_plot,
        "reset_func": reset_controls,
    }
    # Attach to figure to prevent Python garbage collection of callback references
    fig._interactive_controls = controls  # type: ignore[attr-defined]

    return fig, ax, controls


def plot_block_model_3d_isometric(
    block_model: pd.DataFrame,
    grade_col: str = "estimated_grade",
    cutoff_grade: Optional[float] = None,
    samples_xyz: Optional[np.ndarray] = None,
    sample_grades: Optional[np.ndarray] = None,
    grade_bins: Optional[Sequence[float]] = None,
    cmap: str = "viridis",
    grade_unit: str = "% Cu",
    title: Optional[str] = None,
    elev: float = 28.0,
    azim: float = -55.0,
    figsize: Tuple[float, float] = (10.0, 8.5),
) -> Tuple[plt.Figure, plt.Axes]:
    """Plots 3D Isometric View with cut-off filtering to reveal internal ore shoots."""
    for req in ["x", "y", "z", grade_col]:
        if req not in block_model.columns:
            raise ValueError(f"block_model is missing required column '{req}'.")

    # Filter by cutoff grade to avoid waste block occlusion
    valid_mask = np.isfinite(block_model[grade_col])
    if cutoff_grade is not None:
        valid_mask &= block_model[grade_col] >= cutoff_grade
    df_plot = block_model[valid_mask]

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")

    norm, color_map = _get_block_grade_norm_and_cmap(
        block_grades=block_model[grade_col].to_numpy(),
        sample_grades=sample_grades,
        grade_bins=grade_bins,
        cmap_name=cmap,
    )

    if len(df_plot) > 0:
        p = ax.scatter(
            df_plot["x"],
            df_plot["y"],
            df_plot["z"],
            c=df_plot[grade_col],
            cmap=color_map,
            norm=norm,
            marker="s",
            s=45,
            alpha=0.75,
            edgecolors="none",
            label=(
                f"Ore Blocks (≥ {cutoff_grade:.2f} {grade_unit})"
                if cutoff_grade
                else "Blocks"
            ),
        )
        cbar = fig.colorbar(p, ax=ax, shrink=0.7, pad=0.08)
        cbar.set_label(f"Grade ({grade_unit})", fontsize=10, fontweight="bold")

    if samples_xyz is not None:
        c_samples = sample_grades if sample_grades is not None else "red"
        ax.scatter(
            samples_xyz[:, 0],
            samples_xyz[:, 1],
            samples_xyz[:, 2],
            c=c_samples,
            cmap=color_map if sample_grades is not None else None,
            norm=norm if sample_grades is not None else None,
            s=20,
            edgecolor="black",
            linewidth=0.6,
            label="Drillholes",
            zorder=5,
        )

    ax.set_xlabel("Easting (X) [m]", labelpad=8)
    ax.set_ylabel("Northing (Y) [m]", labelpad=8)
    ax.set_zlabel("Elevation (Z) [m]", labelpad=8)
    ax.view_init(elev=elev, azim=azim)

    # Set physical aspect ratio scaling (1:1:1 physical dimensions)
    x_min, x_max = float(block_model["x"].min()), float(block_model["x"].max())
    y_min, y_max = float(block_model["y"].min()), float(block_model["y"].max())
    z_min, z_max = float(block_model["z"].min()), float(block_model["z"].max())
    span_x = max(1.0, x_max - x_min)
    span_y = max(1.0, y_max - y_min)
    span_z = max(1.0, z_max - z_min)
    ax.set_box_aspect((span_x, span_y, span_z))

    cutoff_str = (
        f" [Cut-off ≥ {cutoff_grade:.2f} {grade_unit}]"
        if cutoff_grade is not None
        else ""
    )
    fig_title = title or f"3D Block Model Isometric View{cutoff_str}"
    ax.set_title(fig_title, fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="upper left", framealpha=0.8)

    return fig, ax


def plot_block_model_bench_gallery(
    block_model: pd.DataFrame,
    grade_col: str = "estimated_grade",
    bench_elevations: Optional[Sequence[float]] = None,
    n_cols: int = 3,
    samples_xyz: Optional[np.ndarray] = None,
    sample_grades: Optional[np.ndarray] = None,
    grade_bins: Optional[Sequence[float]] = None,
    cmap: str = "viridis",
    grade_unit: str = "% Cu",
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Plots a multi-bench elevation gallery showing deposit morphology from surface to depth."""
    for req in ["x", "y", "z", "dx", "dy", "dz", grade_col]:
        if req not in block_model.columns:
            raise ValueError(f"block_model is missing required column '{req}'.")

    unique_z = np.sort(block_model["z"].unique())
    if bench_elevations is None:
        if len(unique_z) <= 6:
            chosen_z = unique_z
        else:
            indices = np.linspace(0, len(unique_z) - 1, 6, dtype=int)
            chosen_z = unique_z[indices]
    else:
        chosen_z = [
            unique_z[np.argmin(np.abs(unique_z - bz))] for bz in bench_elevations
        ]

    n_plots = len(chosen_z)
    n_cols = max(1, min(n_cols, n_plots))
    n_rows = int(np.ceil(n_plots / n_cols))

    fig_size = figsize or (5.5 * n_cols + 1.5, 4.8 * n_rows)
    fig, axes_flat = plt.subplots(
        n_rows, n_cols, figsize=fig_size, constrained_layout=True, squeeze=False
    )
    axes = axes_flat.ravel()

    norm, color_map = _get_block_grade_norm_and_cmap(
        block_grades=block_model[grade_col].to_numpy(),
        sample_grades=sample_grades,
        grade_bins=grade_bins,
        cmap_name=cmap,
    )

    last_pc = None
    for i, bz in enumerate(chosen_z):
        ax = axes[i]
        df_bench = block_model[np.isclose(block_model["z"], bz)]
        dz_val = float(df_bench["dz"].iloc[0]) if len(df_bench) > 0 else 5.0
        last_pc = _render_2d_block_patches(
            ax, df_bench, "x", "y", "dx", "dy", grade_col, norm, color_map
        )
        ax.set_title(f"Level Z = {bz:.1f} m", fontsize=10, fontweight="bold")
        ax.set_xlabel("Easting (X) [m]")
        ax.set_ylabel("Northing (Y) [m]")
        ax.set_aspect("equal")
        ax.grid(True, linestyle=":", alpha=0.5, zorder=1)

        if samples_xyz is not None and sample_grades is not None:
            mask_b = np.abs(samples_xyz[:, 2] - bz) <= 0.5 * dz_val
            if np.any(mask_b):
                ax.scatter(
                    samples_xyz[mask_b, 0],
                    samples_xyz[mask_b, 1],
                    c=sample_grades[mask_b],
                    cmap=color_map,
                    norm=norm,
                    edgecolor="black",
                    linewidth=0.8,
                    s=30,
                    zorder=4,
                )

    # Hide unused subplots
    for j in range(n_plots, len(axes)):
        axes[j].set_visible(False)

    if last_pc is not None:
        cbar = fig.colorbar(
            last_pc, ax=axes[:n_plots], orientation="vertical", shrink=0.85, pad=0.015
        )
        cbar.set_label(f"Block Grade ({grade_unit})", fontsize=10, fontweight="bold")

    fig_title = title or "3D Block Model Bench Depth Gallery (Elevation Slices)"
    fig.suptitle(fig_title, fontsize=13, fontweight="bold")
    return fig, axes[:n_plots]


def plot_block_model_orthogonal_slices(
    block_model: pd.DataFrame,
    grade_col: str = "estimated_grade",
    bench_z: Optional[float] = None,
    section_y: Optional[float] = None,
    section_x: Optional[float] = None,
    samples_xyz: Optional[np.ndarray] = None,
    sample_grades: Optional[np.ndarray] = None,
    grade_bins: Optional[Sequence[float]] = None,
    cross_section_view: str = "north",
    long_section_view: str = "west",
    cmap: str = "viridis",
    grade_unit: str = "% Cu",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (19.0, 5.8),
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Plots 3-panel orthogonal slices (Bench Plan, Cross-Section, Longitudinal Section).

    Standard reporting practice in NI 43-101 and JORC technical reports (TODO: Manually Verify):
    1. Bench Plan (X-Y at elevation Z = bench_z): Shows horizontal grade continuity looking down.
    2. Cross-Section (X-Z at northing Y = section_y): Shows vertical depth continuity across strike.
       - Looking North (default): West is left, East is right.
       - Looking South: East is left, West is right (X inverted).
    3. Longitudinal Section (Y-Z at easting X = section_x): Shows plunge along strike.
       - Looking West (default): South is left, North is right.
       - Looking East: North is left, South is right (Y inverted).

    Parameters
    ----------
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates (x, y, z), dimensions (dx, dy, dz),
        and the estimated grade column.
    grade_col : str, default "estimated_grade"
        Grade column to plot.
    bench_z : float, optional
        Target elevation for horizontal bench slice. If None, uses median block elevation.
    section_y : float, optional
        Target northing for cross-section slice. If None, uses median block northing.
    section_x : float, optional
        Target easting for longitudinal slice. If None, uses median block easting.
    samples_xyz : np.ndarray, optional
        Exploration composite coordinates of shape (N, 3) for overlay.
    sample_grades : np.ndarray, optional
        Composite grades of shape (N,) for overlay.
    grade_bins : Sequence[float], optional
        Discrete cutoff thresholds for discrete grade intervals.
    cross_section_view : str, default "north"
        Viewing direction for cross-section ("north" or "south").
    long_section_view : str, default "west"
        Viewing direction for longitudinal section ("west" or "east").
    cmap : str, default "viridis"
        Colormap name.
    grade_unit : str, default "% Cu"
        Unit label for grade colorbar.
    title : str, optional
        Figure title.
    figsize : tuple of float, default (19.0, 5.8)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Sequence[plt.Axes]]
        Matplotlib figure and sequence of 3 axes.
    """
    cross_section_view, long_section_view = _validate_orthogonal_views(
        cross_section_view, long_section_view
    )

    for req in ["x", "y", "z", "dx", "dy", "dz"]:
        if req not in block_model.columns:
            raise ValueError(f"block_model is missing required column '{req}'.")
    if grade_col not in block_model.columns:
        raise ValueError(f"block_model is missing grade column '{grade_col}'.")

    # Pick exact centroid coordinate slices
    target_z, target_y, target_x = _find_nearest_slice_coords(
        block_model,
        bench_z=bench_z,
        section_y=section_y,
        section_x=section_x,
        x_col="x",
        y_col="y",
        z_col="z",
    )

    # Shared normalization and colormap ensuring IDENTICAL scaling between blocks and drillholes
    norm, color_map = _get_block_grade_norm_and_cmap(
        block_grades=block_model[grade_col].to_numpy(),
        sample_grades=sample_grades,
        grade_bins=grade_bins,
        cmap_name=cmap,
    )

    fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)

    # 1. Bench Plan (X-Y at target_z)
    slice_bench = block_model[np.isclose(block_model["z"], target_z)]
    dz_val = float(slice_bench["dz"].iloc[0]) if len(slice_bench) > 0 else 5.0
    pc1 = _render_2d_block_patches(
        axes[0], slice_bench, "x", "y", "dx", "dy", grade_col, norm, color_map
    )
    axes[0].set_title(
        f"Bench Plan (Z = {target_z:.1f} m) [Looking Down]",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_xlabel("Easting (X) [m]")
    axes[0].set_ylabel("Northing (Y) [m]")
    axes[0].set_aspect("equal")

    # 2. Cross-Section (X-Z at target_y)
    slice_sec = block_model[np.isclose(block_model["y"], target_y)]
    dy_val = float(slice_sec["dy"].iloc[0]) if len(slice_sec) > 0 else 10.0
    _render_2d_block_patches(
        axes[1], slice_sec, "x", "z", "dx", "dz", grade_col, norm, color_map
    )
    view_cs_label = (
        "Looking North" if cross_section_view == "north" else "Looking South"
    )
    x_dir_label = (
        "Easting (X) [m] (← West | East →)"
        if cross_section_view == "north"
        else "Easting (X) [m] (← East | West →)"
    )
    axes[1].set_title(
        f"Cross-Section (Y = {target_y:.1f} m) [{view_cs_label}]",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_xlabel(x_dir_label)
    axes[1].set_ylabel("Elevation (Z) [m]")
    axes[1].set_aspect("equal")
    if cross_section_view == "south":
        axes[1].invert_xaxis()

    # 3. Longitudinal Section (Y-Z at target_x)
    slice_long = block_model[np.isclose(block_model["x"], target_x)]
    dx_val = float(slice_long["dx"].iloc[0]) if len(slice_long) > 0 else 10.0
    _render_2d_block_patches(
        axes[2], slice_long, "y", "z", "dy", "dz", grade_col, norm, color_map
    )
    view_ls_label = "Looking West" if long_section_view == "west" else "Looking East"
    y_dir_label = (
        "Northing (Y) [m] (← South | North →)"
        if long_section_view == "west"
        else "Northing (Y) [m] (← North | South →)"
    )
    axes[2].set_title(
        f"Longitudinal Section (X = {target_x:.1f} m) [{view_ls_label}]",
        fontsize=11,
        fontweight="bold",
    )
    axes[2].set_xlabel(y_dir_label)
    axes[2].set_ylabel("Elevation (Z) [m]")
    axes[2].set_aspect("equal")
    if long_section_view == "east":
        axes[2].invert_xaxis()

    # Drillhole composite overlay within corridor with EXACT MATCHING colormap and norm
    if samples_xyz is not None and sample_grades is not None:
        # Bench corridor
        mask_bench = np.abs(samples_xyz[:, 2] - target_z) <= 0.5 * dz_val
        if np.any(mask_bench):
            axes[0].scatter(
                samples_xyz[mask_bench, 0],
                samples_xyz[mask_bench, 1],
                c=sample_grades[mask_bench],
                cmap=color_map,
                norm=norm,
                edgecolor="black",
                linewidth=0.8,
                s=35,
                zorder=4,
                label=f"Composites (±{0.5 * dz_val:.1f}m)",
            )
            axes[0].legend(loc="upper right", framealpha=0.8, fontsize=8)

        # Cross-section corridor
        mask_sec = np.abs(samples_xyz[:, 1] - target_y) <= 0.5 * dy_val
        if np.any(mask_sec):
            axes[1].scatter(
                samples_xyz[mask_sec, 0],
                samples_xyz[mask_sec, 2],
                c=sample_grades[mask_sec],
                cmap=color_map,
                norm=norm,
                edgecolor="black",
                linewidth=0.8,
                s=35,
                zorder=4,
                label=f"Composites (±{0.5 * dy_val:.1f}m)",
            )
            axes[1].legend(loc="upper right", framealpha=0.8, fontsize=8)

        # Longitudinal section corridor
        mask_long = np.abs(samples_xyz[:, 0] - target_x) <= 0.5 * dx_val
        if np.any(mask_long):
            axes[2].scatter(
                samples_xyz[mask_long, 1],
                samples_xyz[mask_long, 2],
                c=sample_grades[mask_long],
                cmap=color_map,
                norm=norm,
                edgecolor="black",
                linewidth=0.8,
                s=35,
                zorder=4,
                label=f"Composites (±{0.5 * dx_val:.1f}m)",
            )
            axes[2].legend(loc="upper right", framealpha=0.8, fontsize=8)

    for ax in axes:
        ax.grid(True, linestyle=":", alpha=0.5, zorder=1)

    cbar = fig.colorbar(pc1, ax=axes, orientation="vertical", shrink=0.85, pad=0.015)
    cbar.set_label(f"Block Grade ({grade_unit})", fontsize=10, fontweight="bold")

    fig_title = title or "3D Block Model Orthogonal Slices & Drillhole Reconciliation"
    fig.suptitle(fig_title, fontsize=13, fontweight="bold")
    return fig, axes


def _plot_categorical_blocks_3d_interactive(
    block_model: pd.DataFrame,
    category_col: str,
    categories: Sequence[str],
    colors: Sequence[str],
    tonnes_col: Optional[str] = "tonnes",
    samples_xyz: Optional[np.ndarray] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    elev: float = 28.0,
    azim: float = -55.0,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (11.0, 9.0),
) -> Tuple[plt.Figure, Axes3D, Dict[str, Any]]:
    """Shared interactive 3D explorer with category toggles and elevation sliders."""
    if block_model.empty:
        raise ValueError("block_model cannot be empty.")
    for req in [x_col, y_col, z_col, category_col]:
        if req not in block_model.columns:
            raise ValueError(f"block_model is missing required column '{req}'.")

    bm = block_model.copy()
    cat_series = bm[category_col].astype(str).str.strip().str.lower()
    n_cats = len(categories)
    cat_to_code = {cat.lower(): i for i, cat in enumerate(categories)}
    default_code = n_cats - 1
    bm["_cat_code"] = cat_series.map(
        lambda s: cat_to_code.get(s, default_code)
    ).to_numpy(dtype=int)

    x_all = bm[x_col].to_numpy()
    y_all = bm[y_col].to_numpy()
    z_all = bm[z_col].to_numpy()
    codes_all = bm["_cat_code"].to_numpy()
    tonnes_all = (
        bm[tonnes_col].to_numpy() if (tonnes_col and tonnes_col in bm.columns) else None
    )

    min_z = float(np.min(z_all))
    max_z = float(np.max(z_all))

    cmap_cat = mcolors.ListedColormap(colors)
    bounds = np.arange(n_cats + 1) - 0.5
    norm_cat = mcolors.BoundaryNorm(bounds, ncolors=n_cats)

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(bottom=0.22, top=0.93, left=0.05, right=0.88)

    p = ax.scatter(
        x_all,
        y_all,
        z_all,
        c=codes_all,
        cmap=cmap_cat,
        norm=norm_cat,
        marker="s",
        s=45,
        alpha=0.75,
        edgecolors="none",
        label="Blocks",
    )

    if samples_xyz is not None and len(samples_xyz) > 0:
        samples_arr = np.asarray(samples_xyz, dtype=float)
        ax.scatter(
            samples_arr[:, 0],
            samples_arr[:, 1],
            samples_arr[:, 2],
            c="black",
            s=20,
            edgecolor="white",
            linewidth=0.5,
            label="Drillholes",
            zorder=5,
        )

    span_x = max(1.0, float(np.ptp(x_all)))
    span_y = max(1.0, float(np.ptp(y_all)))
    span_z = max(1.0, float(np.ptp(z_all)))
    ax.set_box_aspect((span_x, span_y, span_z))
    ax.set_xlabel("Easting (X) [m]", labelpad=8)
    ax.set_ylabel("Northing (Y) [m]", labelpad=8)
    ax.set_zlabel("Elevation (Z) [m]", labelpad=8)
    ax.view_init(elev=elev, azim=azim)

    fig_title = title or "Interactive 3D Block Model Exploration"
    ax.set_title(fig_title, fontsize=12, fontweight="bold", pad=12)

    legend_handles = [
        mpatches.Patch(facecolor=c, edgecolor="none", label=cat)
        for cat, c in zip(categories, colors)
    ]
    ax.legend(handles=legend_handles, loc="upper left", framealpha=0.85, fontsize=8)

    info_box = ax.text2D(
        0.02,
        0.95,
        "",
        transform=ax.transAxes,
        fontsize=9,
        fontfamily="monospace",
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white",
            edgecolor="#cccccc",
            alpha=0.9,
        ),
    )

    # Widgets
    ax_check = fig.add_axes([0.08, 0.03, 0.28, 0.12])
    check_cats = CheckButtons(
        ax=ax_check,
        labels=list(categories),
        actives=[True] * n_cats,
    )
    for txt in check_cats.labels:
        txt.set_fontsize(8)

    ax_slider_z = fig.add_axes([0.42, 0.09, 0.38, 0.035])
    slider_elev = Slider(
        ax=ax_slider_z,
        label="Max Elevation",
        valmin=min_z,
        valmax=max_z,
        valinit=max_z,
        valfmt="%.1f m",
        color="#4a7c59",
    )

    ax_btn = fig.add_axes([0.84, 0.03, 0.11, 0.095])
    btn_reset = Button(ax_btn, "Reset\nControls", hovercolor="#e0e0e0")

    def update_plot(val=None):
        active_flags = check_cats.get_status()
        z_val = slider_elev.val
        active_codes = {i for i, act in enumerate(active_flags) if act}

        mask = np.isin(codes_all, list(active_codes)) & (z_all <= z_val)
        n_vis = int(np.sum(mask))
        n_tot = len(x_all)
        pct = (n_vis / n_tot * 100.0) if n_tot > 0 else 0.0

        if n_vis > 0:
            p._offsets3d = (x_all[mask], y_all[mask], z_all[mask])
            p.set_array(codes_all[mask])
        else:
            p._offsets3d = (np.array([]), np.array([]), np.array([]))
            p.set_array(np.array([]))

        hud_lines = [f"Visible: {n_vis:,} / {n_tot:,} ({pct:.1f}%)"]
        if tonnes_all is not None:
            t_vis = float(np.sum(tonnes_all[mask])) / 1e6
            hud_lines.append(f"Tonnage: {t_vis:.2f} Mt")
        for i, cat in enumerate(categories):
            if i in active_codes:
                c_cnt = int(np.sum(mask & (codes_all == i)))
                c_pct = (c_cnt / n_vis * 100.0) if n_vis > 0 else 0.0
                hud_lines.append(f"• {cat}: {c_cnt:,} ({c_pct:.1f}%)")

        info_box.set_text("\n".join(hud_lines))
        fig.canvas.draw_idle()

    check_cats.on_clicked(update_plot)
    slider_elev.on_changed(update_plot)

    def reset_controls(event):
        slider_elev.reset()
        for i, act in enumerate(check_cats.get_status()):
            if not act:
                check_cats.set_active(i)
        ax.view_init(elev=elev, azim=azim)
        update_plot()

    btn_reset.on_clicked(reset_controls)
    update_plot()

    controls = {
        "check_cats": check_cats,
        "slider_elev": slider_elev,
        "button_reset": btn_reset,
        "btn_reset": btn_reset,
        "reset_func": reset_controls,
        "update_func": update_plot,
    }
    return fig, ax, controls


def _plot_categorical_blocks_3d_isometric(
    block_model: pd.DataFrame,
    category_col: str,
    categories: Sequence[str],
    colors: Sequence[str],
    active_categories: Optional[Sequence[str]] = None,
    bench_z: Optional[float] = None,
    elevation_tolerance: Optional[float] = None,
    samples_xyz: Optional[np.ndarray] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    elev: float = 28.0,
    azim: float = -55.0,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (10.0, 8.0),
) -> Tuple[plt.Figure, Axes3D]:
    """Shared static 3D isometric projection for categorical block models."""
    if block_model.empty:
        raise ValueError("block_model cannot be empty.")
    for req in [x_col, y_col, z_col, category_col]:
        if req not in block_model.columns:
            raise ValueError(f"block_model is missing required column '{req}'.")

    bm = block_model.copy()
    cat_series = bm[category_col].astype(str).str.strip().str.lower()
    n_cats = len(categories)
    cat_to_code = {cat.lower(): i for i, cat in enumerate(categories)}
    default_code = n_cats - 1
    bm["_cat_code"] = cat_series.map(
        lambda s: cat_to_code.get(s, default_code)
    ).to_numpy(dtype=int)

    mask = np.ones(len(bm), dtype=bool)
    if active_categories is not None:
        act_lower = {c.lower() for c in active_categories}
        mask &= cat_series.isin(act_lower)

    if bench_z is not None:
        tol = elevation_tolerance if elevation_tolerance is not None else 5.0
        mask &= (bm[z_col] >= bench_z - tol) & (bm[z_col] <= bench_z + tol)

    bm_vis = bm[mask]

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")

    cmap_cat = mcolors.ListedColormap(colors)
    bounds = np.arange(n_cats + 1) - 0.5
    norm_cat = mcolors.BoundaryNorm(bounds, ncolors=n_cats)

    if len(bm_vis) > 0:
        ax.scatter(
            bm_vis[x_col].to_numpy(),
            bm_vis[y_col].to_numpy(),
            bm_vis[z_col].to_numpy(),
            c=bm_vis["_cat_code"].to_numpy(),
            cmap=cmap_cat,
            norm=norm_cat,
            marker="s",
            s=45,
            alpha=0.75,
            edgecolors="none",
            label="Blocks",
        )

    if samples_xyz is not None and len(samples_xyz) > 0:
        samples_arr = np.asarray(samples_xyz, dtype=float)
        ax.scatter(
            samples_arr[:, 0],
            samples_arr[:, 1],
            samples_arr[:, 2],
            c="black",
            s=20,
            edgecolor="white",
            linewidth=0.5,
            label="Drillholes",
            zorder=5,
        )

    ax.set_xlabel("Easting (X) [m]", labelpad=8)
    ax.set_ylabel("Northing (Y) [m]", labelpad=8)
    ax.set_zlabel("Elevation (Z) [m]", labelpad=8)
    ax.view_init(elev=elev, azim=azim)

    span_x = max(1.0, float(np.ptp(bm[x_col])))
    span_y = max(1.0, float(np.ptp(bm[y_col])))
    span_z = max(1.0, float(np.ptp(bm[z_col])))
    ax.set_box_aspect((span_x, span_y, span_z))

    legend_handles = []
    tot_blocks = max(1, len(bm_vis))
    for i, (cat, c) in enumerate(zip(categories, colors)):
        count = int(np.sum(bm_vis["_cat_code"] == i))
        pct = count / tot_blocks * 100.0
        legend_handles.append(
            mpatches.Patch(
                facecolor=c, edgecolor="none", label=f"{cat} ({count:,} - {pct:.1f}%)"
            )
        )
    if samples_xyz is not None and len(samples_xyz) > 0:
        legend_handles.append(
            mlines.Line2D(
                [],
                [],
                color="black",
                marker="o",
                linestyle="None",
                markersize=5,
                label="Drillholes",
            )
        )
    ax.legend(handles=legend_handles, loc="upper left", framealpha=0.85, fontsize=8)

    fig_title = title or "3D Categorical Block Model Isometric View"
    ax.set_title(fig_title, fontsize=12, fontweight="bold", pad=12)
    return fig, ax


def _plot_categorical_bench_gallery(
    block_model: pd.DataFrame,
    category_col: str,
    categories: Sequence[str],
    colors: Sequence[str],
    bench_elevations: Optional[Sequence[float]] = None,
    n_cols: int = 3,
    samples_xyz: Optional[np.ndarray] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    dx_col: str = "dx",
    dy_col: str = "dy",
    dz_col: str = "dz",
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Shared multi-bench elevation gallery for categorical block models."""
    if block_model.empty:
        raise ValueError("block_model cannot be empty.")
    for req in [x_col, y_col, z_col, category_col]:
        if req not in block_model.columns:
            raise ValueError(f"block_model is missing required column '{req}'.")

    bm = block_model.copy()
    for c, dim_c in [(x_col, dx_col), (y_col, dy_col), (z_col, dz_col)]:
        if dim_c not in bm.columns:
            unq = np.sort(bm[c].unique())
            if len(unq) > 1:
                diffs = np.diff(unq)
                diffs = diffs[diffs > 1e-4]
                val = float(np.median(diffs)) if len(diffs) > 0 else 10.0
            else:
                val = 10.0
            bm[dim_c] = val

    n_cats = len(categories)
    cat_to_code = {cat.lower(): i for i, cat in enumerate(categories)}
    default_code = n_cats - 1
    cat_series = bm[category_col].astype(str).str.strip().str.lower()
    bm["_cat_code"] = cat_series.map(
        lambda s: cat_to_code.get(s, default_code)
    ).to_numpy(dtype=int)

    cmap_cat = mcolors.ListedColormap(colors)
    bounds = np.arange(n_cats + 1) - 0.5
    norm_cat = mcolors.BoundaryNorm(bounds, ncolors=n_cats)

    unique_z = np.sort(bm[z_col].unique())
    if bench_elevations is None:
        if len(unique_z) <= 6:
            chosen_z = unique_z
        else:
            indices = np.linspace(0, len(unique_z) - 1, 6, dtype=int)
            chosen_z = unique_z[indices]
    else:
        chosen_z = [
            unique_z[np.argmin(np.abs(unique_z - bz))] for bz in bench_elevations
        ]

    n_plots = len(chosen_z)
    n_cols = max(1, min(n_cols, n_plots))
    n_rows = int(np.ceil(n_plots / n_cols))

    fig_size = figsize or (5.5 * n_cols + 1.5, 4.8 * n_rows)
    fig, axes_flat = plt.subplots(
        n_rows, n_cols, figsize=fig_size, constrained_layout=True, squeeze=False
    )
    axes = axes_flat.ravel()

    for i, bz in enumerate(chosen_z):
        ax = axes[i]
        df_bench = bm[np.isclose(bm[z_col], bz)]
        dz_val = float(df_bench[dz_col].iloc[0]) if len(df_bench) > 0 else 5.0
        _render_2d_block_patches(
            ax, df_bench, x_col, y_col, dx_col, dy_col, "_cat_code", norm_cat, cmap_cat
        )
        if samples_xyz is not None and len(samples_xyz) > 0:
            samples_arr = np.asarray(samples_xyz, dtype=float)
            mask_dh = np.abs(samples_arr[:, 2] - bz) <= 0.5 * dz_val
            if np.any(mask_dh):
                ax.scatter(
                    samples_arr[mask_dh, 0],
                    samples_arr[mask_dh, 1],
                    c="black",
                    marker="^",
                    s=30,
                    zorder=5,
                )
        ax.set_title(f"Bench Elevation Z = {bz:.1f} m", fontsize=11, fontweight="bold")
        ax.set_xlabel("Easting (X) [m]")
        ax.set_ylabel("Northing (Y) [m]")
        ax.set_aspect("equal")
        ax.grid(True, linestyle=":", alpha=0.5, zorder=1)

    for j in range(n_plots, len(axes)):
        axes[j].axis("off")

    legend_handles = [
        mpatches.Patch(facecolor=c, edgecolor="none", label=cat)
        for cat, c in zip(categories, colors)
    ]
    if samples_xyz is not None and len(samples_xyz) > 0:
        legend_handles.append(
            mlines.Line2D(
                [],
                [],
                color="black",
                marker="^",
                linestyle="None",
                markersize=6,
                label="Drillhole",
            )
        )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(legend_handles),
        fontsize=9,
        framealpha=0.9,
    )

    fig_title = title or "Multi-Bench Depth Gallery"
    fig.suptitle(fig_title, fontsize=13, fontweight="bold", y=1.06)
    return fig, axes[:n_plots]


def _plot_categorical_blocks_orthogonal_slices(
    block_model: pd.DataFrame,
    category_col: str,
    categories: Sequence[str],
    colors: Sequence[str],
    bench_z: Optional[float] = None,
    section_y: Optional[float] = None,
    section_x: Optional[float] = None,
    samples_xyz: Optional[np.ndarray] = None,
    cross_section_view: str = "north",
    long_section_view: str = "west",
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    dx_col: str = "dx",
    dy_col: str = "dy",
    dz_col: str = "dz",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (19.0, 5.8),
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Shared 3-panel synchronized orthogonal slice renderer for categorical block models."""
    if block_model.empty:
        raise ValueError("block_model cannot be empty.")

    cross_section_view, long_section_view = _validate_orthogonal_views(
        cross_section_view, long_section_view
    )

    for req in [x_col, y_col, z_col]:
        if req not in block_model.columns:
            raise ValueError(
                f"block_model is missing required coordinate column '{req}'."
            )
    if category_col not in block_model.columns:
        raise ValueError(f"block_model is missing category column '{category_col}'.")

    bm = block_model.copy()

    # Estimate block dimensions if missing
    for c, dim_c in [(x_col, dx_col), (y_col, dy_col), (z_col, dz_col)]:
        if dim_c not in bm.columns:
            unq = np.sort(bm[c].unique())
            if len(unq) > 1:
                diffs = np.diff(unq)
                diffs = diffs[diffs > 1e-4]
                val = float(np.median(diffs)) if len(diffs) > 0 else 10.0
            else:
                val = 10.0
            bm[dim_c] = val

    n_cats = len(categories)
    cat_to_code = {cat.lower(): i for i, cat in enumerate(categories)}
    default_code = n_cats - 1
    cat_series = bm[category_col].astype(str).str.strip().str.lower()
    bm["_cat_code"] = cat_series.map(
        lambda s: cat_to_code.get(s, default_code)
    ).to_numpy(dtype=int)

    cmap_cat = mcolors.ListedColormap(colors)
    bounds = np.arange(n_cats + 1) - 0.5
    norm_cat = mcolors.BoundaryNorm(bounds, ncolors=n_cats)

    target_z, target_y, target_x = _find_nearest_slice_coords(
        bm,
        bench_z=bench_z,
        section_y=section_y,
        section_x=section_x,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
    )

    fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)

    # 1. Bench Plan (X-Y at target_z)
    slice_bench = bm[np.isclose(bm[z_col], target_z)]
    dz_val = float(slice_bench[dz_col].iloc[0]) if len(slice_bench) > 0 else 5.0
    _render_2d_block_patches(
        axes[0],
        slice_bench,
        x_col,
        y_col,
        dx_col,
        dy_col,
        "_cat_code",
        norm_cat,
        cmap_cat,
    )
    axes[0].set_title(
        f"Bench Plan (Z = {target_z:.1f} m) [Looking Down]",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_xlabel("Easting (X) [m]")
    axes[0].set_ylabel("Northing (Y) [m]")
    axes[0].set_aspect("equal")
    axes[0].axhline(target_y, color="red", linestyle="--", linewidth=1.2, alpha=0.8)
    axes[0].axvline(target_x, color="cyan", linestyle="--", linewidth=1.2, alpha=0.8)

    # 2. Cross-Section (X-Z at target_y)
    slice_sec = bm[np.isclose(bm[y_col], target_y)]
    dy_val = float(slice_sec[dy_col].iloc[0]) if len(slice_sec) > 0 else 10.0
    _render_2d_block_patches(
        axes[1],
        slice_sec,
        x_col,
        z_col,
        dx_col,
        dz_col,
        "_cat_code",
        norm_cat,
        cmap_cat,
    )
    view_cs_label = (
        "Looking North" if cross_section_view == "north" else "Looking South"
    )
    x_dir_label = (
        "Easting (X) [m] (← West | East →)"
        if cross_section_view == "north"
        else "Easting (X) [m] (← East | West →)"
    )
    axes[1].set_title(
        f"Cross-Section (Y = {target_y:.1f} m) [{view_cs_label}]",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_xlabel(x_dir_label)
    axes[1].set_ylabel("Elevation (Z) [m]")
    axes[1].set_aspect("equal")
    if cross_section_view == "south":
        axes[1].invert_xaxis()
    axes[1].axhline(target_z, color="magenta", linestyle="--", linewidth=1.2, alpha=0.8)
    axes[1].axvline(target_x, color="cyan", linestyle="--", linewidth=1.2, alpha=0.8)

    # 3. Longitudinal Section (Y-Z at target_x)
    slice_long = bm[np.isclose(bm[x_col], target_x)]
    dx_val = float(slice_long[dx_col].iloc[0]) if len(slice_long) > 0 else 10.0
    _render_2d_block_patches(
        axes[2],
        slice_long,
        y_col,
        z_col,
        dy_col,
        dz_col,
        "_cat_code",
        norm_cat,
        cmap_cat,
    )
    view_ls_label = "Looking West" if long_section_view == "west" else "Looking East"
    y_dir_label = (
        "Northing (Y) [m] (← South | North →)"
        if long_section_view == "west"
        else "Northing (Y) [m] (← North | South →)"
    )
    axes[2].set_title(
        f"Longitudinal Section (X = {target_x:.1f} m) [{view_ls_label}]",
        fontsize=11,
        fontweight="bold",
    )
    axes[2].set_xlabel(y_dir_label)
    axes[2].set_ylabel("Elevation (Z) [m]")
    axes[2].set_aspect("equal")
    if long_section_view == "east":
        axes[2].invert_xaxis()
    axes[2].axhline(target_z, color="magenta", linestyle="--", linewidth=1.2, alpha=0.8)
    axes[2].axvline(target_y, color="red", linestyle="--", linewidth=1.2, alpha=0.8)

    # Drillhole composite overlay within corridors
    if samples_xyz is not None and len(samples_xyz) > 0:
        samples_arr = np.asarray(samples_xyz, dtype=float)
        mask_bench = np.abs(samples_arr[:, 2] - target_z) <= 0.5 * dz_val
        if np.any(mask_bench):
            axes[0].scatter(
                samples_arr[mask_bench, 0],
                samples_arr[mask_bench, 1],
                c="black",
                marker="^",
                s=35,
                zorder=5,
            )
        mask_sec = np.abs(samples_arr[:, 1] - target_y) <= 0.5 * dy_val
        if np.any(mask_sec):
            axes[1].scatter(
                samples_arr[mask_sec, 0],
                samples_arr[mask_sec, 2],
                c="black",
                marker="^",
                s=35,
                zorder=5,
            )
        mask_long = np.abs(samples_arr[:, 0] - target_x) <= 0.5 * dx_val
        if np.any(mask_long):
            axes[2].scatter(
                samples_arr[mask_long, 1],
                samples_arr[mask_long, 2],
                c="black",
                marker="^",
                s=35,
                zorder=5,
            )

    legend_handles = [
        mpatches.Patch(facecolor=c, edgecolor="none", label=cat)
        for cat, c in zip(categories, colors)
    ]
    if samples_xyz is not None and len(samples_xyz) > 0:
        legend_handles.append(
            mlines.Line2D(
                [],
                [],
                color="black",
                marker="^",
                linestyle="None",
                markersize=6,
                label="Drillhole",
            )
        )
    axes[0].legend(
        handles=legend_handles, loc="upper right", framealpha=0.85, fontsize=8
    )

    for ax in axes:
        ax.grid(True, linestyle=":", alpha=0.5, zorder=1)

    fig_title = title or "3D Block Model Orthogonal Slices"
    fig.suptitle(fig_title, fontsize=13, fontweight="bold")
    return fig, axes


def plot_simulation_realizations_dashboard(
    realizations: np.ndarray,
    grid_xy: np.ndarray,
    cutoff_grade: Optional[float] = None,
    grade_unit: str = "% Cu",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (14.0, 11.0),
    sample_coords: Optional[np.ndarray] = None,
    sample_grades: Optional[np.ndarray] = None,
    cmap: str = "viridis",
    uncertainty_cmap: str = "magma",
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Generates a 4-panel comparison dashboard of simulation realizations vs. E-type map.

    Visualizes:
    1. Realization 1 (showing full spatial variance, texture, and extreme values).
    2. Realization 2 (an alternative equiprobable stochastic outcome).
    3. E-Type Map (the smoothed conditional expectation).
    4. Conditional Uncertainty: Probability of Exceedance if cutoff_grade is given,
       or conditional standard deviation.

    Parameters
    ----------
    realizations : np.ndarray
        Array of shape (M, L) with simulated realizations.
    grid_xy : np.ndarray
        Array of shape (M, 2) with spatial coordinates.
    cutoff_grade : float, optional
        Cut-off grade for probability of exceedance map. If None, plots conditional std dev.
    grade_unit : str, default "% Cu"
        Grade unit label.
    title : str, optional
        Dashboard super-title.
    figsize : tuple of float, default (14.0, 11.0)
        Matplotlib figure dimensions.
    sample_coords : np.ndarray, optional
        Sample spatial coordinates of shape (N, 2) to overlay.
    sample_grades : np.ndarray, optional
        Sample grade values of shape (N,) to color sample points.
    cmap : str, default "viridis"
        Colormap for grade panels (1, 2, and 3).
    uncertainty_cmap : str, default "magma"
        Colormap for uncertainty panel (4).

    Returns
    -------
    Tuple[plt.Figure, Sequence[plt.Axes]]
        Figure and axes sequence of 4 subplots.
    """
    real_arr = np.asarray(realizations, dtype=float)
    grid_arr = np.asarray(grid_xy, dtype=float)

    if real_arr.ndim != 2:
        raise ValueError(
            f"realizations must be a 2D array of shape (M, L), got shape {real_arr.shape}"
        )
    if grid_arr.ndim != 2 or grid_arr.shape[1] != 2:
        raise ValueError(
            f"grid_xy must be a 2D array of shape (M, 2), got shape {grid_arr.shape}"
        )
    if real_arr.shape[0] != grid_arr.shape[0]:
        raise ValueError(
            f"Point count mismatch: realizations has {real_arr.shape[0]} rows, "
            f"grid_xy has {grid_arr.shape[0]} rows"
        )

    n_points, n_real = real_arr.shape
    r1 = real_arr[:, 0]
    r2 = real_arr[:, 1] if n_real > 1 else real_arr[:, 0]
    e_type = np.mean(real_arr, axis=1)

    # Identical scale norm across grade panels (CONTRIBUTING.md Part 1 §5)
    grade_min = min(
        float(np.nanmin(r1)), float(np.nanmin(r2)), float(np.nanmin(e_type))
    )
    grade_max = max(
        float(np.nanmax(r1)), float(np.nanmax(r2)), float(np.nanmax(e_type))
    )
    if sample_grades is not None:
        sg_arr = np.asarray(sample_grades, dtype=float)
        grade_min = min(grade_min, float(np.nanmin(sg_arr)))
        grade_max = max(grade_max, float(np.nanmax(sg_arr)))

    norm_grade = mcolors.Normalize(vmin=grade_min, vmax=grade_max)

    # Uncertainty data
    if cutoff_grade is not None:
        uncertainty_vals = np.mean(real_arr >= cutoff_grade, axis=1)
        norm_unc = mcolors.Normalize(vmin=0.0, vmax=1.0)
        unc_label = "Probability [0, 1]"
        unc_title = (
            f"Probability of Exceedance: P(Grade >= {cutoff_grade:.2f} {grade_unit})"
        )
    else:
        uncertainty_vals = (
            np.std(real_arr, axis=1, ddof=1) if n_real > 1 else np.zeros(n_points)
        )
        norm_unc = mcolors.Normalize(
            vmin=float(np.nanmin(uncertainty_vals)),
            vmax=float(np.nanmax(uncertainty_vals)),
        )
        unc_label = f"Std Dev ({grade_unit})"
        unc_title = f"Conditional Uncertainty: Std Dev ({grade_unit})"

    # Check for regular rectangular grid
    ux = np.unique(grid_arr[:, 0])
    uy = np.unique(grid_arr[:, 1])
    is_regular_grid = len(ux) * len(uy) == n_points

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    ax_list = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]

    def _render_layer(
        ax: plt.Axes,
        values: np.ndarray,
        norm: mcolors.Normalize,
        cmap_name: str,
        cbar_label: str,
    ):
        if is_regular_grid:
            idx_x = np.searchsorted(ux, grid_arr[:, 0])
            idx_y = np.searchsorted(uy, grid_arr[:, 1])
            grid_2d = np.full((len(uy), len(ux)), np.nan)
            grid_2d[idx_y, idx_x] = values
            im = ax.pcolormesh(
                ux, uy, grid_2d, shading="auto", cmap=cmap_name, norm=norm
            )
        else:
            im = ax.scatter(
                grid_arr[:, 0],
                grid_arr[:, 1],
                c=values,
                cmap=cmap_name,
                norm=norm,
                s=25,
            )
        fig.colorbar(im, ax=ax, label=cbar_label)
        return im

    # Panel 1: Realization 1
    _render_layer(ax_list[0], r1, norm_grade, cmap, grade_unit)
    ax_list[0].set_title("Realization 1 (Stochastic Outcome #1)")

    # Panel 2: Realization 2
    r2_label = (
        "Realization 2 (Stochastic Outcome #2)"
        if n_real > 1
        else "Realization 1 (Single Realization)"
    )
    _render_layer(ax_list[1], r2, norm_grade, cmap, grade_unit)
    ax_list[1].set_title(r2_label)

    # Panel 3: E-Type Map
    _render_layer(ax_list[2], e_type, norm_grade, cmap, grade_unit)
    real_vars = np.var(real_arr, axis=0, ddof=1)
    mean_var = float(np.mean(real_vars)) if len(real_vars) > 0 else 1.0
    smooth_ratio = float(np.var(e_type, ddof=1)) / mean_var if mean_var > 0 else 1.0
    ax_list[2].set_title(f"E-Type Map (Conditional Mean, Smoothing={smooth_ratio:.2f})")

    # Panel 4: Uncertainty / Exceedance
    _render_layer(ax_list[3], uncertainty_vals, norm_unc, uncertainty_cmap, unc_label)
    ax_list[3].set_title(unc_title)

    # Overlay sample drillholes if supplied
    if sample_coords is not None:
        sc = np.asarray(sample_coords, dtype=float)
        for i in range(3):
            if sample_grades is not None:
                ax_list[i].scatter(
                    sc[:, 0],
                    sc[:, 1],
                    c=np.asarray(sample_grades, dtype=float),
                    norm=norm_grade,
                    cmap=cmap,
                    edgecolors="black",
                    linewidths=0.5,
                    s=30,
                    label="Samples",
                )
            else:
                ax_list[i].scatter(
                    sc[:, 0],
                    sc[:, 1],
                    c="red",
                    edgecolors="black",
                    linewidths=0.5,
                    s=25,
                    label="Samples",
                )
            ax_list[i].legend(loc="upper right")

        ax_list[3].scatter(
            sc[:, 0],
            sc[:, 1],
            c="cyan",
            edgecolors="black",
            linewidths=0.5,
            s=25,
            label="Samples",
        )
        ax_list[3].legend(loc="upper right")

    for ax in ax_list:
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")

    if title is not None:
        fig.suptitle(title, fontsize=14, y=0.995)

    fig.tight_layout()
    return fig, ax_list


def plot_multigaussian_diagnostics(
    order_ratios_df: pd.DataFrame,
    indicators_df: pd.DataFrame,
    h_scatter_data: Dict[float, Dict[str, Any]],
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (15.0, 12.0),
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Generates a 4-panel diagnostic dashboard to evaluate the multiGaussian assumption.

    Visualizes:
    1. h-Scatter Plot: Symmetrized pairs at shortest lag with 45° equality line and correlation.
    2. Order Ratio Curve: (gamma_1^2 / gamma_2) vs. lag with 1/pi theoretical line.
    3. Indicator Variograms: Experimental vs. Theoretical curves across quantiles,
       with explicit grouping for multi-Gaussian symmetric tail counterparts (p vs 1-p).
    4. Tail Symmetry Check: Comparison of indicator curves for p vs. (1 - p).

    Parameters
    ----------
    order_ratios_df : pd.DataFrame
        Result table from check_multigaussian_order_ratios.
    indicators_df : pd.DataFrame
        Result table from check_multigaussian_indicators.
    h_scatter_data : dict
        Result dict from compute_h_scatter_statistics.
    title : str, optional
        Overall figure title.
    figsize : tuple of float, default (15.0, 12.0)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Sequence[plt.Axes]]
        Figure and axes sequence.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # 1. Panel 1: h-Scatter Plot at smallest lag
    ax1 = axes[0, 0]
    first_lag = min(h_scatter_data.keys()) if h_scatter_data else None
    if first_lag is not None and h_scatter_data[first_lag]["n_pairs"] > 0:
        d = h_scatter_data[first_lag]
        ax1.scatter(
            d["y_head"],
            d["y_tail"],
            alpha=0.5,
            color="royalblue",
            edgecolors="none",
            s=25,
        )
        # 45-degree diagonal reference line
        min_val = (
            min(float(np.nanmin(d["y_head"])), float(np.nanmin(d["y_tail"]))) - 0.2
        )
        max_val = (
            max(float(np.nanmax(d["y_head"])), float(np.nanmax(d["y_tail"]))) + 0.2
        )
        lims = [min_val, max_val]
        ax1.plot(lims, lims, "k--", alpha=0.7, label="1:1 Equality Line")
        ax1.set_xlim(lims)
        ax1.set_ylim(lims)
        ax1.set_title(
            f"h-Scatter Plot (h ≈ {first_lag:.1f} m)\n"
            f"Exp r = {d['correlation']:.3f} | Theor ρ = {d['theor_correlation']:.3f}"
        )
        ax1.set_xlabel("Y(u) [Normal Score]")
        ax1.set_ylabel("Y(u + h) [Normal Score]")
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(loc="upper left")
    else:
        ax1.text(0.5, 0.5, "No pairs for h-scatter", ha="center", va="center")

    # 2. Panel 2: Order Ratio Curve vs 1/pi
    ax2 = axes[0, 1]
    ax2.plot(
        order_ratios_df["lag"],
        order_ratios_df["ratio"],
        "o-",
        color="crimson",
        label="Experimental (γ₁² / γ₂)",
    )
    theor_val = 1.0 / np.pi
    ax2.axhline(
        theor_val,
        color="black",
        linestyle="--",
        linewidth=1.8,
        label=f"MultiGaussian 1/π ≈ {theor_val:.3f}",
    )
    mae = order_ratios_df.attrs.get("mean_abs_error", np.nan)
    ax2.set_title(f"Order Ratio Test: γ₁² / γ₂ (MAE vs 1/π = {mae:.3f})")
    ax2.set_xlabel("Lag Distance h (m)")
    ax2.set_ylabel("Order Ratio")
    ax2.set_ylim([max(0.0, theor_val - 0.25), theor_val + 0.25])
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="best")

    # 3. Panel 3: Indicator Variograms (Exp vs Theor)
    # Note: In multi-Gaussian theory, gamma_I(h; p) == gamma_I(h; 1-p).
    ax3 = axes[1, 0]
    unique_quantiles = sorted(indicators_df["quantile"].unique())

    # Map of styles and distinct colors for each quantile
    q_styles = {
        0.10: {
            "color": "tab:blue",
            "marker": "o",
            "label_exp": "Exp p=0.10 (Lower Decile)",
        },
        0.25: {
            "color": "forestgreen",
            "marker": "s",
            "label_exp": "Exp p=0.25 (Lower Quartile)",
        },
        0.50: {"color": "firebrick", "marker": "D", "label_exp": "Exp p=0.50 (Median)"},
        0.75: {
            "color": "mediumpurple",
            "marker": "^",
            "label_exp": "Exp p=0.75 (Upper Quartile)",
        },
        0.90: {
            "color": "tab:cyan",
            "marker": "v",
            "label_exp": "Exp p=0.90 (Upper Decile)",
        },
    }

    # Plot theoretical curves for unique symmetric pairs
    plotted_theor = set()
    for p in unique_quantiles:
        comp_p = round(1.0 - p, 4)
        theor_key = tuple(sorted([p, comp_p]))
        if theor_key not in plotted_theor:
            plotted_theor.add(theor_key)
            sub = indicators_df[np.isclose(indicators_df["quantile"], p)].sort_values(
                "lag"
            )
            if p == 0.5:
                theor_label = "Theor p=0.50 (Median)"
                theor_color = "black"
                theor_lw = 2.0
            elif p < 0.5:
                theor_label = f"Theor p={p:.2f} & {comp_p:.2f} (Symmetric)"
                theor_color = "dimgray" if p == 0.25 else "darkslategray"
                theor_lw = 1.8
            else:
                continue

            ax3.plot(
                sub["lag"],
                sub["theor_indicator_var"],
                "-",
                color=theor_color,
                linewidth=theor_lw,
                label=theor_label,
            )

    # Plot all experimental curves with distinct markers and colors
    for p in unique_quantiles:
        sub = indicators_df[np.isclose(indicators_df["quantile"], p)].sort_values("lag")
        cfg = q_styles.get(
            p, {"color": "grey", "marker": "o", "label_exp": f"Exp p={p:.2f}"}
        )
        ax3.plot(
            sub["lag"],
            sub["exp_indicator_var"],
            "--",
            marker=cfg["marker"],
            color=cfg["color"],
            alpha=0.85,
            markersize=5,
            label=cfg["label_exp"],
        )

    ax3.set_title("Indicator Semivariograms (Solid: Theor, Markers: Exp)")
    ax3.set_xlabel("Lag Distance h (m)")
    ax3.set_ylabel("Indicator Semivariance γ_I(h)")
    ax3.grid(True, linestyle=":", alpha=0.5)
    ax3.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=7.5, ncol=2)

    # 4. Panel 4: Tail Symmetry Check (p vs 1-p)
    ax4 = axes[1, 1]
    tested_pairs = [(0.1, 0.9), (0.25, 0.75)]
    pair_palettes = [
        {
            "p1_color": "tab:blue",
            "p2_color": "tab:cyan",
            "name": "Deciles (p=0.10 vs 0.90)",
        },
        {
            "p1_color": "forestgreen",
            "p2_color": "mediumpurple",
            "name": "Quartiles (p=0.25 vs 0.75)",
        },
    ]

    for (p1, p2), palette in zip(tested_pairs, pair_palettes):
        sub1 = indicators_df[np.isclose(indicators_df["quantile"], p1)].sort_values(
            "lag"
        )
        sub2 = indicators_df[np.isclose(indicators_df["quantile"], p2)].sort_values(
            "lag"
        )
        if not sub1.empty and not sub2.empty:
            ax4.plot(
                sub1["lag"],
                sub1["exp_indicator_var"],
                "s-",
                color=palette["p1_color"],
                label=f"Exp p={p1:.2f}",
            )
            ax4.plot(
                sub2["lag"],
                sub2["exp_indicator_var"],
                "^--",
                color=palette["p2_color"],
                label=f"Exp p={p2:.2f}",
            )

    sym_err = indicators_df.attrs.get("symmetry_error", np.nan)
    ax4.set_title(
        f"Tail Symmetry Check: γ_I(p) vs γ_I(1-p)\n"
        f"MultiGaussian Symmetry Error = {sym_err:.4f}"
    )
    ax4.set_xlabel("Lag Distance h (m)")
    ax4.set_ylabel("Indicator Semivariance")
    ax4.grid(True, linestyle=":", alpha=0.5)
    ax4.legend(loc="upper left", fontsize=8, ncol=2)

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)

    fig.tight_layout()
    return fig, axes.flatten()


def plot_production_reconciliation(
    reconciliation_df: pd.DataFrame,
    grade_unit: str = "% Cu",
    tonnage_unit: str = "Mt",
    metal_unit: str = "kt",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (14.0, 9.0),
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Generates the industry-standard 4-panel Production Reconciliation Dashboard.

    Visualizes:
    1. Ore Tonnage Comparison (Reserve vs. Grade Control vs. Plant Direct vs. Stockpile Adjusted)
    2. Head Grade Comparison
    3. Contained Metal Comparison
    4. Harry Parker F1, F2, F3 Factors tracking over time against the [0.95, 1.05] benchmark band.

    Parameters
    ----------
    reconciliation_df : pd.DataFrame
        Output of reconcile_production_to_reserve.
    grade_unit : str, default "% Cu"
        Grade unit label.
    tonnage_unit : str, default "Mt"
        Tonnage unit label.
    metal_unit : str, default "kt"
        Contained metal unit label.
    title : str, optional
        Overall dashboard title.
    figsize : tuple of float, default (14.0, 9.0)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Sequence[plt.Axes]]
        Figure and flattened axes array (ax_t, ax_g, ax_m, ax_f).
    """
    # Exclude "Total" row if multi-period for time plots
    has_total = "Total" in reconciliation_df["period"].values
    if has_total and len(reconciliation_df) > 1:
        plot_df = reconciliation_df[reconciliation_df["period"] != "Total"].copy()
    else:
        plot_df = reconciliation_df.copy()

    has_gc = "gc_tonnes" in plot_df.columns
    has_sp = "plant_adj_tonnes" in plot_df.columns
    periods = plot_df["period"].astype(str).tolist()
    n_p = len(periods)
    x = np.arange(n_p)

    # Calculate bar width based on number of series
    num_series = 1 + (1 if has_gc else 0) + 1 + (1 if has_sp else 0)
    width = 0.80 / num_series

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    ax_t, ax_g = axes[0, 0], axes[0, 1]
    ax_m, ax_f = axes[1, 0], axes[1, 1]

    col_res = "#1f77b4"  # Blue (Reserve Model)
    col_gc = "#ff7f0e"  # Orange (Grade Control)
    col_plant = "#2ca02c"  # Green (Plant Direct Feed)
    col_plant_adj = "#9467bd"  # Purple (Plant + Stockpile Delta)

    # Offsets helper
    offsets = np.linspace(
        -width * (num_series - 1) / 2, width * (num_series - 1) / 2, num_series
    )

    # -------------------------------------------------------------------------
    # Panel 1: Ore Tonnage
    # -------------------------------------------------------------------------
    s_idx = 0
    ax_t.bar(
        x + offsets[s_idx],
        plot_df["reserve_tonnes"],
        width,
        label="Reserve Model",
        color=col_res,
        edgecolor="black",
        alpha=0.85,
    )
    s_idx += 1
    if has_gc:
        ax_t.bar(
            x + offsets[s_idx],
            plot_df["gc_tonnes"],
            width,
            label="Grade Control",
            color=col_gc,
            edgecolor="black",
            alpha=0.85,
        )
        s_idx += 1
    ax_t.bar(
        x + offsets[s_idx],
        plot_df["plant_tonnes"],
        width,
        label="Plant (Direct)",
        color=col_plant,
        edgecolor="black",
        alpha=0.85,
    )
    s_idx += 1
    if has_sp:
        ax_t.bar(
            x + offsets[s_idx],
            plot_df["plant_adj_tonnes"],
            width,
            label="Plant (Stockpile-Adj)",
            color=col_plant_adj,
            edgecolor="black",
            alpha=0.85,
        )

    ax_t.set_ylabel(f"Ore Tonnage ({tonnage_unit})", fontsize=10, fontweight="bold")
    ax_t.set_title("Ore Tonnage Reconciliation", fontsize=11, fontweight="bold")
    ax_t.set_xticks(x)
    ax_t.set_xticklabels(periods, fontsize=9)
    ax_t.grid(True, linestyle=":", alpha=0.5)
    ax_t.legend(loc="upper right", fontsize=8.0, framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel 2: Head Grade
    # -------------------------------------------------------------------------
    s_idx = 0
    ax_g.bar(
        x + offsets[s_idx],
        plot_df["reserve_grade"],
        width,
        label="Reserve Model",
        color=col_res,
        edgecolor="black",
        alpha=0.85,
    )
    s_idx += 1
    if has_gc:
        ax_g.bar(
            x + offsets[s_idx],
            plot_df["gc_grade"],
            width,
            label="Grade Control",
            color=col_gc,
            edgecolor="black",
            alpha=0.85,
        )
        s_idx += 1
    ax_g.bar(
        x + offsets[s_idx],
        plot_df["plant_grade"],
        width,
        label="Plant (Direct)",
        color=col_plant,
        edgecolor="black",
        alpha=0.85,
    )
    s_idx += 1
    if has_sp:
        ax_g.bar(
            x + offsets[s_idx],
            plot_df["plant_adj_grade"],
            width,
            label="Plant (Stockpile-Adj)",
            color=col_plant_adj,
            edgecolor="black",
            alpha=0.85,
        )

    ax_g.set_ylabel(f"Head Grade ({grade_unit})", fontsize=10, fontweight="bold")
    ax_g.set_title("Head Grade Reconciliation", fontsize=11, fontweight="bold")
    ax_g.set_xticks(x)
    ax_g.set_xticklabels(periods, fontsize=9)
    ax_g.grid(True, linestyle=":", alpha=0.5)
    ax_g.legend(loc="upper right", fontsize=8.0, framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel 3: Contained Metal
    # -------------------------------------------------------------------------
    s_idx = 0
    ax_m.bar(
        x + offsets[s_idx],
        plot_df["reserve_metal"],
        width,
        label="Reserve Model",
        color=col_res,
        edgecolor="black",
        alpha=0.85,
    )
    s_idx += 1
    if has_gc:
        ax_m.bar(
            x + offsets[s_idx],
            plot_df["gc_metal"],
            width,
            label="Grade Control",
            color=col_gc,
            edgecolor="black",
            alpha=0.85,
        )
        s_idx += 1
    ax_m.bar(
        x + offsets[s_idx],
        plot_df["plant_metal"],
        width,
        label="Plant (Direct)",
        color=col_plant,
        edgecolor="black",
        alpha=0.85,
    )
    s_idx += 1
    if has_sp:
        ax_m.bar(
            x + offsets[s_idx],
            plot_df["plant_adj_metal"],
            width,
            label="Plant (Stockpile-Adj)",
            color=col_plant_adj,
            edgecolor="black",
            alpha=0.85,
        )

    ax_m.set_ylabel(f"Contained Metal ({metal_unit})", fontsize=10, fontweight="bold")
    ax_m.set_title("Contained Metal Reconciliation", fontsize=11, fontweight="bold")
    ax_m.set_xticks(x)
    ax_m.set_xticklabels(periods, fontsize=9)
    ax_m.grid(True, linestyle=":", alpha=0.5)
    ax_m.legend(loc="upper right", fontsize=8.0, framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel 4: Harry Parker F1, F2, F3 Factors Tracking
    # -------------------------------------------------------------------------
    ax_f.axhspan(0.95, 1.05, color="#2ca02c", alpha=0.15, label="Target Band (±5%)")
    ax_f.axhline(1.00, color="black", linestyle="--", linewidth=1.2, alpha=0.7)

    if n_p > 1:
        if has_gc:
            ax_f.plot(
                x,
                plot_df["f1_metal_factor"],
                "-o",
                color=col_res,
                linewidth=2.0,
                markersize=6,
                label="F1 (Model → Mine)",
            )
            ax_f.plot(
                x,
                plot_df["f2_metal_factor"],
                "--s" if has_sp else "-s",
                color=col_gc,
                linewidth=1.8 if has_sp else 2.0,
                markersize=5 if has_sp else 6,
                label="F2 (Direct Mine → Mill)" if has_sp else "F2 (Mine → Mill)",
            )
            if has_sp:
                ax_f.plot(
                    x,
                    plot_df["f2_adj_metal_factor"],
                    "-s",
                    color="#d62728",
                    linewidth=2.2,
                    markersize=6,
                    label="F2 (Stockpile-Adj)",
                )
        ax_f.plot(
            x,
            plot_df["f3_metal_factor"],
            "--^" if has_sp else "-^",
            color=col_plant,
            linewidth=1.8 if has_sp else 2.5,
            markersize=6 if has_sp else 7,
            label="F3 (Direct Total)" if has_sp else "F3 (Total Value Chain)",
        )
        if has_sp:
            ax_f.plot(
                x,
                plot_df["f3_adj_metal_factor"],
                "-^",
                color=col_plant_adj,
                linewidth=2.5,
                markersize=7,
                label="F3 (Stockpile-Adj Total)",
            )
        ax_f.set_xticks(x)
        ax_f.set_xticklabels(periods, fontsize=9)
    else:
        # Single period bar representation
        cats = ["F1 (Model→Mine)"] if has_gc else []
        vals = [float(plot_df["f1_metal_factor"].iloc[0])] if has_gc else []
        bar_c = [col_res] if has_gc else []

        if has_gc:
            cats.append("F2 (Direct)")
            vals.append(float(plot_df["f2_metal_factor"].iloc[0]))
            bar_c.append(col_gc)
            if has_sp:
                cats.append("F2 (Adj)")
                vals.append(float(plot_df["f2_adj_metal_factor"].iloc[0]))
                bar_c.append("#d62728")

        cats.append("F3 (Direct)")
        vals.append(float(plot_df["f3_metal_factor"].iloc[0]))
        bar_c.append(col_plant)
        if has_sp:
            cats.append("F3 (Adj)")
            vals.append(float(plot_df["f3_adj_metal_factor"].iloc[0]))
            bar_c.append(col_plant_adj)

        ax_f.bar(
            range(len(cats)),
            vals,
            width=0.45,
            color=bar_c,
            edgecolor="black",
            alpha=0.85,
        )
        ax_f.set_xticks(range(len(cats)))
        ax_f.set_xticklabels(cats, fontsize=8.5, fontweight="bold")
        for idx, v in enumerate(vals):
            ax_f.text(
                idx, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold"
            )

    ax_f.set_ylabel("Reconciliation Factor (Ratio)", fontsize=10, fontweight="bold")
    ax_f.set_title(
        "Harry Parker F1, F2, F3 Performance Factors", fontsize=11, fontweight="bold"
    )
    ax_f.grid(True, linestyle=":", alpha=0.5)
    ax_f.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    # Health diagnosis annotation
    health_txt = str(reconciliation_df.attrs.get("health_status", ""))
    if health_txt:
        ax_f.text(
            0.03,
            0.06,
            health_txt,
            transform=ax_f.transAxes,
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="#ffffcc",
                edgecolor="gray",
                alpha=0.9,
            ),
        )

    dashboard_title = (
        title or "Mine-to-Mill Production Reconciliation Dashboard (Parker F-Factors)"
    )
    fig.suptitle(dashboard_title, fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout()
    return fig, axes.flatten()


def plot_contact_profile(
    contact_df: pd.DataFrame,
    domain_a_name: Optional[str] = None,
    domain_b_name: Optional[str] = None,
    grade_unit: str = "% Cu",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (11.0, 6.5),
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Generates the industry-standard Contact Profile Plot (Grade vs. Distance from Contact).

    Mandatory deliverable for NI 43-101 / JORC Section 14 (TODO: Manually Verify) to document whether
    geological contacts are treated as Hard, Soft, or Semi-Soft boundaries.

    Parameters
    ----------
    contact_df : pd.DataFrame
        Output of contact_profile_analysis.
    domain_a_name, domain_b_name : str, optional
        Custom display names for domains. Defaults to values in contact_df.attrs.
    grade_unit : str, default "% Cu"
        Grade unit label.
    title : str, optional
        Figure title.
    figsize : tuple of float, default (11.0, 6.5)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Sequence[plt.Axes]]
        Figure and (ax_profile, ax_counts) axes.
    """
    dom_a = domain_a_name or str(
        contact_df.attrs.get("domain_a", "Domain A (Host Rock)")
    )
    dom_b = domain_b_name or str(contact_df.attrs.get("domain_b", "Domain B (Deposit)"))
    b_type = str(contact_df.attrs.get("boundary_type", "Indeterminate"))
    step_val = contact_df.attrs.get("step_change", np.nan)
    step_ratio = contact_df.attrs.get("step_ratio", np.nan)

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=figsize,
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    # Split into Domain A (d < 0) and Domain B (d > 0)
    df_a = contact_df[contact_df["bin_center"] < 0].dropna(subset=["mean_grade"])
    df_b = contact_df[contact_df["bin_center"] > 0].dropna(subset=["mean_grade"])

    # -------------------------------------------------------------------------
    # Panel 1: Grade Profile with Error Bars
    # -------------------------------------------------------------------------
    col_a = "#2ca02c"  # Forest Green
    col_b = "#d62728"  # Crimson Red

    if len(df_a) > 0:
        ax1.errorbar(
            df_a["bin_center"],
            df_a["mean_grade"],
            yerr=df_a["sem_grade"],
            fmt="-o",
            color=col_a,
            linewidth=2.0,
            markersize=6,
            capsize=3,
            label=f"{dom_a} (Host)",
        )

    if len(df_b) > 0:
        ax1.errorbar(
            df_b["bin_center"],
            df_b["mean_grade"],
            yerr=df_b["sem_grade"],
            fmt="-s",
            color=col_b,
            linewidth=2.0,
            markersize=6,
            capsize=3,
            label=f"{dom_b} (Mineralized)",
        )

    # Vertical Contact Line at x = 0
    ax1.axvline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=2.0,
        label="Geological Contact (d=0m)",
    )

    # Step-change callout annotation at contact
    if len(df_a) > 0 and len(df_b) > 0 and not np.isnan(step_val):
        g_a_end = float(df_a.iloc[-1]["mean_grade"])
        g_b_start = float(df_b.iloc[0]["mean_grade"])
        mid_y = (g_a_end + g_b_start) / 2.0

        ax1.annotate(
            f"Step Jump Δ: {step_val:.2f} {grade_unit}\n({step_ratio*100:.1f}% relative)",
            xy=(0.0, mid_y),
            xytext=(10.0, mid_y),
            arrowprops=dict(facecolor="black", shrink=0.08, width=1.5, headwidth=6),
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor="#ffffcc",
                edgecolor="gray",
                alpha=0.9,
            ),
            fontsize=9,
            fontweight="bold",
        )

    # Ensure generous headroom on Y-axis so neither the decision badge nor the legend
    # collides with the contact profile lines or error bars.
    y_min, y_max = ax1.get_ylim()
    y_span = max(y_max - y_min, 1e-4)
    ax1.set_ylim(max(0.0, y_min - 0.05 * y_span), y_max + 0.35 * y_span)

    # Boundary Type Decision Badge
    if b_type == "Hard":
        badge_color = "#ffcccc"
        badge_edge = "#d62728"
        badge_text = (
            "DECISION: HARD BOUNDARY\n(Strict Segregation: No Cross-Boundary Samples)"
        )
    elif b_type == "Soft":
        badge_color = "#ccffcc"
        badge_edge = "#2ca02c"
        badge_text = (
            "DECISION: SOFT BOUNDARY\n(Free Sample Sharing Permitted Across Contact)"
        )
    elif b_type == "Semi-Soft":
        badge_color = "#fff2cc"
        badge_edge = "#ff7f0e"
        badge_text = (
            "DECISION: SEMI-SOFT BOUNDARY\n(Restricted Buffer Sharing Recommended)"
        )
    else:
        badge_color = "#f0f0f0"
        badge_edge = "gray"
        badge_text = "DECISION: INDETERMINATE"

    ax1.text(
        0.03,
        0.95,
        badge_text,
        transform=ax1.transAxes,
        fontsize=9.0,
        fontweight="bold",
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor=badge_color,
            edgecolor=badge_edge,
            linewidth=1.5,
        ),
    )

    ax1.set_ylabel(f"Average Grade ({grade_unit})", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.5)
    c_type = contact_df.attrs.get("contact_type", None)
    c_dip = contact_df.attrs.get("contact_dip", None)
    c_dd = contact_df.attrs.get("contact_dip_direction", None)

    if title is not None:
        plot_title = title
    else:
        plot_title = f"Geological Contact Profile Analysis: {dom_a} vs. {dom_b}"
        if c_type == "3D Plane" and c_dip is not None and c_dd is not None:
            plot_title += (
                f"\n(3D Planar Contact: Dip {c_dip:.0f}°, Dip Dir {c_dd:.0f}°)"
            )
        elif c_type is not None and c_type != "Precomputed Column":
            plot_title += f"\n({c_type})"

    ax1.set_title(plot_title, fontsize=12, fontweight="bold", pad=10)

    # -------------------------------------------------------------------------
    # Panel 2: Sample Count Data Support per Distance Bin
    # -------------------------------------------------------------------------
    bin_w = float(contact_df.attrs.get("bin_width", 2.0))
    bar_colors = [col_a if c < 0 else col_b for c in contact_df["bin_center"]]

    ax2.bar(
        contact_df["bin_center"],
        contact_df["sample_count"],
        width=bin_w * 0.85,
        color=bar_colors,
        edgecolor="black",
        alpha=0.7,
    )
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.5)
    ax2.set_ylabel("Composites", fontsize=10, fontweight="bold")
    ax2.set_xlabel(
        "Signed Distance from Contact Surface (m)", fontsize=11, fontweight="bold"
    )
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    return fig, (ax1, ax2)


def plot_eda_distributions(
    df: pd.DataFrame,
    grade_col: str = "grade",
    capped_grade_col: Optional[str] = None,
    cap_grade: Optional[float] = None,
    bins: int = 30,
    grade_unit: str = "% Cu",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (16.0, 5.0),
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Generates the standard 3-panel Exploratory Data Analysis (EDA) distribution figure.

    Visualizes:
    1. Linear Histogram & Density with Cumulative Frequency (showing mean, median, CV).
    2. Log-Transformed Distribution (diagnosing unimodal vs. bimodal/multimodal mixing).
    3. Log-Probability Plot (normal probability plot of log grades for capping threshold validation).

    Parameters
    ----------
    df : pd.DataFrame
        Assay or composite table.
    grade_col : str, default "grade"
        Grade column name.
    capped_grade_col : str, optional
        Capped grade column name to compare before vs. after distributions.
    cap_grade : float, optional
        Explicit capping threshold value to display as horizontal cutoff on the
        probability plot and vertical line on the histogram.
    bins : int, default 30
        Number of histogram bins.
    grade_unit : str, default "% Cu"
        Grade unit label.
    title : str, optional
        Overall figure title.
    figsize : tuple of float, default (16.0, 5.0)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Sequence[plt.Axes]]
        Matplotlib figure and the three axes objects.
    """
    if grade_col not in df.columns:
        raise ValueError(f"Grade column '{grade_col}' not found in DataFrame.")

    raw_grades = df[grade_col].to_numpy(dtype=float)
    valid_mask = ~np.isnan(raw_grades) & (raw_grades > 0)
    grades = raw_grades[valid_mask]
    n = len(grades)

    if n == 0:
        raise ValueError("No positive non-null grade values available for plotting.")

    mean_g = float(grades.mean())
    med_g = float(np.median(grades))
    std_g = float(grades.std())
    cv_g = float(std_g / mean_g) if mean_g > 0 else 0.0

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # -------------------------------------------------------------------------
    # Panel 1: Linear Histogram + Cumulative Frequency
    # -------------------------------------------------------------------------
    ax1 = axes[0]
    ax1_cum = ax1.twinx()

    counts, bin_edges, _ = ax1.hist(
        grades,
        bins=bins,
        color="#1f77b4",
        edgecolor="black",
        alpha=0.65,
        density=False,
        label="Raw Composites",
    )

    # Overlay capped distribution if available
    if capped_grade_col is not None and capped_grade_col in df.columns:
        capped_g = df[capped_grade_col].to_numpy(dtype=float)[valid_mask]
        ax1.hist(
            capped_g,
            bins=bins,
            color="#d62728",
            edgecolor="#d62728",
            histtype="step",
            linewidth=2.0,
            label="After Capping",
        )

    # Cumulative % curve
    sorted_g = np.sort(grades)
    cum_pct = np.linspace(0.0, 100.0, len(sorted_g))
    ax1_cum.plot(
        sorted_g,
        cum_pct,
        color="#2ca02c",
        linewidth=2.0,
        linestyle="-",
        label="Cum. Freq. (%)",
    )
    ax1_cum.set_ylabel("Cumulative Frequency (%)", color="#2ca02c", fontsize=9.5)
    ax1_cum.tick_params(axis="y", labelcolor="#2ca02c")
    ax1_cum.set_ylim(0, 105)

    # Reference lines
    ax1.axvline(
        mean_g,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Mean: {mean_g:.2f}",
    )
    ax1.axvline(
        med_g,
        color="#ff7f0e",
        linestyle=":",
        linewidth=1.5,
        label=f"Median: {med_g:.2f}",
    )
    if cap_grade is not None:
        ax1.axvline(
            cap_grade,
            color="black",
            linestyle="-.",
            linewidth=1.5,
            label=f"Cap: {cap_grade:.2f}",
        )

    ax1.set_xlabel(f"Grade ({grade_unit})", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Sample Frequency", fontsize=10, fontweight="bold")
    ax1.set_title(
        f"Histogram & Cumulative Frequency\n(N={n}, CV={cv_g:.2f})",
        fontsize=11,
        fontweight="bold",
    )
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Combine legends from both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_cum.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper right",
        fontsize=8,
        framealpha=0.9,
    )

    # -------------------------------------------------------------------------
    # Panel 2: Log-Transformed Distribution (Unimodal vs. Multimodal)
    # -------------------------------------------------------------------------
    ax2 = axes[1]
    log_grades = np.log(grades)

    ax2.hist(
        log_grades,
        bins=bins,
        color="#9467bd",
        edgecolor="black",
        alpha=0.65,
        density=True,
        label="ln(Grade) Density",
    )

    # Fitted normal PDF for visual log-normality reference
    mu_log = float(log_grades.mean())
    std_log = float(log_grades.std())
    x_eval = np.linspace(log_grades.min(), log_grades.max(), 200)
    pdf_eval = stats.norm.pdf(x_eval, mu_log, std_log)
    ax2.plot(
        x_eval, pdf_eval, color="#d62728", linewidth=2.0, label="Fitted Log-Normal"
    )

    ax2.set_xlabel(f"ln(Grade {grade_unit})", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Probability Density", fontsize=10, fontweight="bold")
    ax2.set_title(
        "Log-Transformed Distribution\n(Population Modality)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel 3: Log-Probability Plot (Normal Probability Plot of Log Grades)
    # -------------------------------------------------------------------------
    ax3 = axes[2]

    # Blom plotting position: (i - 0.375) / (N + 0.25)
    i_rank = np.arange(1, n + 1)
    p_blom = (i_rank - 0.375) / (n + 0.25)
    z_scores = stats.norm.ppf(p_blom)

    ax3.scatter(
        z_scores,
        sorted_g,
        s=16,
        color="#1f77b4",
        alpha=0.75,
        edgecolors="none",
        label="Raw Composites",
    )

    if capped_grade_col is not None and capped_grade_col in df.columns:
        sorted_cap = np.sort(df[capped_grade_col].to_numpy(dtype=float)[valid_mask])
        ax3.scatter(
            z_scores,
            sorted_cap,
            s=12,
            color="#d62728",
            alpha=0.75,
            marker="x",
            label="Capped Composites",
        )

    if cap_grade is not None:
        ax3.axhline(
            cap_grade,
            color="#d62728",
            linestyle="--",
            linewidth=1.8,
            label=f"Cap Threshold: {cap_grade:.2f} {grade_unit}",
        )

    ax3.set_yscale("log")

    # Set probability-spaced ticks on x-axis
    prob_ticks = np.array(
        [0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
    )
    z_ticks = stats.norm.ppf(prob_ticks)
    prob_labels = [
        "0.1%",
        "1%",
        "5%",
        "10%",
        "25%",
        "50%",
        "75%",
        "90%",
        "95%",
        "99%",
        "99.9%",
    ]

    # Filter ticks within actual z range
    in_range = (z_ticks >= z_scores.min() - 0.2) & (z_ticks <= z_scores.max() + 0.2)
    ax3.set_xticks(z_ticks[in_range])
    ax3.set_xticklabels(
        [prob_labels[k] for k in range(len(prob_labels)) if in_range[k]], fontsize=8
    )

    ax3.set_xlabel("Cumulative Probability (%)", fontsize=10, fontweight="bold")
    ax3.set_ylabel(f"Grade ({grade_unit}, Log Scale)", fontsize=10, fontweight="bold")
    ax3.set_title(
        "Log-Probability Plot\n(Capping & Outlier Diagnostic)",
        fontsize=11,
        fontweight="bold",
    )
    ax3.grid(True, which="both", linestyle=":", alpha=0.5)
    ax3.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold", y=1.03)

    fig.tight_layout()
    return fig, axes


def plot_capping_analysis(
    capping_analysis_or_df: Union[Dict[str, Any], pd.DataFrame],
    selected_cap_grade: Optional[float] = None,
    grade_col: str = "grade",
    length_col: Optional[str] = "length",
    grade_unit: str = "% Cu",
    title: str = "High-Grade Capping Analysis & Outlier Diagnostics (Parrish 1997)",
    figsize: Tuple[float, float] = (15.0, 5.4),
) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]:
    """Generates dual-panel Parrish Decile and Cutting Curve diagnostic audit plot.

    Standard CIM / NI 43-101 Item 14 and JORC Section 3 audit graphic supporting the Qualified Person's
    selection of top-cutting thresholds (Parrish 1997; SME Handbook §4.3.4) (TODO: Manually Verify):
    - Panel 1: Parrish Decile metal distribution with inset of Decile 10 centiles, showing
      statutory threshold lines (40% decile, 10% centile).
    - Panel 2: Metal Loss % and Capped CV sensitivity cutting curve with selected cap annotation.

    Parameters
    ----------
    capping_analysis_or_df : Dict[str, Any] or pd.DataFrame
        Output of analyze_capping_thresholds or a composited DataFrame to analyze directly.
    selected_cap_grade : float, optional
        Selected cap grade threshold to display as an audit marker. If None, uses
        recommended_cap_grade from the analysis.
    grade_col : str, default "grade"
        Grade column name if DataFrame passed.
    length_col : str, optional, default "length"
        Length column name if DataFrame passed.
    grade_unit : str, default "% Cu"
        Unit label for mineral grade.
    title : str, default "High-Grade Capping Analysis & Outlier Diagnostics (Parrish 1997)"
        Figure title.
    figsize : Tuple[float, float], default (15.0, 5.4)
        Figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]
        Matplotlib figure and pair of axes (ax_decile, ax_curve).
    """
    if isinstance(capping_analysis_or_df, pd.DataFrame):
        analysis = analyze_capping_thresholds(
            capping_analysis_or_df,
            grade_col=grade_col,
            length_col=length_col,
        )
    elif isinstance(capping_analysis_or_df, dict):
        analysis = capping_analysis_or_df
    else:
        raise TypeError(
            f"capping_analysis_or_df must be a dict or DataFrame, got {type(capping_analysis_or_df)}"
        )

    deciles_df = analysis["parrish_deciles"]
    centiles_df = analysis["parrish_centiles"]
    cutting_df = analysis["cutting_curve"]
    target_cap = (
        selected_cap_grade
        if selected_cap_grade is not None
        else analysis["recommended_cap_grade"]
    )

    fig, (ax_decile, ax_curve) = plt.subplots(1, 2, figsize=figsize)

    # -------------------------------------------------------------------------
    # PANEL 1: PARRISH DECILE & CENTILE DISTRIBUTION
    # -------------------------------------------------------------------------
    decile_nums = deciles_df["decile"].to_numpy()
    decile_metals = deciles_df["metal_pct"].to_numpy()
    colors = ["#2b5c8f"] * 9 + (
        ["#d95f02"] if decile_metals[-1] > 40.0 else ["#2b5c8f"]
    )

    bars = ax_decile.bar(
        decile_nums,
        decile_metals,
        color=colors,
        edgecolor="black",
        linewidth=0.8,
        alpha=0.9,
    )
    ax_decile.axhline(
        40.0,
        color="#b2182b",
        linestyle="--",
        linewidth=1.8,
        label="Parrish Decile Limit (40%)",
    )

    for bar, val in zip(bars, decile_metals):
        ax_decile.annotate(
            f"{val:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax_decile.set_xticks(decile_nums)
    ax_decile.set_xticklabels([f"D{d}" for d in decile_nums], fontsize=9)
    ax_decile.set_xlabel(
        "Sample Deciles (10% sample increments)", fontsize=11, fontweight="bold"
    )
    ax_decile.set_ylabel("Contained Metal Share (%)", fontsize=11, fontweight="bold")
    ax_decile.set_title(
        "Parrish (1997) Decile Metal Contribution",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax_decile.set_ylim(0, max(50.0, float(np.max(decile_metals)) * 1.15))
    ax_decile.grid(True, linestyle=":", alpha=0.55, axis="y")
    ax_decile.legend(loc="upper left", framealpha=0.92, fontsize=8.8)

    # Inset for Decile 10 Centiles (91st to 100th)
    ax_inset = ax_decile.inset_axes([0.15, 0.44, 0.48, 0.50])
    c_nums = centiles_df["centile"].to_numpy()
    c_metals = centiles_df["metal_pct"].to_numpy()
    c_colors = ["#4575b4"] * (len(c_nums) - 1) + (
        ["#d73027"] if c_metals[-1] > 10.0 else ["#4575b4"]
    )
    c_bars = ax_inset.bar(
        np.arange(len(c_nums)),
        c_metals,
        color=c_colors,
        edgecolor="black",
        linewidth=0.6,
        alpha=0.9,
    )
    ax_inset.axhline(10.0, color="#b2182b", linestyle="--", linewidth=1.4)
    ax_inset.set_xticks(np.arange(len(c_nums)))
    ax_inset.set_xticklabels([str(c) for c in c_nums], fontsize=7, rotation=45)
    ax_inset.set_title("Decile 10 Centiles (91-100)", fontsize=8.5, fontweight="bold")
    ax_inset.set_ylabel("Metal %", fontsize=8, fontweight="bold")
    ax_inset.tick_params(axis="both", labelsize=7.5)
    ax_inset.grid(True, linestyle=":", alpha=0.5, axis="y")

    # -------------------------------------------------------------------------
    # PANEL 2: CUTTING CURVE & CV SENSITIVITY
    # -------------------------------------------------------------------------
    caps = cutting_df["cap_grade"].to_numpy()
    losses = cutting_df["metal_loss_pct"].to_numpy()
    cvs = cutting_df["capped_cv"].to_numpy()

    color_loss = "#b2182b"
    color_cv = "#1f77b4"

    l1 = ax_curve.plot(
        caps, losses, color=color_loss, linewidth=2.2, label="Metal Reduction (%)"
    )
    ax_curve.set_xlabel(
        f"Capping Threshold Grade ({grade_unit})", fontsize=11, fontweight="bold"
    )
    ax_curve.set_ylabel(
        "Global Metal Reduction (%)", fontsize=11, fontweight="bold", color=color_loss
    )
    ax_curve.tick_params(axis="y", labelcolor=color_loss)
    ax_curve.set_ylim(bottom=-0.2)
    ax_curve.grid(True, linestyle=":", alpha=0.55)

    ax_twin = ax_curve.twinx()
    l2 = ax_twin.plot(
        caps, cvs, color=color_cv, linestyle="--", linewidth=2.0, label="Capped CV"
    )
    ax_twin.set_ylabel(
        "Coefficient of Variation (CV)", fontsize=11, fontweight="bold", color=color_cv
    )
    ax_twin.tick_params(axis="y", labelcolor=color_cv)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]

    if target_cap is not None:
        idx_match = np.argmin(np.abs(caps - target_cap))
        loss_at_cap = float(losses[idx_match])
        cv_at_cap = float(cvs[idx_match])
        v_line = ax_curve.axvline(
            target_cap,
            color="#2ca02c",
            linestyle="-.",
            linewidth=2.0,
            label=f"Selected Cap: {target_cap:.2f} {grade_unit}",
        )
        lines.append(v_line)
        labels.append(f"Selected Cap: {target_cap:.2f} {grade_unit}")

        ax_curve.annotate(
            f"Cap: {target_cap:.2f} {grade_unit}\nMetal Loss: {loss_at_cap:.2f}%\nCV: {cv_at_cap:.2f}",
            xy=(target_cap, loss_at_cap),
            xytext=(15, 25),
            textcoords="offset points",
            fontsize=9.0,
            fontweight="bold",
            color="#2ca02c",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="#f0fff0",
                edgecolor="#2ca02c",
                alpha=0.95,
            ),
            arrowprops=dict(
                arrowstyle="->", connectionstyle="arc3,rad=.2", color="#2ca02c", lw=1.5
            ),
        )

    ax_curve.legend(lines, labels, loc="upper right", framealpha=0.92, fontsize=8.8)
    ax_curve.set_title(
        "Cutting Curve: Metal Reduction vs. CV Reduction",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    return fig, (ax_decile, ax_curve)


def plot_sample_length_distribution(
    assay_df: pd.DataFrame,
    proposed_length: Optional[float] = None,
    from_col: str = "from_m",
    to_col: str = "to_m",
    length_col: Optional[str] = "length",
    domain_col: Optional[str] = None,
    bin_width: Optional[float] = None,
    bench_height: Optional[float] = None,
    title: str = "Raw Drill Core Sample Length Distribution & Compositing Justification",
    figsize: Tuple[float, float] = (14.0, 5.2),
) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]:
    """Generates dual-panel diagnostic plot of raw sample lengths and compositing coverage.

    Standard CIM / NI 43-101 and JORC Section 3 audit graphic supporting the Qualified Person's
    selection of down-hole composite length:
    - Panel 1: Frequency histogram of raw sample lengths with color-coded intervals
      (intact vs. split under proposed length), highlighting median, mode, and proposed length.
    - Panel 2: Empirical cumulative distribution function (CDF, %) demonstrating sample coverage,
      with percentiles (P50, P75, P90) and diagnostic audit metrics.

    Parameters
    ----------
    assay_df : pd.DataFrame
        Table of raw drillhole intervals.
    proposed_length : float, optional
        Selected candidate composite length (e.g. 2.0m). If None, uses the recommended length
        from analyze_sample_lengths.
    from_col, to_col : str, default "from_m", "to_m"
        Depth column names.
    length_col : str, optional, default "length"
        Interval length column name.
    domain_col : str, optional
        Geological domain column.
    bin_width : float, optional
        Histogram bin width in meters. If None, auto-calculated from data range (typically 0.1m - 0.25m).
    bench_height : float, optional
        Mining bench height (meters) to display as structural mining reference.
    title : str, default "Raw Drill Core Sample Length Distribution & Compositing Justification"
        Figure title.
    figsize : Tuple[float, float], default (14.0, 5.2)
        Figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]
        Matplotlib figure and pair of axes (ax_hist, ax_cdf).
    """
    analysis = analyze_sample_lengths(
        assay_df=assay_df,
        from_col=from_col,
        to_col=to_col,
        length_col=length_col,
        domain_col=domain_col,
        proposed_lengths=[proposed_length] if proposed_length is not None else None,
        bench_height=bench_height,
    )

    stats_dict = analysis["global_stats"]
    p_dict = analysis["percentiles"]
    recom_length = analysis["recommended_length"]
    target_len = (
        float(proposed_length) if proposed_length is not None else float(recom_length)
    )

    # Extract lengths
    if length_col is not None and length_col in assay_df.columns:
        lengths = assay_df[length_col].to_numpy(dtype=float)
    else:
        lengths = (assay_df[to_col] - assay_df[from_col]).to_numpy(dtype=float)
    lengths = lengths[np.isfinite(lengths) & (lengths > 0)]

    fig, (ax_hist, ax_cdf) = plt.subplots(1, 2, figsize=figsize)

    # Determine binning
    if bin_width is None:
        data_span = float(np.max(lengths) - np.min(lengths))
        bin_width = 0.10 if data_span <= 4.0 else 0.20
    max_val = float(np.max(lengths))
    bins = np.arange(0.0, max_val + bin_width * 1.5, bin_width)

    # Panel 1: Histogram with segmented color coding
    lte_lengths = lengths[lengths <= target_len]
    gt_lengths = lengths[lengths > target_len]

    ax_hist.hist(
        [lte_lengths, gt_lengths],
        bins=bins,
        stacked=True,
        color=["#2b5c8f", "#d95f02"],
        edgecolor="black",
        linewidth=0.8,
        label=[
            f"Intact Intervals (\u2264 {target_len:.1f}m: {len(lte_lengths)} [{len(lte_lengths)/len(lengths)*100:.1f}%])",
            f"Split Intervals (> {target_len:.1f}m: {len(gt_lengths)} [{len(gt_lengths)/len(lengths)*100:.1f}%])",
        ],
        alpha=0.9,
    )

    # Reference lines on histogram
    ax_hist.axvline(
        target_len,
        color="#b2182b",
        linestyle="--",
        linewidth=2.2,
        label=f"Selected Composite L = {target_len:.1f}m",
    )
    ax_hist.axvline(
        stats_dict["median_m"],
        color="#2ca02c",
        linestyle="-.",
        linewidth=1.8,
        label=f"Median = {stats_dict['median_m']:.2f}m",
    )
    if not np.isclose(stats_dict["mode_m"], stats_dict["median_m"], atol=0.05):
        ax_hist.axvline(
            stats_dict["mode_m"],
            color="#555555",
            linestyle=":",
            linewidth=1.8,
            label=f"Mode = {stats_dict['mode_m']:.2f}m",
        )

    ax_hist.set_xlabel("Sample Interval Length (m)", fontsize=11, fontweight="bold")
    ax_hist.set_ylabel("Interval Frequency (Count)", fontsize=11, fontweight="bold")
    ax_hist.set_title(
        "Sample Length Frequency Histogram", fontsize=12, fontweight="bold", pad=10
    )
    ax_hist.grid(True, linestyle=":", alpha=0.55)
    ax_hist.legend(loc="upper right", framealpha=0.92, fontsize=8.8)

    # Panel 2: Cumulative Frequency Distribution (CDF)
    sorted_len = np.sort(lengths)
    n_pts = len(sorted_len)
    cum_pct = (np.arange(1, n_pts + 1) / n_pts) * 100.0

    ax_cdf.plot(
        sorted_len,
        cum_pct,
        color="#1f77b4",
        linewidth=2.4,
        label="Empirical Length CDF",
    )

    # Shaded region under target length
    mask_cov = sorted_len <= target_len
    if np.any(mask_cov):
        ax_cdf.fill_between(
            sorted_len[mask_cov],
            0.0,
            cum_pct[mask_cov],
            color="#2b5c8f",
            alpha=0.18,
            label=f"Composited Coverage (\u2264 {target_len:.1f}m)",
        )

    # Percentile reference lines
    for p_val, col in [(50.0, "#2ca02c"), (75.0, "#e7298a"), (90.0, "#7570b3")]:
        len_at_p = p_dict[f"P{int(p_val)}"]
        ax_cdf.axhline(p_val, color=col, linestyle=":", alpha=0.75, linewidth=1.2)
        ax_cdf.axvline(len_at_p, color=col, linestyle=":", alpha=0.75, linewidth=1.2)
        ax_cdf.plot(len_at_p, p_val, marker="o", color=col, markersize=5)
        ax_cdf.annotate(
            f"P{int(p_val)} = {len_at_p:.2f}m",
            xy=(len_at_p, p_val),
            xytext=(6, -6),
            textcoords="offset points",
            fontsize=8.5,
            color=col,
            fontweight="bold",
        )

    cov_target_pct = float(np.mean(lengths <= target_len) * 100.0)
    ax_cdf.plot(
        target_len, cov_target_pct, marker="D", color="#b2182b", markersize=8, zorder=5
    )
    ax_cdf.axvline(
        target_len, color="#b2182b", linestyle="--", linewidth=1.8, alpha=0.9
    )
    ax_cdf.axhline(
        cov_target_pct, color="#b2182b", linestyle="--", linewidth=1.8, alpha=0.9
    )

    ax_cdf.annotate(
        f"L = {target_len:.1f}m\nCoverage: {cov_target_pct:.1f}%",
        xy=(target_len, cov_target_pct),
        xytext=(-70, -35) if cov_target_pct > 70 else (10, 15),
        textcoords="offset points",
        fontsize=9.5,
        fontweight="bold",
        color="#b2182b",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#fff2f2",
            edgecolor="#b2182b",
            alpha=0.95,
        ),
        arrowprops=dict(
            arrowstyle="->", connectionstyle="arc3,rad=.2", color="#b2182b", lw=1.5
        ),
    )

    # Summary audit text box
    audit_text = (
        f"Drill Core Support Summary:\n"
        f"  Total Intervals: {stats_dict['count']:,}\n"
        f"  Drilled Meters: {stats_dict['total_drilled_meters']:.1f}m\n"
        f"  Mean \u00b1 Std: {stats_dict['mean_m']:.2f} \u00b1 {stats_dict['std_m']:.2f}m\n"
        f"  Median: {stats_dict['median_m']:.2f}m | Mode: {stats_dict['mode_m']:.2f}m\n"
        f"  Covered without split: {cov_target_pct:.1f}%\n"
        f"  Intervals split: {len(gt_lengths):,} ({len(gt_lengths)/len(lengths)*100:.1f}%)"
    )
    ax_cdf.text(
        0.97,
        0.05,
        audit_text,
        transform=ax_cdf.transAxes,
        fontsize=8.5,
        family="monospace",
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor="#f8f9fa",
            edgecolor="#6c757d",
            alpha=0.95,
        ),
    )

    ax_cdf.set_xlim(left=0.0, right=max_val * 1.05)
    ax_cdf.set_ylim(-2.0, 103.0)
    ax_cdf.set_xlabel("Sample Interval Length (m)", fontsize=11, fontweight="bold")
    ax_cdf.set_ylabel("Cumulative Percentage (%)", fontsize=11, fontweight="bold")
    ax_cdf.set_title(
        "Cumulative Sample Length Coverage (CDF)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax_cdf.grid(True, linestyle=":", alpha=0.55)
    ax_cdf.legend(
        loc="lower right", bbox_to_anchor=(0.97, 0.40), framealpha=0.92, fontsize=8.8
    )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    return fig, (ax_hist, ax_cdf)


def plot_in_situ_vs_diluted_curves(
    in_situ_gt: pd.DataFrame,
    diluted_gt: pd.DataFrame,
    grade_unit: str = "% Cu",
    tonnage_unit: str = "Mt",
    title: str = "Grade–Tonnage Shift: In-Situ Resource vs. Diluted Reserve",
    figsize: tuple[float, float] = (12, 6),
) -> tuple[plt.Figure, plt.Axes]:
    """Plots comparative Grade-Tonnage curves demonstrating the dilution grade shift.

    Visualizes the classic operational shift from in-situ resource to run-of-mine
    reserve:
    - Tonnage shifts higher (dashed to solid blue curve) due to wall rock dilution.
    - Average head grade shifts downward (dashed to solid red curve) due to low-grade dilution.

    Parameters
    ----------
    in_situ_gt : pd.DataFrame
        Grade-tonnage table of in-situ resources.
    diluted_gt : pd.DataFrame
        Grade-tonnage table of diluted/recovered reserves.
    grade_unit : str, default "% Cu"
        Grade unit label.
    tonnage_unit : str, default "Mt"
        Tonnage unit label.
    title : str
        Figure title.
    figsize : tuple[float, float], default (12, 6)
        Figure size.

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
    """
    t_scale = 1e6 if tonnage_unit == "Mt" else (1e3 if tonnage_unit == "kt" else 1.0)

    fig, ax1 = plt.subplots(figsize=figsize)
    ax2 = ax1.twinx()

    cutoffs = in_situ_gt.index.to_numpy(dtype=float)

    # In-Situ Curves (Dashed)
    (line1,) = ax1.plot(
        cutoffs,
        in_situ_gt["ore_tonnes"] / t_scale,
        color="#1f77b4",
        linestyle="--",
        linewidth=2.0,
        label="In-Situ Resource Tonnage",
    )
    (line2,) = ax2.plot(
        cutoffs,
        in_situ_gt["ore_grade"],
        color="#d62728",
        linestyle="--",
        linewidth=2.0,
        label="In-Situ Resource Grade",
    )

    # Diluted ROM Curves (Solid with markers)
    (line3,) = ax1.plot(
        cutoffs,
        diluted_gt["ore_tonnes"] / t_scale,
        color="#1f77b4",
        linestyle="-",
        linewidth=2.5,
        marker="o",
        label="Diluted Reserve Tonnage (ROM)",
    )
    (line4,) = ax2.plot(
        cutoffs,
        diluted_gt["ore_grade"],
        color="#d62728",
        linestyle="-",
        linewidth=2.5,
        marker="s",
        label="Diluted Reserve Grade (ROM)",
    )

    ax1.set_xlabel(f"Cutoff Grade ({grade_unit})", fontsize=11, fontweight="bold")
    ax1.set_ylabel(
        f"Ore Tonnage ({tonnage_unit})", fontsize=11, fontweight="bold", color="#1f77b4"
    )
    ax2.set_ylabel(
        f"Average Grade ({grade_unit})", fontsize=11, fontweight="bold", color="#d62728"
    )

    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax1.grid(True, linestyle=":", alpha=0.5)

    lines = [line1, line3, line2, line4]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right", framealpha=0.9, fontsize=9.5)

    ax1.set_title(title, fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig, ax1


def plot_resource_classification_3d_interactive(
    block_model: pd.DataFrame,
    category_col: str = "category",
    tonnes_col: Optional[str] = "tonnes",
    samples_xyz: Optional[np.ndarray] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    elev: float = 28.0,
    azim: float = -55.0,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (11.0, 9.0),
) -> Tuple[plt.Figure, Axes3D, Dict[str, Any]]:
    """Interactive 3D explorer for CIM/JORC Mineral Resource Classification.

    Provides real-time interactive checkboxes to toggle category visibility (Measured,
    Indicated, Inferred, Unclassified), an elevation slider to slice benches downward,
    and a live HUD reporting active block counts, percentages, and tonnage.

    Parameters
    ----------
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates (x, y, z) and classification category.
    category_col : str, default "category"
        Resource classification column ("Measured", "Indicated", "Inferred", "Unclassified").
    tonnes_col : str, optional, default "tonnes"
        Column containing block tonnage for real-time HUD mass accounting.
    samples_xyz : np.ndarray, optional
        Drillhole composite coordinates for spatial overlay.
    x_col, y_col, z_col : str, default "x", "y", "z"
        Coordinate column names.
    elev, azim : float, default 28.0, -55.0
        Initial 3D camera angles.
    title : str, optional
        Window and plot title.
    figsize : Tuple[float, float], default (11.0, 9.0)
        Figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Axes3D, Dict[str, Any]]
        Figure, 3D axes, and widget controls dictionary.
    """
    return _plot_categorical_blocks_3d_interactive(
        block_model=block_model,
        category_col=category_col,
        categories=["Measured", "Indicated", "Inferred", "Unclassified"],
        colors=["#2ca02c", "#1f77b4", "#ff7f0e", "#d3d3d3"],
        tonnes_col=tonnes_col,
        samples_xyz=samples_xyz,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
        elev=elev,
        azim=azim,
        title=title or "Interactive 3D Resource Classification Explorer",
        figsize=figsize,
    )


def plot_resource_classification_3d_isometric(
    block_model: pd.DataFrame,
    category_col: str = "category",
    active_categories: Optional[Sequence[str]] = None,
    bench_z: Optional[float] = None,
    elevation_tolerance: Optional[float] = None,
    samples_xyz: Optional[np.ndarray] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    elev: float = 28.0,
    azim: float = -55.0,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (10.0, 8.0),
) -> Tuple[plt.Figure, Axes3D]:
    """Renders static 3D isometric view of CIM/JORC Mineral Resource Classification categories.

    Parameters
    ----------
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates (x, y, z) and classification category.
    category_col : str, default "category"
        Resource classification column ("Measured", "Indicated", "Inferred", "Unclassified").
    active_categories : Sequence[str], optional
        Subset of categories to display (e.g. ['Measured', 'Indicated']). Defaults to all.
    bench_z : float, optional
        Center elevation for horizontal bench corridor filter.
    elevation_tolerance : float, optional
        Half-thickness in meters for bench corridor filter (default 5.0m).
    samples_xyz : np.ndarray, optional
        Drillhole composite coordinates for spatial overlay.
    x_col, y_col, z_col : str, default "x", "y", "z"
        Coordinate column names.
    elev, azim : float, default 28.0, -55.0
        Matplotlib 3D camera viewing angles.
    title : str, optional
        Figure title.
    figsize : Tuple[float, float], default (10.0, 8.0)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Axes3D]
        Figure and 3D axes.
    """
    return _plot_categorical_blocks_3d_isometric(
        block_model=block_model,
        category_col=category_col,
        categories=["Measured", "Indicated", "Inferred", "Unclassified"],
        colors=["#2ca02c", "#1f77b4", "#ff7f0e", "#d3d3d3"],
        active_categories=active_categories,
        bench_z=bench_z,
        elevation_tolerance=elevation_tolerance,
        samples_xyz=samples_xyz,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
        elev=elev,
        azim=azim,
        title=title or "3D Mineral Resource Classification (CIM / JORC)",
        figsize=figsize,
    )


def plot_resource_classification_bench_gallery(
    block_model: pd.DataFrame,
    category_col: str = "category",
    bench_elevations: Optional[Sequence[float]] = None,
    n_cols: int = 3,
    samples_xyz: Optional[np.ndarray] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    dx_col: str = "dx",
    dy_col: str = "dy",
    dz_col: str = "dz",
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Plots multi-bench elevation gallery of CIM/JORC Mineral Resource Classification slices.

    Parameters
    ----------
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates (x, y, z) and classification category.
    category_col : str, default "category"
        Resource classification column ("Measured", "Indicated", "Inferred", "Unclassified").
    bench_elevations : Sequence[float], optional
        Specific bench elevations to plot. If None, samples up to 6 evenly spaced levels.
    n_cols : int, default 3
        Number of subplot columns in gallery grid.
    samples_xyz : np.ndarray, optional
        Composite drillhole coordinates for corridor overlay.
    x_col, y_col, z_col : str, default "x", "y", "z"
        Coordinate column names.
    dx_col, dy_col, dz_col : str, default "dx", "dy", "dz"
        Block dimension column names.
    title : str, optional
        Super-title for figure.
    figsize : Tuple[float, float], optional
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Sequence[plt.Axes]]
        Figure and active axes sequence.
    """
    return _plot_categorical_bench_gallery(
        block_model=block_model,
        category_col=category_col,
        categories=["Measured", "Indicated", "Inferred", "Unclassified"],
        colors=["#2ca02c", "#1f77b4", "#ff7f0e", "#d3d3d3"],
        bench_elevations=bench_elevations,
        n_cols=n_cols,
        samples_xyz=samples_xyz,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
        dx_col=dx_col,
        dy_col=dy_col,
        dz_col=dz_col,
        title=title
        or "CIM / JORC Mineral Resource Classification: Multi-Bench Depth Gallery",
        figsize=figsize,
    )


def plot_resource_classification_orthogonal_slices(
    block_model: pd.DataFrame,
    category_col: str = "category",
    bench_z: Optional[float] = None,
    section_y: Optional[float] = None,
    section_x: Optional[float] = None,
    samples_xyz: Optional[np.ndarray] = None,
    cross_section_view: str = "north",
    long_section_view: str = "west",
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    dx_col: str = "dx",
    dy_col: str = "dy",
    dz_col: str = "dz",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (19.0, 5.8),
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Generates 3-panel synchronized orthogonal slices of regulatory resource classification.

    Mandated by international reporting guidelines (CIM Definition Standards 2014, JORC Code 2012 Table 1)
    (TODO: Manually Verify) to document spatial continuity and drill spacing compliance in 3D:
    - Panel 1: Bench Plan (X-Y at elevation Z = bench_z): Horizontal continuity of Measured/Indicated blocks.
    - Panel 2: Cross-Section (X-Z at northing Y = section_y): Vertical continuity across deposit strike.
      * Looking North (default): West is left, East is right.
      * Looking South: East is left, West is right (X-axis inverted).
    - Panel 3: Longitudinal Section (Y-Z at easting X = section_x): Continuity and plunge along strike.
      * Looking West (default): South is left, North is right.
      * Looking East: North is left, South is right (Y-axis inverted).

    Standard regulatory classification colors:
    - Measured: Forest Green (#2ca02c)
    - Indicated: Royal Blue (#1f77b4)
    - Inferred: Amber / Orange (#ff7f0e)
    - Unclassified: Light Grey (#d3d3d3)

    Parameters
    ----------
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates (x, y, z) and category column.
    category_col : str, default "category"
        Resource classification column ("Measured", "Indicated", "Inferred", "Unclassified").
    bench_z : float, optional
        Target elevation for horizontal bench slice. If None, uses median block elevation.
    section_y : float, optional
        Target northing for cross-section slice. If None, uses median block northing.
    section_x : float, optional
        Target easting for longitudinal slice. If None, uses median block easting.
    samples_xyz : np.ndarray, optional
        Drillhole composite coordinates of shape (N, 3) for slice corridor overlay.
    cross_section_view : str, default "north"
        Viewing direction for cross-section ("north" or "south").
    long_section_view : str, default "west"
        Viewing direction for longitudinal section ("west" or "east").
    x_col, y_col, z_col : str, default "x", "y", "z"
        Centroid coordinate column names.
    dx_col, dy_col, dz_col : str, default "dx", "dy", "dz"
        Block dimension column names (auto-estimated from coordinates if absent).
    title : str, optional
        Super-title for the figure.
    figsize : Tuple[float, float], default (19.0, 5.8)
        Matplotlib figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Sequence[plt.Axes]]
        Figure and tuple of 3 axes: (ax_bench, ax_cross, ax_long).
    """
    return _plot_categorical_blocks_orthogonal_slices(
        block_model=block_model,
        category_col=category_col,
        categories=["Measured", "Indicated", "Inferred", "Unclassified"],
        colors=["#2ca02c", "#1f77b4", "#ff7f0e", "#d3d3d3"],
        bench_z=bench_z,
        section_y=section_y,
        section_x=section_x,
        samples_xyz=samples_xyz,
        cross_section_view=cross_section_view,
        long_section_view=long_section_view,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
        dx_col=dx_col,
        dy_col=dy_col,
        dz_col=dz_col,
        title=title or "3D Resource Classification Orthogonal Slices (CIM / JORC)",
        figsize=figsize,
    )


def plot_resource_classification_map(
    block_model: pd.DataFrame,
    category_col: str = "category",
    boundary: Optional[Sequence[tuple[float, float]]] = None,
    drillholes: Optional[pd.DataFrame] = None,
    bench_z: Optional[float] = None,
    elevation_tolerance: float = 5.0,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: tuple[float, float] = (10, 8),
) -> tuple[plt.Figure, plt.Axes]:
    """Renders 2D spatial mine plan map colored by regulatory mineral resource category.

    In accordance with CIM Definition Standards (2014) and JORC Code (2012) (TODO: Manually Verify):
    - Measured Resource: Forest Green (#2ca02c)
    - Indicated Resource: Royal Blue (#1f77b4)
    - Inferred Resource: Amber / Orange (#ff7f0e)
    - Unclassified: Light Grey (#d3d3d3)

    Supports horizontal bench slice filtering via `bench_z` and `elevation_tolerance`
    to prevent 3D block overplotting on 2D mine plans.

    Parameters
    ----------
    block_model : pd.DataFrame
        Table with block coordinates and category column (e.g. 'category').
    category_col : str, default "category"
        Column containing resource classification string ("Measured", "Indicated", "Inferred", "Unclassified").
    boundary : Sequence[tuple[float, float]], optional
        Perimeter boundary polygon coordinates.
    drillholes : pd.DataFrame, optional
        Collar coordinates table with 'x' and 'y' columns.
    bench_z : float, optional
        Target elevation for horizontal bench slice. If specified, isolates blocks within
        elevation_tolerance of bench_z to eliminate 3D overplotting.
    elevation_tolerance : float, default 5.0
        Half-thickness (± meters) for bench slice filtering.
    x_col, y_col : str, default "x", "y"
        Coordinate column names.
    z_col : str, default "z"
        Elevation coordinate column name (required if bench_z is provided).
    title : str, optional
        Plot title.
    ax : plt.Axes, optional
        Existing axes to draw on.
    figsize : tuple[float, float], default (10, 8)
        Dimensions of figure.

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
    """
    return _plot_categorical_2d_map(
        block_model=block_model,
        category_col=category_col,
        categories=["Measured", "Indicated", "Inferred", "Unclassified"],
        colors=["#2ca02c", "#1f77b4", "#ff7f0e", "#d3d3d3"],
        boundary=boundary,
        drillholes=drillholes,
        bench_z=bench_z,
        elevation_tolerance=elevation_tolerance,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
        title=title,
        default_title="CIM / JORC Mineral Resource Classification Map",
        ax=ax,
        figsize=figsize,
        alpha=0.85,
        boundary_color="red",
        boundary_linestyle="--",
        boundary_label="Concession Perimeter",
    )


def plot_reserve_classification_3d_interactive(
    block_model: pd.DataFrame,
    status_col: str = "status",
    tonnes_col: Optional[str] = "tonnes",
    samples_xyz: Optional[np.ndarray] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    elev: float = 28.0,
    azim: float = -55.0,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (11.0, 9.0),
) -> Tuple[plt.Figure, Axes3D, Dict[str, Any]]:
    """Interactive 3D explorer for Mineral Reserve status categories.

    Provides real-time checkboxes to toggle Proven, Probable, Inferred Excluded,
    and Waste blocks, an elevation slider for bench-by-bench slice exploration,
    and a live HUD reporting reserve tonnage and percentage breakdowns.

    Parameters
    ----------
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates and reserve status.
    status_col : str, default "status"
        Reserve status column.
    tonnes_col : str, optional, default "tonnes"
        Tonnage column for real-time HUD mass accounting.
    samples_xyz : np.ndarray, optional
        Drillhole coordinates.
    x_col, y_col, z_col : str, default "x", "y", "z"
        Coordinate column names.
    elev, azim : float, default 28.0, -55.0
        Camera viewing angles.
    title : str, optional
        Window and plot title.
    figsize : Tuple[float, float], default (11.0, 9.0)
        Figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Axes3D, Dict[str, Any]]
        Figure, 3D axes, and interactive controls dictionary.
    """
    return _plot_categorical_blocks_3d_interactive(
        block_model=block_model,
        category_col=status_col,
        categories=[
            "Proven Reserve",
            "Probable Reserve",
            "Inferred Resource (Excluded)",
            "Sub-Economic / Waste",
        ],
        colors=["#2ca02c", "#1f77b4", "#9467bd", "#d3d3d3"],
        tonnes_col=tonnes_col,
        samples_xyz=samples_xyz,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
        elev=elev,
        azim=azim,
        title=title or "Interactive 3D Mineral Reserve Explorer",
        figsize=figsize,
    )


def plot_reserve_classification_3d_isometric(
    block_model: pd.DataFrame,
    status_col: str = "status",
    active_categories: Optional[Sequence[str]] = None,
    bench_z: Optional[float] = None,
    elevation_tolerance: Optional[float] = None,
    samples_xyz: Optional[np.ndarray] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    elev: float = 28.0,
    azim: float = -55.0,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (10.0, 8.0),
) -> Tuple[plt.Figure, Axes3D]:
    """Renders static 3D isometric projection of Mineral Reserve status categories.

    Allows filtering to specific reserve categories (e.g. only Proven and Probable
    to isolate the mineable orebody from waste) or bench elevation ranges.

    Parameters
    ----------
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates and reserve status.
    status_col : str, default "status"
        Reserve status column.
    active_categories : Sequence[str], optional
        Categories to render (e.g. ['Proven Reserve', 'Probable Reserve']).
    bench_z, elevation_tolerance : float, optional
        Elevation bench slice corridor.
    samples_xyz : np.ndarray, optional
        Drillhole coordinates.
    x_col, y_col, z_col : str, default "x", "y", "z"
        Coordinate column names.
    elev, azim : float, default 28.0, -55.0
        Camera angles.
    title : str, optional
        Plot title.
    figsize : Tuple[float, float], default (10.0, 8.0)
        Figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Axes3D]
        Figure and 3D axes.
    """
    return _plot_categorical_blocks_3d_isometric(
        block_model=block_model,
        category_col=status_col,
        categories=[
            "Proven Reserve",
            "Probable Reserve",
            "Inferred Resource (Excluded)",
            "Sub-Economic / Waste",
        ],
        colors=["#2ca02c", "#1f77b4", "#9467bd", "#d3d3d3"],
        active_categories=active_categories,
        bench_z=bench_z,
        elevation_tolerance=elevation_tolerance,
        samples_xyz=samples_xyz,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
        elev=elev,
        azim=azim,
        title=title or "3D Mineral Reserve Classification",
        figsize=figsize,
    )


def plot_reserve_classification_bench_gallery(
    block_model: pd.DataFrame,
    status_col: str = "status",
    bench_elevations: Optional[Sequence[float]] = None,
    n_cols: int = 3,
    samples_xyz: Optional[np.ndarray] = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    dx_col: str = "dx",
    dy_col: str = "dy",
    dz_col: str = "dz",
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Plots multi-bench elevation gallery of Mineral Reserve status slices.

    Parameters
    ----------
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates and reserve status.
    status_col : str, default "status"
        Reserve status column.
    bench_elevations : Sequence[float], optional
        Elevations to plot.
    n_cols : int, default 3
        Number of gallery columns.
    samples_xyz : np.ndarray, optional
        Drillhole coordinates for overlay.
    x_col, y_col, z_col : str, default "x", "y", "z"
        Coordinate column names.
    dx_col, dy_col, dz_col : str, default "dx", "dy", "dz"
        Block dimension column names.
    title : str, optional
        Plot title.
    figsize : Tuple[float, float], optional
        Figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Sequence[plt.Axes]]
        Figure and active axes sequence.
    """
    return _plot_categorical_bench_gallery(
        block_model=block_model,
        category_col=status_col,
        categories=[
            "Proven Reserve",
            "Probable Reserve",
            "Inferred Resource (Excluded)",
            "Sub-Economic / Waste",
        ],
        colors=["#2ca02c", "#1f77b4", "#9467bd", "#d3d3d3"],
        bench_elevations=bench_elevations,
        n_cols=n_cols,
        samples_xyz=samples_xyz,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
        dx_col=dx_col,
        dy_col=dy_col,
        dz_col=dz_col,
        title=title or "Mineral Reserve Status: Multi-Bench Depth Gallery",
        figsize=figsize,
    )


def plot_reserve_classification_orthogonal_slices(
    block_model: pd.DataFrame,
    status_col: str = "status",
    bench_z: Optional[float] = None,
    section_y: Optional[float] = None,
    section_x: Optional[float] = None,
    samples_xyz: Optional[np.ndarray] = None,
    cross_section_view: str = "north",
    long_section_view: str = "west",
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    dx_col: str = "dx",
    dy_col: str = "dy",
    dz_col: str = "dz",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (19.0, 5.8),
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Generates 3-panel synchronized orthogonal slices of regulatory Mineral Reserve status.

    Standard coloring:
    - Proven Reserve: Forest Green (#2ca02c)
    - Probable Reserve: Royal Blue (#1f77b4)
    - Inferred Resource (Excluded): Purple / Magenta (#9467bd)
    - Sub-Economic / Waste: Light Grey (#d3d3d3)

    Parameters
    ----------
    block_model : pd.DataFrame
        Table of blocks containing centroid coordinates and reserve status column.
    status_col : str, default "status"
        Column containing reserve classification status.
    bench_z, section_y, section_x : float, optional
        Target slice coordinates.
    samples_xyz : np.ndarray, optional
        Drillhole composite coordinates for overlay.
    cross_section_view, long_section_view : str, default "north", "west"
        Viewing directions.
    x_col, y_col, z_col : str, default "x", "y", "z"
        Coordinate column names.
    dx_col, dy_col, dz_col : str, default "dx", "dy", "dz"
        Block dimension column names.
    title : str, optional
        Figure title.
    figsize : Tuple[float, float], default (19.0, 5.8)
        Dimensions of figure.

    Returns
    -------
    Tuple[plt.Figure, Sequence[plt.Axes]]
        Figure and sequence of 3 axes (ax_bench, ax_cross, ax_long).
    """
    return _plot_categorical_blocks_orthogonal_slices(
        block_model=block_model,
        category_col=status_col,
        categories=[
            "Proven Reserve",
            "Probable Reserve",
            "Inferred Resource (Excluded)",
            "Sub-Economic / Waste",
        ],
        colors=["#2ca02c", "#1f77b4", "#9467bd", "#d3d3d3"],
        bench_z=bench_z,
        section_y=section_y,
        section_x=section_x,
        samples_xyz=samples_xyz,
        cross_section_view=cross_section_view,
        long_section_view=long_section_view,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
        dx_col=dx_col,
        dy_col=dy_col,
        dz_col=dz_col,
        title=title or "3D Mineral Reserve Status Orthogonal Slices",
        figsize=figsize,
    )


def plot_reserve_classification_map(
    block_model: pd.DataFrame,
    boundary: Optional[Sequence[tuple[float, float]]] = None,
    drillholes: Optional[pd.DataFrame] = None,
    status_col: str = "status",
    bench_z: Optional[float] = None,
    elevation_tolerance: float = 5.0,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: tuple[float, float] = (10, 8),
) -> tuple[plt.Figure, plt.Axes]:
    """Renders 2D spatial mine plan map colored by regulatory reserve status.

    Standard coloring:
    - Proven Reserve: Forest Green (#2ca02c)
    - Probable Reserve: Royal Blue (#1f77b4)
    - Inferred Resource (Excluded): Purple / Magenta (#9467bd)
    - Sub-Economic / Waste (< Cutoff): Light Grey (#d3d3d3)

    Supports horizontal bench slice filtering via `bench_z` and `elevation_tolerance`
    to prevent 3D block overplotting on 2D mine plans.

    Parameters
    ----------
    block_model : pd.DataFrame
        Table with block coordinates and 'status' column indicating category.
    boundary : Sequence[tuple[float, float]], optional
        Perimeter boundary polygon coordinates.
    drillholes : pd.DataFrame, optional
        Collar coordinates table with 'x' and 'y' columns.
    status_col : str, default "status"
        Column containing status string.
    bench_z : float, optional
        Target elevation for horizontal bench slice. If specified, isolates blocks within
        elevation_tolerance of bench_z to eliminate 3D overplotting.
    elevation_tolerance : float, default 5.0
        Half-thickness (± meters) for bench slice filtering.
    x_col, y_col : str, default "x", "y"
        Coordinate column names.
    z_col : str, default "z"
        Elevation coordinate column name (required if bench_z is provided).
    title : str, optional
        Plot title.
    ax : plt.Axes, optional
        Existing axes to draw on.
    figsize : tuple[float, float], default (10, 8)
        Dimensions of figure.

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
    """
    return _plot_categorical_2d_map(
        block_model=block_model,
        category_col=status_col,
        categories=[
            "Proven Reserve",
            "Probable Reserve",
            "Inferred Resource (Excluded)",
            "Sub-Economic / Waste",
        ],
        colors=["#2ca02c", "#1f77b4", "#9467bd", "#d3d3d3"],
        boundary=boundary,
        drillholes=drillholes,
        bench_z=bench_z,
        elevation_tolerance=elevation_tolerance,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
        title=title,
        default_title="Mineral Reserve & Resource Classification Map",
        ax=ax,
        figsize=figsize,
        alpha=0.75,
        boundary_color="black",
        boundary_linestyle="-",
        boundary_label="Mine Boundary",
    )


def _plot_categorical_2d_map(
    block_model: pd.DataFrame,
    category_col: str,
    categories: Sequence[str],
    colors: Sequence[str],
    boundary: Optional[Sequence[tuple[float, float]]] = None,
    drillholes: Optional[pd.DataFrame] = None,
    bench_z: Optional[float] = None,
    elevation_tolerance: float = 5.0,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    title: Optional[str] = None,
    default_title: str = "Classification Map",
    ax: Optional[plt.Axes] = None,
    figsize: tuple[float, float] = (10, 8),
    point_size: float = 35.0,
    alpha: float = 0.85,
    boundary_color: str = "black",
    boundary_linestyle: str = "-",
    boundary_label: str = "Mine Boundary",
) -> tuple[plt.Figure, plt.Axes]:
    """Shared 2D spatial mine plan map renderer for categorical block models."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    df_plot = _filter_bench_slice(
        block_model=block_model,
        bench_z=bench_z,
        elevation_tolerance=elevation_tolerance,
        z_col=z_col,
    )

    cats_lower = df_plot[category_col].astype(str).str.strip().str.lower()

    for cat_name, color in zip(categories, colors):
        sub = df_plot[cats_lower == cat_name.lower()]
        if len(sub) > 0:
            ax.scatter(
                sub[x_col],
                sub[y_col],
                c=color,
                label=f"{cat_name} ({len(sub):,} blocks)",
                s=point_size,
                marker="s",
                alpha=alpha,
                edgecolors="none",
            )

    # Perimeter boundary polygon
    if boundary is not None and len(boundary) >= 3:
        poly_patch = MplPolygon(
            boundary,
            closed=True,
            fill=False,
            edgecolor=boundary_color,
            linewidth=2.0,
            linestyle=boundary_linestyle,
            label=boundary_label,
            zorder=5,
        )
        ax.add_patch(poly_patch)

    # Drillhole collars
    if drillholes is not None and len(drillholes) > 0:
        dh_x = (
            drillholes["x"]
            if "x" in drillholes
            else (drillholes[x_col] if x_col in drillholes else drillholes.iloc[:, 0])
        )
        dh_y = (
            drillholes["y"]
            if "y" in drillholes
            else (drillholes[y_col] if y_col in drillholes else drillholes.iloc[:, 1])
        )
        ax.scatter(
            dh_x,
            dh_y,
            c="black",
            s=50,
            marker="^",
            label=f"Drillholes (N={len(drillholes)})",
            zorder=6,
        )

    ax.set_xlabel("Easting (m)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Northing (m)", fontsize=11, fontweight="bold")
    plot_title = title
    if plot_title is None:
        plot_title = default_title
        if bench_z is not None:
            plot_title += f" (Bench Z = {bench_z:.1f} m)"
    ax.set_title(plot_title, fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", framealpha=0.9, fontsize=9.5)
    fig.tight_layout()
    return fig, ax


def plot_resource_to_reserve_waterfall(
    resource_df: pd.DataFrame,
    reserve_df: pd.DataFrame,
    cutoff_grade: float,
    mining_dilution_pct: float,
    mining_recovery_pct: float,
    dilution_grade: float = 0.0,
    category_col: str = "category",
    grade_col: str = "grade",
    tonnes_col: str = "tonnes",
    tonnage_unit: str = "Mt",
    metal_unit: str = "kt",
    metal_factor: float = 0.01,
    grade_unit: str = "% Cu",
    title: Optional[str] = None,
    figsize: tuple[float, float] = (16, 7),
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Generates dual-panel waterfall reconciliation charts (Tonnage & Contained Metal).

    Reconciles in-situ Measured & Indicated Mineral Resources to Run-of-Mine (ROM)
    Mineral Reserves through each modifying factor step:
    1. In-Situ M&I Resource Inventory
    2. Sub-Economic Cutoff Truncation (< Cutoff Grade)
    3. Mining Ore Loss (Recovery < 100%)
    4. Mining Dilution Tonnage Added
    5. Final Delivered Run-of-Mine (ROM) Mineral Reserve

    Parameters
    ----------
    resource_df : pd.DataFrame
        Classified mineral resource block model / polygon table.
    reserve_df : pd.DataFrame
        Run-of-Mine mineral reserve table produced by convert_resource_to_reserve.
    cutoff_grade : float
        Economic cut-off grade applied.
    mining_dilution_pct : float
        Mining dilution percentage applied.
    mining_recovery_pct : float
        Mining recovery percentage applied.
    dilution_grade : float, default 0.0
        Grade of diluting rock.
    category_col : str, default "category"
        Column in resource_df with classifications.
    grade_col : str, default "grade"
        In-situ grade column name.
    tonnes_col : str, default "tonnes"
        In-situ tonnage column name.
    tonnage_unit : str, default "Mt"
        Tonnage scale unit ("t", "kt", "Mt").
    metal_unit : str, default "kt"
        Metal scale unit ("t", "kt", "Mt", "koz").
    metal_factor : float, default 0.01
        Multiplier converting (grade * tonnes) to raw metal tonnes. Default 0.01 for %.
    grade_unit : str, default "% Cu"
        Grade display unit.
    title : str, optional
        Overall figure title.
    figsize : tuple[float, float], default (16, 7)
        Matplotlib figure dimensions.

    Returns
    -------
    tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]
        Matplotlib figure and pair of axes (tonnage_ax, metal_ax).
    """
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

    # 1. Filter for Measured & Indicated in-situ resource
    cat_s = resource_df[category_col].astype(str).str.strip().str.capitalize()
    is_mi = cat_s.str.startswith("Meas") | cat_s.str.startswith("Ind")
    mi_df = resource_df.loc[is_mi].copy()

    # Step 1: In-Situ M&I
    t_step1 = float(mi_df[tonnes_col].sum())
    m_step1 = float((mi_df[tonnes_col] * mi_df[grade_col] * metal_factor).sum())

    # Step 2: Cut-Off Loss
    sub_cutoff = mi_df[mi_df[grade_col] < cutoff_grade]
    delta_t_co = -float(sub_cutoff[tonnes_col].sum())
    delta_m_co = -float(
        (sub_cutoff[tonnes_col] * sub_cutoff[grade_col] * metal_factor).sum()
    )

    t_above_co = t_step1 + delta_t_co
    m_above_co = m_step1 + delta_m_co

    # Step 3: Mining Ore Loss
    ore_loss_frac = max(0.0, 1.0 - (mining_recovery_pct / 100.0))
    delta_t_loss = -float(t_above_co * ore_loss_frac)
    delta_m_loss = -float(m_above_co * ore_loss_frac)

    # Step 4: Mining Dilution
    dil_frac = (mining_dilution_pct / 100.0) * (mining_recovery_pct / 100.0)
    delta_t_dil = float(t_above_co * dil_frac)
    delta_m_dil = float(delta_t_dil * dilution_grade * metal_factor)

    # Step 5: Final ROM Reserve
    t_final = float(reserve_df["rom_tonnes"].sum())
    m_final = float(reserve_df["contained_metal"].sum())

    # Check for dilution sub-cutoff loss (material degraded below cutoff by dilution)
    t_running = t_above_co + delta_t_loss + delta_t_dil
    m_running = m_above_co + delta_m_loss + delta_m_dil
    delta_t_spoilage = t_final - t_running
    delta_m_spoilage = m_final - m_running

    has_spoilage = (abs(delta_t_spoilage / max(1e-9, t_step1)) > 1e-4) or (
        abs(delta_m_spoilage / max(1e-9, m_step1)) > 1e-4
    )

    if has_spoilage:
        steps = [
            "In-Situ M&I\nResource",
            f"Sub-Cutoff\n(<{cutoff_grade:.2f}{grade_unit})",
            f"Ore Loss\n({100-mining_recovery_pct:.1f}%)",
            f"Dilution\n(+{mining_dilution_pct:.1f}%)",
            f"Dilution Spoilage\n(<{cutoff_grade:.2f}{grade_unit})",
            "Run-of-Mine\nReserve",
        ]
        t_deltas = [
            t_step1 / t_scale,
            delta_t_co / t_scale,
            delta_t_loss / t_scale,
            delta_t_dil / t_scale,
            delta_t_spoilage / t_scale,
            t_final / t_scale,
        ]
        m_deltas = [
            m_step1 / m_scale,
            delta_m_co / m_scale,
            delta_m_loss / m_scale,
            delta_m_dil / m_scale,
            delta_m_spoilage / m_scale,
            m_final / m_scale,
        ]
    else:
        steps = [
            "In-Situ M&I\nResource",
            f"Sub-Cutoff\n(<{cutoff_grade:.2f}{grade_unit})",
            f"Ore Loss\n({100-mining_recovery_pct:.1f}%)",
            f"Dilution\n(+{mining_dilution_pct:.1f}%)",
            "Run-of-Mine\nReserve",
        ]
        t_deltas = [
            t_step1 / t_scale,
            delta_t_co / t_scale,
            delta_t_loss / t_scale,
            delta_t_dil / t_scale,
            t_final / t_scale,
        ]
        m_deltas = [
            m_step1 / m_scale,
            delta_m_co / m_scale,
            delta_m_loss / m_scale,
            delta_m_dil / m_scale,
            m_final / m_scale,
        ]

    fig, (ax_t, ax_m) = plt.subplots(1, 2, figsize=figsize)

    def _render_waterfall(ax, deltas, finals, unit, label):
        n = len(deltas)
        bottoms = np.zeros(n)
        heights = np.zeros(n)
        colors = []

        # Step 0: Initial Total
        bottoms[0] = 0.0
        heights[0] = deltas[0]
        colors.append("#1f77b4")  # Blue total

        running_total = deltas[0]
        for i in range(1, n - 1):
            d = deltas[i]
            if d < 0:
                bottoms[i] = running_total + d
                heights[i] = abs(d)
                colors.append("#d62728")  # Red deduction
            else:
                bottoms[i] = running_total
                heights[i] = d
                colors.append("#ff7f0e")  # Orange addition
            running_total += d

        # Step n-1: Final Total
        bottoms[-1] = 0.0
        heights[-1] = finals
        colors.append("#2ca02c")  # Green final reserve

        bars = ax.bar(
            range(n),
            heights,
            bottom=bottoms,
            color=colors,
            edgecolor="black",
            linewidth=1.2,
            width=0.6,
        )

        # Connecting dashed lines
        cur_lev = deltas[0]
        for i in range(1, n - 1):
            ax.plot(
                [i - 1 + 0.3, i - 0.3],
                [cur_lev, cur_lev],
                "k--",
                linewidth=1.0,
                alpha=0.6,
            )
            cur_lev += deltas[i]
        ax.plot(
            [n - 2 + 0.3, n - 1 - 0.3],
            [cur_lev, cur_lev],
            "k--",
            linewidth=1.0,
            alpha=0.6,
        )

        # Callout values
        for i, bar in enumerate(bars):
            val = heights[i]
            val_signed = (
                deltas[i] if (0 < i < n - 1) else (finals if i == n - 1 else val)
            )
            prefix = "+" if (0 < i < n - 1 and val_signed > 0) else ""
            y_pos = bottoms[i] + heights[i] + (max(deltas[0], finals) * 0.02)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{prefix}{val_signed:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        ax.set_xticks(range(n))
        ax.set_xticklabels(steps, fontsize=9.5, fontweight="bold")
        ax.set_ylabel(f"{label} ({unit})", fontsize=11, fontweight="bold")
        ax.set_ylim(0, max(deltas[0], finals) * 1.18)
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    # Render Tonnage Waterfall
    _render_waterfall(
        ax_t,
        t_deltas,
        t_final / t_scale,
        tonnage_unit,
        "Ore Tonnage",
    )
    ax_t.set_title("Tonnage Reconciliation Waterfall", fontsize=12, fontweight="bold")

    # Render Contained Metal Waterfall
    _render_waterfall(
        ax_m,
        m_deltas,
        m_final / m_scale,
        metal_unit,
        "Contained Metal",
    )
    ax_m.set_title(
        "Contained Metal Reconciliation Waterfall", fontsize=12, fontweight="bold"
    )

    fig_title = (
        title
        if title
        else "Resource-to-Reserve Bridge (Modifying Factors Reconciliation)"
    )
    fig.suptitle(fig_title, fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout()
    return fig, (ax_t, ax_m)


def plot_swath_analysis_3axis(
    block_model: pd.DataFrame,
    drillholes: Optional[pd.DataFrame] = None,
    bin_widths: Union[float, Tuple[float, float, float], Sequence[float]] = (
        50.0,
        50.0,
        10.0,
    ),
    grade_col: str = "estimated_grade",
    validation_grade_col: Optional[str] = None,
    drillhole_grade_col: str = "grade",
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    tonnes_col: Optional[str] = "tonnes",
    model_name: str = "Ordinary Kriging",
    validation_model_name: str = "Nearest Neighbor (Declustered)",
    grade_unit: str = "% Cu",
    tonnage_unit: str = "Mt",
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (16.0, 12.0),
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """Generates a synchronized 3-axis swath plot suite across Easting, Northing, and Elevation.

    Mandated by international reporting codes (NI 43-101 and JORC Code 2012 Table 1) (TODO: Manually Verify)
    to demonstrate local unbiasedness of the 3D resource estimate across all spatial directions.
    Plots primary estimated grades, declustered validation grades (e.g. Nearest Neighbor), and informing
    drillhole composite grades along Cartesian slices, with secondary Y-axis tonnage bars:
    - Panel 1: Easting (X corridor swaths)
    - Panel 2: Northing (Y corridor swaths)
    - Panel 3: Elevation (Z bench swaths)

    Parameters
    ----------
    block_model : pd.DataFrame
        Table of block model estimates with coordinates and estimated grade.
    drillholes : pd.DataFrame, optional
        Table of drillhole composites with coordinates and assay grades.
    bin_widths : float or tuple of (float, float, float), default (50.0, 50.0, 10.0)
        Swath slice widths in meters for (Easting, Northing, Elevation).
    grade_col : str, default "estimated_grade"
        Primary grade estimate column in `block_model`. Falls back to 'grade' if 'estimated_grade' is absent.
    validation_grade_col : str, optional
        Declustered benchmark model column in `block_model` (e.g. NN grade).
    drillhole_grade_col : str, default "grade"
        Grade column name in `drillholes`.
    x_col : str, default "x"
        Easting coordinate column name.
    y_col : str, default "y"
        Northing coordinate column name.
    z_col : str, default "z"
        Elevation coordinate column name.
    tonnes_col : str, optional, default "tonnes"
        Tonnage column name in `block_model`.
    model_name : str, default "Ordinary Kriging"
        Label for the primary estimator being validated.
    validation_model_name : str, default "Nearest Neighbor (Declustered)"
        Label for the declustered benchmark model.
    grade_unit : str, default "% Cu"
        Unit label for mineral grade.
    tonnage_unit : str, default "Mt"
        Unit label for slice ore tonnage.
    title : str, optional
        Overall figure super-title.
    figsize : Tuple[float, float], default (16.0, 12.0)
        Figure dimensions.

    Returns
    -------
    Tuple[plt.Figure, Sequence[plt.Axes]]
        Matplotlib Figure and sequence of 3 primary Axes (Easting, Northing, Elevation).
    """
    if block_model.empty:
        raise ValueError("block_model cannot be empty.")

    # Resolve primary grade column fallback if default 'estimated_grade' is not in block_model but 'grade' is
    eff_grade_col = grade_col
    if eff_grade_col not in block_model.columns and "grade" in block_model.columns:
        eff_grade_col = "grade"
    elif eff_grade_col not in block_model.columns:
        raise ValueError(
            f"grade_col '{grade_col}' not found in block_model columns: {list(block_model.columns)}."
        )

    # Resolve bin widths
    if isinstance(bin_widths, (int, float)):
        bw_x = bw_y = bw_z = float(bin_widths)
    elif len(bin_widths) == 3:
        bw_x, bw_y, bw_z = (
            float(bin_widths[0]),
            float(bin_widths[1]),
            float(bin_widths[2]),
        )
    else:
        raise ValueError(
            f"bin_widths must be a float or a sequence of 3 floats, got {bin_widths}."
        )

    if bw_x <= 0.0 or bw_y <= 0.0 or bw_z <= 0.0:
        raise ValueError("All bin_widths must be strictly positive.")

    # Check required coordinate columns
    for col, name in [(x_col, "x"), (y_col, "y"), (z_col, "z")]:
        if col not in block_model.columns:
            raise ValueError(
                f"Required coordinate column '{col}' ({name}) not found in block_model."
            )

    fig, axes = plt.subplots(3, 1, figsize=figsize)

    axes_configs = [
        ("x", bw_x, axes[0], "Easting (X Swaths)"),
        ("y", bw_y, axes[1], "Northing (Y Swaths)"),
        ("z", bw_z, axes[2], "Elevation (Z Benches)"),
    ]

    for axis_dir, bw, ax, panel_name in axes_configs:
        plot_swath_analysis(
            block_model=block_model,
            drillholes=drillholes,
            axis=axis_dir,
            bin_width=bw,
            grade_col=eff_grade_col,
            validation_grade_col=validation_grade_col,
            drillhole_grade_col=drillhole_grade_col,
            x_col=x_col,
            y_col=y_col,
            z_col=z_col,
            tonnes_col=tonnes_col,
            model_name=model_name,
            validation_model_name=validation_model_name,
            grade_unit=grade_unit,
            tonnage_unit=tonnage_unit,
            title=f"Local Drift Validation Along {panel_name}",
            ax=ax,
        )

    sup_title = (
        title
        if title is not None
        else f"3-Axis Swath Plot Validation: {model_name}"
        + (f" vs. {validation_model_name}" if validation_grade_col is not None else "")
    )
    fig.suptitle(sup_title, fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout()

    return fig, (axes[0], axes[1], axes[2])


def plot_swath_analysis(
    block_model: pd.DataFrame,
    drillholes: Optional[pd.DataFrame] = None,
    axis: str = "x",
    bin_width: float = 50.0,
    grade_col: str = "grade",
    validation_grade_col: Optional[str] = None,
    drillhole_grade_col: str = "grade",
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
    tonnes_col: Optional[str] = "tonnes",
    model_name: str = "Ordinary Kriging",
    validation_model_name: str = "Nearest Neighbor (Declustered Proxy)",
    grade_unit: str = "% Cu",
    tonnage_unit: str = "Mt",
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (10.0, 5.2),
) -> Tuple[plt.Figure, plt.Axes]:
    """Validates block model estimates against informing drillhole composites across spatial swaths.

    Swath plots are the industry-wide validation tool mandated under NI 43-101 and JORC (TODO: Manually Verify).
    They slice the deposit along major Cartesian corridors (Easting, Northing, or Elevation),
    comparing the estimated model against a declustered validation model (e.g., Nearest
    Neighbor / Polygonal) and raw drillhole composites, overlaid with slice tonnages on
    a secondary Y-axis to assess local unbiasedness across data-dense and sparse zones.

    Important Geostatistical Standard:
    ---------------------------------
    Directly comparing block estimates to naive drillhole composite averages can reveal
    apparent local bias because drillholes are preferentially clustered in high-grade
    sweet spots. Industry best practice compares the estimate against a declustered
    block proxy (e.g., Nearest Neighbor block grades) or block-averaged composites.

    Parameters
    ----------
    block_model : pd.DataFrame
        Table of block model estimates with coordinates and estimated grade.
    drillholes : pd.DataFrame, optional
        Table of drillhole composites with coordinates and assay grades.
    axis : str, default "x"
        Direction of slicing: "x" / "easting", "y" / "northing", or "z" / "elevation".
    bin_width : float, default 50.0
        Width of spatial swath corridor in meters.
    grade_col : str, default "grade"
        Column name in `block_model` for the primary model estimate.
    validation_grade_col : str, optional
        Column name in `block_model` for the declustered validation check (e.g. NN grade).
    drillhole_grade_col : str, default "grade"
        Grade column name in `drillholes`.
    x_col : str, default "x"
        Column name for X coordinate (Easting).
    y_col : str, default "y"
        Column name for Y coordinate (Northing).
    z_col : str, default "z"
        Column name for Z coordinate (Elevation).
    tonnes_col : str, optional, default "tonnes"
        Column name for block tonnage in `block_model`.
    model_name : str, default "Ordinary Kriging"
        Label for the primary estimator being validated.
    validation_model_name : str, default "Nearest Neighbor (Declustered Proxy)"
        Label for the declustered benchmark model.
    grade_unit : str, default "% Cu"
        Unit label for mineral grade.
    tonnage_unit : str, default "Mt"
        Unit label for slice ore tonnage.
    title : str, optional
        Plot title. If None, automatically generated.
    ax : plt.Axes, optional
        Primary Matplotlib Axes if embedding in an existing layout.
    figsize : Tuple[float, float], default (10.0, 5.2)
        Figure dimensions if a new figure is created.

    Returns
    -------
    Tuple[plt.Figure, plt.Axes]
        Matplotlib Figure and primary Axes.
    """
    if block_model.empty:
        raise ValueError("block_model cannot be empty.")

    # Determine slice axis coordinate column and descriptive label
    ax_lower = axis.strip().lower()
    if ax_lower in ("x", "easting", "east", "e"):
        coord_col = x_col
        axis_label = "Easting (X, meters)"
        default_dir = "Easting"
    elif ax_lower in ("y", "northing", "north", "n"):
        coord_col = y_col
        axis_label = "Northing (Y, meters)"
        default_dir = "Northing"
    elif ax_lower in ("z", "elevation", "elev", "rl"):
        coord_col = z_col
        axis_label = "Elevation (Z, meters)"
        default_dir = "Elevation"
    else:
        raise ValueError(f"Unknown swath axis '{axis}'. Choose 'x', 'y', or 'z'.")

    # Establish swath bins
    valid_blocks = block_model.dropna(subset=[coord_col, grade_col]).copy()
    if valid_blocks.empty:
        raise ValueError(
            f"No valid blocks with coordinates in '{coord_col}' and '{grade_col}'."
        )

    min_coord = float(valid_blocks[coord_col].min())
    max_coord = float(valid_blocks[coord_col].max())

    bins = np.arange(min_coord, max_coord + bin_width, bin_width)
    if len(bins) < 2:
        bins = np.array([min_coord, min_coord + bin_width])

    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    n_bins = len(bin_centers)

    t_scale = 1e6 if tonnage_unit.upper() == "MT" else 1e3

    # Aggregate block model slices
    est_grades = []
    val_grades = []
    slice_tonnes = []
    valid_centers = []

    has_val = (
        validation_grade_col is not None
        and validation_grade_col in valid_blocks.columns
    )
    has_tonnes = tonnes_col is not None and tonnes_col in valid_blocks.columns

    for k in range(n_bins):
        low, high = bins[k], bins[k + 1]
        in_bin = valid_blocks[
            (valid_blocks[coord_col] >= low) & (valid_blocks[coord_col] < high)
        ]
        if len(in_bin) == 0:
            continue

        valid_centers.append(bin_centers[k])

        if has_tonnes:
            t = in_bin[tonnes_col].to_numpy()
            total_t = float(t.sum())
            slice_tonnes.append(total_t / t_scale)
            if total_t > 0:
                est_g = float((in_bin[grade_col] * t).sum() / total_t)
                est_grades.append(est_g)
                if has_val:
                    val_g = float((in_bin[validation_grade_col] * t).sum() / total_t)
                    val_grades.append(val_g)
            else:
                est_grades.append(float(in_bin[grade_col].mean()))
                if has_val:
                    val_grades.append(float(in_bin[validation_grade_col].mean()))
        else:
            slice_tonnes.append(len(in_bin))
            est_grades.append(float(in_bin[grade_col].mean()))
            if has_val:
                val_grades.append(float(in_bin[validation_grade_col].mean()))

    # Aggregate drillholes slices if provided
    dh_centers = []
    dh_grades = []
    if (
        drillholes is not None
        and not drillholes.empty
        and coord_col in drillholes.columns
    ):
        valid_dh = drillholes.dropna(subset=[coord_col, drillhole_grade_col])
        for k in range(n_bins):
            low, high = bins[k], bins[k + 1]
            in_bin_dh = valid_dh[
                (valid_dh[coord_col] >= low) & (valid_dh[coord_col] < high)
            ]
            if len(in_bin_dh) > 0:
                dh_centers.append(bin_centers[k])
                dh_grades.append(float(in_bin_dh[drillhole_grade_col].mean()))

    # Initialize plot
    if ax is None:
        fig, ax1 = plt.subplots(figsize=figsize)
    else:
        ax1 = ax
        fig = ax1.figure

    ax2 = ax1.twinx()

    # Plot slice volume / tonnage bars on secondary axis
    bar_width = bin_width * 0.75
    tonnage_label = f"Slice Tonnage ({tonnage_unit})" if has_tonnes else "Block Count"
    bars = ax2.bar(
        valid_centers,
        slice_tonnes,
        width=bar_width,
        color="#c6dbef",
        edgecolor="#9ecae1",
        alpha=0.6,
        label=tonnage_label,
        zorder=1,
    )
    ax2.set_ylabel(tonnage_label, fontsize=10, fontweight="bold", color="#6baed6")
    ax2.tick_params(axis="y", labelcolor="#6baed6")
    ax2.grid(False)

    lines = []
    labels = []

    # Plot primary model estimated grade
    line_est = ax1.plot(
        valid_centers,
        est_grades,
        color="#1f77b4",
        linewidth=2.4,
        marker="o",
        markersize=6,
        label=f"{model_name} (Estimate)",
        zorder=4,
    )
    lines += line_est
    labels.append(f"{model_name} (Estimate)")

    # Plot validation model check line
    if has_val and len(val_grades) == len(valid_centers):
        line_val = ax1.plot(
            valid_centers,
            val_grades,
            color="#ff7f0e",
            linewidth=2.0,
            linestyle="--",
            marker="s",
            markersize=5,
            label=validation_model_name,
            zorder=5,
        )
        lines += line_val
        labels.append(validation_model_name)

    # Plot raw drillhole composite average
    if len(dh_grades) > 0:
        line_dh = ax1.plot(
            dh_centers,
            dh_grades,
            color="#2ca02c",
            linewidth=1.8,
            linestyle=":",
            marker="^",
            markersize=6,
            label="Drillhole Composites",
            zorder=6,
        )
        lines += line_dh
        labels.append("Drillhole Composites")

    # Combine legends from both axes
    lines.append(bars)
    labels.append(tonnage_label)

    ax1.set_xlabel(axis_label, fontsize=11, fontweight="bold")
    ax1.set_ylabel(
        f"Average Grade ({grade_unit})", fontsize=11, fontweight="bold", color="#1f77b4"
    )
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    plot_title = (
        title if title else f"Swath Plot (Local Drift Analysis) Along {default_dir}"
    )
    ax1.set_title(plot_title, fontsize=12, fontweight="bold", pad=12)
    ax1.legend(lines, labels, loc="upper right", framealpha=0.9, fontsize=9)

    fig.tight_layout()
    return fig, ax1


def _render_2d_block_patches(
    ax: plt.Axes,
    df_slice: pd.DataFrame,
    u_col: str,
    v_col: str,
    du_col: str,
    dv_col: str,
    val_col: str,
    norm: mcolors.Normalize,
    cmap: Any,
    edgecolor: str = "none",
    linewidth: float = 0.2,
) -> PatchCollection:
    """Renders 2D block model slices using vector PatchCollection at true support coordinates."""
    patches = []
    vals = df_slice[val_col].to_numpy()
    u = df_slice[u_col].to_numpy()
    v = df_slice[v_col].to_numpy()
    du = df_slice[du_col].to_numpy()
    dv = df_slice[dv_col].to_numpy()

    for i in range(len(df_slice)):
        rect = MplRectangle(
            (u[i] - 0.5 * du[i], v[i] - 0.5 * dv[i]),
            du[i],
            dv[i],
        )
        patches.append(rect)

    pc = PatchCollection(
        patches,
        cmap=cmap,
        norm=norm,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=2,
    )
    pc.set_array(vals)
    ax.add_collection(pc)
    ax.autoscale_view()
    return pc


def _get_block_grade_norm_and_cmap(
    block_grades: np.ndarray,
    sample_grades: Optional[np.ndarray] = None,
    grade_bins: Optional[Sequence[float]] = None,
    cmap_name: str = "viridis",
) -> Tuple[mcolors.Normalize, Any]:
    """Ensures identical colormap and normalization between blocks and drillholes."""
    all_vals = []
    valid_blk = block_grades[np.isfinite(block_grades)]
    if len(valid_blk) > 0:
        all_vals.append(valid_blk)
    if sample_grades is not None:
        valid_smp = sample_grades[np.isfinite(sample_grades)]
        if len(valid_smp) > 0:
            all_vals.append(valid_smp)

    combined = np.concatenate(all_vals) if all_vals else np.array([0.0, 1.0])
    vmin = float(np.min(combined))
    vmax = float(np.max(combined))
    if np.isclose(vmin, vmax):
        vmax = vmin + 1.0

    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(color="#e0e0e0")

    if grade_bins is not None:
        bins = np.sort(np.asarray(grade_bins, dtype=float))
        norm = mcolors.BoundaryNorm(bins, ncolors=cmap.N, extend="both")
    else:
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    return norm, cmap
