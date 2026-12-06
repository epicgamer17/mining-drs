"""Polygonal mineral resource and reserve estimation.

Provides functional tools for geometric polygonal estimation (method of polygons
of influence), global reserve calculations, cutoff-grade sensitivity analysis
(grade-tonnage curves), and spatial 2D plan map visualizations.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Literal, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import Delaunay, KDTree, cKDTree
from scipy.spatial.distance import cdist
from shapely.geometry import MultiPoint, Point, Polygon, box
from shapely.ops import voronoi_diagram


def grade_tonnage_table(
    df: pd.DataFrame,
    cutoffs: Sequence[float],
    grade_col: str = "grade",
    tonnes_col: str = "tonnes",
    metal_factor: float = 0.01,
    external_waste_tonnes: Optional[float] = None,
) -> pd.DataFrame:
    """Computes ore-waste distribution, internal subgrade ratio, and recovery across cutoff grades.

    In open-pit and underground mining (SME Mining Engineering Handbook Ch. 6.1 and
    CIM MRMR Best Practice Guidelines (Section 7 on Mineral Reserve Estimation and Internal Waste) (TODO: Manually Verify), sub-economic material located within the mineralized wireframe
    is internal sub-grade waste (internal_waste_ratio = internal_waste_tonnes / ore_tonnes).
    If external wall-rock or overburden tonnage (external_waste_tonnes) is provided,
    the true open-pit stripping ratio is calculated:
    strip_ratio = (external_waste_tonnes + internal_waste_tonnes) / ore_tonnes.

    Parameters
    ----------
    df : pd.DataFrame
        Polygonal or block model table containing tonnage and grade columns.
    cutoffs : Sequence[float]
        List of cutoff grades to evaluate (e.g. [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]).
    grade_col : str, default "grade"
        Grade column name.
    tonnes_col : str, default "tonnes"
        Tonnage column name.
    metal_factor : float, default 0.01
        Multiplier converting (grade * tonnes) to contained metal quantity.
        Default is 0.01 for percentage grades (% Cu).
    external_waste_tonnes : float, optional
        External pit wall-rock, overburden, or interburden tonnage from pit optimization.
        If provided, computes overall open-pit strip_ratio.

    Returns
    -------
    pd.DataFrame
        Summary table indexed by cutoff grade with columns:
        - ore_tonnes: Tonnage of mineral exceeding cutoff
        - ore_grade: Weighted average grade of ore
        - internal_waste_tonnes: Sub-grade material within wireframe
        - contained_metal: Metal quantity in ore
        - internal_waste_ratio: Internal sub-grade to ore tonnage ratio
        - ore_recovery_pct: Percentage of total deposit tonnage retained as ore
        - metal_recovery_pct: Percentage of total contained metal recovered in ore
        - strip_ratio: Overall open-pit stripping ratio (included if external_waste_tonnes is provided)
    """
    total_tonnes = float(df[tonnes_col].sum()) if not df.empty else 0.0
    total_metal = (
        float((df[tonnes_col] * df[grade_col] * metal_factor).sum())
        if not df.empty
        else 0.0
    )

    rows = []
    for c in sorted(cutoffs):
        ore_mask = df[grade_col] >= c
        ore_tonnes = float(df.loc[ore_mask, tonnes_col].sum())
        ore_metal = float(
            (
                df.loc[ore_mask, tonnes_col]
                * df.loc[ore_mask, grade_col]
                * metal_factor
            ).sum()
        )
        ore_grade = (
            float(
                (df.loc[ore_mask, tonnes_col] * df.loc[ore_mask, grade_col]).sum()
                / ore_tonnes
            )
            if ore_tonnes > 0.0
            else 0.0
        )
        int_waste_tonnes = max(0.0, total_tonnes - ore_tonnes)
        int_waste_ratio = (
            (int_waste_tonnes / ore_tonnes) if ore_tonnes > 0.0 else float("inf")
        )
        ore_rec = (ore_tonnes / total_tonnes * 100.0) if total_tonnes > 0.0 else 0.0
        metal_rec = (ore_metal / total_metal * 100.0) if total_metal > 0.0 else 0.0

        row_dict = {
            "cutoff": c,
            "ore_tonnes": ore_tonnes,
            "ore_grade": ore_grade,
            "internal_waste_tonnes": int_waste_tonnes,
            "contained_metal": ore_metal,
            "internal_waste_ratio": int_waste_ratio,
            "ore_recovery_pct": ore_rec,
            "metal_recovery_pct": metal_rec,
        }
        if external_waste_tonnes is not None:
            tot_waste = float(external_waste_tonnes) + int_waste_tonnes
            row_dict["strip_ratio"] = (
                (tot_waste / ore_tonnes) if ore_tonnes > 0.0 else float("inf")
            )

        rows.append(row_dict)

    res_df = pd.DataFrame(rows)
    return res_df.set_index("cutoff")


# =============================================================================
# SPATIAL VARIOGRAPHY & STRUCTURAL ANALYSIS (EXPERIMENTAL & MODEL FITTING)
# =============================================================================

# =============================================================================
# 3D BLOCK MODELING & BLOCK KRIGING (SUPPORT EFFECT & DISCRETIZATION)
# =============================================================================


def _build_multigrid_levels(
    grid_points: np.ndarray,
    n_multigrids: int = 1,
) -> List[np.ndarray]:
    """Partitions grid node indices into hierarchical nested multigrid levels.

    Parameters
    ----------
    grid_points : np.ndarray
        Array of shape (M, 2) or (M, 3) with target grid coordinates.
    n_multigrids : int, default 1
        Number of dyadic multigrid levels (1 = single flat grid, >= 2 = nested grids).

    Returns
    -------
    levels : List[np.ndarray]
        List of 1D integer arrays containing node indices for each multigrid level,
        ordered from coarsest (Level G) to finest (Level 1).
    """
    n_nodes = len(grid_points)
    if n_nodes == 0 or n_multigrids <= 1:
        return [np.arange(n_nodes)]

    dim = grid_points.shape[1]
    int_indices = np.zeros((n_nodes, dim), dtype=int)
    is_regular = True

    for d in range(dim):
        coords_d = grid_points[:, d]
        unique_d = np.unique(np.round(coords_d, decimals=5))
        if len(unique_d) <= 1:
            int_indices[:, d] = 0
            continue
        diffs = np.diff(unique_d)
        min_spacing = float(np.min(diffs))
        if min_spacing <= 1e-6 or not np.allclose(
            diffs, min_spacing, rtol=1e-2, atol=1e-4
        ):
            is_regular = False
            break
        int_indices[:, d] = np.round((coords_d - unique_d[0]) / min_spacing).astype(int)

    if not is_regular:
        warnings.warn(
            f"Cannot construct {n_multigrids} multigrids: grid_points do not form a regular "
            "orthogonal grid spacing. Falling back to a single random path (n_multigrids=1).",
            UserWarning,
            stacklevel=2,
        )
        return [np.arange(n_nodes)]

    # Construct dyadic levels from coarsest (2^(G-1)) down to 1
    levels = []
    assigned = np.zeros(n_nodes, dtype=bool)

    for g in range(n_multigrids, 0, -1):
        stride = 2 ** (g - 1)
        matches_stride = np.all(int_indices % stride == 0, axis=1)
        level_nodes = np.where(matches_stride & ~assigned)[0]
        if len(level_nodes) > 0:
            levels.append(level_nodes)
            assigned[level_nodes] = True

    remaining = np.where(~assigned)[0]
    if len(remaining) > 0:
        levels.append(remaining)

    return levels


def compare_model_estimation_methods(
    samples_xy: np.ndarray,
    sample_grades: np.ndarray,
    block_model: pd.DataFrame,
    cutoff_grades: Sequence[float],
    grade_cols: Mapping[str, str],
    sample_weights: Optional[np.ndarray] = None,
    grade_unit: str = "% Cu",
    tonnes_col: str = "tonnes",
    metal_factor: float = 0.01,
) -> pd.DataFrame:
    """Produces the global statistical bias and method comparison table.

    Mandated by CIM MRMR Best Practice Guidelines (§6.10) and JORC Code (2012 Table 1)
    (TODO: Manually Verify), compares block estimates across multiple estimation techniques
    against the declustered sample distribution to detect global over/under-estimation and smoothing severity:
    - Declustered Samples (global spatial benchmark)
    - Nearest Neighbor (NN: unbiased global block model benchmark with zero smoothing)
    - Inverse Distance Weighting (IDW)
    - Ordinary Kriging (OK)
    - Simple Kriging (SK)

    Parameters
    ----------
    samples_xy : np.ndarray
        Array of shape (N, 2) or (N, 3) with drillhole sample coordinates.
    sample_grades : np.ndarray
        Array of shape (N,) with continuous raw assay grades.
    block_model : pd.DataFrame
        Block model DataFrame containing estimated grade columns and tonnage.
    cutoff_grades : Sequence[float]
        Sequence of economic cut-off grades to evaluate (e.g., [0.0, 0.3, 0.5, 0.8]).
        Required without default (CONTRIBUTING.md).
    grade_cols : Mapping[str, str]
        Mapping of method display name to block_model column name, e.g.:
        {'Nearest Neighbor': 'grade_nn', 'Ordinary Kriging': 'grade_ok', 'IDW': 'grade_idw'}.
    sample_weights : np.ndarray, optional
        Cell declustering weights for conditioning samples. If None, unweighted mean is used.
    grade_unit : str, default "% Cu"
        Grade display unit.
    tonnes_col : str, default "tonnes"
        Block model column containing block tonnage.
    metal_factor : float, default 0.01
        Multiplier converting grade * tonnes into metal units (0.01 for %, 1e-6 for g/t).

    Returns
    -------
    pd.DataFrame
        Method comparison table reporting Tonnage (Mt), Mean Grade, Contained Metal,
        and relative % differences against Nearest Neighbor benchmark per method across
        all specified cut-off grades.
        Attached in `.attrs`:
        - 'declustered_sample_mean': Declustered sample mean at zero cut-off.
        - 'naive_sample_mean': Unweighted sample mean.
        - 'global_bias_pct': Mapping of method name to global bias % vs declustered samples.
        - 'nn_benchmark_method': Method identified as the NN benchmark.
        - 'footnotes': Compliance disclosures conforming to CIM MRMR §6.10 (TODO: Manually Verify).
    """
    if len(cutoff_grades) == 0:
        raise ValueError(
            "cutoff_grades must be a non-empty sequence of cut-off grades."
        )

    if tonnes_col not in block_model.columns:
        raise ValueError(
            f"tonnes_col '{tonnes_col}' not found in block_model DataFrame."
        )

    total_model_tonnes = float(block_model[tonnes_col].sum())
    if total_model_tonnes <= 0:
        raise ValueError(
            f"Total tonnage in block_model['{tonnes_col}'] must be strictly positive."
        )

    for method_name, col_name in grade_cols.items():
        if col_name not in block_model.columns:
            raise ValueError(
                f"Grade column '{col_name}' for method '{method_name}' not found in block_model."
            )

    s_grades = np.asarray(sample_grades, dtype=float)
    if len(s_grades) == 0:
        raise ValueError("sample_grades must not be empty.")

    if sample_weights is not None:
        weights = np.asarray(sample_weights, dtype=float)
        if len(weights) != len(s_grades):
            raise ValueError(
                f"sample_weights length ({len(weights)}) must match sample_grades ({len(s_grades)})."
            )
        w_sum = np.sum(weights)
        if w_sum <= 0:
            raise ValueError("Sum of sample_weights must be strictly positive.")
        w_norm = weights / w_sum
    else:
        w_norm = np.ones(len(s_grades), dtype=float) / len(s_grades)

    declustered_sample_mean = float(np.sum(w_norm * s_grades))
    naive_sample_mean = float(np.mean(s_grades))

    # Identify Nearest Neighbor benchmark method
    nn_method_name = None
    for m_name, c_name in grade_cols.items():
        if (
            "nearest" in m_name.lower()
            or "nn" in m_name.lower()
            or "nearest" in c_name.lower()
            or "nn" in c_name.lower()
        ):
            nn_method_name = m_name
            break

    sorted_cutoffs = sorted(cutoff_grades)

    # First pass: compute metrics for all methods across all cutoffs
    records = []
    # Dict to look up NN metrics: cutoff -> {ore_tonnes, mean_grade, contained_metal}
    nn_metrics = {}

    for c in sorted_cutoffs:
        for method_name, col_name in grade_cols.items():
            vals = block_model[col_name].to_numpy(dtype=float)
            tonnes = block_model[tonnes_col].to_numpy(dtype=float)

            valid_mask = np.isfinite(vals) & (vals >= c)
            ore_tonnes = float(np.sum(tonnes[valid_mask]))
            ore_metal = float(
                np.sum(tonnes[valid_mask] * vals[valid_mask] * metal_factor)
            )
            mean_grade = (
                float(np.sum(tonnes[valid_mask] * vals[valid_mask]) / ore_tonnes)
                if ore_tonnes > 0.0
                else 0.0
            )

            rec = {
                "cutoff": c,
                "method": method_name,
                "ore_tonnes": ore_tonnes,
                "mean_grade": mean_grade,
                "contained_metal": ore_metal,
            }
            records.append(rec)

            if method_name == nn_method_name:
                nn_metrics[c] = {
                    "ore_tonnes": ore_tonnes,
                    "mean_grade": mean_grade,
                    "contained_metal": ore_metal,
                }

    # Second pass: calculate relative % differences vs NN benchmark
    for rec in records:
        c = rec["cutoff"]
        if nn_method_name is not None and c in nn_metrics:
            ref = nn_metrics[c]
            rec["tonnes_diff_pct_vs_nn"] = (
                float(
                    (rec["ore_tonnes"] - ref["ore_tonnes"]) / ref["ore_tonnes"] * 100.0
                )
                if ref["ore_tonnes"] > 0
                else 0.0
            )
            rec["grade_diff_pct_vs_nn"] = (
                float(
                    (rec["mean_grade"] - ref["mean_grade"]) / ref["mean_grade"] * 100.0
                )
                if ref["mean_grade"] > 0
                else 0.0
            )
            rec["metal_diff_pct_vs_nn"] = (
                float(
                    (rec["contained_metal"] - ref["contained_metal"])
                    / ref["contained_metal"]
                    * 100.0
                )
                if ref["contained_metal"] > 0
                else 0.0
            )
        else:
            rec["tonnes_diff_pct_vs_nn"] = np.nan
            rec["grade_diff_pct_vs_nn"] = np.nan
            rec["metal_diff_pct_vs_nn"] = np.nan

    res_df = pd.DataFrame(records)

    # Calculate global bias at zero cut-off (or minimum cut-off) vs Declustered Sample Mean
    min_cutoff = sorted_cutoffs[0]
    global_bias_dict = {}
    for method_name in grade_cols.keys():
        m_row = res_df.loc[
            (res_df["cutoff"] == min_cutoff) & (res_df["method"] == method_name)
        ]
        if not m_row.empty:
            m_grade = float(m_row["mean_grade"].iloc[0])
            bias_pct = (
                float(
                    (m_grade - declustered_sample_mean)
                    / declustered_sample_mean
                    * 100.0
                )
                if declustered_sample_mean > 0
                else np.nan
            )
            global_bias_dict[method_name] = bias_pct

    res_df.attrs["declustered_sample_mean"] = declustered_sample_mean
    res_df.attrs["naive_sample_mean"] = naive_sample_mean
    res_df.attrs["global_bias_pct"] = global_bias_dict
    res_df.attrs["nn_benchmark_method"] = nn_method_name
    res_df.attrs["footnotes"] = [
        "Model estimation method comparison in accordance with CIM MRMR Best Practice Guidelines (§6.10) "
        "and JORC Code (2012 Table 1) (TODO: Manually Verify).",
        f"Global Declustered Sample Mean = {declustered_sample_mean:.3f} {grade_unit} "
        f"(Naive Sample Mean = {naive_sample_mean:.3f} {grade_unit}).",
        "Nearest Neighbor (NN) represents the declustered, volumetrically-weighted block model benchmark "
        "with zero spatial smoothing (CIM MRMR §6.10).",
        "Global bias at zero cut-off within +/- 2% to +/- 5% indicates acceptable global calibration; "
        "biases exceeding +/- 5% require investigation into search neighborhood parameters.",
    ]

    return res_df
