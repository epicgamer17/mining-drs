"""Spatial cell declustering routines for mineral resource evaluation."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


def weighted_cell_declustering(
    drillholes: pd.DataFrame,
    cell_sizes: Optional[
        Union[float, Sequence[float], Sequence[Tuple[float, float, float]]]
    ] = None,
    grade_col: str = "grade",
    x_col: str = "x",
    y_col: str = "y",
    z_col: Optional[str] = None,
    z_aspect_ratio: float = 1.0,
    domain_col: Optional[str] = None,
    n_offsets: int = 8,
    min_mean: bool = True,
) -> Tuple[np.ndarray, pd.DataFrame, float]:
    """Calculates spatial declustering weights and cell size sensitivity in 2D or 3D via cell-weighted averaging.

    In exploration drilling, geologists cluster drillholes preferentially in high-grade
    zones, causing naive sample averages to overestimate global deposit grade.
    Cell-weighted declustering (Journel 1983; Deutsch & Journel 1998; SME Handbook Section 4.3;
    Navarra 2026, Section 4.1, Slide 66) (TODO: Manually Verify)
    superimposes a regular grid over the data and assigns weights inversely proportional
    to the number of samples sharing each cell: w_i = 1 / (n_C * N_samples_in_cell(i)).

    In 3D exploration drillholes, sampling along the borehole trajectory is typically dense
    (e.g., 1–2m assays or 5m composites) compared to wide lateral drillhole spacing (e.g., 50–100m).
    Providing `z_col` activates full 3D cell declustering with anisotropic cell dimensions
    (Lx, Ly, Lz = Lx * z_aspect_ratio), properly resolving both lateral and vertical clustering
    in accordance with CIM MRMR Best Practice Guidelines (§4.2) (TODO: Manually Verify).

    Parameters
    ----------
    drillholes : pd.DataFrame
        Table of drillholes containing spatial coordinates and grades.
    cell_sizes : float, Sequence[float], or Sequence[Tuple[float, float, float]], optional
        Single cell dimension, sequence of lateral dimensions, or sequence of (Lx, Ly, Lz) tuples.
        If None, automatically determines a comprehensive range from below the minimum
        spacing up to 3.5x the deposit extent, guaranteeing a complete U-shaped curve.
    grade_col : str, default "grade"
        Grade column name in drillholes.
    x_col : str, default "x"
        X coordinate column name (Easting).
    y_col : str, default "y"
        Y coordinate column name (Northing).
    z_col : str, optional
        Z coordinate column name (Elevation). If provided, performs 3D cell declustering.
    z_aspect_ratio : float, default 1.0
        Vertical-to-horizontal cell dimension ratio (Lz / Lx) when generating 3D cell sizes.
        For deposits drilled vertically on a 50m grid with 10m benches, z_aspect_ratio=0.20.
    domain_col : str, optional
        Geological domain column in drillholes. If provided, samples are strictly segregated
        by domain and declustered independently within their respective spatial volumes
        in compliance with CIM MRMR domain segregation rules (TODO: Manually Verify).
    n_offsets : int, default 8
        Number of origin offset increments per axis to average out boundary jumps.
        In 3D, offset counts are automatically balanced (up to 4 per axis, giving 64 shifts)
        to maintain rapid calculation.
    min_mean : bool, default True
        If True, selects the optimal cell size at the minimum declustered mean (standard
        for deposits drilled preferentially in high-grade ore). If False, selects maximum.

    Returns
    -------
    Tuple[np.ndarray, pd.DataFrame, float]
        - weights: 1D array of normalized sample weights for the optimal cell size (sum to 1.0).
        - sensitivity_df: DataFrame of columns ['cell_size', 'declustered_mean', 'declustered_variance']
          (plus 'cell_size_x', 'cell_size_y', 'cell_size_z' in 3D).
        - optimal_cell_size: The chosen lateral cell dimension (float). The full 3D dimensions
          are accessible in sensitivity_df.attrs['optimal_cell_size_3d'] when in 3D.
    """
    if len(drillholes) == 0:
        raise ValueError("Drillholes DataFrame cannot be empty.")

    if x_col not in drillholes.columns:
        raise ValueError(f"X coordinate column '{x_col}' not found in DataFrame.")
    if y_col not in drillholes.columns:
        raise ValueError(f"Y coordinate column '{y_col}' not found in DataFrame.")
    if grade_col not in drillholes.columns:
        raise ValueError(f"Grade column '{grade_col}' not found in DataFrame.")
    if z_col is not None and z_col not in drillholes.columns:
        raise ValueError(f"Z coordinate column '{z_col}' not found in DataFrame.")
    if z_aspect_ratio <= 0:
        raise ValueError(
            f"z_aspect_ratio must be strictly positive, got {z_aspect_ratio}"
        )

    # Domain-segregated declustering
    if domain_col is not None:
        if domain_col not in drillholes.columns:
            raise ValueError(f"Domain column '{domain_col}' not found in DataFrame.")

        unique_domains = drillholes[domain_col].unique()
        if len(unique_domains) > 1:
            weights = np.zeros(len(drillholes), dtype=float)
            domain_dfs = []
            for dom in unique_domains:
                mask = (drillholes[domain_col] == dom).to_numpy()
                sub_df = drillholes.loc[mask]
                sub_w, sub_sens, _ = weighted_cell_declustering(
                    sub_df,
                    cell_sizes=cell_sizes,
                    grade_col=grade_col,
                    x_col=x_col,
                    y_col=y_col,
                    z_col=z_col,
                    z_aspect_ratio=z_aspect_ratio,
                    domain_col=None,
                    n_offsets=n_offsets,
                    min_mean=min_mean,
                )
                domain_frac = len(sub_df) / len(drillholes)
                weights[mask] = sub_w * domain_frac
                sub_sens_copy = sub_sens.copy()
                sub_sens_copy["domain"] = dom
                domain_dfs.append(sub_sens_copy)

            combined_sens = pd.concat(domain_dfs, ignore_index=True)
            # Weighted average per cell size across domains
            summary_rows = []
            for cs, group in combined_sens.groupby("cell_size"):
                dom_weights = [
                    len(drillholes[drillholes[domain_col] == d])
                    for d in group["domain"]
                ]
                w_mean = float(
                    np.average(group["declustered_mean"], weights=dom_weights)
                )
                w_var = float(
                    np.average(group["declustered_variance"], weights=dom_weights)
                )
                row_dict = {
                    "cell_size": cs,
                    "declustered_mean": w_mean,
                    "declustered_variance": w_var,
                }
                if "cell_size_z" in group.columns:
                    row_dict["cell_size_z"] = group["cell_size_z"].iloc[0]
                summary_rows.append(row_dict)

            summary_sens = pd.DataFrame(summary_rows)
            if min_mean:
                opt_idx = int(summary_sens["declustered_mean"].idxmin())
            else:
                opt_idx = int(summary_sens["declustered_mean"].idxmax())

            opt_cell_size = float(summary_sens.loc[opt_idx, "cell_size"])
            w_sum = weights.sum()
            if w_sum > 0:
                weights /= w_sum

            return weights, summary_sens, opt_cell_size

    is_3d = z_col is not None
    x = np.asarray(drillholes[x_col], dtype=float)
    y = np.asarray(drillholes[y_col], dtype=float)
    z = np.asarray(drillholes[z_col], dtype=float) if is_3d else None
    grades = np.asarray(drillholes[grade_col], dtype=float)
    n_samples = len(x)

    if cell_sizes is None:
        dx = float(x.max() - x.min())
        dy = float(y.max() - y.min())
        if is_3d:
            dz = float(z.max() - z.min())
            diag = float(np.sqrt(dx**2 + dy**2 + (dz / z_aspect_ratio) ** 2))
            if n_samples > 1:
                pts = np.column_stack([x, y, z / z_aspect_ratio])
                diffs = pts[:, None, :] - pts[None, :, :]
                dists = np.linalg.norm(diffs, axis=2)
                np.fill_diagonal(dists, np.inf)
                min_dist = float(dists.min())
                min_cs = max(min_dist * 0.5, 1e-3)
            else:
                min_cs = 1.0
            max_cs = max(diag * 7.0, min_cs * 15.0)
            lateral_sizes = list(np.linspace(min_cs, max_cs, 45))
            cell_dims_list = [(cs, cs, cs * z_aspect_ratio) for cs in lateral_sizes]
        else:
            diag = float(np.hypot(dx, dy))
            if n_samples > 1:
                pts = np.column_stack([x, y])
                diffs = pts[:, None, :] - pts[None, :, :]
                dists = np.linalg.norm(diffs, axis=2)
                np.fill_diagonal(dists, np.inf)
                min_dist = float(dists.min())
                min_cs = max(min_dist * 0.5, 1e-3)
            else:
                min_cs = 1.0
            max_cs = max(diag * 7.0, min_cs * 15.0)
            lateral_sizes = list(np.linspace(min_cs, max_cs, 45))
            cell_dims_list = [(cs, cs) for cs in lateral_sizes]
    elif isinstance(cell_sizes, (int, float)):
        cs = float(cell_sizes)
        lateral_sizes = [cs]
        cell_dims_list = [(cs, cs, cs * z_aspect_ratio)] if is_3d else [(cs, cs)]
    else:
        cell_dims_list = []
        lateral_sizes = []
        for item in cell_sizes:
            if isinstance(item, (tuple, list)):
                if len(item) == 3:
                    cell_dims_list.append(
                        (float(item[0]), float(item[1]), float(item[2]))
                    )
                    lateral_sizes.append(float(item[0]))
                elif len(item) == 2:
                    cell_dims_list.append((float(item[0]), float(item[1])))
                    lateral_sizes.append(float(item[0]))
                else:
                    raise ValueError(
                        f"Cell size tuple must have 2 or 3 elements, got {item}"
                    )
            else:
                cs = float(item)
                lateral_sizes.append(cs)
                if is_3d:
                    cell_dims_list.append((cs, cs, cs * z_aspect_ratio))
                else:
                    cell_dims_list.append((cs, cs))

    if is_3d:
        nx_off = max(1, min(int(n_offsets), 4))
        ny_off = max(1, min(int(n_offsets), 4))
        nz_off = max(1, min(int(n_offsets), 4))
        total_shifts = nx_off * ny_off * nz_off
        x_min, y_min, z_min = float(x.min()), float(y.min()), float(z.min())
    else:
        n_off = max(1, int(n_offsets))
        total_shifts = n_off * n_off
        x_min, y_min = float(x.min()), float(y.min())

    weights_by_cell = []
    means = []
    variances = []

    for c_dim in cell_dims_list:
        cs_x = c_dim[0]
        cs_y = c_dim[1]
        cs_z = c_dim[2] if is_3d else None
        if cs_x <= 0 or cs_y <= 0 or (is_3d and cs_z <= 0):
            raise ValueError(f"Cell dimensions must be strictly positive, got {c_dim}")

        weights_sum = np.zeros(n_samples, dtype=float)

        if is_3d:
            for ox in range(nx_off):
                shift_x = x_min - (ox / nx_off) * cs_x
                for oy in range(ny_off):
                    shift_y = y_min - (oy / ny_off) * cs_y
                    for oz in range(nz_off):
                        shift_z = z_min - (oz / nz_off) * cs_z

                        idx_x = np.floor((x - shift_x) / cs_x).astype(np.int64)
                        idx_y = np.floor((y - shift_y) / cs_y).astype(np.int64)
                        idx_z = np.floor((z - shift_z) / cs_z).astype(np.int64)

                        cell_keys = list(zip(idx_x, idx_y, idx_z))
                        counts = Counter(cell_keys)
                        n_occupied = len(counts)

                        for i, ck in enumerate(cell_keys):
                            weights_sum[i] += 1.0 / (n_occupied * counts[ck])
        else:
            for ox in range(n_off):
                shift_x = x_min - (ox / n_off) * cs_x
                for oy in range(n_off):
                    shift_y = y_min - (oy / n_off) * cs_y

                    idx_x = np.floor((x - shift_x) / cs_x).astype(np.int64)
                    idx_y = np.floor((y - shift_y) / cs_y).astype(np.int64)

                    cell_keys = list(zip(idx_x, idx_y))
                    counts = Counter(cell_keys)
                    n_occupied = len(counts)

                    for i, ck in enumerate(cell_keys):
                        weights_sum[i] += 1.0 / (n_occupied * counts[ck])

        w = weights_sum / total_shifts
        w_sum = w.sum()
        if w_sum > 0:
            w /= w_sum

        mean_val = float(np.sum(w * grades))
        var_val = float(np.sum(w * ((grades - mean_val) ** 2)))

        weights_by_cell.append(w)
        means.append(mean_val)
        variances.append(var_val)

    sens_dict = {
        "cell_size": lateral_sizes,
        "declustered_mean": means,
        "declustered_variance": variances,
    }
    if is_3d:
        sens_dict["cell_size_x"] = [c[0] for c in cell_dims_list]
        sens_dict["cell_size_y"] = [c[1] for c in cell_dims_list]
        sens_dict["cell_size_z"] = [c[2] for c in cell_dims_list]

    sensitivity_df = pd.DataFrame(sens_dict)

    if min_mean:
        opt_idx = int(sensitivity_df["declustered_mean"].idxmin())
    else:
        opt_idx = int(sensitivity_df["declustered_mean"].idxmax())

    optimal_cell_size = float(sensitivity_df.loc[opt_idx, "cell_size"])
    optimal_weights = weights_by_cell[opt_idx]

    if is_3d:
        sensitivity_df.attrs["optimal_cell_size_3d"] = cell_dims_list[opt_idx]

    return optimal_weights, sensitivity_df, optimal_cell_size


def random_cell_declustering(
    drillholes: pd.DataFrame,
    cell_sizes: Optional[
        Union[float, Sequence[float], Sequence[Tuple[float, float, float]]]
    ] = None,
    grade_col: str = "grade",
    x_col: str = "x",
    y_col: str = "y",
    z_col: Optional[str] = None,
    z_aspect_ratio: float = 1.0,
    domain_col: Optional[str] = None,
    seed: Optional[int] = None,
    n_realizations: int = 1,
    min_mean: bool = True,
) -> Tuple[np.ndarray, pd.DataFrame, float]:
    """Calculates spatial declustering weights by randomly retaining one sample per occupied grid cell.

    In random sample declustering (Navarra 2026, Section 4.1, Slide 65; Journel 1983) (TODO: Manually Verify),
    a regular grid of cells is superimposed over the deposit volume. For every occupied cell containing
    one or more drillhole samples, exactly one sample is chosen at random. Unsampled cells are excluded
    (leaving $n_C$ sampled cells). All retained samples receive equal weights $w_i = 1 / n_C$, while unselected
    samples receive $w_i = 0$.

    Parameters
    ----------
    drillholes : pd.DataFrame
        Table of drillholes containing spatial coordinates and grades.
    cell_sizes : float, Sequence[float], or Sequence[Tuple[float, float, float]], optional
        Single cell dimension, sequence of lateral dimensions, or sequence of (Lx, Ly, Lz) tuples.
    grade_col : str, default "grade"
        Grade column name in drillholes.
    x_col : str, default "x"
        X coordinate column name (Easting).
    y_col : str, default "y"
        Y coordinate column name (Northing).
    z_col : str, optional
        Z coordinate column name (Elevation). If provided, performs 3D cell declustering.
    z_aspect_ratio : float, default 1.0
        Vertical-to-horizontal cell dimension ratio (Lz / Lx) when generating 3D cell sizes.
    domain_col : str, optional
        Geological domain column in drillholes. If provided, samples are segregated and declustered independently.
    seed : int, optional
        Random seed for reproducible sample selection per cell.
    n_realizations : int, default 1
        Number of repeated Monte Carlo selections. If > 1, sample weights are averaged across realizations.
    min_mean : bool, default True
        If True, selects the optimal cell size at the minimum declustered mean.

    Returns
    -------
    Tuple[np.ndarray, pd.DataFrame, float]
        - weights: 1D array of normalized sample weights for the optimal cell size (sum to 1.0).
        - sensitivity_df: DataFrame of columns ['cell_size', 'declustered_mean', 'declustered_variance'].
        - optimal_cell_size: The chosen lateral cell dimension (float).
    """
    # TODO: Implement Random Cell Declustering (Navarra 2026, Slide 65) (TODO: Manually Verify):
    # 1. Validate inputs (empty DataFrame, coordinate columns, grade column).
    # 2. Determine cell size sequence (if None, use adaptive spatial heuristics matching weighted_cell_declustering).
    # 3. For each cell size candidate:
    #    a. Assign samples into grid cells: cell_idx_x = floor((x - min_x) / cell_size_x), etc.
    #    b. Group samples by cell and randomly draw 1 sample per occupied cell using rng (np.random.default_rng(seed)).
    #    c. Assign equal weight w_i = 1 / n_occupied_cells to selected samples; w_i = 0 to unselected samples.
    #    d. When n_realizations > 1, repeat Monte Carlo draws and average the resulting weights or metrics.
    #    e. Calculate declustered mean m = sum(w_i * grade_i) and variance s^2 = sum(w_i * (grade_i - m)^2).
    # 4. Select optimal cell size at min_mean (or max_mean) and return (weights, sensitivity_df, optimal_cell_size).
    raise NotImplementedError("random_cell_declustering is planned for implementation.")


def nearest_neighbour_cell_declustering(
    drillholes: pd.DataFrame,
    cell_sizes: Optional[
        Union[float, Sequence[float], Sequence[Tuple[float, float, float]]]
    ] = None,
    grade_col: str = "grade",
    x_col: str = "x",
    y_col: str = "y",
    z_col: Optional[str] = None,
    z_aspect_ratio: float = 1.0,
    domain_col: Optional[str] = None,
    min_mean: bool = True,
) -> Tuple[np.ndarray, pd.DataFrame, float]:
    """Calculates spatial declustering weights by retaining the single sample closest to each cell centroid.

    In nearest neighbor cell declustering (Navarra 2026, Section 4.1, Slide 65; Deutsch & Journel 1998) (TODO: Manually Verify),
    a regular grid is superimposed over the deposit. For each occupied cell, the sample with the minimum Euclidean distance
    to the geometric cell centroid is selected. All retained samples receive equal weights $w_i = 1 / n_C$, while unselected
    samples receive $w_i = 0$.

    Parameters
    ----------
    drillholes : pd.DataFrame
        Table of drillholes containing spatial coordinates and grades.
    cell_sizes : float, Sequence[float], or Sequence[Tuple[float, float, float]], optional
        Single cell dimension, sequence of lateral dimensions, or sequence of (Lx, Ly, Lz) tuples.
    grade_col : str, default "grade"
        Grade column name in drillholes.
    x_col : str, default "x"
        X coordinate column name (Easting).
    y_col : str, default "y"
        Y coordinate column name (Northing).
    z_col : str, optional
        Z coordinate column name (Elevation). If provided, performs 3D cell declustering.
    z_aspect_ratio : float, default 1.0
        Vertical-to-horizontal cell dimension ratio (Lz / Lx) when generating 3D cell sizes.
    domain_col : str, optional
        Geological domain column in drillholes. If provided, samples are segregated and declustered independently.
    min_mean : bool, default True
        If True, selects the optimal cell size at the minimum declustered mean.

    Returns
    -------
    Tuple[np.ndarray, pd.DataFrame, float]
        - weights: 1D array of normalized sample weights for the optimal cell size (sum to 1.0).
        - sensitivity_df: DataFrame of columns ['cell_size', 'declustered_mean', 'declustered_variance'].
        - optimal_cell_size: The chosen lateral cell dimension (float).
    """
    # TODO: Implement Nearest Neighbor Cell Declustering (Navarra 2026, Slide 65) (TODO: Manually Verify):
    # 1. Validate inputs (empty DataFrame, coordinate columns, grade column).
    # 2. Determine cell size sequence (if None, use adaptive spatial heuristics matching weighted_cell_declustering).
    # 3. For each cell size candidate:
    #    a. Assign samples into grid cells and compute geometric center for each cell.
    #    b. For each cell, compute distance from each sample to cell centroid.
    #    c. Select the sample with minimum distance to center.
    #    d. Assign weight w_i = 1 / n_occupied_cells to selected samples; w_i = 0 to unselected samples.
    #    e. Calculate declustered mean m = sum(w_i * grade_i) and variance s^2 = sum(w_i * (grade_i - m)^2).
    # 4. Select optimal cell size at min_mean (or max_mean) and return (weights, sensitivity_df, optimal_cell_size).
    raise NotImplementedError(
        "nearest_neighbour_cell_declustering is planned for implementation."
    )
