"""Non-linear transfer functions and volumetric uncertainty for conditional simulations.

Provides vectorized transfer functions that evaluate point-support conditional simulation
ensembles over mining cutoffs and recoverable resource volumes
(Journel 1983; Rossi & Deutsch 2014; Ortiz 2019) (TODO: Manually Verify).

Adheres to CONTRIBUTING.md standards:
- Functional design with standard NumPy arrays and pandas DataFrames.
- Strict input validation and fast failure with informative error messages.
- Vectorized execution across realizations without Python loop overhead.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def simulation_grade_tonnage_uncertainty(
    realizations: np.ndarray,
    cutoffs: Sequence[float],
    tonnes: np.ndarray,
    percentiles: Sequence[float] = (10.0, 50.0, 90.0),
    grade_unit: str = "% Cu",
) -> pd.DataFrame:
    """Evaluates Grade-Tonnage curves across all conditional realizations simultaneously.

    Applies the non-linear cutoff recovery transfer function directly to each realization
    to evaluate the distribution of recoverable ore tonnage, average grade, and contained metal
    (Journel 1983; Rossi & Deutsch 2014) (TODO: Manually Verify).

    Parameters
    ----------
    realizations : np.ndarray
        Array of shape (M, L) representing L simulated realizations across M spatial points/blocks.
    cutoffs : Sequence[float]
        List of cut-off grades to evaluate.
    tonnes : np.ndarray
        Array of block/point tonnages of shape (M,).
    percentiles : Sequence[float], default (10.0, 50.0, 90.0)
        Percentiles to evaluate across realizations.
    grade_unit : str, default "% Cu"
        Grade unit label.

    Returns
    -------
    pd.DataFrame
        Table indexed by cutoff with expected values, standard deviations, and percentiles
        for ore tonnage, average ore grade, and metal tonnes.
        Attributes (.attrs) contain a list of individual `grade_tonnage_table` DataFrames
        for every realization.
    """
    real_arr = np.asarray(realizations, dtype=float)
    if real_arr.ndim != 2:
        raise ValueError(f"realizations must be a 2D array, got shape {real_arr.shape}")
    n_points, n_real = real_arr.shape
    if n_points == 0 or n_real == 0:
        raise ValueError("realizations array cannot be empty.")

    t_arr = np.asarray(tonnes, dtype=float)
    if t_arr.shape != (n_points,):
        raise ValueError(f"tonnes must have shape ({n_points},), got {t_arr.shape}")
    if np.any(t_arr < 0):
        raise ValueError("tonnes cannot contain negative values.")

    cutoff_list = sorted([float(c) for c in cutoffs])
    if len(cutoff_list) == 0:
        raise ValueError("cutoffs list cannot be empty.")
    if cutoff_list[0] < 0:
        raise ValueError("cutoffs cannot be negative.")

    pct_list = [float(p) for p in percentiles]
    for p in pct_list:
        if not (0.0 < p < 100.0):
            raise ValueError(f"Percentile must be strictly between 0 and 100, got {p}")

    records = []
    realization_tables: list[pd.DataFrame] = [
        pd.DataFrame(
            index=cutoff_list,
            columns=["ore_tonnes", "ore_grade", "metal_tonnes"],
            dtype=float,
        )
        for _ in range(n_real)
    ]

    for c in cutoff_list:
        # Mask shape: (M, L)
        mask = real_arr >= c
        ore_tonnes_real = np.sum(t_arr[:, None] * mask, axis=0)  # Shape: (L,)
        metal_tonnes_real = np.sum(
            t_arr[:, None] * (mask * real_arr) * 0.01, axis=0
        )  # Shape: (L,)

        # Average grade above cutoff
        ore_grades_real = np.where(
            ore_tonnes_real > 0.0,
            (metal_tonnes_real / (ore_tonnes_real * 0.01)),
            0.0,
        )

        for l_idx in range(n_real):
            realization_tables[l_idx].loc[c, "ore_tonnes"] = float(
                ore_tonnes_real[l_idx]
            )
            realization_tables[l_idx].loc[c, "ore_grade"] = float(
                ore_grades_real[l_idx]
            )
            realization_tables[l_idx].loc[c, "metal_tonnes"] = float(
                metal_tonnes_real[l_idx]
            )

        rec: dict[str, Any] = {
            "cutoff": c,
            "expected_ore_tonnes": float(np.mean(ore_tonnes_real)),
            "ore_tonnes_std": (
                float(np.std(ore_tonnes_real, ddof=1)) if n_real > 1 else 0.0
            ),
        }
        for p in pct_list:
            t_label = f"ore_tonnes_p{int(p) if p.is_integer() else p}"
            rec[t_label] = float(np.percentile(ore_tonnes_real, p))

        rec["expected_grade"] = float(np.mean(ore_grades_real))
        rec["grade_std"] = float(np.std(ore_grades_real, ddof=1)) if n_real > 1 else 0.0
        for p in pct_list:
            g_label = f"grade_p{int(p) if p.is_integer() else p}"
            rec[g_label] = float(np.percentile(ore_grades_real, p))

        rec["expected_metal"] = float(np.mean(metal_tonnes_real))
        for p in pct_list:
            m_label = f"metal_p{int(p) if p.is_integer() else p}"
            rec[m_label] = float(np.percentile(metal_tonnes_real, p))

        records.append(rec)

    df_out = pd.DataFrame(records).set_index("cutoff")
    df_out.attrs["n_realizations"] = n_real
    df_out.attrs["grade_unit"] = grade_unit
    df_out.attrs["realization_tables"] = realization_tables
    return df_out


def compute_simulation_grade_tonnage_envelopes(
    block_realizations: np.ndarray,
    block_model: pd.DataFrame,
    cutoff_grades: Sequence[float],
    tonnes_col: str = "tonnes",
    metal_factor: float = 0.01,
) -> pd.DataFrame:
    """Evaluates geological risk envelopes (P10, P50, P90) across simulated realizations.

    In accordance with SME Mining Engineering Handbook (§4.6) (TODO: Manually Verify) and
    Rossi & Deutsch (2014, Chapter 12) (TODO: Manually Verify), evaluating Grade-Tonnage curves
    across all L simulated realizations reveals the true non-linear dispersion variance and provides
    defensible confidence bounds:
    - P10: Optimistic / high case (90th percentile of realization distribution).
    - P50: Median / expected case (50th percentile).
    - P90: Conservative / low case (10th percentile of realization distribution).

    Parameters
    ----------
    block_realizations : np.ndarray
        Array of shape (n_blocks, n_realizations) with simulated block grades.
    block_model : pd.DataFrame
        Block model DataFrame containing block tonnages.
    cutoff_grades : Sequence[float]
        Sequence of economic cut-off grades to evaluate.
    tonnes_col : str, default "tonnes"
        Column containing block tonnage.
    metal_factor : float, default 0.01
        Multiplier to calculate contained metal (0.01 for %, 1e-6 for g/t).

    Returns
    -------
    pd.DataFrame
        Risk envelope table containing for each cut-off grade:
        - cutoff_grade : float
        - tonnage_p10, tonnage_p50, tonnage_p90, tonnage_mean : float
        - grade_p10, grade_p50, grade_p90, grade_mean : float
        - metal_p10, metal_p50, metal_p90, metal_mean : float
        Attached in `.attrs`:
        - 'n_realizations' : L
        - 'n_blocks' : N
        - 'footnotes' : list of compliance citations with (TODO: Manually Verify).
    """
    reals = np.asarray(block_realizations, dtype=float)
    if reals.ndim == 1:
        reals = reals[:, np.newaxis]
    elif reals.ndim != 2:
        raise ValueError(
            f"block_realizations must be a 1D or 2D array, got shape {reals.shape}"
        )

    if not isinstance(block_model, pd.DataFrame):
        raise TypeError(
            f"block_model must be a pandas DataFrame, got {type(block_model)}"
        )
    if tonnes_col not in block_model.columns:
        raise ValueError(f"tonnes_col '{tonnes_col}' not found in block_model")

    n_blocks, n_reals = reals.shape
    if len(block_model) != n_blocks:
        raise ValueError(
            f"block_model rows ({len(block_model)}) must match block_realizations rows ({n_blocks})"
        )

    if (
        not isinstance(cutoff_grades, (list, tuple, np.ndarray, Sequence))
        or len(cutoff_grades) == 0
    ):
        raise ValueError("cutoff_grades must be a non-empty sequence of cut-off values")

    tonnes = block_model[tonnes_col].values.astype(float)
    c_grades = np.sort(np.asarray(cutoff_grades, dtype=float))
    if np.any(c_grades < 0):
        raise ValueError("Cut-off grades must be non-negative (>= 0)")

    rows = []
    for cog in c_grades:
        t_reals = np.zeros(n_reals, dtype=float)
        g_reals = np.zeros(n_reals, dtype=float)
        m_reals = np.zeros(n_reals, dtype=float)

        for l in range(n_reals):
            mask = reals[:, l] >= cog
            ore_t = float(np.sum(tonnes[mask]))
            if ore_t > 0:
                ore_g = float(np.sum(tonnes[mask] * reals[mask, l]) / ore_t)
                ore_m = float(ore_t * ore_g * metal_factor)
            else:
                ore_g = 0.0
                ore_m = 0.0
            t_reals[l] = ore_t
            g_reals[l] = ore_g
            m_reals[l] = ore_m

        rows.append(
            {
                "cutoff_grade": cog,
                # In mining risk conventions: P10 is optimistic (high), P90 is conservative (low)
                "tonnage_p10": float(np.percentile(t_reals, 90)),
                "tonnage_p50": float(np.percentile(t_reals, 50)),
                "tonnage_p90": float(np.percentile(t_reals, 10)),
                "tonnage_mean": float(np.mean(t_reals)),
                "grade_p10": float(np.percentile(g_reals, 90)),
                "grade_p50": float(np.percentile(g_reals, 50)),
                "grade_p90": float(np.percentile(g_reals, 10)),
                "grade_mean": float(np.mean(g_reals)),
                "metal_p10": float(np.percentile(m_reals, 90)),
                "metal_p50": float(np.percentile(m_reals, 50)),
                "metal_p90": float(np.percentile(m_reals, 10)),
                "metal_mean": float(np.mean(m_reals)),
            }
        )

    res_df = pd.DataFrame(rows)

    res_df.attrs["n_realizations"] = n_reals
    res_df.attrs["n_blocks"] = n_blocks
    res_df.attrs["tonnes_col"] = tonnes_col
    res_df.attrs["metal_factor"] = metal_factor
    res_df.attrs["footnotes"] = [
        "Grade-Tonnage risk envelopes evaluated across conditional simulation realizations (SME §4.6) (TODO: Manually Verify).",
        "P10 represents high case (90th percentile), P50 median case, and P90 conservative low case (10th percentile) (TODO: Manually Verify).",
        "Simulation grade-tonnage distributions quantify non-linear recoverable resource uncertainty (Rossi & Deutsch 2014) (TODO: Manually Verify).",
    ]

    return res_df


def drill_spacing_analysis_by_simulation(
    block_realizations: np.ndarray,
    block_model: pd.DataFrame,
    production_volume_m3: float,
    confidence_level: float = 0.90,
    target_precision_pct: float = 15.0,
    tonnes_col: str = "tonnes",
) -> pd.DataFrame:
    """Calibrates CIM / JORC drillhole spacing criteria using conditional simulation.

    In accordance with CIM MRMR Guidelines (§6.11) (TODO: Manually Verify) and industry
    standard practices (Verly, Postolski & Parker 2014; Rossi & Deutsch 2014) (TODO: Manually Verify):
    - Measured Mineral Resource: Quarterly production volume known to within +/- 15%
      at a 90% confidence level (or annual volume with higher precision).
    - Indicated Mineral Resource: Annual production volume known to within +/- 15%
      at a 90% confidence level.
    Aggregates simulated blocks into contiguous mining production parcels matching the production
    volume to measure the relative estimation error as a function of drill spacing.

    Parameters
    ----------
    block_realizations : np.ndarray
        Array of shape (n_blocks, n_realizations) containing simulated grades.
    block_model : pd.DataFrame
        Block model with coordinates and tonnages.
    production_volume_m3 : float
        Volume of the production period (e.g. quarterly or annual production parcel) (> 0).
    confidence_level : float, default 0.90
        Target statistical confidence level (standard is 0.90 for 90%).
    target_precision_pct : float, default 15.0
        Target relative error percentage (standard is +/- 15%).
    tonnes_col : str, default "tonnes"
        Tonnage column name.

    Returns
    -------
    pd.DataFrame
        Drill spacing calibration table with parcel_id, block_count, parcel_tonnes,
        mean_grade, std_grade, p_lower, p_upper, relative_error_pct, status,
        and classification_qualification ('Measured Candidate', 'Indicated Candidate', etc.).
    """
    reals = np.asarray(block_realizations, dtype=float)
    if reals.ndim == 1:
        reals = reals[:, np.newaxis]
    elif reals.ndim != 2:
        raise ValueError(
            f"block_realizations must be a 1D or 2D array, got shape {reals.shape}"
        )

    if not isinstance(block_model, pd.DataFrame):
        raise TypeError(
            f"block_model must be a pandas DataFrame, got {type(block_model)}"
        )
    if tonnes_col not in block_model.columns:
        raise ValueError(f"tonnes_col '{tonnes_col}' not found in block_model")

    n_blocks, n_reals = reals.shape
    if len(block_model) != n_blocks:
        raise ValueError(
            f"block_model rows ({len(block_model)}) must match block_realizations rows ({n_blocks})"
        )

    if production_volume_m3 <= 0:
        raise ValueError(
            f"production_volume_m3 must be strictly positive (> 0), got {production_volume_m3}"
        )
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(
            f"confidence_level must be between 0 and 1, got {confidence_level}"
        )
    if target_precision_pct <= 0:
        raise ValueError(
            f"target_precision_pct must be strictly positive (> 0), got {target_precision_pct}"
        )

    tonnes = block_model[tonnes_col].values.astype(float)

    # Estimate block volume in m3 (assuming standard 2.7 t/m3 if no volume column provided)
    if "block_volume" in block_model.columns:
        b_vol = block_model["block_volume"].values.astype(float)
    elif "density" in block_model.columns and np.all(block_model["density"] > 0):
        b_vol = tonnes / block_model["density"].values.astype(float)
    else:
        b_vol = tonnes / 2.70

    mean_b_vol = float(np.mean(b_vol)) if len(b_vol) > 0 else 1.0
    blocks_per_parcel = max(1, int(round(production_volume_m3 / max(1e-3, mean_b_vol))))

    # Spatial sorting if coordinates present
    coord_cols = [c for c in ["z", "y", "x"] if c in block_model.columns]
    if len(coord_cols) > 0:
        sort_order = block_model.sort_values(by=coord_cols).index.values
    else:
        sort_order = np.arange(n_blocks)

    sorted_reals = reals[sort_order, :]
    sorted_tonnes = tonnes[sort_order]
    sorted_vols = b_vol[sort_order]

    # Partition blocks into contiguous parcels
    alpha = 1.0 - confidence_level
    p_low_pct = 100.0 * (alpha / 2.0)
    p_high_pct = 100.0 * (1.0 - alpha / 2.0)

    records = []
    n_parcels = int(np.ceil(n_blocks / blocks_per_parcel))

    for p_idx in range(n_parcels):
        start_i = p_idx * blocks_per_parcel
        end_i = min(n_blocks, (p_idx + 1) * blocks_per_parcel)
        if start_i >= end_i:
            continue

        p_t = sorted_tonnes[start_i:end_i]
        p_v = sorted_vols[start_i:end_i]
        tot_p_t = float(np.sum(p_t))
        tot_p_v = float(np.sum(p_v))

        # Realization parcel grades
        if tot_p_t > 0:
            p_grades_reals = (
                np.sum(sorted_reals[start_i:end_i, :] * p_t[:, np.newaxis], axis=0)
                / tot_p_t
            )
        else:
            p_grades_reals = np.mean(sorted_reals[start_i:end_i, :], axis=0)

        mean_g = float(np.mean(p_grades_reals))
        std_g = float(np.std(p_grades_reals, ddof=1)) if n_reals > 1 else 0.0
        q_low = float(np.percentile(p_grades_reals, p_low_pct))
        q_high = float(np.percentile(p_grades_reals, p_high_pct))

        # Relative error % = (Q_high - Q_low) / (2 * Mean) * 100
        denom = max(1e-6, mean_g)
        rel_err = float(((q_high - q_low) / (2.0 * denom)) * 100.0)

        qualifies = rel_err <= target_precision_pct
        status = (
            f"Qualifies (≤ {target_precision_pct:.0f}%)"
            if qualifies
            else f"Exceeds Limit (> {target_precision_pct:.0f}%)"
        )

        # Classification candidate
        if qualifies:
            qualification = (
                "Measured Candidate"
                if production_volume_m3 <= 50000.0
                else "Indicated Candidate"
            )
        else:
            qualification = "Inferred / Requires Infill Drilling"

        records.append(
            {
                "parcel_id": f"Parcel_{p_idx + 1:02d}",
                "block_count": end_i - start_i,
                "parcel_volume_m3": tot_p_v,
                "parcel_tonnes": tot_p_t,
                "mean_grade": mean_g,
                "std_grade": std_g,
                "p_lower": q_low,
                "p_upper": q_high,
                "relative_error_pct": rel_err,
                "status": status,
                "classification_qualification": qualification,
                "meets_target_precision": qualifies,
            }
        )

    res_df = pd.DataFrame(records)

    tot_p = len(res_df)
    n_qual = int(res_df["meets_target_precision"].sum()) if tot_p > 0 else 0
    qual_rate = (n_qual / tot_p) * 100.0 if tot_p > 0 else 0.0
    avg_rel_err = float(res_df["relative_error_pct"].mean()) if tot_p > 0 else 0.0

    overall_verdict = (
        f"CONFIRMED: Meets ±{target_precision_pct:.0f}% Precision at {confidence_level*100:.0f}% Confidence"
        if qual_rate >= 85.0
        else f"UNCONFIRMED: Requires Tighter Spacing ({qual_rate:.1f}% parcels meet target)"
    )

    res_df.attrs["total_parcels"] = tot_p
    res_df.attrs["parcels_qualifying"] = n_qual
    res_df.attrs["qualification_rate_pct"] = qual_rate
    res_df.attrs["mean_relative_error_pct"] = avg_rel_err
    res_df.attrs["production_volume_m3"] = production_volume_m3
    res_df.attrs["confidence_level"] = confidence_level
    res_df.attrs["target_precision_pct"] = target_precision_pct
    res_df.attrs["overall_classification_verdict"] = overall_verdict
    res_df.attrs["footnotes"] = [
        "Drillhole spacing calibration conducted using conditional simulation (CIM MRMR §6.11) (TODO: Manually Verify).",
        "Measured resource criterion: quarterly production known to +/- 15% at 90% confidence (Verly et al. 2014) (TODO: Manually Verify).",
        "Indicated resource criterion: annual production known to +/- 15% at 90% confidence (Rossi & Deutsch 2014) (TODO: Manually Verify).",
    ]

    return res_df


# TODO: is the notion of hardcoding a cutoff grade to rigid? What if we wanted other transform functions? Should we create or use existing functions for the percentiles and stuff? I feel like those could be generally reusable? Are there other places where we kind of hardcode logic like this into it, when maybe we shouldn't? ss
def compute_etype_mtype_maps(
    realizations: np.ndarray,
    cutoff_grade: Optional[float] = None,
    percentiles: Tuple[float, float] = (10.0, 90.0),
) -> pd.DataFrame:
    """Computes E-Type (mean), M-Type (median), and spatial uncertainty metrics from realizations.

    Definitions:
    ------------
    1. E-Type (Conditional Expectation):
       e_type(x) = (1 / L) * sum_{l=1}^L Z^{(l)}(x)
       Pointwise average across all realizations. In a multi-Gaussian framework,
       the E-type map asymptotically converges to the Simple Kriging estimate.
    2. M-Type (Conditional Median / P50):
       m_type(x) = median({Z^{(1)}(x), ..., Z^{(L)}(x)})
       Pointwise 50th percentile. More robust than E-type in highly skewed,
       high-nugget deposits (e.g. epithermal gold) where extreme tail simulations
       would otherwise distort the expectation.
    3. Conditional Variance & Standard Deviation:
       Quantifies local estimation uncertainty and risk at each grid point.
    4. Probability of Exceedance:
       P(Z(x) >= cutoff) = (1 / L) * sum_{l=1}^L I(Z^{(l)}(x) >= cutoff)
       Evaluates the spatial probability that a block exceeds the economic cutoff grade.

    Theoretical Limitations of E-Type Mapping:
    -------------------------------------------
    E-type maps are mathematically smoothed conditional expectations. Because averaging
    suppresses spatial variance (Var(E-type) << Var(Realization)), E-type estimates:
    - Underestimate high grades and overestimate low grades (re-introducing Kriging smoothing).
    - Fail to reproduce extreme values and short-scale spatial variability (nugget effect).
    - Fail to reproduce higher-order geological structures (e.g., connected high-permeability
      channels or fault boundaries).
    IMPORTANT: Non-linear transfer functions (such as pit optimization, flow modeling, or
    mill blending simulations) must be evaluated individually on each realization and then
    summarized, rather than evaluated once on the smoothed E-type map.

    Parameters
    ----------
    realizations : np.ndarray
        Array of shape (M, L) where M is the number of grid points and L is the
        number of equiprobable realizations.
    cutoff_grade : float, optional
        Economic cut-off grade for calculating Probability of Exceedance P(Z >= cutoff).
    percentiles : tuple of (float, float), default (10.0, 90.0)
        Lower and upper percentiles for uncertainty confidence bounds.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - "e_type": Conditional expectation (mean).
        - "m_type": Conditional median (P50).
        - "conditional_std": Local standard deviation (uncertainty).
        - "conditional_var": Local variance.
        - "p_lower": Lower confidence percentile (default P10).
        - "p_upper": Upper confidence percentile (default P90).
        - "prob_exceedance": P(Z >= cutoff) if cutoff_grade is provided.
        Attributes (.attrs) contain the smoothing ratio and regulatory audit notes.
    """
    realizations = np.asarray(realizations, dtype=float)
    if realizations.ndim != 2:
        raise ValueError(
            f"Expected a 2D array of shape (n_points, n_realizations), got {realizations.shape}."
        )

    n_pts, n_real = realizations.shape
    if n_real < 2:
        raise ValueError(
            f"Need at least 2 realizations to compute statistics, got {n_real}."
        )

    p_low, p_high = percentiles
    e_type = np.mean(realizations, axis=1)
    m_type = np.median(realizations, axis=1)
    cond_var = np.var(realizations, axis=1, ddof=1)
    cond_std = np.sqrt(cond_var)
    p_lower_vals = np.percentile(realizations, p_low, axis=1)
    p_upper_vals = np.percentile(realizations, p_high, axis=1)

    data = {
        "e_type": e_type,
        "m_type": m_type,
        "conditional_std": cond_std,
        "conditional_var": cond_var,
        f"p{int(p_low)}": p_lower_vals,
        f"p{int(p_high)}": p_upper_vals,
    }

    if cutoff_grade is not None:
        data["prob_exceedance"] = np.mean(realizations >= cutoff_grade, axis=1)

    df_out = pd.DataFrame(data)

    # Calculate smoothing ratio: Var(E-type) / Mean(Var(Realization))
    realization_variances = np.var(realizations, axis=0, ddof=1)
    mean_real_var = (
        float(np.mean(realization_variances)) if len(realization_variances) > 0 else 1.0
    )
    etype_var = float(np.var(e_type, ddof=1))
    smoothing_ratio = etype_var / mean_real_var if mean_real_var > 0 else 1.0

    df_out.attrs["smoothing_ratio"] = smoothing_ratio
    df_out.attrs["n_realizations"] = n_real
    df_out.attrs["n_points"] = n_pts
    df_out.attrs["limitations_note"] = (
        "E-type maps are smoothed conditional expectations. They fail to reproduce extreme "
        "grades or short-range spatial variance. Non-linear processes (e.g. pit limits, "
        "flow simulation) should be run directly on individual realizations."
    )
    return df_out
