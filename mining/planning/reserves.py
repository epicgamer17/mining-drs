"""Mineral reserve conversion, classification, reporting, and reconciliation routines."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd

from ..utils import round_significant_figures


def convert_resource_to_reserve(
    resource_df: pd.DataFrame,
    mining_dilution_pct: float,
    mining_recovery_pct: float,
    cutoff_grade: float,
    dilution_grade: float = 0.0,
    category_col: str = "category",
    grade_col: str = "grade",
    tonnes_col: str = "tonnes",
    metal_factor: float = 0.01,
    cutoff_type: Literal["rom", "in_situ"] = "rom",
) -> pd.DataFrame:
    """Converts classified Mineral Resources into Mineral Reserves applying Modifying Factors.

    Strict Regulatory Compliance Framework:
    ---------------------------------------
    Under CRIRSCO International Reporting Template (Clause 28), CIM Definition Standards (2014),
    CIM MRMR Best Practice Guidelines (§7.1–§7.7 on Modifying Factors), JORC Code (2012, Clause 29 on Modifying Factors and Ore Reserves), and
    SEC Regulation S-K 1300 (§229.1302(d)(4)) (TODO: Manually Verify):
    1. 'Measured' Mineral Resources convert into 'Proven' (or 'Proved') Mineral Reserves.
    2. 'Indicated' Mineral Resources convert into 'Probable' Mineral Reserves.
    3. 'Inferred' Mineral Resources CANNOT be converted into Mineral Reserves under any
       circumstances due to low geological confidence. Inferred material is strictly excluded.
    4. 'Unclassified' or waste blocks cannot be converted into Mineral Reserves.
    5. Applies Mining Dilution: waste or contact rock inadvertently blasted and hauled with ore,
       increasing run-of-mine tonnage and lowering delivered head grade.
    6. Applies Mining Recovery (Ore Loss): unrecovered ore due to blast scatter or
       stability pillars, reducing delivered tonnage.
    7. Cut-off Grade Application (CIM MRMR §7.2.1 & SME Mining Engineering Handbook Ch. 6.1) (TODO: Manually Verify):
       The economic cut-off grade represents the marginal economic threshold of the delivered
       Run-of-Mine (ROM) product at the processing plant gate. When mining dilution is added,
       wall-rock dilution lowers the head grade of the delivered ore. Under standard practice
       (`cutoff_type='rom'`, default), the economic cut-off criterion is tested against the
       delivered ROM grade (rom_grade >= cutoff_grade). Blocks whose diluted head grade falls
       below the cut-off cannot pay for processing and delivery, and are excluded from the reserve
       and audited in `attrs['excluded_subeconomic_diluted_tonnes']`. Alternatively, if the practitioner
       has pre-adjusted the in-situ cut-off for dilution (COG_insitu = COG_rom * (1 + Dilution)),
       `cutoff_type='in_situ'` applies the filter directly to in-situ grades.

    Parameters
    ----------
    resource_df : pd.DataFrame
        Classified block model or polygon table containing classification, grade, and tonnage.
    mining_dilution_pct : float
        Mining dilution percentage (e.g., 5.0 for 5% dilution). Required without default.
    mining_recovery_pct : float
        Mining extraction recovery percentage (e.g., 95.0 for 95% recovery, meaning 5% ore loss).
        Required without default.
    cutoff_grade : float
        Economic cut-off grade for reserve delineation. Required without default.
    dilution_grade : float, default 0.0
        Grade of the diluting waste or contact rock.
    category_col : str, default "category"
        Column containing resource classifications ('Measured', 'Indicated', 'Inferred').
    grade_col : str, default "grade"
        In-situ grade column name.
    tonnes_col : str, default "tonnes"
        In-situ tonnage column name.
    metal_factor : float, default 0.01
        Multiplier converting (grade * tonnes) to contained metal quantity.
        Default is 0.01 for percentage grades (% Cu). For g/t or ppm, use 1e-6 (or 1.0 for grams).
    cutoff_type : Literal["rom", "in_situ"], default "rom"
        Basis for economic cut-off grade evaluation:
        - "rom" (default, industry standard): Economic cut-off is applied to the delivered Run-of-Mine
          (ROM) diluted head grade (rom_grade >= cutoff_grade). Diluted blocks falling below cutoff
          are excluded as sub-economic.
        - "in_situ": Economic cut-off is applied directly to in-situ resource grades
          (in_situ_grade >= cutoff_grade). Use only if cutoff_grade has already been adjusted for dilution.

    Returns
    -------
    pd.DataFrame
        Run-of-Mine (ROM) Mineral Reserve DataFrame with columns:
        - 'reserve_category': 'Proven Reserve' or 'Probable Reserve'
        - 'rom_tonnes': Diluted and recovered ore tonnage delivered to plant
        - 'rom_grade': Diluted head grade delivered to plant
        - 'contained_metal': Contained metal after dilution and recovery
        - 'in_situ_tonnes', 'in_situ_grade': Original resource values before modifying factors
        - Spatial coordinate columns ('x', 'y', 'z') if present in resource_df.
    """
    for col in (category_col, grade_col, tonnes_col):
        if col not in resource_df.columns:
            raise ValueError(
                f"Required column '{col}' not found in resource DataFrame."
            )

    if mining_dilution_pct < 0.0:
        raise ValueError(
            f"Mining dilution cannot be negative, got {mining_dilution_pct}%"
        )
    if mining_recovery_pct <= 0.0 or mining_recovery_pct > 100.0:
        raise ValueError(
            f"Mining recovery must be in (0, 100]%, got {mining_recovery_pct}%"
        )
    if cutoff_grade < 0.0:
        raise ValueError(f"cutoff_grade cannot be negative, got {cutoff_grade}")
    if cutoff_type not in ("rom", "in_situ"):
        raise ValueError(f"cutoff_type must be 'rom' or 'in_situ', got '{cutoff_type}'")

    # Normalize category strings for robust matching
    cat_series = resource_df[category_col].astype(str).str.strip().str.capitalize()

    # Segregate and audit Inferred and Unclassified material
    is_meas = cat_series.str.startswith("Meas")
    is_ind = cat_series.str.startswith("Ind")
    is_inferred = cat_series.str.startswith("Infer")
    is_unclassified = ~(is_meas | is_ind | is_inferred)

    inferred_tonnes = float(resource_df.loc[is_inferred, tonnes_col].sum())
    unclassified_tonnes = float(resource_df.loc[is_unclassified, tonnes_col].sum())

    # Only Measured and Indicated resources are eligible for conversion
    eligible_mask = is_meas | is_ind

    # Candidate blocks: must be eligible classification and part of mineral resource (>= cutoff in-situ)
    above_insitu = eligible_mask & (resource_df[grade_col] >= cutoff_grade)
    res_subset = resource_df.loc[above_insitu].copy()

    if len(res_subset) == 0:
        empty_df = pd.DataFrame(
            columns=[
                "reserve_category",
                "rom_tonnes",
                "rom_grade",
                "contained_metal",
                "in_situ_tonnes",
                "in_situ_grade",
            ]
        )
        empty_df.attrs["excluded_inferred_tonnes"] = inferred_tonnes
        empty_df.attrs["excluded_unclassified_tonnes"] = unclassified_tonnes
        empty_df.attrs["excluded_subeconomic_diluted_tonnes"] = 0.0
        empty_df.attrs["excluded_subeconomic_diluted_metal"] = 0.0
        empty_df.attrs["excluded_subeconomic_insitu_tonnes"] = 0.0
        empty_df.attrs["excluded_subeconomic_insitu_metal"] = 0.0
        empty_df.attrs["mining_dilution_pct"] = mining_dilution_pct
        empty_df.attrs["mining_recovery_pct"] = mining_recovery_pct
        empty_df.attrs["cutoff_grade"] = cutoff_grade
        empty_df.attrs["cutoff_type"] = cutoff_type
        empty_df.attrs["metal_factor"] = metal_factor
        return empty_df

    # In-situ values of candidate blocks
    t_insitu = res_subset[tonnes_col].to_numpy(dtype=float)
    g_insitu = res_subset[grade_col].to_numpy(dtype=float)

    # 1. Apply Mining Dilution:
    # T_dil = T_insitu * (1 + Dilution)
    # g_dil = (T_insitu * g_insitu + T_waste * g_waste) / T_dil
    dil_frac = mining_dilution_pct / 100.0
    t_diluted = t_insitu * (1.0 + dil_frac)
    t_waste = t_diluted - t_insitu
    g_diluted = (t_insitu * g_insitu + t_waste * float(dilution_grade)) / np.maximum(
        1e-9, t_diluted
    )

    # 2. Apply Mining Recovery (Ore Loss):
    # T_rom = T_diluted * Mining_Recovery
    # g_rom = g_diluted (ore loss drops mass, but does not alter blended head grade)
    rec_frac = mining_recovery_pct / 100.0
    t_rom = t_diluted * rec_frac
    g_rom = g_diluted
    contained_metal = t_rom * g_rom * metal_factor

    # 3. Apply Economic Cut-off Grade Criterion (CIM MRMR §7.2.1 / SME Handbook Ch. 6.1) (TODO: Manually Verify)
    if cutoff_type == "rom":
        economic_mask = g_rom >= cutoff_grade
    else:
        economic_mask = np.ones(len(res_subset), dtype=bool)

    # Audit candidate blocks that fell below cutoff after dilution
    subecon_mask = ~economic_mask
    excluded_subecon_diluted_tonnes = float(np.sum(t_rom[subecon_mask]))
    excluded_subecon_diluted_metal = float(np.sum(contained_metal[subecon_mask]))
    excluded_subecon_insitu_tonnes = float(np.sum(t_insitu[subecon_mask]))
    excluded_subecon_insitu_metal = float(
        np.sum((t_insitu * g_insitu * metal_factor)[subecon_mask])
    )

    if not np.any(economic_mask):
        empty_df = pd.DataFrame(
            columns=[
                "reserve_category",
                "rom_tonnes",
                "rom_grade",
                "contained_metal",
                "in_situ_tonnes",
                "in_situ_grade",
            ]
        )
        empty_df.attrs["excluded_inferred_tonnes"] = inferred_tonnes
        empty_df.attrs["excluded_unclassified_tonnes"] = unclassified_tonnes
        empty_df.attrs["excluded_subeconomic_diluted_tonnes"] = (
            excluded_subecon_diluted_tonnes
        )
        empty_df.attrs["excluded_subeconomic_diluted_metal"] = (
            excluded_subecon_diluted_metal
        )
        empty_df.attrs["excluded_subeconomic_insitu_tonnes"] = (
            excluded_subecon_insitu_tonnes
        )
        empty_df.attrs["excluded_subeconomic_insitu_metal"] = (
            excluded_subecon_insitu_metal
        )
        empty_df.attrs["mining_dilution_pct"] = mining_dilution_pct
        empty_df.attrs["mining_recovery_pct"] = mining_recovery_pct
        empty_df.attrs["cutoff_grade"] = cutoff_grade
        empty_df.attrs["cutoff_type"] = cutoff_type
        empty_df.attrs["metal_factor"] = metal_factor
        return empty_df

    # Map categories strictly to reserve classifications for economic blocks
    subset_cats = cat_series.loc[above_insitu].iloc[economic_mask]
    reserve_cats = np.empty(int(np.sum(economic_mask)), dtype=object)

    subset_meas = subset_cats.str.startswith("Meas")
    subset_ind = subset_cats.str.startswith("Ind")

    reserve_cats[subset_meas.to_numpy()] = "Proven Reserve"
    reserve_cats[subset_ind.to_numpy()] = "Probable Reserve"

    econ_res_subset = res_subset.iloc[economic_mask].copy()

    reserve_df = pd.DataFrame(
        {
            "reserve_category": reserve_cats,
            "rom_tonnes": t_rom[economic_mask],
            "rom_grade": g_rom[economic_mask],
            "contained_metal": contained_metal[economic_mask],
            "in_situ_tonnes": t_insitu[economic_mask],
            "in_situ_grade": g_insitu[economic_mask],
        },
        index=econ_res_subset.index,
    )

    # Preserve spatial coordinates if present
    for coord in ("x", "y", "z", "easting", "northing", "elevation"):
        if coord in econ_res_subset.columns:
            reserve_df[coord] = econ_res_subset[coord]

    # Attach conversion audit metadata
    reserve_df.attrs["excluded_inferred_tonnes"] = inferred_tonnes
    reserve_df.attrs["excluded_unclassified_tonnes"] = unclassified_tonnes
    reserve_df.attrs["excluded_subeconomic_diluted_tonnes"] = (
        excluded_subecon_diluted_tonnes
    )
    reserve_df.attrs["excluded_subeconomic_diluted_metal"] = (
        excluded_subecon_diluted_metal
    )
    reserve_df.attrs["excluded_subeconomic_insitu_tonnes"] = (
        excluded_subecon_insitu_tonnes
    )
    reserve_df.attrs["excluded_subeconomic_insitu_metal"] = (
        excluded_subecon_insitu_metal
    )
    reserve_df.attrs["mining_dilution_pct"] = mining_dilution_pct
    reserve_df.attrs["mining_recovery_pct"] = mining_recovery_pct
    reserve_df.attrs["cutoff_grade"] = cutoff_grade
    reserve_df.attrs["cutoff_type"] = cutoff_type
    reserve_df.attrs["metal_factor"] = metal_factor
    return reserve_df


def classify_reserve_status(
    block_model: pd.DataFrame,
    cutoff_grade: float,
    mining_dilution_pct: float = 0.0,
    mining_recovery_pct: float = 100.0,
    dilution_grade: float = 0.0,
    category_col: str = "category",
    grade_col: str = "grade",
    tonnes_col: str = "tonnes",
    cutoff_type: Literal["rom", "in_situ"] = "rom",
    status_col: str = "status",
) -> pd.DataFrame:
    """Classifies every block in a 3D block model into CIM / JORC Mineral Reserve statuses.

    Produces a 1-to-1 spatial table where every block is assigned one of the 4 regulatory statuses:
    1. 'Proven Reserve': Measured mineral resource meeting economic modifying factor cut-off.
    2. 'Probable Reserve': Indicated mineral resource meeting economic modifying factor cut-off.
    3. 'Inferred Resource (Excluded)': Inferred mineral resource strictly prohibited from reserve
       conversion under CRIRSCO / CIM / JORC reporting standards (TODO: Manually Verify).
    4. 'Sub-Economic / Waste': Blocks falling below economic cut-off grade or unclassified waste.

    Parameters
    ----------
    block_model : pd.DataFrame
        Classified block model table containing spatial coordinates, resource category, and grades.
    cutoff_grade : float
        Economic cut-off grade for reserve delineation.
    mining_dilution_pct : float, default 0.0
        Mining dilution percentage applied to candidate ore.
    mining_recovery_pct : float, default 100.0
        Mining recovery percentage applied to candidate ore.
    dilution_grade : float, default 0.0
        Grade of diluting material.
    category_col : str, default "category"
        Resource classification column ('Measured', 'Indicated', 'Inferred', 'Unclassified').
    grade_col : str, default "grade"
        Block grade column name.
    tonnes_col : str, default "tonnes"
        Block tonnage column name.
    cutoff_type : Literal["rom", "in_situ"], default "rom"
        Cut-off application basis.
    status_col : str, default "status"
        Name of the resulting status column.

    Returns
    -------
    pd.DataFrame
        Copy of block_model with the new status column populated for 100% of blocks.
    """
    if block_model.empty:
        raise ValueError("block_model cannot be empty.")
    for req in [category_col, grade_col, tonnes_col]:
        if req not in block_model.columns:
            raise ValueError(f"Required column '{req}' not found in block_model.")

    res_df = convert_resource_to_reserve(
        resource_df=block_model,
        mining_dilution_pct=mining_dilution_pct,
        mining_recovery_pct=mining_recovery_pct,
        cutoff_grade=cutoff_grade,
        dilution_grade=dilution_grade,
        category_col=category_col,
        grade_col=grade_col,
        tonnes_col=tonnes_col,
        cutoff_type=cutoff_type,
    )
    df_out = block_model.copy()
    status_arr = np.full(len(df_out), "Sub-Economic / Waste", dtype=object)
    cat_series = df_out[category_col].astype(str).str.strip().str.lower()
    is_inferred = cat_series.str.startswith("infer")
    status_arr[is_inferred] = "Inferred Resource (Excluded)"
    status_arr[res_df.index] = res_df["reserve_category"]
    df_out[status_col] = status_arr
    df_out.attrs["total_blocks"] = len(df_out)
    df_out.attrs["proven_count"] = int((status_arr == "Proven Reserve").sum())
    df_out.attrs["probable_count"] = int((status_arr == "Probable Reserve").sum())
    df_out.attrs["inferred_excluded_count"] = int(
        (status_arr == "Inferred Resource (Excluded)").sum()
    )
    df_out.attrs["subeconomic_waste_count"] = int(
        (status_arr == "Sub-Economic / Waste").sum()
    )
    df_out.attrs["reserve_df"] = res_df
    return df_out


def format_reserve_statement(
    reserve_df: pd.DataFrame,
    cutoff_grade: float,
    mining_dilution_pct: float,
    mining_recovery_pct: float,
    commodity_price: str,
    metallurgical_recovery: float,
    category_col: str = "reserve_category",
    grade_col: str = "rom_grade",
    tonnes_col: str = "rom_tonnes",
    grade_unit: str = "% Cu",
    tonnage_unit: str = "Mt",
    metal_unit: str = "kt",
    metal_factor: float = 0.01,
    rpeee_constraint: str = "Constrained within engineered final pit design",
    point_of_reference: str = "Run-of-Mine (ROM) delivered to processing facility",
    sig_figs: Optional[dict[str, int]] = None,
) -> pd.DataFrame:
    """Formats an official NI 43-101 / JORC compliant Mineral Reserve Statement (TODO: Manually Verify).

    Enforces:
    - Segregation into Proven, Probable, and Total Proven + Probable reserves.
    - Tiered significant figures rounding to eliminate false precision.
    - Mandatory regulatory footnotes disclosing all applied Modifying Factors.
    - Mandatory Point of Reference: Discloses the reference point (e.g., Run-of-Mine delivered to
      processing facility, plant feed, or marketable product) under SEC Regulation S-K 1300
      (§229.1303(b)(1)), JORC Code (Clause 35), and CRIRSCO Template (Clause 38) (TODO: Manually Verify).

    Parameters
    ----------
    reserve_df : pd.DataFrame
        Mineral reserve DataFrame generated by convert_resource_to_reserve.
    cutoff_grade : float
        Cut-off grade used for reserve delineation. Required without default.
    mining_dilution_pct : float
        Mining dilution percentage applied. Required without default.
    mining_recovery_pct : float
        Mining recovery percentage applied. Required without default.
    commodity_price : str
        Commodity price disclosure (e.g., "$3.80/lb Cu"). Required without default.
    metallurgical_recovery : float
        Metallurgical recovery percentage (e.g., 88.0). Required without default.
    category_col : str, default "reserve_category"
        Column indicating reserve classification.
    grade_col : str, default "rom_grade"
        Run-of-mine grade column name.
    tonnes_col : str, default "rom_tonnes"
        Run-of-mine tonnage column name.
    grade_unit : str, default "% Cu"
        Grade display unit.
    tonnage_unit : str, default "Mt"
        Tonnage display unit ("t", "kt", "Mt").
    metal_unit : str, default "kt"
        Contained metal display unit.
    metal_factor : float, default 0.01
        Multiplier to convert (grade * tonnes) to raw metal tonnes. Default 0.01 for %.
    rpeee_constraint : str, default "Constrained within engineered final pit design"
        Engineering design constraint statement.
    point_of_reference : str, default "Run-of-Mine (ROM) delivered to processing facility"
        Mandatory reference point under SEC S-K 1300 (§229.1303(b)(1)) and
        CRIRSCO Template (Clause 38) / JORC Code (Clause 35) (TODO: Manually Verify).
    sig_figs : dict, optional
        Custom significant figures per category.

    Returns
    -------
    pd.DataFrame
        Formatted Mineral Reserve Statement with attached compliance footnotes.
    """
    for col in (category_col, grade_col, tonnes_col):
        if col not in reserve_df.columns:
            raise ValueError(f"Required column '{col}' not found in reserve DataFrame.")

    if not isinstance(point_of_reference, str) or not point_of_reference.strip():
        raise ValueError(
            "point_of_reference must be a non-empty string specifying the reference point "
            "(e.g., 'Run-of-Mine (ROM) delivered to processing facility', 'Plant feed', or 'Marketable product') "
            "in compliance with SEC Regulation S-K 1300 (§229.1303(b)(1)) and CRIRSCO / JORC standards."
        )
    ref_point = point_of_reference.strip()

    default_sig_figs = {
        "Proven Reserve": 3,
        "Probable Reserve": 2,
        "Total Proven + Probable": 3,
    }
    if sig_figs:
        default_sig_figs.update(sig_figs)

    # Unit scaling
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

    rows = []
    # 1. Proven Reserves
    prov_mask = reserve_df[category_col].astype(str).str.strip().str.startswith("Prov")
    prov_df = reserve_df.loc[prov_mask]

    t_prov = float(prov_df[tonnes_col].sum())
    g_prov = (
        float((prov_df[tonnes_col] * prov_df[grade_col]).sum() / max(1e-9, t_prov))
        if t_prov > 0
        else 0.0
    )
    m_prov = t_prov * g_prov * metal_factor if t_prov > 0 else 0.0

    # 2. Probable Reserves
    prob_mask = reserve_df[category_col].astype(str).str.strip().str.startswith("Prob")
    prob_df = reserve_df.loc[prob_mask]

    t_prob = float(prob_df[tonnes_col].sum())
    g_prob = (
        float((prob_df[tonnes_col] * prob_df[grade_col]).sum() / max(1e-9, t_prob))
        if t_prob > 0
        else 0.0
    )
    m_prob = t_prob * g_prob * metal_factor if t_prob > 0 else 0.0

    # 3. Total Proven + Probable
    t_tot = t_prov + t_prob
    g_tot = (
        float((t_prov * g_prov + t_prob * g_prob) / max(1e-9, t_tot))
        if t_tot > 0
        else 0.0
    )
    m_tot = m_prov + m_prob

    for cat_name, t_val, g_val, m_val in [
        ("Proven Reserve", t_prov, g_prov, m_prov),
        ("Probable Reserve", t_prob, g_prob, m_prob),
        ("Total Proven + Probable", t_tot, g_tot, m_tot),
    ]:
        n_sf = default_sig_figs.get(cat_name, 3)
        rows.append(
            {
                "Classification": cat_name,
                f"Cutoff ({grade_unit})": f"{cutoff_grade:.2f}",
                f"Tonnage ({tonnage_unit})": round_significant_figures(
                    t_val / t_scale, n_sf
                ),
                f"Grade ({grade_unit})": round_significant_figures(g_val, n_sf),
                f"Contained Metal ({metal_unit})": round_significant_figures(
                    m_val / m_scale, n_sf
                ),
            }
        )

    statement_df = pd.DataFrame(rows)

    # Mandatory CIM / JORC / SEC S-K 1300 Compliance Footnotes (TODO: Manually Verify)
    footnotes = [
        "1. Mineral Reserves are reported in accordance with CIM Definition Standards (2014) / JORC Code (2012) (TODO: Manually Verify).",
        "2. Tonnages, grades, and contained metal are rounded to reflect relative uncertainty. Totals may not sum due to rounding.",
        "3. Mineral Reserves represent the economically mineable part of Measured and Indicated Mineral Resources demonstrated by at least a Pre-Feasibility Study.",
        (
            f"4. Modifying Factors applied: Mining Dilution = {mining_dilution_pct:.1f}%, Mining Recovery = {mining_recovery_pct:.1f}%, "
            f"Metallurgical Recovery = {metallurgical_recovery:.1f}%, Base Cutoff Grade = {cutoff_grade:.2f}{grade_unit}, Commodity Price = {commodity_price}."
        ),
        f"5. {rpeee_constraint}.",
        f"6. Point of Reference: {ref_point} in compliance with SEC Regulation S-K 1300 (§229.1303(b)(1)) and CRIRSCO / JORC standards (TODO: Manually Verify).",
    ]
    statement_df.attrs["footnotes"] = footnotes
    statement_df.attrs["point_of_reference"] = ref_point
    statement_df.attrs["metal_factor"] = metal_factor
    return statement_df


# =============================================================================
# STAGE 5: PRODUCTION RECONCILIATION (PARKER F1, F2, F3 MINE-TO-MILL FACTORS)
# =============================================================================


def reconcile_production_to_reserve(
    reserve_data: Union[pd.DataFrame, Dict[str, float]],
    plant_data: Union[pd.DataFrame, Dict[str, float]],
    grade_control_data: Optional[Union[pd.DataFrame, Dict[str, float]]] = None,
    stockpile_data: Optional[Union[pd.DataFrame, Dict[str, float]]] = None,
    tonnes_col: str = "tonnes",
    grade_col: str = "grade",
    period_col: Optional[str] = None,
    grade_unit: str = "% Cu",
) -> pd.DataFrame:
    """Reconciles mine production against the long-term mineral reserve model.

    Implements the Harry Parker (2012) F1, F2, F3 reconciliation framework (TODO: Manually Verify):
    - F1 Factor (Model to Mine / Ore Selection):
      F1 = Metal(Grade Control) / Metal(Reserve)
      Measures reserve model accuracy and local estimation bias.
    - F2 Factor (Mine to Mill / Delivery Efficiency):
      F2 = Metal(Plant Received) / Metal(Grade Control)
      Measures mining execution: unplanned dilution, ore loss, and misrouting.
    - F3 Factor (Total System Reconciliation):
      F3 = F1 * F2 = Metal(Plant Received) / Metal(Reserve)
      Measures total value chain health and cash-flow delivery.

    Stockpile Accounting (Harry Parker 2012 §4 & SME Mining Engineering Handbook §13) (TODO: Manually Verify):
    In operating mines, ore mined does not necessarily equal ore processed in the same period
    due to ROM stockpiling, low-grade blending pads, and stockpile drawdowns.
    Without explicit stockpile accounting, stockpiling produces false-alarm drops in F2 (apparent ore loss),
    while reclaim produces false-alarm surges in F2 (phantom metal creation).
    When `stockpile_data` is provided, conservation of mass is applied:
      Delta Stockpile = Closing Inventory - Opening Inventory = Additions - Reclaims
      Adjusted Plant Delivery = Plant Received + Delta Stockpile
      F2_adj = Metal(Adjusted Plant) / Metal(Grade Control)
      F3_adj = Metal(Adjusted Plant) / Metal(Reserve)

    Parameters
    ----------
    reserve_data : pd.DataFrame or dict
        Predicted reserve model feed (tonnes, grade).
    plant_data : pd.DataFrame or dict
        Actual received plant/mill feed (weightometer tonnes, assayed head grade).
    grade_control_data : pd.DataFrame or dict, optional
        Short-term grade control / blasthole model (delineated/trucked ore).
    stockpile_data : pd.DataFrame or dict, optional
        Intermediate stockpile inventory or movement data. If None, assumes direct
        mine-to-mill delivery (no stockpiling). Accepts any of 3 standard industry formats:
        1. Opening/closing balances: 'opening_tonnes', 'opening_grade', 'closing_tonnes', 'closing_grade'
        2. Movement flows: 'added_tonnes', 'added_grade', 'reclaimed_tonnes', 'reclaimed_grade'
        3. Direct net deltas: 'delta_tonnes', and ('delta_grade' or 'delta_metal')
    tonnes_col : str, default "tonnes"
        Tonnage column name.
    grade_col : str, default "grade"
        Grade column name.
    period_col : str, optional
        Production period column (e.g. "month", "quarter", "year").
        If omitted or single record, treats data as a single global reconciliation.
    grade_unit : str, default "% Cu"
        Grade unit label.

    Returns
    -------
    pd.DataFrame
        Reconciliation summary table per period (plus Total row) with F1, F2, F3
        factors and component ratios. If stockpile_data is provided, includes both
        unadjusted and stockpile-adjusted factors. Attributes (.attrs) contain cumulative metrics
        and the value chain health diagnosis.
    """

    def _to_df(data: Union[pd.DataFrame, Dict[str, float]]) -> pd.DataFrame:
        if isinstance(data, dict):
            return pd.DataFrame([data])
        return data.copy()

    def _extract_stockpile_delta(
        sp_row: pd.Series, g_scale: float
    ) -> Tuple[float, float]:
        """Extracts (delta_tonnes, delta_metal) from a stockpile record."""
        # Format 1: Opening & closing inventory balances
        open_t = next(
            (
                c
                for c in sp_row.index
                if c in ("opening_tonnes", "open_tonnes", "opening_t", "open_t")
            ),
            None,
        )
        close_t = next(
            (
                c
                for c in sp_row.index
                if c in ("closing_tonnes", "close_tonnes", "closing_t", "close_t")
            ),
            None,
        )
        if open_t is not None and close_t is not None:
            open_g = next(
                (
                    c
                    for c in sp_row.index
                    if c in ("opening_grade", "open_grade", "opening_g", "open_g")
                ),
                None,
            )
            close_g = next(
                (
                    c
                    for c in sp_row.index
                    if c in ("closing_grade", "close_grade", "closing_g", "close_g")
                ),
                None,
            )
            if open_g is None or close_g is None:
                raise ValueError(
                    "Stockpile opening/closing balances require both tonnes and grade columns."
                )
            t_o, g_o = float(sp_row[open_t]), float(sp_row[open_g])
            t_c, g_c = float(sp_row[close_t]), float(sp_row[close_g])
            d_t = t_c - t_o
            d_m = (t_c * g_c - t_o * g_o) / g_scale
            return d_t, d_m

        # Format 2: Movement receipts and reclaims
        add_t = next(
            (
                c
                for c in sp_row.index
                if c
                in (
                    "added_tonnes",
                    "deposit_tonnes",
                    "inflow_tonnes",
                    "feed_tonnes",
                    "add_tonnes",
                )
            ),
            None,
        )
        rec_t = next(
            (
                c
                for c in sp_row.index
                if c
                in (
                    "reclaimed_tonnes",
                    "reclaim_tonnes",
                    "drawdown_tonnes",
                    "outflow_tonnes",
                )
            ),
            None,
        )
        if add_t is not None and rec_t is not None:
            add_g = next(
                (
                    c
                    for c in sp_row.index
                    if c
                    in (
                        "added_grade",
                        "deposit_grade",
                        "inflow_grade",
                        "feed_grade",
                        "add_grade",
                    )
                ),
                None,
            )
            rec_g = next(
                (
                    c
                    for c in sp_row.index
                    if c
                    in (
                        "reclaimed_grade",
                        "reclaim_grade",
                        "drawdown_grade",
                        "outflow_grade",
                    )
                ),
                None,
            )
            if add_g is None or rec_g is None:
                raise ValueError(
                    "Stockpile movement flows require both added/reclaimed tonnes and grade columns."
                )
            t_a, g_a = float(sp_row[add_t]), float(sp_row[add_g])
            t_r, g_r = float(sp_row[rec_t]), float(sp_row[rec_g])
            d_t = t_a - t_r
            d_m = (t_a * g_a - t_r * g_r) / g_scale
            return d_t, d_m

        # Format 3: Direct deltas
        d_t_col = next(
            (
                c
                for c in sp_row.index
                if c in ("delta_tonnes", "delta_t", "stockpile_delta_tonnes", "tonnes")
            ),
            None,
        )
        if d_t_col is not None:
            d_m_col = next(
                (
                    c
                    for c in sp_row.index
                    if c in ("delta_metal", "delta_m", "stockpile_delta_metal", "metal")
                ),
                None,
            )
            if d_m_col is not None:
                return float(sp_row[d_t_col]), float(sp_row[d_m_col])
            d_g_col = next(
                (
                    c
                    for c in sp_row.index
                    if c in ("delta_grade", "delta_g", "stockpile_delta_grade", "grade")
                ),
                None,
            )
            if d_g_col is not None:
                d_t = float(sp_row[d_t_col])
                d_g = float(sp_row[d_g_col])
                return d_t, d_t * (d_g / g_scale)

        raise ValueError(
            "stockpile_data must contain either opening/closing balances ('opening_tonnes', 'opening_grade', 'closing_tonnes', 'closing_grade'), "
            "movement flows ('added_tonnes', 'added_grade', 'reclaimed_tonnes', 'reclaimed_grade'), "
            "or net deltas ('delta_tonnes', 'delta_grade' / 'delta_metal')."
        )

    df_res = _to_df(reserve_data)
    df_plant = _to_df(plant_data)
    has_gc = grade_control_data is not None
    df_gc = _to_df(grade_control_data) if has_gc else None
    has_stockpile = stockpile_data is not None
    df_sp = _to_df(stockpile_data) if has_stockpile else None

    # Handle period identifier
    if period_col is None or period_col not in df_res.columns:
        p_col = "period"
        df_res[p_col] = [
            f"P{i+1}" if len(df_res) > 1 else "Total" for i in range(len(df_res))
        ]
        df_plant[p_col] = df_res[p_col].values
        if has_gc:
            df_gc[p_col] = df_res[p_col].values
        if has_stockpile:
            df_sp[p_col] = df_res[p_col].values
    else:
        p_col = period_col

    for df_chk, name in [(df_res, "reserve"), (df_plant, "plant")]:
        for col in (tonnes_col, grade_col):
            if col not in df_chk.columns:
                raise ValueError(f"Column '{col}' not found in {name} data.")
    if has_gc:
        for col in (tonnes_col, grade_col):
            if col not in df_gc.columns:
                raise ValueError(f"Column '{col}' not found in grade_control data.")
    if has_stockpile and p_col not in df_sp.columns:
        if len(df_sp) == len(df_res):
            df_sp[p_col] = df_res[p_col].values
        else:
            raise ValueError(
                f"Period column '{p_col}' not found in stockpile_data and length does not match reserve data."
            )

    grade_scale = 100.0 if "%" in grade_unit else 1.0

    # Ensure period ordering matches
    periods = df_res[p_col].tolist()
    records = []

    for p in periods:
        r_row = df_res[df_res[p_col] == p].iloc[0]
        p_row = df_plant[df_plant[p_col] == p].iloc[0]

        t_res = float(r_row[tonnes_col])
        g_res = float(r_row[grade_col])
        m_res = t_res * (g_res / grade_scale)

        t_plant = float(p_row[tonnes_col])
        g_plant = float(p_row[grade_col])
        m_plant = t_plant * (g_plant / grade_scale)

        rec = {
            "period": p,
            "reserve_tonnes": t_res,
            "reserve_grade": g_res,
            "reserve_metal": m_res,
            "plant_tonnes": t_plant,
            "plant_grade": g_plant,
            "plant_metal": m_plant,
        }

        if has_gc:
            gc_row = df_gc[df_gc[p_col] == p].iloc[0]
            t_gc = float(gc_row[tonnes_col])
            g_gc = float(gc_row[grade_col])
            m_gc = t_gc * (g_gc / grade_scale)

            rec["gc_tonnes"] = t_gc
            rec["gc_grade"] = g_gc
            rec["gc_metal"] = m_gc

            # F1: Reserve to Grade Control
            rec["f1_tonnes_ratio"] = t_gc / t_res if t_res > 0 else 1.0
            rec["f1_grade_ratio"] = g_gc / g_res if g_res > 0 else 1.0
            rec["f1_metal_factor"] = m_gc / m_res if m_res > 0 else 1.0

            # F2: Grade Control to Plant (Direct)
            rec["f2_tonnes_ratio"] = t_plant / t_gc if t_gc > 0 else 1.0
            rec["f2_grade_ratio"] = g_plant / g_gc if g_gc > 0 else 1.0
            rec["f2_metal_factor"] = m_plant / m_gc if m_gc > 0 else 1.0

        # F3: Reserve to Plant (Direct)
        rec["f3_tonnes_ratio"] = t_plant / t_res if t_res > 0 else 1.0
        rec["f3_grade_ratio"] = g_plant / g_res if g_res > 0 else 1.0
        rec["f3_metal_factor"] = m_plant / m_res if m_res > 0 else 1.0

        # Stockpile-adjusted reconciliation
        if has_stockpile:
            sp_match = df_sp[df_sp[p_col] == p]
            if sp_match.empty:
                raise ValueError(f"Period '{p}' not found in stockpile_data.")
            d_t, d_m = _extract_stockpile_delta(sp_match.iloc[0], grade_scale)
            d_g = (d_m / d_t) * grade_scale if d_t != 0 else 0.0

            t_plant_adj = t_plant + d_t
            m_plant_adj = m_plant + d_m
            g_plant_adj = (
                (m_plant_adj / t_plant_adj) * grade_scale if t_plant_adj > 0 else 0.0
            )

            rec["stockpile_delta_tonnes"] = d_t
            rec["stockpile_delta_grade"] = d_g
            rec["stockpile_delta_metal"] = d_m
            rec["plant_adj_tonnes"] = t_plant_adj
            rec["plant_adj_grade"] = g_plant_adj
            rec["plant_adj_metal"] = m_plant_adj

            if has_gc:
                rec["f2_adj_tonnes_ratio"] = t_plant_adj / t_gc if t_gc > 0 else 1.0
                rec["f2_adj_grade_ratio"] = g_plant_adj / g_gc if g_gc > 0 else 1.0
                rec["f2_adj_metal_factor"] = m_plant_adj / m_gc if m_gc > 0 else 1.0

            rec["f3_adj_tonnes_ratio"] = t_plant_adj / t_res if t_res > 0 else 1.0
            rec["f3_adj_grade_ratio"] = g_plant_adj / g_res if g_res > 0 else 1.0
            rec["f3_adj_metal_factor"] = m_plant_adj / m_res if m_res > 0 else 1.0

        records.append(rec)

    res_df = pd.DataFrame(records)

    # Compute Overall Total Row if multi-period
    if len(res_df) > 1:
        tot_t_res = float(res_df["reserve_tonnes"].sum())
        tot_m_res = float(res_df["reserve_metal"].sum())
        tot_g_res = (tot_m_res / tot_t_res) * grade_scale if tot_t_res > 0 else 0.0

        tot_t_plant = float(res_df["plant_tonnes"].sum())
        tot_m_plant = float(res_df["plant_metal"].sum())
        tot_g_plant = (
            (tot_m_plant / tot_t_plant) * grade_scale if tot_t_plant > 0 else 0.0
        )

        tot_rec = {
            "period": "Total",
            "reserve_tonnes": tot_t_res,
            "reserve_grade": tot_g_res,
            "reserve_metal": tot_m_res,
            "plant_tonnes": tot_t_plant,
            "plant_grade": tot_g_plant,
            "plant_metal": tot_m_plant,
        }

        if has_gc:
            tot_t_gc = float(res_df["gc_tonnes"].sum())
            tot_m_gc = float(res_df["gc_metal"].sum())
            tot_g_gc = (tot_m_gc / tot_t_gc) * grade_scale if tot_t_gc > 0 else 0.0

            tot_rec["gc_tonnes"] = tot_t_gc
            tot_rec["gc_grade"] = tot_g_gc
            tot_rec["gc_metal"] = tot_m_gc

            tot_rec["f1_tonnes_ratio"] = tot_t_gc / tot_t_res if tot_t_res > 0 else 1.0
            tot_rec["f1_grade_ratio"] = tot_g_gc / tot_g_res if tot_g_res > 0 else 1.0
            tot_rec["f1_metal_factor"] = tot_m_gc / tot_m_res if tot_m_res > 0 else 1.0

            tot_rec["f2_tonnes_ratio"] = tot_t_plant / tot_t_gc if tot_t_gc > 0 else 1.0
            tot_rec["f2_grade_ratio"] = tot_g_plant / tot_g_gc if tot_g_gc > 0 else 1.0
            tot_rec["f2_metal_factor"] = tot_m_plant / tot_m_gc if tot_m_gc > 0 else 1.0

        tot_rec["f3_tonnes_ratio"] = tot_t_plant / tot_t_res if tot_t_res > 0 else 1.0
        tot_rec["f3_grade_ratio"] = tot_g_plant / tot_g_res if tot_g_res > 0 else 1.0
        tot_rec["f3_metal_factor"] = tot_m_plant / tot_m_res if tot_m_res > 0 else 1.0

        if has_stockpile:
            tot_d_t = float(res_df["stockpile_delta_tonnes"].sum())
            tot_d_m = float(res_df["stockpile_delta_metal"].sum())
            tot_d_g = (tot_d_m / tot_d_t) * grade_scale if tot_d_t != 0 else 0.0
            tot_t_plant_adj = tot_t_plant + tot_d_t
            tot_m_plant_adj = tot_m_plant + tot_d_m
            tot_g_plant_adj = (
                (tot_m_plant_adj / tot_t_plant_adj) * grade_scale
                if tot_t_plant_adj > 0
                else 0.0
            )

            tot_rec["stockpile_delta_tonnes"] = tot_d_t
            tot_rec["stockpile_delta_grade"] = tot_d_g
            tot_rec["stockpile_delta_metal"] = tot_d_m
            tot_rec["plant_adj_tonnes"] = tot_t_plant_adj
            tot_rec["plant_adj_grade"] = tot_g_plant_adj
            tot_rec["plant_adj_metal"] = tot_m_plant_adj

            if has_gc:
                tot_rec["f2_adj_tonnes_ratio"] = (
                    tot_t_plant_adj / tot_t_gc if tot_t_gc > 0 else 1.0
                )
                tot_rec["f2_adj_grade_ratio"] = (
                    tot_g_plant_adj / tot_g_gc if tot_g_gc > 0 else 1.0
                )
                tot_rec["f2_adj_metal_factor"] = (
                    tot_m_plant_adj / tot_m_gc if tot_m_gc > 0 else 1.0
                )

            tot_rec["f3_adj_tonnes_ratio"] = (
                tot_t_plant_adj / tot_t_res if tot_t_res > 0 else 1.0
            )
            tot_rec["f3_adj_grade_ratio"] = (
                tot_g_plant_adj / tot_g_res if tot_g_res > 0 else 1.0
            )
            tot_rec["f3_adj_metal_factor"] = (
                tot_m_plant_adj / tot_m_res if tot_m_res > 0 else 1.0
            )

        res_df = pd.concat([res_df, pd.DataFrame([tot_rec])], ignore_index=True)

    # Attach summary attributes
    final_row = res_df.iloc[-1]
    f3_tot = float(final_row["f3_metal_factor"])
    f1_tot = float(final_row["f1_metal_factor"]) if has_gc else None
    f2_tot = float(final_row["f2_metal_factor"]) if has_gc else None

    if has_stockpile:
        res_df.attrs["stockpile_mode"] = "Inventory adjusted"
        f3_adj_tot = float(final_row["f3_adj_metal_factor"])
        res_df.attrs["f3_factor"] = f3_adj_tot
        res_df.attrs["f3_adjusted_factor"] = f3_adj_tot
        res_df.attrs["f3_unadjusted_factor"] = f3_tot
        if has_gc:
            f2_adj_tot = float(final_row["f2_adj_metal_factor"])
            res_df.attrs["f2_factor"] = f2_adj_tot
            res_df.attrs["f2_adjusted_factor"] = f2_adj_tot
            res_df.attrs["f2_unadjusted_factor"] = f2_tot
            res_df.attrs["f1_factor"] = f1_tot

        eval_f3 = f3_adj_tot
        suffix = " (stockpile-adjusted)"
    else:
        res_df.attrs["stockpile_mode"] = "Direct feed (no intermediate stockpiling)"
        res_df.attrs["f3_factor"] = f3_tot
        if has_gc:
            res_df.attrs["f1_factor"] = f1_tot
            res_df.attrs["f2_factor"] = f2_tot
        eval_f3 = f3_tot
        suffix = ""

    if 0.95 <= eval_f3 <= 1.05:
        health_status = f"EXCELLENT: Production is within +/-5% of reserve model (Bankable benchmark{suffix})."
    elif 0.90 <= eval_f3 <= 1.10:
        health_status = f"GOOD: Production is within +/-10% of reserve model{suffix}."
    elif eval_f3 < 0.90:
        health_status = f"WARNING: Metal under-performance (>10% deficit vs. reserve model{suffix}). Check dilution or over-smoothing."
    else:
        health_status = f"WARNING: Metal over-performance (>10% surplus vs. reserve model{suffix}). Check conservative bias or unmodeled ore."

    res_df.attrs["health_status"] = health_status
    res_df.attrs["grade_unit"] = grade_unit
    return res_df
