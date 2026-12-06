from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union
import warnings

import numpy as np
import pandas as pd
from scipy import stats


def analyze_capping_thresholds(
    composite_df: pd.DataFrame,
    grade_col: str = "grade",
    length_col: Optional[str] = "length",
    max_metal_loss_pct: Optional[float] = None,
    target_cv: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluates high-grade outlier concentration using Parrish (1997) Decile Analysis and cutting curves.

    Implements statutory high-grade capping diagnostics in accordance with CIM Exploration
    Best Practice Guidelines (2018), JORC Code (2012), and the SME Mining Engineering
    Handbook §4.3.4 (Parrish 1997; Rossi & Deutsch 2014) (TODO: Manually Verify).

    Methodology:
    1. Parrish Decile & Centile Analysis:
       - Sorts assays in ascending order and divides them into 10 equal deciles (10% of samples each).
       - Subdivides the top decile (90th-100th percentile) into 10 equal centiles (1% of samples each).
       - Evaluates Parrish's empirical risk criteria:
         * Decile 10 contains > 40% of total deposit metal (TODO: Manually Verify).
         * Centile 100 (top 1% of samples) contains > 10% of total deposit metal (TODO: Manually Verify).
         * Decile 10 mean / median ratio > 4.0, indicating extreme internal skewness (TODO: Manually Verify).
       - If any criterion is triggered, outlier smearing is mathematically confirmed and top-cutting
         is mandatory. Computes the Parrish recommended cap grade that restricts the top centile to <= 10%
         of total metal.
    2. Metal Loss & CV Cutting Curve:
       - Evaluates candidate capping thresholds from P85 up to the maximum sample assay.
       - Quantifies the trade-off between metal loss percentage and reduction in Coefficient of Variation (CV).
       - If max_metal_loss_pct or target_cv are provided by the user, computes the corresponding threshold.
       - Avoids hardcoded deposit-specific loss or CV targets in accordance with repository
         contribution standards.

    Parameters
    ----------
    composite_df : pd.DataFrame
        Table of composited drillhole intervals with assay grades.
    grade_col : str, default "grade"
        Grade column name in composite_df.
    length_col : str, optional, default "length"
        Interval length column name used for length-weighted metal accumulation.
    max_metal_loss_pct : float, optional
        User-specified maximum acceptable metal reduction percentage (e.g. 2.0% or 3.0%).
        If provided, determines the corresponding cap grade on the cutting curve.
    target_cv : float, optional
        User-specified target Coefficient of Variation after capping.
        If provided, determines the corresponding cap grade on the cutting curve.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing:
        - "parrish_deciles": pd.DataFrame of 10 deciles with grade ranges, sample counts, metal %, and mean/median.
        - "parrish_centiles": pd.DataFrame of 10 centiles for Decile 10 with grade ranges, metal %, and mean/median.
        - "parrish_capping_required": bool indicating whether Parrish criteria were triggered.
        - "parrish_rules": Dict[str, Any] detailing specific pass/fail outcomes for each Parrish rule.
        - "parrish_recommended_cap": Optional[float] indicating the cap grade satisfying Parrish limits.
        - "cutting_curve": pd.DataFrame with candidate cap grades, metal loss %, capped CV, and capped sample counts.
        - "loss_constrained_cap": Optional[float] if max_metal_loss_pct provided.
        - "cv_constrained_cap": Optional[float] if target_cv provided.
        - "recommended_cap_grade": Optional[float] synthesized threshold.
        - "compliance_summary": Comprehensive audit narrative formatted for NI 43-101 Item 14 reporting.
    """
    if not isinstance(composite_df, pd.DataFrame):
        raise TypeError(
            f"composite_df must be a pandas DataFrame, got {type(composite_df)}"
        )
    if len(composite_df) == 0:
        raise ValueError("composite_df cannot be empty.")
    if grade_col not in composite_df.columns:
        raise ValueError(f"Grade column '{grade_col}' not found in composite_df.")

    grades_raw = composite_df[grade_col].to_numpy(dtype=float)
    if length_col is not None and length_col in composite_df.columns:
        weights_raw = composite_df[length_col].to_numpy(dtype=float)
    else:
        weights_raw = np.ones(len(grades_raw), dtype=float)

    valid_mask = (
        np.isfinite(grades_raw)
        & np.isfinite(weights_raw)
        & (grades_raw >= 0)
        & (weights_raw > 0)
    )
    if not np.any(valid_mask):
        raise ValueError("No valid positive assay samples found for capping analysis.")

    grades = grades_raw[valid_mask]
    weights = weights_raw[valid_mask]
    n_samples = len(grades)

    # Sort ascending by grade
    sort_idx = np.argsort(grades)
    grades = grades[sort_idx]
    weights = weights[sort_idx]

    metal = grades * weights
    total_metal = float(np.sum(metal))
    total_weight = float(np.sum(weights))

    uncapped_mean = float(total_metal / total_weight) if total_weight > 0 else 0.0
    uncapped_var = (
        float(np.sum(weights * (grades - uncapped_mean) ** 2) / total_weight)
        if total_weight > 0
        else 0.0
    )
    uncapped_std = float(np.sqrt(uncapped_var))
    uncapped_cv = float(uncapped_std / uncapped_mean) if uncapped_mean > 0 else 0.0

    # 1. Parrish Deciles (up to 10 equal groups)
    n_dec_groups = min(10, n_samples)
    decile_indices = np.array_split(np.arange(n_samples), n_dec_groups)
    decile_rows = []
    for d_idx, idx_group in enumerate(decile_indices, 1):
        if len(idx_group) == 0:
            continue
        d_grades = grades[idx_group]
        d_weights = weights[idx_group]
        d_metal = float(np.sum(d_grades * d_weights))
        d_tonnes = float(np.sum(d_weights))
        d_mean = float(d_metal / d_tonnes) if d_tonnes > 0 else 0.0
        d_median = float(np.median(d_grades))
        d_ratio = float(d_mean / d_median) if d_median > 0 else 0.0
        metal_pct = float(d_metal / total_metal * 100.0) if total_metal > 0 else 0.0
        decile_rows.append(
            {
                "decile": d_idx,
                "sample_count": len(idx_group),
                "min_grade": float(np.min(d_grades)),
                "max_grade": float(np.max(d_grades)),
                "mean_grade": d_mean,
                "median_grade": d_median,
                "mean_median_ratio": d_ratio,
                "total_metal": d_metal,
                "metal_pct": metal_pct,
            }
        )
    deciles_df = pd.DataFrame(decile_rows)

    # 2. Parrish Centiles for Decile 10 (top 10% divided into up to 10 centiles)
    top_decile_indices = decile_indices[-1]
    if len(top_decile_indices) == 0:
        top_decile_indices = np.array([n_samples - 1])
    n_cent_groups = min(10, len(top_decile_indices))
    centile_indices = np.array_split(top_decile_indices, n_cent_groups)
    centile_rows = []
    start_centile_num = 101 - len(centile_indices)
    for c_offset, idx_group in enumerate(centile_indices):
        if len(idx_group) == 0:
            continue
        c_idx = start_centile_num + c_offset
        c_grades = grades[idx_group]
        c_weights = weights[idx_group]
        c_metal = float(np.sum(c_grades * c_weights))
        c_tonnes = float(np.sum(c_weights))
        c_mean = float(c_metal / c_tonnes) if c_tonnes > 0 else 0.0
        c_median = float(np.median(c_grades))
        c_ratio = float(c_mean / c_median) if c_median > 0 else 0.0
        metal_pct = float(c_metal / total_metal * 100.0) if total_metal > 0 else 0.0
        centile_rows.append(
            {
                "centile": c_idx,
                "sample_count": len(idx_group),
                "min_grade": float(np.min(c_grades)),
                "max_grade": float(np.max(c_grades)),
                "mean_grade": c_mean,
                "median_grade": c_median,
                "mean_median_ratio": c_ratio,
                "total_metal": c_metal,
                "metal_pct": metal_pct,
            }
        )
    if not centile_rows:
        centile_rows.append(
            {
                "centile": 100,
                "sample_count": 1,
                "min_grade": float(grades[-1]),
                "max_grade": float(grades[-1]),
                "mean_grade": float(grades[-1]),
                "median_grade": float(grades[-1]),
                "mean_median_ratio": 1.0,
                "total_metal": float(metal[-1]),
                "metal_pct": (
                    float(metal[-1] / total_metal * 100.0) if total_metal > 0 else 0.0
                ),
            }
        )
    centiles_df = pd.DataFrame(centile_rows)

    # 3. Parrish Criteria Assessment
    d10 = deciles_df.iloc[-1]
    c100 = centiles_df.iloc[-1]

    rule1_d10_metal = bool(d10["metal_pct"] > 40.0)
    rule2_c100_metal = bool(c100["metal_pct"] > 10.0)
    rule3_d10_skew = bool(d10["mean_median_ratio"] > 4.0)

    parrish_capping_required = rule1_d10_metal or rule2_c100_metal or rule3_d10_skew
    parrish_rules = {
        "rule1_decile10_metal_gt_40pct": {
            "triggered": rule1_d10_metal,
            "observed_value": float(d10["metal_pct"]),
            "threshold": 40.0,
            "status": "FAIL (High-grade concentration)" if rule1_d10_metal else "PASS",
        },
        "rule2_centile100_metal_gt_10pct": {
            "triggered": rule2_c100_metal,
            "observed_value": float(c100["metal_pct"]),
            "threshold": 10.0,
            "status": (
                "FAIL (Nugget effect / extreme outlier)" if rule2_c100_metal else "PASS"
            ),
        },
        "rule3_decile10_skewness_gt_4": {
            "triggered": rule3_d10_skew,
            "observed_value": float(d10["mean_median_ratio"]),
            "threshold": 4.0,
            "status": "FAIL (Extreme internal skewness)" if rule3_d10_skew else "PASS",
        },
    }

    # 4. Parrish Recommended Cap Grade calculation
    parrish_recommended_cap = None
    if parrish_capping_required:
        min_test_cap = (
            float(d10["min_grade"])
            if d10["min_grade"] < np.max(grades)
            else float(np.percentile(grades, 50.0))
        )
        test_caps = np.linspace(min_test_cap, float(np.max(grades)), 500)
        c100_idx = centile_indices[-1]
        d10_idx = top_decile_indices

        for cap_cand in test_caps:
            capped_g = np.minimum(grades, cap_cand)
            m_total_cap = float(np.sum(capped_g * weights))
            if m_total_cap <= 0:
                continue
            m_c100_cap = float(np.sum(capped_g[c100_idx] * weights[c100_idx]))
            m_d10_cap = float(np.sum(capped_g[d10_idx] * weights[d10_idx]))
            pct_c100 = m_c100_cap / m_total_cap * 100.0
            pct_d10 = m_d10_cap / m_total_cap * 100.0

            if pct_c100 <= 10.0 and pct_d10 <= 40.0:
                parrish_recommended_cap = float(round(cap_cand, 3))
                break
        if parrish_recommended_cap is None:
            parrish_recommended_cap = float(round(min_test_cap, 3))

    # 5. Cutting Curve generation
    p85 = float(np.percentile(grades, 85.0))
    max_g = float(np.max(grades))
    curve_candidates = np.unique(np.linspace(p85, max_g, 100))
    curve_rows = []
    loss_cap = None
    cv_cap = None

    for cand in curve_candidates:
        capped_g = np.minimum(grades, cand)
        m_cap = float(np.sum(capped_g * weights))
        loss_pct = (
            float((total_metal - m_cap) / total_metal * 100.0)
            if total_metal > 0
            else 0.0
        )
        n_cap = int(np.sum(grades > cand))
        pct_cap = float(n_cap / n_samples * 100.0)

        mean_c = float(m_cap / total_weight) if total_weight > 0 else 0.0
        var_c = (
            float(np.sum(weights * (capped_g - mean_c) ** 2) / total_weight)
            if total_weight > 0
            else 0.0
        )
        std_c = float(np.sqrt(var_c))
        cv_c = float(std_c / mean_c) if mean_c > 0 else 0.0

        curve_rows.append(
            {
                "cap_grade": float(cand),
                "metal_loss_pct": loss_pct,
                "samples_capped_count": n_cap,
                "samples_capped_pct": pct_cap,
                "capped_mean": mean_c,
                "capped_cv": cv_c,
            }
        )

    cutting_df = pd.DataFrame(curve_rows)

    if max_metal_loss_pct is not None and max_metal_loss_pct > 0:
        valid_loss = cutting_df[cutting_df["metal_loss_pct"] <= max_metal_loss_pct]
        if len(valid_loss) > 0:
            loss_cap = float(valid_loss.iloc[0]["cap_grade"])

    if target_cv is not None and target_cv > 0:
        valid_cv = cutting_df[cutting_df["capped_cv"] <= target_cv]
        if len(valid_cv) > 0:
            cv_cap = float(valid_cv.iloc[-1]["cap_grade"])

    # Final synthesized recommendation
    if parrish_capping_required:
        recommended_cap = parrish_recommended_cap
    elif loss_cap is not None:
        recommended_cap = loss_cap
    elif cv_cap is not None:
        recommended_cap = cv_cap
    else:
        recommended_cap = None

    recom_pct = (
        float(np.mean(grades <= recommended_cap) * 100.0)
        if recommended_cap is not None and n_samples > 0
        else None
    )

    verdict_str = (
        "CAPPING REQUIRED"
        if parrish_capping_required
        else "NO CAPPING REQUIRED (Well-behaved)"
    )
    pct_str = (
        f" (approx. {recom_pct:.1f}th percentile)" if recom_pct is not None else ""
    )
    recom_str = (
        f"{recommended_cap:.2f}{pct_str}" if recommended_cap is not None else "None"
    )
    compliance_summary = (
        f"Parrish (1997) High-Grade Outlier Analysis ({n_samples} samples, mean {uncapped_mean:.2f}, CV {uncapped_cv:.2f}):\n"
        f"  • Verdict: {verdict_str}\n"
        f"  • Decile 10 Metal Share: {d10['metal_pct']:.1f}% (Parrish Threshold: 40.0% -> {parrish_rules['rule1_decile10_metal_gt_40pct']['status']})\n"
        f"  • Centile 100 Metal Share: {c100['metal_pct']:.1f}% (Parrish Threshold: 10.0% -> {parrish_rules['rule2_centile100_metal_gt_10pct']['status']})\n"
        f"  • Decile 10 Mean/Median Ratio: {d10['mean_median_ratio']:.2f} (Threshold: 4.00 -> {parrish_rules['rule3_decile10_skewness_gt_4']['status']})\n"
        f"  • Recommended Cap Grade: {recom_str}\n"
        f"  • Statutory Guidance: In accordance with CIM Exploration Guidelines (2018) and JORC Code (2012) "
        f"(TODO: Manually Verify), top-cutting mitigates artificial grade balloons during linear kriging without "
        f"arbitrary metal destruction."
    )

    return {
        "parrish_deciles": deciles_df,
        "parrish_centiles": centiles_df,
        "parrish_capping_required": parrish_capping_required,
        "parrish_rules": parrish_rules,
        "parrish_recommended_cap": parrish_recommended_cap,
        "cutting_curve": cutting_df,
        "loss_constrained_cap": loss_cap,
        "cv_constrained_cap": cv_cap,
        "recommended_cap_grade": recommended_cap,
        "recommended_cap_percentile": recom_pct,
        "compliance_summary": compliance_summary,
    }


def apply_grade_capping(
    composite_df: pd.DataFrame,
    cap_grade: Optional[Union[float, str]] = None,
    percentile: Optional[float] = None,
    grade_col: str = "grade",
    length_col: Optional[str] = "length",
    output_col: str = "capped_grade",
) -> pd.DataFrame:
    """Applies statistical top-cutting (capping) to composited drillhole intervals.

    Mitigates the Proportional Effect and prevents erratic high-grade outliers from
    smearing artificial grade balloons across neighboring mining blocks during
    spatial estimation (CIM Exploration Guidelines 2018; JORC 2012) (TODO: Manually Verify).

    Parameters
    ----------
    composite_df : pd.DataFrame
        Composited drillhole intervals. Capping must always follow compositing.
    cap_grade : float or "auto", optional
        - If numeric (float): explicit maximum grade threshold clamped at cap_grade.
        - If "auto": runs Parrish (1997) Decile Analysis and cutting curve analysis automatically, # TODO: maybe don't allow auto for cap grade, and just a float, the user can call the analysis and pass the computed one on there own
          applying the recommended threshold.
        - If None (and percentile is None): applies NO capping (retains raw grades) and emits
          a UserWarning.
    percentile : float, optional
        Percentile threshold (e.g., 99.0 or 99.5) to compute cap_grade if cap_grade is not provided.
    grade_col : str, default "grade"
        Grade column name in composite_df.
    length_col : str, optional, default "length"
        Interval length column used for calculating length-weighted metal reduction.
    output_col : str, default "capped_grade"
        Column name to store the capped grades in the returned DataFrame.

    Returns
    -------
    pd.DataFrame
        Copy of composite_df with output_col containing capped grades and
        comprehensive audit metadata attached in .attrs["capping_summary"].
    """
    if grade_col not in composite_df.columns:
        raise ValueError(f"Grade column '{grade_col}' not found in DataFrame.")

    grades = composite_df[grade_col].to_numpy(dtype=float)
    if len(grades) == 0:
        res = composite_df.copy()
        res[output_col] = grades
        return res

    if cap_grade is not None and percentile is not None:
        raise ValueError(
            "Cannot specify both 'cap_grade' and 'percentile'. Choose either an explicit "
            "cap_grade (or 'auto'), or an explicit percentile."
        )

    cap_val = None
    if cap_grade is None and percentile is None:
        warnings.warn(
            "No grade capping applied (cap_grade=None and percentile=None). "
            "Raw high-grade outliers are retained, which may cause localized grade overestimation "
            "during spatial interpolation.",
            UserWarning,
            stacklevel=2,
        )
        capped_grades = grades.copy()
    elif isinstance(cap_grade, str):
        if cap_grade == "auto":
            analysis = analyze_capping_thresholds(
                composite_df,
                grade_col=grade_col,
                length_col=length_col,
            )
            cap_val = analysis["recommended_cap_grade"]
            if cap_val is not None:
                capped_grades = np.minimum(grades, cap_val)
            else:
                capped_grades = grades.copy()
        else:
            raise ValueError(
                f"Invalid string for cap_grade: '{cap_grade}'. Must be 'auto' or a numeric value."
            )
    elif cap_grade is not None:
        if cap_grade <= 0:
            raise ValueError(f"cap_grade must be strictly positive, got {cap_grade}")
        cap_val = float(cap_grade)
        capped_grades = np.minimum(grades, cap_val)
    elif percentile is not None:
        if not (0.0 < percentile <= 100.0):
            raise ValueError(f"Percentile must be in (0, 100], got {percentile}")
        warnings.warn(
            f"Capping by a fixed percentile ({percentile:.1f}%) is sensitive to drillhole spacing and "
            "exploration clustering bias. Best practice (CIM / JORC / SME Handbook §4.3.4) (TODO: Manually Verify) "
            "recommends capping at an explicit geological grade threshold (or using cap_grade='auto' with "
            "Parrish decile analysis) rather than a blind percentile cut.",
            UserWarning,
            stacklevel=2,
        )
        cap_val = float(np.percentile(grades, percentile))
        capped_grades = np.minimum(grades, cap_val)
    else:
        capped_grades = grades.copy()

    # Weights for metal calculation
    if length_col is not None and length_col in composite_df.columns:
        weights = composite_df[length_col].to_numpy(dtype=float)
    else:
        weights = np.ones(len(grades), dtype=float)

    uncapped_metal = float((weights * grades).sum())
    capped_metal = float((weights * capped_grades).sum())
    metal_reduction_pct = (
        ((uncapped_metal - capped_metal) / uncapped_metal) * 100.0
        if uncapped_metal > 0
        else 0.0
    )

    n_capped = int((grades > cap_val).sum()) if cap_val is not None else 0
    n_total = len(grades)

    uncapped_mean = float(grades.mean())
    capped_mean = float(capped_grades.mean())
    uncapped_std = float(grades.std())
    capped_std = float(capped_grades.std())

    uncapped_cv = float(uncapped_std / uncapped_mean) if uncapped_mean > 0 else 0.0
    capped_cv = float(capped_std / capped_mean) if capped_mean > 0 else 0.0

    result_df = composite_df.copy()
    result_df[output_col] = capped_grades

    cap_pct = (
        float(np.mean(grades <= cap_val) * 100.0)
        if cap_val is not None and n_total > 0
        else None
    )

    summary = {
        "cap_grade": cap_val,
        "cap_percentile": cap_pct,
        "total_samples": n_total,
        "samples_capped": n_capped,
        "samples_capped_pct": float(n_capped / n_total * 100.0) if n_total > 0 else 0.0,
        "metal_reduction_pct": float(metal_reduction_pct),
        "uncapped_mean": uncapped_mean,
        "capped_mean": capped_mean,
        "uncapped_std": uncapped_std,
        "capped_std": capped_std,
        "uncapped_cv": uncapped_cv,
        "capped_cv": capped_cv,
    }
    result_df.attrs["capping_summary"] = summary
    return result_df
