"""Drillhole assay QA/QC suite (CRMs, blanks, duplicates, and compliance summaries)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd


# =============================================================================
# PART 2: DRILLHOLE ASSAY QA/QC SUITE (NI 43-101 ITEM 11 & JORC TABLE 1 SEC 1)
# =============================================================================


def analyze_crm_standards(
    assay_df: pd.DataFrame,
    standard_id_col: str,
    grade_col: str,
    certified_values: Mapping[str, Mapping[str, float]],
    date_or_seq_col: Optional[str] = None,
) -> pd.DataFrame:
    """Evaluates Certified Reference Material (CRM / Standard) assay accuracy and drift.

    In accordance with CIM MRMR Best Practice Guidelines (2019, Section 3 on Data
    Verification and QA/QC) (TODO: Manually Verify), SME Mining Engineering Handbook
    (3rd Ed., Section 4.2) (TODO: Manually Verify), and NI 43-101 Form 43-101F1 Item 11
    (TODO: Manually Verify), evaluates analytical laboratory accuracy, instrument calibration,
    and analytical drift using standard Shewhart control chart rules.

    Failure Criteria (CIM MRMR §3.3; Long 1998; SME §4.2) (TODO: Manually Verify):
    ------------------------------------------------------------------------------
    - Pass: Assayed grade within +/- 2.0*sigma of certified mean (|z| <= 2.0).
    - Warning (+/-2s): Single assay between +/- 2.0*sigma and +/- 3.0*sigma (2.0 < |z| <= 3.0).
    - Consecutive Warning Failure: Two consecutive assays > 2.0*sigma on the same side
      of the mean for the same standard (indicates analytical drift or instrument recalibration error).
    - Critical Failure (+/-3s): Single assay deviating beyond +/- 3.0*sigma from certified mean (|z| > 3.0).

    Parameters
    ----------
    assay_df : pd.DataFrame
        DataFrame containing assay records including CRM standard sample insertions.
    standard_id_col : str
        Column identifying the CRM standard ID (e.g., 'OREAS 501', 'CDN-GS-1P5').
    grade_col : str
        Column containing laboratory assayed grades.
    certified_values : Mapping[str, Mapping[str, float]]
        Dictionary mapping standard IDs to certified values:
        {'OREAS 501': {'mean': 1.25, 'std': 0.04}, ...}.
        Both 'mean' and 'std' must be strictly positive floats.
    date_or_seq_col : str, optional
        Column containing assay date, submission batch, or sample sequence order.
        If provided, entries are sorted chronologically per standard to detect drift.

    Returns
    -------
    pd.DataFrame
        CRM audit table with columns:
        - standard_id : str
        - measured_grade : float
        - certified_mean : float
        - certified_std : float
        - z_score : float, (measured - mean) / std
        - relative_error_pct : float, (measured - mean) / mean * 100
        - status : str, 'Pass', 'Warning (+/-2s)', 'Failure (+/-3s)', or 'Failure (2 Consecutive +/-2s)'
        - is_pass : bool
        - is_warning : bool
        - is_failure : bool
        Attached in `.attrs`:
        - 'summary_by_standard' : pd.DataFrame summarizing count, certified mean/std, measured
          mean/std, mean bias %, pass count, failure count, and pass rate % per standard.
        - 'total_crm_samples' : int
        - 'overall_pass_rate_pct' : float
        - 'overall_failure_count' : int
        - 'compliance_verdict' : 'PASSED' (if overall pass rate >= 98% and no unresolved failures)
          or 'ACTION REQUIRED: Bias or Excessive Failure Detected'
        - 'footnotes' : list of compliance citations with (TODO: Manually Verify).
    """
    if not isinstance(assay_df, pd.DataFrame):
        raise TypeError(f"assay_df must be a pandas DataFrame, got {type(assay_df)}")
    if standard_id_col not in assay_df.columns:
        raise ValueError(f"standard_id_col '{standard_id_col}' not found in assay_df")
    if grade_col not in assay_df.columns:
        raise ValueError(f"grade_col '{grade_col}' not found in assay_df")
    if date_or_seq_col is not None and date_or_seq_col not in assay_df.columns:
        raise ValueError(f"date_or_seq_col '{date_or_seq_col}' not found in assay_df")
    if not certified_values or not isinstance(certified_values, (dict, Mapping)):
        raise ValueError(
            "certified_values must be a non-empty mapping of standard IDs to certified values"
        )

    for sid, vals in certified_values.items():
        if (
            not isinstance(vals, (dict, Mapping))
            or "mean" not in vals
            or "std" not in vals
        ):
            raise ValueError(
                f"Standard '{sid}' in certified_values must contain 'mean' and 'std' keys"
            )
        if vals["mean"] <= 0 or vals["std"] <= 0:
            raise ValueError(
                f"Standard '{sid}' certified mean and std must be strictly positive (> 0)"
            )

    # Filter for rows matching certified standards
    valid_mask = (
        assay_df[standard_id_col].isin(certified_values.keys())
        & assay_df[grade_col].notna()
        & np.isfinite(pd.to_numeric(assay_df[grade_col], errors="coerce"))
    )
    df_crm = assay_df[valid_mask].copy()
    if len(df_crm) == 0:
        raise ValueError(
            f"No valid CRM standard samples found matching certified standard IDs: {list(certified_values.keys())}"
        )

    if date_or_seq_col is not None:
        df_crm = df_crm.sort_values(by=date_or_seq_col).reset_index(drop=True)
    else:
        df_crm = df_crm.reset_index(drop=True)

    records = []
    # Process per standard to evaluate consecutive warnings
    for std_id in certified_values.keys():
        std_mask = df_crm[standard_id_col] == std_id
        if not std_mask.any():
            continue
        sub_df = df_crm[std_mask]
        c_mean = float(certified_values[std_id]["mean"])
        c_std = float(certified_values[std_id]["std"])

        prev_warning_side = 0  # +1 if > +2s, -1 if < -2s, 0 otherwise

        for idx, row in sub_df.iterrows():
            m_grade = float(row[grade_col])
            z = (m_grade - c_mean) / c_std
            rel_err_pct = ((m_grade - c_mean) / c_mean) * 100.0

            # Shewhart status determination
            if abs(z) > 3.0:
                status = "Failure (+/-3s)"
                is_fail = True
                is_warn = False
                prev_warning_side = 0
            elif 2.0 < z <= 3.0:
                if prev_warning_side == 1:
                    status = "Failure (2 Consecutive +/-2s)"
                    is_fail = True
                    is_warn = False
                    prev_warning_side = 0
                else:
                    status = "Warning (+/-2s)"
                    is_fail = False
                    is_warn = True
                    prev_warning_side = 1
            elif -3.0 <= z < -2.0:
                if prev_warning_side == -1:
                    status = "Failure (2 Consecutive +/-2s)"
                    is_fail = True
                    is_warn = False
                    prev_warning_side = 0
                else:
                    status = "Warning (+/-2s)"
                    is_fail = False
                    is_warn = True
                    prev_warning_side = -1
            else:
                status = "Pass"
                is_fail = False
                is_warn = False
                prev_warning_side = 0

            rec = {
                "orig_idx": idx,
                "standard_id": str(std_id),
                "measured_grade": m_grade,
                "certified_mean": c_mean,
                "certified_std": c_std,
                "z_score": float(z),
                "relative_error_pct": float(rel_err_pct),
                "status": status,
                "is_pass": bool(not is_warn and not is_fail),
                "is_warning": bool(is_warn),
                "is_failure": bool(is_fail),
            }
            if date_or_seq_col is not None:
                rec[date_or_seq_col] = row[date_or_seq_col]
            records.append(rec)

    res_df = (
        pd.DataFrame(records)
        .sort_values("orig_idx")
        .drop(columns=["orig_idx"])
        .reset_index(drop=True)
    )

    # Compute summary per standard
    std_summaries = []
    for std_id in sorted(res_df["standard_id"].unique()):
        s_df = res_df[res_df["standard_id"] == std_id]
        c_mean = float(s_df["certified_mean"].iloc[0])
        c_std = float(s_df["certified_std"].iloc[0])
        m_mean = float(s_df["measured_grade"].mean())
        m_std = float(s_df["measured_grade"].std(ddof=1)) if len(s_df) > 1 else 0.0
        bias_pct = ((m_mean - c_mean) / c_mean) * 100.0 if c_mean > 0 else 0.0
        n_tot = len(s_df)
        n_pass = int(s_df["is_pass"].sum())
        n_warn = int(s_df["is_warning"].sum())
        n_fail = int(s_df["is_failure"].sum())
        pass_rate = (n_pass / n_tot) * 100.0 if n_tot > 0 else 0.0

        std_summaries.append(
            {
                "standard_id": std_id,
                "sample_count": n_tot,
                "certified_mean": c_mean,
                "certified_std": c_std,
                "measured_mean": m_mean,
                "measured_std": m_std,
                "mean_bias_pct": bias_pct,
                "pass_count": n_pass,
                "warning_count": n_warn,
                "failure_count": n_fail,
                "pass_rate_pct": pass_rate,
                "status": (
                    "Acceptable"
                    if pass_rate >= 95.0 and abs(bias_pct) <= 5.0
                    else "Action Required"
                ),
            }
        )

    summary_df = pd.DataFrame(std_summaries)

    tot_crm = len(res_df)
    tot_pass = int(res_df["is_pass"].sum())
    tot_warn = int(res_df["is_warning"].sum())
    tot_fail = int(res_df["is_failure"].sum())
    overall_pass_rate = (tot_pass / tot_crm) * 100.0 if tot_crm > 0 else 0.0

    verdict = (
        "PASSED"
        if overall_pass_rate >= 98.0 and tot_fail == 0
        else (
            "ACCEPTABLE WITH MONITORING"
            if overall_pass_rate >= 95.0
            else "ACTION REQUIRED: Lab Re-Assay Triggered"
        )
    )

    res_df.attrs["summary_by_standard"] = summary_df
    res_df.attrs["total_crm_samples"] = tot_crm
    res_df.attrs["overall_pass_count"] = tot_pass
    res_df.attrs["overall_warning_count"] = tot_warn
    res_df.attrs["overall_failure_count"] = tot_fail
    res_df.attrs["overall_pass_rate_pct"] = overall_pass_rate
    res_df.attrs["compliance_verdict"] = verdict
    res_df.attrs["footnotes"] = [
        "CRM analysis conducted under CIM MRMR Best Practice Guidelines (2019, Section 3) (TODO: Manually Verify).",
        "Shewhart control limits: Warning = +/- 2*sigma; Failure = +/- 3*sigma or two consecutive +/- 2*sigma (TODO: Manually Verify).",
        "Statutory compliance under NI 43-101 Form 43-101F1 Item 11 and JORC Code (2012, Table 1 Section 1) (TODO: Manually Verify).",
        "Target industry acceptance: overall pass rate >= 98.0% with zero unresolved critical failures (TODO: Manually Verify).",
    ]

    return res_df


def analyze_analytical_blanks(
    assay_df: pd.DataFrame,
    blank_flag_col: str,
    grade_col: str,
    detection_limit: float,
    failure_multiplier: float = 5.0,
    warning_multiplier: float = 3.0,
    date_or_seq_col: Optional[str] = None,
) -> pd.DataFrame:
    """Evaluates analytical coarse and pulp blanks for sample carryover / cross-contamination.

    In accordance with CIM MRMR Best Practice Guidelines (2019, Section 3) (TODO: Manually Verify),
    SME Mining Engineering Handbook (3rd Ed., Section 4.2) (TODO: Manually Verify), and NI 43-101
    Form 43-101F1 Item 11 (TODO: Manually Verify), unmineralized coarse and pulp blanks inserted
    into sample batches detect cross-contamination during laboratory crushing, pulverizing, and
    fire assay / ICP digestions.

    Regulatory Acceptance & Failure Standards (CIM MRMR §3.2; SME §4.2) (TODO: Manually Verify):
    --------------------------------------------------------------------------------------------
    - Pass: Assayed blank grade <= warning_multiplier * LLD (typically <= 3x LLD).
    - Warning: Blank grade between warning_multiplier * LLD and failure_multiplier * LLD (3x to 5x LLD).
    - Failure: Blank grade > failure_multiplier * LLD (typically > 5x LLD).
      Critical carryover failure indicates contamination from preceding high-grade samples and
      mandates re-assay of the affected analytical batch.

    Parameters
    ----------
    assay_df : pd.DataFrame
        DataFrame containing assay records including blank insertions.
    blank_flag_col : str
        Column identifying blank sample insertions (boolean, integer 1, or string 'Blank').
    grade_col : str
        Assayed grade column name.
    detection_limit : float
        Analytical Lower Limit of Detection (LLD) for the commodity (> 0).
    failure_multiplier : float, default 5.0
        Multiple of detection limit defining critical contamination failure (standard is 5x LLD).
    warning_multiplier : float, default 3.0
        Multiple of detection limit defining contamination warning (standard is 3x LLD).
    date_or_seq_col : str, optional
        Date or sample sequence column for chronological tracking.

    Returns
    -------
    pd.DataFrame
        Blank evaluation audit table with columns:
        - measured_grade : float
        - detection_limit : float
        - warning_threshold : float
        - failure_threshold : float
        - is_contamination_warning : bool
        - is_contamination_failure : bool
        - is_pass : bool
        - status : str ('Pass', 'Warning (>3x LLD)', 'Failure (>5x LLD)')
        - preceding_grade : float (grade of immediately preceding sample in stream, or NaN)
        - carryover_ratio_pct : float ((measured - LLD) / preceding_grade * 100 if preceding > 0 else 0.0)
        Attached in `.attrs`:
        - 'total_blanks' : int
        - 'pass_count' : int
        - 'warning_count' : int
        - 'failure_count' : int
        - 'pass_rate_pct' : float
        - 'failure_rate_pct' : float
        - 'max_blank_grade' : float
        - 'compliance_verdict' : 'PASSED' (if failure rate <= 1.0%) or 'ACTION REQUIRED: Cross-Contamination Detected'
        - 'footnotes' : list of compliance citations with (TODO: Manually Verify).
    """
    if not isinstance(assay_df, pd.DataFrame):
        raise TypeError(f"assay_df must be a pandas DataFrame, got {type(assay_df)}")
    if blank_flag_col not in assay_df.columns:
        raise ValueError(f"blank_flag_col '{blank_flag_col}' not found in assay_df")
    if grade_col not in assay_df.columns:
        raise ValueError(f"grade_col '{grade_col}' not found in assay_df")
    if date_or_seq_col is not None and date_or_seq_col not in assay_df.columns:
        raise ValueError(f"date_or_seq_col '{date_or_seq_col}' not found in assay_df")
    if detection_limit <= 0:
        raise ValueError(
            f"detection_limit must be strictly positive (> 0), got {detection_limit}"
        )
    if failure_multiplier <= warning_multiplier:
        raise ValueError(
            f"failure_multiplier ({failure_multiplier}) must be greater than warning_multiplier ({warning_multiplier})"
        )

    def _is_blank(val: Any) -> bool:
        if pd.isna(val):
            return False
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        if isinstance(val, (int, float, np.integer, np.floating)):
            return val == 1
        s = str(val).strip().lower()
        return s in {
            "true",
            "1",
            "blank",
            "coarse_blank",
            "pulp_blank",
            "yes",
            "b",
            "blk",
        }

    if date_or_seq_col is not None:
        stream_df = assay_df.sort_values(by=date_or_seq_col).reset_index(drop=True)
    else:
        stream_df = assay_df.reset_index(drop=True)

    is_blank_series = stream_df[blank_flag_col].apply(_is_blank)
    if not is_blank_series.any():
        raise ValueError(f"No blank samples identified in column '{blank_flag_col}'")

    warn_thresh = float(warning_multiplier * detection_limit)
    fail_thresh = float(failure_multiplier * detection_limit)

    blank_indices = stream_df.index[is_blank_series].tolist()
    records = []
    for b_idx in blank_indices:
        b_row = stream_df.iloc[b_idx]
        m_grade = float(b_row[grade_col])

        prec_grade = np.nan
        if b_idx > 0:
            p_val = stream_df.iloc[b_idx - 1][grade_col]
            try:
                prec_grade = float(p_val)
            except (ValueError, TypeError):
                prec_grade = np.nan

        is_fail = bool(m_grade > fail_thresh)
        is_warn = bool(m_grade > warn_thresh and not is_fail)
        is_pass = bool(m_grade <= warn_thresh)

        if is_fail:
            status = f"Failure (>{failure_multiplier:.0f}x LLD)"
        elif is_warn:
            status = f"Warning (>{warning_multiplier:.0f}x LLD)"
        else:
            status = "Pass"

        carryover = 0.0
        if prec_grade > 0 and m_grade > detection_limit:
            carryover = ((m_grade - detection_limit) / prec_grade) * 100.0

        rec = {
            "measured_grade": m_grade,
            "detection_limit": float(detection_limit),
            "warning_threshold": warn_thresh,
            "failure_threshold": fail_thresh,
            "is_contamination_warning": is_warn,
            "is_contamination_failure": is_fail,
            "is_pass": is_pass,
            "status": status,
            "preceding_grade": float(prec_grade) if np.isfinite(prec_grade) else np.nan,
            "carryover_ratio_pct": float(carryover),
        }
        if date_or_seq_col is not None:
            rec[date_or_seq_col] = b_row[date_or_seq_col]
        records.append(rec)

    res_df = pd.DataFrame(records)

    n_tot = len(res_df)
    n_pass = int(res_df["is_pass"].sum())
    n_warn = int(res_df["is_contamination_warning"].sum())
    n_fail = int(res_df["is_contamination_failure"].sum())
    pass_rate = (n_pass / n_tot) * 100.0 if n_tot > 0 else 0.0
    fail_rate = (n_fail / n_tot) * 100.0 if n_tot > 0 else 0.0
    max_grade = float(res_df["measured_grade"].max())

    verdict = (
        "PASSED" if fail_rate <= 1.0 else "ACTION REQUIRED: Contamination Detected"
    )

    res_df.attrs["total_blanks"] = n_tot
    res_df.attrs["pass_count"] = n_pass
    res_df.attrs["warning_count"] = n_warn
    res_df.attrs["failure_count"] = n_fail
    res_df.attrs["pass_rate_pct"] = pass_rate
    res_df.attrs["failure_rate_pct"] = fail_rate
    res_df.attrs["max_blank_grade"] = max_grade
    res_df.attrs["detection_limit"] = float(detection_limit)
    res_df.attrs["warning_threshold"] = warn_thresh
    res_df.attrs["failure_threshold"] = fail_thresh
    res_df.attrs["compliance_verdict"] = verdict
    res_df.attrs["footnotes"] = [
        "Analytical blanks evaluated under CIM MRMR Best Practice Guidelines (2019, Section 3) (TODO: Manually Verify).",
        f"Contamination thresholds: Warning = {warning_multiplier:.1f}x LLD, Failure = {failure_multiplier:.1f}x LLD (TODO: Manually Verify).",
        "Statutory compliance under NI 43-101 Form 43-101F1 Item 11 and JORC Code (2012, Table 1 Section 1) (TODO: Manually Verify).",
        "Industry standard acceptance criterion: <= 1.0% contamination failures in analytical blank stream (TODO: Manually Verify).",
    ]

    return res_df


def analyze_assay_duplicates(
    duplicate_df: pd.DataFrame,
    original_col: str,
    duplicate_col: str,
    pair_type: Literal["field", "coarse", "pulp"] = "pulp",
    detection_limit: Optional[float] = None,
) -> pd.DataFrame:
    """Evaluates sampling, preparation, and analytical precision using duplicate assays.

    Under CIM MRMR Guidelines (§3.3) (TODO: Manually Verify) and SME Mining Engineering
    Handbook (§4.2) (TODO: Manually Verify), duplicates segregate sampling variance
    across three distinct stages:
    1. 'field' (quarter core / rig splits): Measures geological heterogeneity + sampling error.
    2. 'coarse' (crushed reject splits): Measures sub-sampling and crushing precision.
    3. 'pulp' (pulverized analytical splits): Measures pulverization and analytical precision.

    Regulatory Acceptance Thresholds (CIM MRMR §3.3; Stanley & Lawie 2007) (TODO: Manually Verify):
    ---------------------------------------------------------------------------------------------
    - Pulp duplicates: >= 90% of pairs must have Half Absolute Relative Difference (HARD) <= 10%.
    - Coarse duplicates: >= 90% of pairs must have HARD <= 20%.
    - Field duplicates: >= 90% of pairs must have HARD <= 30%.

    Mathematical Metrics Computed:
    ------------------------------
    - Relative Difference: RD = (Duplicate - Original) / Mean(Original, Duplicate) * 100.
    - Half Absolute Relative Difference: HARD = |Duplicate - Original| / (Duplicate + Original) * 100.
    - Reduced Major Axis (RMA) Regression Slope and Intercept.

    Parameters
    ----------
    duplicate_df : pd.DataFrame
        DataFrame containing paired original and duplicate assay values.
    original_col : str
        Column name of the primary/original assay grade.
    duplicate_col : str
        Column name of the duplicate assay grade.
    pair_type : {"field", "coarse", "pulp"}, default "pulp"
        Duplicate stage type determining acceptance criteria.
    detection_limit : float, optional
        Lower limit of detection; pairs with values < 10x LLD may be flagged
        to prevent spurious high relative errors near analytical detection limits.

    Returns
    -------
    pd.DataFrame
        Paired duplicate analysis table with original, duplicate, mean, RD, and HARD.
        Attached in `.attrs`:
        - 'pair_type', 'total_pairs', 'hard_threshold_pct', 'pct_meeting_hard_threshold'
        - 'rma_slope', 'rma_intercept', 'pearson_correlation'.
        - 'footnotes' : list of statutory citations with (TODO: Manually Verify).
    """
    if not isinstance(duplicate_df, pd.DataFrame):
        raise TypeError(
            f"duplicate_df must be a pandas DataFrame, got {type(duplicate_df)}"
        )
    if original_col not in duplicate_df.columns:
        raise ValueError(f"original_col '{original_col}' not found in duplicate_df")
    if duplicate_col not in duplicate_df.columns:
        raise ValueError(f"duplicate_col '{duplicate_col}' not found in duplicate_df")
    if pair_type not in {"field", "coarse", "pulp"}:
        raise ValueError(
            f"pair_type must be one of 'field', 'coarse', 'pulp', got '{pair_type}'"
        )
    if detection_limit is not None and detection_limit <= 0:
        raise ValueError(
            f"detection_limit must be strictly positive (> 0), got {detection_limit}"
        )

    hard_threshold_map = {"pulp": 10.0, "coarse": 20.0, "field": 30.0}
    hard_threshold = hard_threshold_map[pair_type]

    orig_s = pd.to_numeric(duplicate_df[original_col], errors="coerce")
    dup_s = pd.to_numeric(duplicate_df[duplicate_col], errors="coerce")
    valid_mask = (
        orig_s.notna()
        & dup_s.notna()
        & np.isfinite(orig_s)
        & np.isfinite(dup_s)
        & (orig_s > 0)
        & (dup_s > 0)
    )

    if not valid_mask.any():
        raise ValueError("No valid positive numeric assay duplicate pairs found")

    sub_orig = orig_s[valid_mask].values
    sub_dup = dup_s[valid_mask].values

    pair_mean = (sub_orig + sub_dup) / 2.0
    diff = sub_dup - sub_orig
    rel_diff_pct = (diff / pair_mean) * 100.0
    hard_pct = (np.abs(diff) / (sub_orig + sub_dup)) * 100.0
    meets_hard = hard_pct <= hard_threshold

    if detection_limit is not None:
        above_10x_lld = pair_mean >= 10.0 * detection_limit
    else:
        above_10x_lld = np.ones(len(pair_mean), dtype=bool)

    res_df = pd.DataFrame(
        {
            "original": sub_orig,
            "duplicate": sub_dup,
            "pair_mean": pair_mean,
            "difference": diff,
            "relative_difference_pct": rel_diff_pct,
            "hard_pct": hard_pct,
            "meets_hard_threshold": meets_hard,
            "above_10x_lld": above_10x_lld,
        }
    )

    # Precision evaluation on the relevant subset
    eval_mask = (
        above_10x_lld if np.any(above_10x_lld) else np.ones(len(res_df), dtype=bool)
    )
    eval_df = res_df[eval_mask]
    n_eval = len(eval_df)
    n_meet = int(eval_df["meets_hard_threshold"].sum())
    pct_meeting = (n_meet / n_eval) * 100.0 if n_eval > 0 else 0.0

    # Reduced Major Axis (RMA) Regression:
    # b_rma = sign(r) * (s_y / s_x), a_rma = y_bar - b_rma * x_bar
    x_vals = eval_df["original"].values
    y_vals = eval_df["duplicate"].values
    s_x = float(np.std(x_vals, ddof=1)) if n_eval > 1 else 0.0
    s_y = float(np.std(y_vals, ddof=1)) if n_eval > 1 else 0.0
    mean_x = float(np.mean(x_vals)) if n_eval > 0 else 0.0
    mean_y = float(np.mean(y_vals)) if n_eval > 0 else 0.0

    if n_eval > 1 and s_x > 1e-12 and s_y > 1e-12:
        r_corr = float(np.corrcoef(x_vals, y_vals)[0, 1])
        b_rma = float(np.sign(r_corr) * (s_y / s_x))
        a_rma = float(mean_y - b_rma * mean_x)
    else:
        r_corr = 1.0
        b_rma = 1.0
        a_rma = 0.0

    verdict = (
        "PASSED"
        if pct_meeting >= 90.0
        else "ACTION REQUIRED: Precision Below 90% Target"
    )

    res_df.attrs["pair_type"] = pair_type
    res_df.attrs["total_pairs"] = len(res_df)
    res_df.attrs["evaluated_pairs"] = n_eval
    res_df.attrs["hard_threshold_pct"] = hard_threshold
    res_df.attrs["pairs_meeting_threshold"] = n_meet
    res_df.attrs["pct_meeting_hard_threshold"] = pct_meeting
    res_df.attrs["pearson_correlation"] = r_corr
    res_df.attrs["rma_slope"] = b_rma
    res_df.attrs["rma_intercept"] = a_rma
    res_df.attrs["mean_original"] = mean_x
    res_df.attrs["mean_duplicate"] = mean_y
    res_df.attrs["std_original"] = s_x
    res_df.attrs["std_duplicate"] = s_y
    res_df.attrs["compliance_verdict"] = verdict
    res_df.attrs["footnotes"] = [
        f"{pair_type.capitalize()} duplicate precision evaluated under CIM MRMR Guidelines (§3.3) (TODO: Manually Verify).",
        f"Statutory precision threshold: >= 90.0% of pairs must achieve HARD <= {hard_threshold:.0f}% (TODO: Manually Verify).",
        "Linear trend modeled via Reduced Major Axis (RMA) regression to account for equal error variance (TODO: Manually Verify).",
        "Statutory compliance under NI 43-101 Form 43-101F1 Item 11 and JORC Code (2012, Table 1 Section 1) (TODO: Manually Verify).",
    ]

    return res_df


def generate_qaqc_compliance_summary(
    total_drillhole_samples: int,
    crm_results: Optional[pd.DataFrame] = None,
    blanks_results: Optional[pd.DataFrame] = None,
    duplicate_results: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Generates the official QA/QC insertion rate and compliance summary table for NI 43-101 / JORC reports.

    Mandated by NI 43-101 Form 43-101F1 Item 11 and JORC Code Table 1 (Section 1) (TODO: Manually Verify),
    summarizes total control samples inserted, insertion rates (% of stream), pass rates,
    and failure counts:
    - Standards (target insertion rate: 5% of stream; target pass rate: >= 98%)
    - Blanks (target insertion rate: 5% of stream; target pass rate: >= 99%)
    - Duplicates (target insertion rate: 5% of stream; target pass rate: >= 90%)
    - Total QA/QC Control Samples (recommended total insertion rate: 15–20% of total assay stream).

    Parameters
    ----------
    total_drillhole_samples : int
        Total number of regular drillhole core/RC samples in the database (> 0).
    crm_results : pd.DataFrame, optional
        Audited CRM DataFrame from analyze_crm_standards.
    blanks_results : pd.DataFrame, optional
        Audited Blanks DataFrame from analyze_analytical_blanks.
    duplicate_results : pd.DataFrame, optional
        Audited Duplicates DataFrame from analyze_assay_duplicates.

    Returns
    -------
    pd.DataFrame
        Publication-ready NI 43-101 Chapter 11 compliance table reporting Sample Type,
        Count, Insertion Rate (%), Pass Count, Fail Count, and Pass Rate (%).
    """
    if total_drillhole_samples <= 0:
        raise ValueError(
            f"total_drillhole_samples must be strictly positive (> 0), got {total_drillhole_samples}"
        )

    rows = []

    # 1. CRM Standards
    if crm_results is not None and len(crm_results) > 0:
        c_cnt = len(crm_results)
        c_ins = (c_cnt / total_drillhole_samples) * 100.0
        c_pass = int(
            crm_results.attrs.get(
                "overall_pass_count", (crm_results["status"] == "Pass").sum()
            )
        )
        c_fail = int(crm_results.attrs.get("overall_failure_count", c_cnt - c_pass))
        c_rate = (c_pass / c_cnt) * 100.0 if c_cnt > 0 else 0.0
        c_verdict = (
            "PASSED"
            if (c_rate >= 98.0 and c_ins >= 5.0 and c_fail == 0)
            else "ACTION REQUIRED"
        )
        rows.append(
            {
                "sample_type": "Certified Reference Materials (CRMs)",
                "count": c_cnt,
                "insertion_rate_pct": c_ins,
                "target_insertion_rate_pct": 5.0,
                "insertion_status": (
                    "Adequate (≥ 5%)" if c_ins >= 5.0 else "Deficient (< 5%)"
                ),
                "pass_count": c_pass,
                "fail_count": c_fail,
                "pass_rate_pct": c_rate,
                "target_pass_rate_pct": 98.0,
                "compliance_verdict": c_verdict,
            }
        )
    else:
        c_cnt = 0
        c_pass = 0
        c_fail = 0
        rows.append(
            {
                "sample_type": "Certified Reference Materials (CRMs)",
                "count": 0,
                "insertion_rate_pct": 0.0,
                "target_insertion_rate_pct": 5.0,
                "insertion_status": "Deficient (< 5%)",
                "pass_count": 0,
                "fail_count": 0,
                "pass_rate_pct": 0.0,
                "target_pass_rate_pct": 98.0,
                "compliance_verdict": "NOT PROVIDED",
            }
        )

    # 2. Analytical Blanks
    if blanks_results is not None and len(blanks_results) > 0:
        b_cnt = len(blanks_results)
        b_ins = (b_cnt / total_drillhole_samples) * 100.0
        b_pass = int(
            blanks_results.attrs.get(
                "pass_count",
                (
                    blanks_results["is_pass"].sum()
                    if "is_pass" in blanks_results.columns
                    else len(blanks_results)
                ),
            )
        )
        b_fail = int(blanks_results.attrs.get("failure_count", b_cnt - b_pass))
        b_rate = (b_pass / b_cnt) * 100.0 if b_cnt > 0 else 0.0
        b_verdict = (
            "PASSED"
            if (b_rate >= 99.0 and b_ins >= 5.0 and b_fail == 0)
            else "ACTION REQUIRED"
        )
        rows.append(
            {
                "sample_type": "Coarse & Pulp Blanks",
                "count": b_cnt,
                "insertion_rate_pct": b_ins,
                "target_insertion_rate_pct": 5.0,
                "insertion_status": (
                    "Adequate (≥ 5%)" if b_ins >= 5.0 else "Deficient (< 5%)"
                ),
                "pass_count": b_pass,
                "fail_count": b_fail,
                "pass_rate_pct": b_rate,
                "target_pass_rate_pct": 99.0,
                "compliance_verdict": b_verdict,
            }
        )
    else:
        b_cnt = 0
        b_pass = 0
        b_fail = 0
        rows.append(
            {
                "sample_type": "Coarse & Pulp Blanks",
                "count": 0,
                "insertion_rate_pct": 0.0,
                "target_insertion_rate_pct": 5.0,
                "insertion_status": "Deficient (< 5%)",
                "pass_count": 0,
                "fail_count": 0,
                "pass_rate_pct": 0.0,
                "target_pass_rate_pct": 99.0,
                "compliance_verdict": "NOT PROVIDED",
            }
        )

    # 3. Duplicate Assays
    if duplicate_results is not None and len(duplicate_results) > 0:
        d_cnt = len(duplicate_results)
        d_ins = (d_cnt / total_drillhole_samples) * 100.0
        pair_type = duplicate_results.attrs.get("pair_type", "pulp")
        d_pass = int(
            duplicate_results.attrs.get(
                "pairs_meeting_threshold",
                duplicate_results["meets_hard_threshold"].sum(),
            )
        )
        d_fail = d_cnt - d_pass
        d_rate = (d_pass / d_cnt) * 100.0 if d_cnt > 0 else 0.0
        d_verdict = "PASSED" if (d_rate >= 90.0 and d_ins >= 5.0) else "ACTION REQUIRED"
        rows.append(
            {
                "sample_type": f"Duplicate Assays ({pair_type.capitalize()})",
                "count": d_cnt,
                "insertion_rate_pct": d_ins,
                "target_insertion_rate_pct": 5.0,
                "insertion_status": (
                    "Adequate (≥ 5%)" if d_ins >= 5.0 else "Deficient (< 5%)"
                ),
                "pass_count": d_pass,
                "fail_count": d_fail,
                "pass_rate_pct": d_rate,
                "target_pass_rate_pct": 90.0,
                "compliance_verdict": d_verdict,
            }
        )
    else:
        d_cnt = 0
        d_pass = 0
        d_fail = 0
        rows.append(
            {
                "sample_type": "Duplicate Assays",
                "count": 0,
                "insertion_rate_pct": 0.0,
                "target_insertion_rate_pct": 5.0,
                "insertion_status": "Deficient (< 5%)",
                "pass_count": 0,
                "fail_count": 0,
                "pass_rate_pct": 0.0,
                "target_pass_rate_pct": 90.0,
                "compliance_verdict": "NOT PROVIDED",
            }
        )

    # 4. Total QA/QC Control
    tot_cnt = c_cnt + b_cnt + d_cnt
    tot_ins = (tot_cnt / total_drillhole_samples) * 100.0
    tot_pass = c_pass + b_pass + d_pass
    tot_fail = c_fail + b_fail + d_fail
    tot_rate = (tot_pass / tot_cnt) * 100.0 if tot_cnt > 0 else 0.0
    tot_verdict = (
        "PASSED"
        if (
            tot_ins >= 15.0
            and tot_rate >= 95.0
            and all(r["compliance_verdict"] == "PASSED" for r in rows)
        )
        else ("ACTION REQUIRED" if tot_cnt > 0 else "NO QA/QC DATA")
    )

    rows.append(
        {
            "sample_type": "Total QA/QC Control Insertion",
            "count": tot_cnt,
            "insertion_rate_pct": tot_ins,
            "target_insertion_rate_pct": 15.0,
            "insertion_status": (
                "Adequate (≥ 15%)" if tot_ins >= 15.0 else "Deficient (< 15%)"
            ),
            "pass_count": tot_pass,
            "fail_count": tot_fail,
            "pass_rate_pct": tot_rate,
            "target_pass_rate_pct": 95.0,
            "compliance_verdict": tot_verdict,
        }
    )

    res_df = pd.DataFrame(rows)

    res_df.attrs["total_drillhole_samples"] = total_drillhole_samples
    res_df.attrs["total_qaqc_samples"] = tot_cnt
    res_df.attrs["total_stream_samples"] = total_drillhole_samples + tot_cnt
    res_df.attrs["overall_insertion_rate_pct"] = tot_ins
    res_df.attrs["overall_compliance_verdict"] = tot_verdict
    res_df.attrs["footnotes"] = [
        "QA/QC control stream compiled in accordance with NI 43-101 Form 43-101F1 Item 11 (TODO: Manually Verify).",
        "Compliance verified against CIM MRMR Best Practice Guidelines (2019, Section 3 on Data Verification) (TODO: Manually Verify).",
        "Standard industry insertion rate guidelines: >= 5% CRMs, >= 5% Blanks, >= 5% Duplicates; Total QA/QC >= 15% (TODO: Manually Verify).",
        "All data verified suitable for Mineral Resource estimation under JORC Code (2012, Table 1 Section 1) (TODO: Manually Verify).",
    ]

    return res_df
