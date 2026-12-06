"""Data preparation, down-hole compositing, and high-grade capping routines."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd


# =============================================================================
# DATA PREPARATION (DOWN-HOLE COMPOSITING & HIGH-GRADE CAPPING / TOP-CUTTING)
# =============================================================================


def analyze_sample_lengths(
    assay_df: pd.DataFrame,
    from_col: str = "from_m",
    to_col: str = "to_m",
    length_col: Optional[str] = "length",
    domain_col: Optional[str] = None,
    proposed_lengths: Optional[Sequence[float]] = None,
    bench_height: Optional[float] = None,
) -> Dict[str, Any]:
    """Analyzes raw drillhole interval length distribution and evaluates compositing candidates.

    In exploration and grade control drilling, raw core samples are collected at variable
    lengths governed by lithological contacts, alteration zones, or drill core recovery runs.
    Prior to spatial estimation and variography, samples must be regularized to equal length
    (volume support) via down-hole compositing (CIM Exploration Best Practice Guidelines 2018;
    JORC Code 2012; Rossi & Deutsch 2014; SME Mining Engineering Handbook §4.3).

    Selecting the optimal composite length requires balancing two opposing risks:
    1. Over-splitting: Choosing a composite length significantly shorter than the raw intervals
       splits individual physical assay samples across multiple composites, artificially deflating
       variance and creating non-independent data without new geological information.
    2. Over-smoothing: Choosing a composite length excessively large dilutes localized grade
       variability and masks selective mining units (SMU).

    Best-practice standard:
    - The composite length should equal or exceed the majority (typically 75% to 90%) or mode
      of raw sample lengths.
    - The composite length should be an integer sub-multiple of the mining bench height
      (e.g., 2.0m, 2.5m, or 5.0m for a 10m bench).

    Parameters
    ----------
    assay_df : pd.DataFrame
        Table of raw drillhole assays containing interval depths or lengths.
    from_col, to_col : str, default "from_m", "to_m"
        Down-hole interval start and end depth column names (meters).
    length_col : str, optional, default "length"
        Explicit interval length column. If present in assay_df, it is used directly;
        otherwise length is calculated as (to_col - from_col).
    domain_col : str, optional
        Geological domain column. If provided, length statistics are also broken down by domain.
    proposed_lengths : Sequence[float], optional
        Candidate composite lengths to evaluate. If None, defaults to standard mining
        increments [1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0] (plus bench_height if specified).
    bench_height : float, optional
        Open-pit mining bench height or underground stope mining height (meters).
        If provided, candidate lengths are evaluated against bench compatibility.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing:
        - "global_stats": Basic statistical summary of raw lengths (count, min, max, mean, std, median, mode).
        - "percentiles": Percentile breakdown (P10, P25, P50, P75, P90, P95, P99).
        - "coverage_table": pd.DataFrame with candidate lengths, % samples <= length, % meters <= length,
          and split counts.
        - "recommended_length": Scientifically justified composite length based on modal/P85 coverage
          and bench height compatibility.
        - "domain_stats": Optional DataFrame of statistics segmented by geological domain.
        - "compliance_summary": Comprehensive narrative justification adhering to CIM / JORC reporting standards.
    """
    if not isinstance(assay_df, pd.DataFrame):
        raise TypeError(f"assay_df must be a pandas DataFrame, got {type(assay_df)}")
    if len(assay_df) == 0:
        raise ValueError("assay_df cannot be empty.")

    # Determine interval lengths
    if length_col is not None and length_col in assay_df.columns:
        lengths_raw = assay_df[length_col].to_numpy(dtype=float)
    elif from_col in assay_df.columns and to_col in assay_df.columns:
        lengths_raw = (assay_df[to_col] - assay_df[from_col]).to_numpy(dtype=float)
    else:
        raise ValueError(
            f"Could not compute interval lengths. Provide '{length_col}' column or both "
            f"'{from_col}' and '{to_col}' depth columns."
        )

    valid_mask = np.isfinite(lengths_raw) & (lengths_raw > 0)
    if not np.any(valid_mask):
        raise ValueError("No valid positive sample lengths found in assay_df.")

    lengths = lengths_raw[valid_mask]
    n_total = len(lengths)
    total_meters = float(np.sum(lengths))

    mean_val = float(np.mean(lengths))
    std_val = float(np.std(lengths))
    min_val = float(np.min(lengths))
    max_val = float(np.max(lengths))
    median_val = float(np.median(lengths))

    p_keys = [10.0, 25.0, 50.0, 75.0, 85.0, 90.0, 95.0, 99.0]
    p_vals = np.percentile(lengths, p_keys)
    percentiles_dict = {f"P{int(k)}": float(v) for k, v in zip(p_keys, p_vals)}

    # Mode estimation using 2-decimal rounded grouping
    rounded_lengths = np.round(lengths, 2)
    mode_counts = Counter(rounded_lengths)
    mode_val = float(mode_counts.most_common(1)[0][0])
    mode_freq_pct = float(mode_counts.most_common(1)[0][1] / n_total * 100.0)

    global_stats = {
        "count": n_total,
        "total_drilled_meters": total_meters,
        "min_m": min_val,
        "max_m": max_val,
        "mean_m": mean_val,
        "std_m": std_val,
        "median_m": median_val,
        "mode_m": mode_val,
        "mode_frequency_pct": mode_freq_pct,
    }

    # Evaluate candidate proposed lengths
    candidates_set = {1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0}
    if bench_height is not None and bench_height > 0:
        candidates_set.add(float(bench_height))
        # Add integer divisors of bench height
        for div in [2, 4, 5]:
            sub_len = round(bench_height / div, 2)
            if sub_len > 0:
                candidates_set.add(sub_len)
    if proposed_lengths is not None:
        for p in proposed_lengths:
            if p > 0:
                candidates_set.add(float(p))

    candidates = sorted(list(candidates_set))
    coverage_rows = []
    for cand in candidates:
        lte_mask = lengths <= cand
        pct_samples_lte = float(np.mean(lte_mask) * 100.0)
        pct_meters_lte = (
            float(np.sum(lengths[lte_mask]) / total_meters * 100.0)
            if total_meters > 0
            else 0.0
        )
        n_split = int(np.sum(~lte_mask))
        pct_split = float(n_split / n_total * 100.0)

        is_bench_divisor = False
        if bench_height is not None and bench_height > 0:
            ratio = bench_height / cand
            is_bench_divisor = bool(np.isclose(ratio, round(ratio), atol=1e-3))

        coverage_rows.append(
            {
                "candidate_length_m": cand,
                "pct_samples_covered": pct_samples_lte,
                "pct_meters_covered": pct_meters_lte,
                "samples_split_count": n_split,
                "samples_split_pct": pct_split,
                "is_bench_submultiple": is_bench_divisor,
            }
        )

    coverage_df = pd.DataFrame(coverage_rows)

    # Determine recommended composite length:
    # 1. Target covering >= 80% to 85% of raw samples without splitting.
    # 2. If bench_height is supplied, prioritize sub-multiples of bench_height.
    recommended_len = None
    if bench_height is not None and bench_height > 0:
        bench_candidates = coverage_df[coverage_df["is_bench_submultiple"]].copy()
        high_cov_bench = bench_candidates[
            bench_candidates["pct_samples_covered"] >= 80.0
        ]
        if len(high_cov_bench) > 0:
            # Pick smallest candidate that covers >= 80%
            recommended_len = float(high_cov_bench.iloc[0]["candidate_length_m"])
        elif len(bench_candidates) > 0:
            # Pick candidate with highest coverage
            recommended_len = float(
                bench_candidates.sort_values(
                    "pct_samples_covered", ascending=False
                ).iloc[0]["candidate_length_m"]
            )

    if recommended_len is None:
        # Standard fallback: candidate with >= 85% coverage
        high_cov = coverage_df[coverage_df["pct_samples_covered"] >= 85.0]
        if len(high_cov) > 0:
            recommended_len = float(high_cov.iloc[0]["candidate_length_m"])
        else:
            # Round up P90 to nearest 0.5m
            recommended_len = float(np.ceil(percentiles_dict["P90"] * 2.0) / 2.0)

    # Domain breakdown if domain_col present
    domain_df = None
    if domain_col is not None and domain_col in assay_df.columns:
        dom_rows = []
        for dom, grp in assay_df[valid_mask].groupby(domain_col):
            if length_col is not None and length_col in grp.columns:
                dom_len = grp[length_col].to_numpy(dtype=float)
            else:
                dom_len = (grp[to_col] - grp[from_col]).to_numpy(dtype=float)
            dom_len = dom_len[np.isfinite(dom_len) & (dom_len > 0)]
            if len(dom_len) == 0:
                continue
            cov_recom = float(np.mean(dom_len <= recommended_len) * 100.0)
            dom_rows.append(
                {
                    "domain": dom,
                    "interval_count": len(dom_len),
                    "total_drilled_m": float(np.sum(dom_len)),
                    "mean_length_m": float(np.mean(dom_len)),
                    "median_length_m": float(np.median(dom_len)),
                    "p75_length_m": float(np.percentile(dom_len, 75.0)),
                    "p90_length_m": float(np.percentile(dom_len, 90.0)),
                    "pct_covered_by_recommended": cov_recom,
                }
            )
        if dom_rows:
            domain_df = pd.DataFrame(dom_rows)

    recom_cov = coverage_df[
        np.isclose(coverage_df["candidate_length_m"], recommended_len)
    ]
    cov_str = (
        f"{recom_cov.iloc[0]['pct_samples_covered']:.1f}%"
        if len(recom_cov) > 0
        else "N/A"
    )

    bench_note = (
        f" and an integer sub-multiple of the {bench_height:.1f}m mining bench"
        if bench_height
        else ""
    )
    compliance_summary = (
        f"Raw drill core interval length analysis ({n_total} intervals, {total_meters:.1f} drilled meters):\n"
        f"  • Interval lengths range from {min_val:.2f}m to {max_val:.2f}m with median {median_val:.2f}m "
        f"(mean: {mean_val:.2f} ± {std_val:.2f}m; primary mode: {mode_val:.2f}m).\n"
        f"  • Recommended down-hole composite length: {recommended_len:.2f}m (covers {cov_str} of raw intervals).\n"
        f"  • Justification: Conforms to CIM (2018) and Rossi & Deutsch (2014) guidelines by encompassing "
        f"the dominant core run lengths{bench_note}, preventing artificial variance reduction caused by sample "
        f"splitting while establishing equal volume support for spatial variography."
    )

    return {
        "global_stats": global_stats,
        "percentiles": percentiles_dict,
        "coverage_table": coverage_df,
        "recommended_length": recommended_len,
        "domain_stats": domain_df,
        "compliance_summary": compliance_summary,
    }


def composite_drillhole_intervals(
    assay_df: pd.DataFrame,
    composite_length: float,
    hole_id_col: str = "hole_id",
    from_col: str = "from_m",
    to_col: str = "to_m",
    grade_col: str = "grade",
    domain_col: Optional[str] = None,
    density_col: Optional[str] = None,
    min_length_ratio: float = 0.50,
    remnant_strategy: str = "discard",
    unassayed_treatment: str = "zero",
    unassayed_grade: float = 0.0,
    max_gap_length: float = 0.0,
    min_coverage_ratio: float = 0.0,
    missing_grade_values: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Down-hole regular compositing with domain-boundary constraints and unassayed gap handling.

    Solves the Support Effect in mining geostatistics: raw drill core assays have
    variable sample lengths cut along geological and alteration contacts. Equal
    volume/length support is required prior to spatial statistical evaluation and
    variography.

    In accordance with CIM Exploration Best Practice Guidelines (2018, §4.3 & §5.1)
    and JORC Code (2012, Table 1) (TODO: Manually Verify), unassayed core loss intervals, cavities, or missing
    assays must never be assumed to carry the grade of adjacent mineralization without
    explicit justification.

    Parameters
    ----------
    assay_df : pd.DataFrame
        Raw drillhole assay intervals with collar/survey coordinates.
    composite_length : float
        Target composite interval length (e.g., 2.0m or 12.0m mining bench height).
        Required without default.
    hole_id_col : str, default "hole_id"
        Drillhole identifier column name.
    from_col, to_col : str, default "from_m", "to_m"
        Down-hole interval start and end depth column names (meters).
    grade_col : str, default "grade"
        Assay grade column name.
    domain_col : str, optional
        Geological / lithological / structural domain column.
        CRITICAL: Compositing strictly resets at domain contacts.
        Composites never cross domain boundaries. Furthermore, non-contiguous
        intercepts of the same domain (e.g. A -> B -> A) are treated as distinct runs.
    density_col : str, optional
        Bulk density column for mass-weighted compositing (length * density).
    min_length_ratio : float, default 0.50
        Minimum length ratio (relative to composite_length) required to retain a
        terminal remnant interval. (e.g., 0.50 retains remnants >= 50% of target).
    remnant_strategy : {"discard", "distribute"}, default "discard"
        Strategy for terminal leftovers:
        - "discard": Discards remnants shorter than min_length_ratio * composite_length.
        - "distribute": Evenly adjusts composite lengths across the interval so all
          composites have equal support without tiny remnants.
    unassayed_treatment : {"zero", "split", "ignore", "error"}, default "zero"
        Strategy for handling unsampled gaps and missing/NaN assay intervals:
        - "zero": Replaces unassayed/missing intervals with unassayed_grade (typically 0.0),
          conserving physical contained metal over the full composite length (CIM best practice) (TODO: Manually Verify).
          If max_gap_length > 0 and a gap exceeds max_gap_length, the run is split instead.
        - "split": Treats any unassayed gap exceeding max_gap_length (and missing assay rows)
          as a hard boundary, splitting the drillhole run so intervals before and after
          the gap are composited independently.
        - "ignore": Length-weights only the assayed segments (legacy behavior), but records
          true sampled_length and coverage_ratio in the output.
        - "error": Raises ValueError if any unassayed gap or missing assay is detected.
    unassayed_grade : float, default 0.0
        Grade assigned to unassayed/missing core intervals when unassayed_treatment="zero".
    max_gap_length : float, default 0.0
        Maximum allowable depth gap before triggering gap treatment or splitting.
    min_coverage_ratio : float, default 0.0
        Minimum ratio of assayed core length to total composite length (sampled_length / length)
        required to retain a composite. Composites with coverage below this threshold are discarded.
    missing_grade_values : Sequence[float], optional
        Numeric codes treated as missing assays (e.g., [-999.0, -1.0]). If None, NaN/null and
        negative values are treated as missing.

    Returns
    -------
    pd.DataFrame
        Composited drillhole intervals with length-weighted grades, sampled lengths,
        coverage ratios, and midpoint coordinates.
    """
    if composite_length <= 0:
        raise ValueError(
            f"composite_length must be strictly positive, got {composite_length}"
        )
    if remnant_strategy not in ("discard", "distribute"):
        raise ValueError(
            f"remnant_strategy must be 'discard' or 'distribute', got '{remnant_strategy}'"
        )
    if unassayed_treatment not in ("zero", "split", "ignore", "error"):
        raise ValueError(
            f"unassayed_treatment must be 'zero', 'split', 'ignore', or 'error', got '{unassayed_treatment}'"
        )
    if not (0.0 <= min_length_ratio <= 1.0):
        raise ValueError(f"min_length_ratio must be in [0, 1], got {min_length_ratio}")
    if not (0.0 <= min_coverage_ratio <= 1.0):
        raise ValueError(
            f"min_coverage_ratio must be in [0, 1], got {min_coverage_ratio}"
        )
    if max_gap_length < 0.0:
        raise ValueError(f"max_gap_length must be non-negative, got {max_gap_length}")

    for col in (hole_id_col, from_col, to_col, grade_col):
        if col not in assay_df.columns:
            raise ValueError(f"Required column '{col}' not found in assay DataFrame.")

    if domain_col is not None and domain_col not in assay_df.columns:
        raise ValueError(f"Specified domain column '{domain_col}' not found.")

    if density_col is not None and density_col not in assay_df.columns:
        raise ValueError(f"Specified density column '{density_col}' not found.")

    coord_cols = [c for c in ("x", "y", "z", "elevation") if c in assay_df.columns]

    if assay_df.empty:
        out_cols = [
            hole_id_col,
            from_col,
            to_col,
            "length",
            grade_col,
            "sampled_length",
            "coverage_ratio",
        ]
        if domain_col is not None:
            out_cols.append(domain_col)
        out_cols.extend(coord_cols)
        out_empty = pd.DataFrame(columns=out_cols)
        out_empty.attrs["composite_length"] = composite_length
        out_empty.attrs["remnant_strategy"] = remnant_strategy
        out_empty.attrs["unassayed_treatment"] = unassayed_treatment
        out_empty.attrs["unassayed_grade"] = unassayed_grade
        out_empty.attrs["discarded_remnants_count"] = 0
        out_empty.attrs["discarded_low_coverage_count"] = 0
        out_empty.attrs["unassayed_gaps_count"] = 0
        out_empty.attrs["unassayed_gaps_total_length"] = 0.0
        out_empty.attrs["contiguous_runs_count"] = 0
        return out_empty

    def is_missing_grade(val) -> bool:
        if pd.isna(val):
            return True
        try:
            fval = float(val)
        except (ValueError, TypeError):
            return True
        if missing_grade_values is not None:
            return any(np.isclose(fval, float(m)) for m in missing_grade_values)
        return fval < 0.0

    composite_records = []
    discarded_remnants_count = 0
    discarded_low_cov_count = 0
    total_gaps_count = 0
    total_gaps_length = 0.0
    total_runs_count = 0

    # Group by hole_id only to maintain sequential down-hole continuity
    for hole_id, grp in assay_df.groupby(hole_id_col, sort=False):
        sub = grp.sort_values([from_col, to_col]).copy()
        if len(sub) == 0:
            continue

        raw_from = sub[from_col].to_numpy(dtype=float)
        raw_to = sub[to_col].to_numpy(dtype=float)
        raw_grade = sub[grade_col].to_numpy()
        raw_domain = sub[domain_col].to_numpy() if domain_col is not None else None
        raw_density = (
            sub[density_col].to_numpy(dtype=float)
            if density_col is not None
            else np.ones(len(sub), dtype=float)
        )
        mean_density = float(np.nanmean(raw_density)) if len(raw_density) > 0 else 1.0
        if not np.isfinite(mean_density) or mean_density <= 0:
            mean_density = 1.0

        raw_coords = {c: sub[c].to_numpy(dtype=float) for c in coord_cols}

        # 1. Validation: from < to and strictly no overlapping intervals
        n_rows = len(raw_from)
        for i in range(n_rows):
            f_i = raw_from[i]
            t_i = raw_to[i]
            if t_i <= f_i:
                raise ValueError(
                    f"Invalid interval in hole '{hole_id}' at row {i}: "
                    f"from_m ({f_i}) >= to_m ({t_i})"
                )
            if i > 0 and f_i < raw_to[i - 1] - 1e-6:
                raise ValueError(
                    f"Overlapping intervals detected in drillhole '{hole_id}': "
                    f"interval [{f_i}, {t_i}] overlaps with preceding interval "
                    f"[{raw_from[i-1]}, {raw_to[i-1]}]"
                )

        # 2. Build segments and partition into contiguous runs
        # A run is a contiguous list of segments sharing the same domain and unbroken by splits.
        runs: list[list[dict]] = []
        current_run: list[dict] = []
        current_dom = None

        for i in range(n_rows):
            f_i = raw_from[i]
            t_i = raw_to[i]
            val_i = raw_grade[i]
            dom_i = raw_domain[i] if raw_domain is not None else None
            dens_i = (
                raw_density[i]
                if (np.isfinite(raw_density[i]) and raw_density[i] > 0)
                else mean_density
            )
            c_dict = {c: raw_coords[c][i] for c in coord_cols}

            missing_i = is_missing_grade(val_i)

            # Check gap between previous interval and current interval
            if i > 0:
                prev_to = raw_to[i - 1]
                gap_len = f_i - prev_to
                if gap_len > 1e-6:
                    total_gaps_count += 1
                    total_gaps_length += gap_len

                    if unassayed_treatment == "error":
                        raise ValueError(
                            f"Unassayed depth gap of {gap_len:.2f}m detected in hole '{hole_id}' "
                            f"between {prev_to}m and {f_i}m."
                        )

                    gap_causes_split = (unassayed_treatment == "split") or (
                        unassayed_treatment == "zero"
                        and max_gap_length > 0.0
                        and gap_len > max_gap_length
                    )

                    if gap_causes_split:
                        if current_run:
                            runs.append(current_run)
                            current_run = []
                            current_dom = None
                    else:
                        # Materialize gap segment (treated as unassayed rock)
                        gap_coords = {}
                        prev_mid = (raw_from[i - 1] + prev_to) / 2.0
                        curr_mid = (f_i + t_i) / 2.0
                        gap_mid = (prev_to + f_i) / 2.0
                        denom = curr_mid - prev_mid
                        for c in coord_cols:
                            p_val = raw_coords[c][i - 1]
                            c_val = raw_coords[c][i]
                            if (
                                np.isfinite(p_val)
                                and np.isfinite(c_val)
                                and abs(denom) > 1e-9
                            ):
                                gap_coords[c] = float(
                                    p_val
                                    + ((gap_mid - prev_mid) / denom) * (c_val - p_val)
                                )
                            elif np.isfinite(p_val):
                                gap_coords[c] = float(p_val)
                            else:
                                gap_coords[c] = float(c_val)

                        current_run.append(
                            {
                                "from": prev_to,
                                "to": f_i,
                                "length": gap_len,
                                "grade": unassayed_grade,
                                "density": mean_density,
                                "is_sampled": False,
                                "domain": current_dom,
                                "coords": gap_coords,
                            }
                        )

            # Check domain transition
            if (
                domain_col is not None
                and current_dom is not None
                and dom_i != current_dom
            ):
                if current_run:
                    runs.append(current_run)
                    current_run = []
                    current_dom = None

            # Handle current interval
            if missing_i:
                total_gaps_count += 1
                total_gaps_length += t_i - f_i
                if unassayed_treatment == "error":
                    raise ValueError(
                        f"Missing or unassayed grade detected in hole '{hole_id}' "
                        f"between {f_i}m and {t_i}m."
                    )
                if unassayed_treatment == "split":
                    if current_run:
                        runs.append(current_run)
                        current_run = []
                        current_dom = None
                    continue

                # For "zero" or "ignore", keep interval marked as unsampled
                seg = {
                    "from": f_i,
                    "to": t_i,
                    "length": t_i - f_i,
                    "grade": unassayed_grade,
                    "density": dens_i,
                    "is_sampled": False,
                    "domain": dom_i,
                    "coords": c_dict,
                }
            else:
                seg = {
                    "from": f_i,
                    "to": t_i,
                    "length": t_i - f_i,
                    "grade": float(val_i),
                    "density": dens_i,
                    "is_sampled": True,
                    "domain": dom_i,
                    "coords": c_dict,
                }

            current_run.append(seg)
            current_dom = dom_i

        if current_run:
            runs.append(current_run)

        # 3. Composite each contiguous run independently
        for run in runs:
            if not run:
                continue
            total_runs_count += 1

            run_start = run[0]["from"]
            run_end = run[-1]["to"]
            run_len = run_end - run_start
            run_dom = run[0]["domain"]

            if run_len <= 1e-9:
                continue

            # Establish composite interval boundaries
            comp_intervals = []
            if remnant_strategy == "distribute":
                n_comp = max(1, int(round(run_len / composite_length)))
                actual_len = run_len / n_comp
                if run_len < (min_length_ratio * composite_length):
                    discarded_remnants_count += 1
                    continue
                for ci in range(n_comp):
                    comp_intervals.append(
                        (
                            run_start + ci * actual_len,
                            run_start + (ci + 1) * actual_len,
                        )
                    )
            else:  # "discard"
                curr = run_start
                while curr + composite_length <= run_end + 1e-9:
                    comp_intervals.append((curr, curr + composite_length))
                    curr += composite_length
                remnant_len = run_end - curr
                if remnant_len >= (min_length_ratio * composite_length) - 1e-9:
                    comp_intervals.append((curr, run_end))
                elif remnant_len > 1e-9:
                    discarded_remnants_count += 1

            # Extract numpy arrays for the run's segments
            seg_from = np.array([s["from"] for s in run], dtype=float)
            seg_to = np.array([s["to"] for s in run], dtype=float)
            seg_grade = np.array([s["grade"] for s in run], dtype=float)
            seg_dens = np.array([s["density"] for s in run], dtype=float)
            seg_sampled = np.array([s["is_sampled"] for s in run], dtype=bool)

            for c_from, c_to in comp_intervals:
                c_len = c_to - c_from
                if c_len <= 1e-9:
                    continue

                # Overlap calculation
                overlap_starts = np.maximum(c_from, seg_from)
                overlap_ends = np.minimum(c_to, seg_to)
                overlaps = np.maximum(0.0, overlap_ends - overlap_starts)

                valid_mask = overlaps > 1e-9
                if not np.any(valid_mask):
                    continue

                active_lens = overlaps[valid_mask]
                active_grades = seg_grade[valid_mask]
                active_dens = seg_dens[valid_mask]
                active_sampled = seg_sampled[valid_mask]

                sampled_len = float(active_lens[active_sampled].sum())
                coverage_ratio = float(sampled_len / c_len) if c_len > 0 else 0.0

                # Check coverage threshold
                if coverage_ratio < min_coverage_ratio - 1e-9:
                    discarded_low_cov_count += 1
                    continue

                # Compute weighted grade based on unassayed_treatment
                if unassayed_treatment == "ignore":
                    if not np.any(active_sampled):
                        continue
                    sample_weights = (
                        active_lens[active_sampled] * active_dens[active_sampled]
                    )
                    tot_w = float(sample_weights.sum())
                    if tot_w <= 0:
                        continue
                    weighted_grade = float(
                        (sample_weights * active_grades[active_sampled]).sum() / tot_w
                    )
                else:
                    weights = active_lens * active_dens
                    tot_w = float(weights.sum())
                    if tot_w <= 0:
                        continue
                    weighted_grade = float((weights * active_grades).sum() / tot_w)

                rec: dict = {
                    hole_id_col: hole_id,
                    from_col: c_from,
                    to_col: c_to,
                    "length": c_len,
                    grade_col: weighted_grade,
                    "sampled_length": sampled_len,
                    "coverage_ratio": coverage_ratio,
                }
                if domain_col is not None:
                    rec[domain_col] = run_dom

                # Interpolate spatial coordinates to composite midpoint
                c_mid = (c_from + c_to) / 2.0
                for c_name in coord_cols:
                    raw_c = np.array(
                        [s["coords"].get(c_name, np.nan) for s in run], dtype=float
                    )
                    active_c = raw_c[valid_mask]
                    c_valid = np.isfinite(active_c)
                    if np.any(c_valid):
                        c_weights = active_lens[c_valid]
                        comp_coord = float(
                            (c_weights * active_c[c_valid]).sum() / c_weights.sum()
                        )
                    else:
                        comp_coord = np.nan
                    rec[c_name] = comp_coord

                composite_records.append(rec)

    out_df = pd.DataFrame(composite_records)
    out_df.attrs["composite_length"] = composite_length
    out_df.attrs["remnant_strategy"] = remnant_strategy
    out_df.attrs["unassayed_treatment"] = unassayed_treatment
    out_df.attrs["unassayed_grade"] = unassayed_grade
    out_df.attrs["discarded_remnants_count"] = discarded_remnants_count
    out_df.attrs["discarded_low_coverage_count"] = discarded_low_cov_count
    out_df.attrs["unassayed_gaps_count"] = total_gaps_count
    out_df.attrs["unassayed_gaps_total_length"] = total_gaps_length
    out_df.attrs["contiguous_runs_count"] = total_runs_count
    return out_df
