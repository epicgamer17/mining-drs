"""End-to-End Functional Resource Estimation Workflow (Stages 1 through 5).

Demonstrates the complete industry-standard workflow complying with CIM / NI 43-101 / JORC:
1. Data Preparation: Down-hole compositing (equal support) and high-grade capping (top-cutting).
2. Exploratory Data Analysis (EDA): Global statistics, CV rule of thumb, and log-probability diagnostics.
3. Spatial Domain Delineation: Boundary contact analysis (Hard vs. Soft boundary evaluation).
4. Interpolation / Extrapolation: Ordinary Kriging, RPEEE resource statement, and reserve conversion.
5. Production Reconciliation: Harry Parker (2012) F1, F2, F3 Mine-to-Mill performance factors.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mining.geostats import (
    analyze_crm_standards,
    plot_crm_control_chart,
    analyze_analytical_blanks,
    plot_blanks_performance,
    analyze_assay_duplicates,
    plot_duplicate_analysis,
    generate_qaqc_compliance_summary,
    analyze_sample_lengths,
    plot_sample_length_distribution,
    composite_drillhole_intervals,
    analyze_capping_thresholds,
    plot_capping_analysis,
    apply_grade_capping,
    exploratory_data_analysis,
    plot_eda_distributions,
    contact_profile_analysis,
    plot_contact_profile,
    calculate_downhole_variogram,
    calculate_experimental_semivariogram,
    calculate_variogram_map,
    plot_variogram_map,
    fit_1d_variogram_model,
    plot_1d_variogram_model,
    fit_3d_variogram_model,
    plot_3d_variogram_model,
    recommend_block_dimensions,
    plot_block_dimension_recommendation,
    ordinary_kriging_grid_estimation,
    calculate_cut_off_grade,
    classify_mineral_resources,
    convert_resource_to_reserve,
    classify_reserve_status,
    format_resource_statement,
    format_reserve_statement,
    plot_resource_to_reserve_waterfall,
    plot_resource_classification_map,
    plot_reserve_classification_map,
    reconcile_production_to_reserve,
    plot_production_reconciliation,
    weighted_cell_declustering,
    is_within_convex_hull,
)
from mining.economics import (
    calculate_net_smelter_return,
    calculate_equivalent_grade,
    plot_net_smelter_return_breakdown,
)


def generate_synthetic_deposit() -> pd.DataFrame:
    """Generates raw exploration drill core assays across two geological domains."""
    np.random.seed(42)
    records = []
    hole_ids = [f"DH{i+1:02d}" for i in range(36)]

    # 36 drillholes arranged on a 6x6 grid across a contact at x = 200m
    # 3 columns in SkarnWallRock (x = 75, 125, 175) and 3 columns in PorphyryCore (x = 225, 275, 325)
    for idx, hid in enumerate(hole_ids):
        col_x = 75.0 + (idx % 6) * 50.0
        col_y = 65.0 + (idx // 6) * 50.0

        # Down-hole depth from 0 to 60m with variable core run lengths (0.8m to 2.2m)
        depth = 0.0
        while depth < 60.0:
            interval_len = np.random.uniform(0.8, 2.2)
            to_depth = min(60.0, depth + interval_len)

            # Geological domain: Porphyry Core (x >= 200) vs. Skarn Wall Rock (x < 200)
            is_core = col_x >= 200.0
            domain = "PorphyryCore" if is_core else "SkarnWallRock"

            # Grade distribution: Core has higher grade with log-normal skewness
            if is_core:
                base_g = np.random.lognormal(mean=0.35, sigma=0.45)
            else:
                base_g = np.random.lognormal(mean=-0.80, sigma=0.40)

            # Signed distance to north-south geological contact at x = 200m
            dist_to_contact = col_x - 200.0

            records.append({
                "hole_id": hid,
                "from_m": depth,
                "to_m": to_depth,
                "length": to_depth - depth,
                "grade": max(0.05, float(base_g)),
                "domain": domain,
                "x": col_x,
                "y": col_y,
                "z": 500.0 - (depth + to_depth) / 2.0,
                "dist_to_contact": dist_to_contact,
            })
            depth = to_depth

    df = pd.DataFrame(records)
    # Inject a couple of extreme outlier nugget assays to test capping
    df.loc[12, "grade"] = 18.50
    df.loc[85, "grade"] = 14.20
    return df


def generate_synthetic_qaqc_data(n_samples: int = 650):
    """Generates synthetic CRM standards, analytical blanks, and duplicate assays."""
    np.random.seed(101)
    # Ensure >= 5.2% insertion rate per stream (and > 15.5% overall)
    n_ctrl = max(30, int(np.ceil(n_samples * 0.052)))

    # 1. CRM Standards: insertions of OREAS-501 (certified mean=1.25%, std=0.04%)
    crm_grades = np.random.normal(1.249, 0.038, n_ctrl)
    # Keep within +/-2.5s for compliant pass rate >= 98%
    crm_grades = np.clip(crm_grades, 1.25 - 2.4 * 0.04, 1.25 + 2.4 * 0.04)
    crm_df = pd.DataFrame({
        "standard_id": ["OREAS-501"] * n_ctrl,
        "grade": crm_grades,
        "insertion_idx": np.linspace(1, n_samples, n_ctrl, dtype=int),
    })

    # 2. Analytical Blanks: coarse & pulp blanks (LLD = 0.005% Cu)
    blank_grades = np.random.uniform(0.001, 0.006, n_ctrl)
    blanks_df = pd.DataFrame({
        "sample_type": ["blank"] * n_ctrl,
        "grade": blank_grades,
        "insertion_idx": np.linspace(5, n_samples - 5, n_ctrl, dtype=int),
    })

    # 3. Duplicate Assays: pairs of pulp duplicates
    orig_grades = np.random.uniform(0.35, 2.80, n_ctrl)
    dup_grades = orig_grades * np.random.normal(1.0, 0.032, n_ctrl)
    dup_df = pd.DataFrame({
        "original": orig_grades,
        "duplicate": dup_grades,
    })

    return crm_df, blanks_df, dup_df


def main():
    parser = argparse.ArgumentParser(description="End-to-End Resource Estimation Workflow")
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable figure generation and file saving",
    )
    args = parser.parse_args()

    print("\n" + "=" * 75)
    print("      END-TO-END RESOURCE ESTIMATION & PRODUCTION RECONCILIATION WORKFLOW")
    print("=" * 75)

    plots_dir = Path("plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # STAGE 0: DRILLHOLE ASSAY QA/QC VERIFICATION (NI 43-101 ITEM 11 & JORC TABLE 1)
    # -------------------------------------------------------------------------
    print("\n>>> STAGE 0: DRILLHOLE ASSAY QA/QC VERIFICATION (NI 43-101 Item 11 & JORC Table 1)")
    raw_df = generate_synthetic_deposit()
    print(f"  • Loaded {len(raw_df)} raw drill core assay intervals across {raw_df['hole_id'].nunique()} holes.")
    print(f"  • Raw interval lengths: min={raw_df['length'].min():.2f}m, max={raw_df['length'].max():.2f}m.")

    crm_df, blanks_df, dup_df = generate_synthetic_qaqc_data(len(raw_df))
    certified_vals = {"OREAS-501": {"mean": 1.25, "std": 0.04}}

    # 1. CRM Accuracy & Drift Analysis (Shewhart Control Rules)
    crm_res = analyze_crm_standards(
        assay_df=crm_df,
        standard_id_col="standard_id",
        grade_col="grade",
        certified_values=certified_vals,
        date_or_seq_col="insertion_idx",
    )
    print(f"  • CRM Standard OREAS-501: Pass Rate = {crm_res.attrs['overall_pass_rate_pct']:.1f}% ({crm_res.attrs['compliance_verdict']})")

    # 2. Analytical Blanks Carryover & Cross-Contamination Analysis
    blanks_res = analyze_analytical_blanks(
        assay_df=blanks_df,
        blank_flag_col="sample_type",
        grade_col="grade",
        detection_limit=0.005,
        date_or_seq_col="insertion_idx",
    )
    print(f"  • Analytical Blanks (LLD=0.005%): Pass Rate = {blanks_res.attrs['pass_rate_pct']:.1f}% ({blanks_res.attrs['compliance_verdict']})")

    # 3. Duplicate Precision Assessment (HARD & RMA Regression)
    dup_res = analyze_assay_duplicates(
        duplicate_df=dup_df,
        original_col="original",
        duplicate_col="duplicate",
        pair_type="pulp",
        detection_limit=0.005,
    )
    print(f"  • Pulp Duplicates: {dup_res.attrs['pct_meeting_hard_threshold']:.1f}% meeting HARD <= 10% (Target >= 90%, RMA Slope = {dup_res.attrs['rma_slope']:.3f})")

    # 4. Official QA/QC Compliance Table (NI 43-101 Chapter 11 / JORC Code)
    qaqc_summary = generate_qaqc_compliance_summary(
        total_drillhole_samples=len(raw_df),
        crm_results=crm_res,
        blanks_results=blanks_res,
        duplicate_results=dup_res,
    )
    print("\n--- NI 43-101 Item 11 QA/QC Insertion & Compliance Summary ---")
    print(qaqc_summary[["sample_type", "count", "insertion_rate_pct", "pass_rate_pct", "compliance_verdict"]].to_string(index=False))

    # Save Stage 0 Plots
    if not args.no_plot:
        fig_crm, _ = plot_crm_control_chart(crm_res, standard_name="OREAS-501", grade_unit="% Cu")
        crm_path = plots_dir / "workflow_crm_control_chart.png"
        fig_crm.savefig(crm_path, dpi=180, bbox_inches="tight")
        plt.close(fig_crm)
        print(f"  • CRM Shewhart control chart saved to: {crm_path}")

        fig_blk, _ = plot_blanks_performance(blanks_res, grade_unit="% Cu")
        blk_path = plots_dir / "workflow_blanks_performance.png"
        fig_blk.savefig(blk_path, dpi=180, bbox_inches="tight")
        plt.close(fig_blk)
        print(f"  • Blanks performance chart saved to: {blk_path}")

        fig_dup, _ = plot_duplicate_analysis(dup_res, grade_unit="% Cu")
        dup_path = plots_dir / "workflow_duplicate_precision.png"
        fig_dup.savefig(dup_path, dpi=180, bbox_inches="tight")
        plt.close(fig_dup)
        print(f"  • Duplicate precision charts saved to: {dup_path}")

    # -------------------------------------------------------------------------
    # STAGE 1: DATA PREPARATION (COMPOSITING & CAPPING)
    # -------------------------------------------------------------------------
    print("\n>>> STAGE 1: DATA PREPARATION (Support Effect & Capping)")

    # 1. Exploratory sample length analysis to justify compositing support
    length_analysis = analyze_sample_lengths(
        raw_df,
        length_col="length",
        from_col="from_m",
        to_col="to_m",
        domain_col="domain",
        proposed_lengths=[2.0],
        bench_height=10.0,
    )
    g_stats = length_analysis["global_stats"]
    p_cov = length_analysis["coverage_table"]
    recom_l = length_analysis["recommended_length"]
    cov_2m = p_cov[np.isclose(p_cov["candidate_length_m"], 2.0)].iloc[0]["pct_samples_covered"]

    print(f"  • Analyzed raw drill core intervals: {g_stats['count']} samples, {g_stats['total_drilled_meters']:.1f}m drilled.")
    print(f"  • Raw interval lengths: range [{g_stats['min_m']:.2f}m, {g_stats['max_m']:.2f}m], median {g_stats['median_m']:.2f}m, mode {g_stats['mode_m']:.2f}m.")
    print(f"  • Selected 2.0m composite length envelopes {cov_2m:.1f}% of raw intervals without sample splitting.")
    print(f"  • Bench compatibility: 2.0m is a clean 1/5th sub-multiple of the 10.0m mining bench.")

    if not args.no_plot:
        fig_len, _ = plot_sample_length_distribution(
            raw_df,
            proposed_length=2.0,
            length_col="length",
            from_col="from_m",
            to_col="to_m",
            domain_col="domain",
            bench_height=10.0,
            title="Raw Drill Core Sample Length Distribution & 2.0m Compositing Justification",
        )
        len_path = plots_dir / "workflow_sample_length_distribution.png"
        fig_len.savefig(len_path, dpi=180, bbox_inches="tight")
        plt.close(fig_len)
        print(f"  • Sample length distribution chart saved to: {len_path}")

    # 2. Down-hole regular compositing to 2.0m with domain boundary constraint
    comp_df = composite_drillhole_intervals(
        raw_df,
        composite_length=2.0,
        domain_col="domain",
        min_length_ratio=0.50,
        remnant_strategy="discard",
    )
    print(f"  • Created {len(comp_df)} regular 2.0m composites constrained by geological domain.")
    print(f"  • Discarded terminal remnants: {comp_df.attrs['discarded_remnants_count']}.")

    # 3. High-grade outlier diagnostic & Parrish (1997) Decile Analysis
    capping_diag = analyze_capping_thresholds(
        comp_df,
        grade_col="grade",
        length_col="length",
    )
    p_rules = capping_diag["parrish_rules"]
    d10_metal = p_rules["rule1_decile10_metal_gt_40pct"]["observed_value"]
    c100_metal = p_rules["rule2_centile100_metal_gt_10pct"]["observed_value"]
    rec_cap = capping_diag["recommended_cap_grade"]

    print(f"  • Parrish (1997) Outlier Analysis: Decile 10 metal = {d10_metal:.1f}% (Limit: 40%), Centile 100 metal = {c100_metal:.1f}% (Limit: 10%).")
    verdict_text = "CAPPING MANDATORY" if capping_diag["parrish_capping_required"] else "NO CAPPING REQUIRED"
    rec_cap_display = f"{rec_cap:.2f}% Cu" if rec_cap is not None else "None"
    print(f"  • Statutory Verdict: {verdict_text} (Mathematically recommended cap: {rec_cap_display}).")

    if not args.no_plot:
        fig_cap, _ = plot_capping_analysis(
            capping_diag,
            selected_cap_grade=rec_cap,
            grade_unit="% Cu",
            title="High-Grade Outlier Diagnostics & Parrish (1997) Capping Analysis",
        )
        cap_path = plots_dir / "workflow_capping_analysis.png"
        fig_cap.savefig(cap_path, dpi=180, bbox_inches="tight")
        plt.close(fig_cap)
        print(f"  • Capping diagnostic chart saved to: {cap_path}")

    # 4. Statistical Top-Cutting (Capping) on composites using "auto" threshold
    capped_df = apply_grade_capping(
        comp_df,
        cap_grade="auto",
        grade_col="grade",
        length_col="length",
        output_col="capped_grade",
    )
    cap_sum = capped_df.attrs["capping_summary"]
    cap_disp = f"{cap_sum['cap_grade']:.2f}% Cu" if cap_sum['cap_grade'] is not None else "None (Uncapped)"
    print(f"  • Applied automatic capping at {cap_disp} (Parrish threshold).")
    print(f"  • Capped samples: {cap_sum['samples_capped']} ({cap_sum['samples_capped_pct']:.1f}%).")
    print(f"  • Total metal reduction: {cap_sum['metal_reduction_pct']:.2f}% (acceptable industry range: 1–5%).")
    print(f"  • CV reduction: {cap_sum['uncapped_cv']:.2f} -> {cap_sum['capped_cv']:.2f}.")

    # -------------------------------------------------------------------------
    # STAGE 2: EXPLORATORY DATA ANALYSIS (EDA)
    # -------------------------------------------------------------------------
    print("\n>>> STAGE 2: EXPLORATORY DATA ANALYSIS (EDA)")
    # Run cell declustering to compute spatial weights for EDA comparison
    weights, _, _ = weighted_cell_declustering(
        capped_df,
        grade_col="capped_grade",
    )
    capped_df["declust_weight"] = weights

    eda_summary = exploratory_data_analysis(
        capped_df,
        grade_col="capped_grade",
        weights_col="declust_weight",
    )
    print(eda_summary[["Naive", "Declustered"]].round(3).to_string())
    print(f"\n  • Geostatistical CV Audit: {eda_summary.attrs['cv_status']}")
    if "clustering_bias_pct" in eda_summary.attrs:
        print(f"  • Preferential Drilling Bias: {eda_summary.attrs['clustering_bias_pct']:+.1f}%")

    # Generate 3-Panel EDA Distribution Plot
    if not args.no_plot:
        fig_eda, _ = plot_eda_distributions(
            capped_df,
            grade_col="grade",
            capped_grade_col="capped_grade",
            cap_grade=cap_sum["cap_grade"],
            grade_unit="% Cu",
            title="Deposit Exploratory Data Analysis & Capping Validation",
        )
        eda_plot_path = plots_dir / "workflow_eda_distribution.png"
        fig_eda.savefig(eda_plot_path, dpi=180, bbox_inches="tight")
        plt.close(fig_eda)
        print(f"  • EDA distribution plot saved to: {eda_plot_path}")

    # -------------------------------------------------------------------------
    # STAGE 3: SPATIAL DOMAIN DELINEATION (CONTACT ANALYSIS)
    # -------------------------------------------------------------------------
    print("\n>>> STAGE 3: SPATIAL DOMAIN DELINEATION (Contact Analysis)")
    contact_df = contact_profile_analysis(
        capped_df,
        domain_col="domain",
        grade_col="capped_grade",
        contact_surface=[(200.0, 0.0), (200.0, 500.0)],
        bin_width=20.0,
        max_distance=120.0,
        domain_a="SkarnWallRock",
        domain_b="PorphyryCore",
    )
    print(f"  • Evaluated boundary continuity: SkarnWallRock vs. PorphyryCore.")
    print(f"  • Contact Step Jump Δ: {contact_df.attrs['step_change']:.2f}% Cu ({contact_df.attrs['step_ratio']*100:.1f}% relative).")
    print(f"  • Boundary Decision: {contact_df.attrs['boundary_type']}")
    print(f"  • Recommendation: {contact_df.attrs['recommendation']}")

    if not args.no_plot:
        fig_contact, _ = plot_contact_profile(
            contact_df,
            domain_a_name="Skarn Wall Rock",
            domain_b_name="Porphyry Core",
            grade_unit="% Cu",
            title="Boundary Contact Analysis: Skarn vs. Porphyry Contact",
        )
        contact_plot_path = plots_dir / "workflow_contact_profile.png"
        fig_contact.savefig(contact_plot_path, dpi=180, bbox_inches="tight")
        plt.close(fig_contact)
        print(f"  • Contact profile plot saved to: {contact_plot_path}")

    # -------------------------------------------------------------------------
    # STAGE 4: SPATIAL CONTINUITY MODELING & INTERPOLATION
    # -------------------------------------------------------------------------
    print("\n>>> STAGE 4: SPATIAL CONTINUITY MODELING & INTERPOLATION")

    # -------------------------------------------------------------------------
    # STAGE 4: SPATIAL CONTINUITY MODELING (STAGE 6: RANGES & ANISOTROPY ELLIPSOID)
    # -------------------------------------------------------------------------
    # 1. Down-hole variography to isolate true 3D micro-scale nugget effect c0
    dh_var = calculate_downhole_variogram(
        capped_df,
        lag_distance=2.0,
        n_lags=5,
        grade_col="capped_grade",
        domain_col="domain",
    )
    dh_fit = fit_1d_variogram_model(dh_var, model="spherical")
    c0_global = float(dh_var.attrs["nugget_estimate"])
    print(f"  • Down-hole Variogram Analysis: Extrapolated 3D Nugget Effect c0 = {c0_global:.3f} (% Cu)^2 (R² = {dh_fit['r2']:.3f}).")

    if not args.no_plot:
        fig_dh_var, _ = plot_1d_variogram_model(
            experimental_data=dh_var,
            fitted_model=dh_fit,
            grade_unit="% Cu",
            title="Down-Hole Experimental Semivariogram & Nugget Isolation (CIM §5, SME §4.3)",
        )
        dh_var_path = plots_dir / "workflow_downhole_variogram.png"
        fig_dh_var.savefig(dh_var_path, dpi=180, bbox_inches="tight")
        plt.close(fig_dh_var)
        print(f"  • Down-hole variogram plot saved to: {dh_var_path}")

    # 2. Variogram Surface Maps in 3D Slices (find principal axes of continuity across XY, XZ, YZ)
    vmap_3d = calculate_variogram_map(
        capped_df,
        grades="capped_grade",
        lag_distance=50.0,
        n_lags=5,
        plane="all",
        domain_col="domain",
    )
    print(f"  • 3D Variogram Surface Map Suite:")
    print(f"    - Horizontal Plan (XY) Major Azimuth : {vmap_3d['xy']['estimated_major_azimuth']:.1f}° (Anisotropy Ratio = {vmap_3d['xy']['estimated_anisotropy_ratio']:.2f})")
    print(f"    - Vertical E-W (XZ) Apparent Dip     : {vmap_3d['xz']['estimated_major_azimuth']:.1f}° (Anisotropy Ratio = {vmap_3d['xz']['estimated_anisotropy_ratio']:.2f})")
    print(f"    - Vertical N-S (YZ) Apparent Dip     : {vmap_3d['yz']['estimated_major_azimuth']:.1f}° (Anisotropy Ratio = {vmap_3d['yz']['estimated_anisotropy_ratio']:.2f})")

    if not args.no_plot:
        fig_vmap_3d, _ = plot_variogram_map(
            vmap_3d,
            title="3D Orthogonal Variogram Surface Map Suite (SME §4.3, Leapfrog/Supervisor Equivalent)",
            overlay_ellipse=True,
        )
        vmap_3d_path = plots_dir / "workflow_variogram_surface_maps_3d.png"
        fig_vmap_3d.savefig(vmap_3d_path, dpi=180, bbox_inches="tight")
        plt.close(fig_vmap_3d)
        print(f"  • 3D Variogram surface map suite saved to: {vmap_3d_path}")

    # 3. Physical Structural Geology Alignment & 3D Geometric Anisotropy Fitting
    # Physical geology: N-S contact strike=0.0°, dip=0.0° measured from acoustic televiewers / oriented core
    acoustic_televiewer_orientation = (0.0, 0.0)
    fit_3d = fit_3d_variogram_model(
        coords=capped_df[["x", "y", "z"]],
        grades=capped_df["capped_grade"],
        lag_distance=40.0,
        n_lags=5,
        angles=(vmap_3d["xy"]["estimated_major_azimuth"], 0.0, 0.0),
        geological_orientation=acoustic_televiewer_orientation,
        enforce_geological_alignment=True,
        fix_nugget=c0_global,
        model="spherical",
    )
    geo_align = fit_3d["geological_alignment"]
    print(f"  • Physical Geology Alignment (Acoustic Televiewer / Oriented Core):")
    print(f"    - Measured Structural Geology: Strike = {geo_align['geological_strike']:.1f}°, Dip = {geo_align['geological_dip']:.1f}°")
    print(f"    - Empirical Variogram Strike : {geo_align['variogram_strike']:.1f}° (Deviation = {geo_align['strike_deviation_deg']:.1f}°, Aligned={geo_align['is_aligned']})")
    print(f"  • 3D Geometric Anisotropy Ellipsoid Fit: Major={fit_3d['ranges'][0]:.1f}m, Semi-Major={fit_3d['ranges'][1]:.1f}m, Minor={fit_3d['ranges'][2]:.1f}m (Global R²={fit_3d['r2']:.3f}).")

    if not args.no_plot:
        fig_3d, _ = plot_3d_variogram_model(
            fit_3d,
            grade_unit="% Cu",
            title="3D Geometric Anisotropy Ellipsoid Model Audit (CIM MRMR §6.8, JORC Table 1)",
        )
        fit_3d_path = plots_dir / "workflow_3d_anisotropy_fit.png"
        fig_3d.savefig(fit_3d_path, dpi=180, bbox_inches="tight")
        plt.close(fig_3d)
        print(f"  • 3D Anisotropy ellipsoid audit plot saved to: {fit_3d_path}")

    # 4. Block Model Grid Sizing Justification (1/4 to 1/3 Spacing Rule)
    block_rec = recommend_block_dimensions(
        capped_df,
        bench_height=10.0,
        x_col="x",
        y_col="y",
        hole_id_col="hole_id",
        ratio="third",
        round_to_nearest=1.0,
    )
    dx, dy, dz = block_rec["recommended_block_size"]
    x0, y0, z0 = block_rec["recommended_origin"]
    nx, ny, nz = block_rec["recommended_n_blocks"]
    nom_spacing = block_rec["nominal_drill_spacing"]

    print(f"  • Drillhole Spacing Analysis: Nominal collar spacing = {nom_spacing:.1f}m (median nearest-neighbor).")
    print(f"  • Recommended Block Dimensions (dx, dy, dz): ({dx:.1f}m, {dy:.1f}m, {dz:.1f}m) based on 1/3 rule.")
    print(f"  • Recommended Grid: {nx}x{ny} horizontal blocks (origin=({x0:.1f}, {y0:.1f})).")

    if not args.no_plot:
        fig_blk, _ = plot_block_dimension_recommendation(
            block_rec,
            drillholes=capped_df,
            x_col="x",
            y_col="y",
            hole_id_col="hole_id",
            title="Drillhole Spacing Analysis & Recommended Block Model Grid Dimensions",
        )
        blk_path = plots_dir / "workflow_block_dimension_recommendation.png"
        fig_blk.savefig(blk_path, dpi=180, bbox_inches="tight")
        plt.close(fig_blk)
        print(f"  • Block sizing recommendation plot saved to: {blk_path}")

    # 5. Multi-domain Ordinary Kriging: honors Hard Boundary diagnosed in Stage 3
    dh_all = capped_df.groupby(["hole_id", "domain"])[["x", "y", "capped_grade"]].mean().reset_index()
    samples_xy = dh_all[["x", "y"]].to_numpy()
    sample_grades = dh_all["capped_grade"].to_numpy()
    sample_domains = dh_all["domain"].to_numpy()

    # Target grid derived directly from recommended block model dimensions
    grid_x = x0 + (np.arange(nx) + 0.5) * dx
    grid_y = y0 + (np.arange(ny) + 0.5) * dy
    gx, gy = np.meshgrid(grid_x, grid_y)
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])
    grid_domains = np.where(grid_pts[:, 0] >= 200.0, "PorphyryCore", "SkarnWallRock")

    # Fit domain variogram models
    domain_models = {}
    for dom in ["PorphyryCore", "SkarnWallRock"]:
        sub = dh_all[dh_all["domain"] == dom]
        exp_dom = calculate_experimental_semivariogram(
            coords=sub[["x", "y"]].values,
            grades=sub["capped_grade"].values,
            lag_distance=50.0,
            n_lags=4,
        )
        fit_dom = fit_1d_variogram_model(
            exp_dom,
            model="spherical",
            fix_nugget=min(c0_global * 0.2, float(exp_dom.attrs["sample_variance"]) * 0.3),
        )
        domain_models[dom] = fit_dom

    sill_dict = {dom: max(0.01, float(fit["sill"])) for dom, fit in domain_models.items()}
    range_dict = {dom: max(50.0, float(fit["range"])) for dom, fit in domain_models.items()}
    nugget_dict = {dom: max(0.005, float(fit["nugget"])) for dom, fit in domain_models.items()}
    print(f"  • Porphyry Core Variogram: Spherical (c0={nugget_dict['PorphyryCore']:.3f}, c={sill_dict['PorphyryCore']:.3f}, a={range_dict['PorphyryCore']:.1f}m)")
    print(f"  • Skarn Wall Rock Variogram: Spherical (c0={nugget_dict['SkarnWallRock']:.3f}, c={sill_dict['SkarnWallRock']:.3f}, a={range_dict['SkarnWallRock']:.1f}m)")

    # Pass fitted 3D anisotropy ellipsoid parameters and downhole nugget into Ordinary Kriging
    aniso_ranges_2d = (float(fit_3d["ranges"][0]), float(fit_3d["ranges"][1]))
    aniso_angle_2d = float(fit_3d["angles"][0])
    sample_hole_ids = dh_all["hole_id"].to_numpy()

    ok_estimates, ok_vars = ordinary_kriging_grid_estimation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=grid_pts,
        sill=sill_dict,
        range_param=range_dict,
        nugget=nugget_dict,
        variogram_model=fit_3d["model"],
        anisotropy_ranges=aniso_ranges_2d,
        anisotropy_angles=aniso_angle_2d,
        k_neighbors=min(12, len(samples_xy)),
        sample_domains=sample_domains,
        grid_domains=grid_domains,
        sample_hole_ids=sample_hole_ids,
        max_per_drillhole=2,
    )

    # Cut-Off Grade Determination
    cog = calculate_cut_off_grade(
        processing_cost=10.50,
        ga_cost=2.20,
        commodity_price=3.80,
        metallurgical_recovery=88.0,
        payable_metal_factor=0.95,  # 95% smelter copper payability
        mining_cost=2.40,
        selling_cost=0.35,
        metal_conversion_factor=22.0462,  # % Cu to lbs/t
    )
    print(f"  • Economic Breakeven Cut-Off Grade: {cog:.3f}% Cu.")

    # Concession boundary and spatial interpolation audit
    gb = block_rec["grid_bounds"]
    concession_boundary = [(gb["x_min"], gb["y_min"]), (gb["x_max"], gb["y_min"]), (gb["x_max"], gb["y_max"]), (gb["x_min"], gb["y_max"])]
    is_interp = is_within_convex_hull(samples_xy, grid_pts)

    block_tonnes = float(dx * dy * dz * 2.70)  # Volume * specific gravity (2.70 t/m3)
    block_cats = classify_mineral_resources(
        grid_points=grid_pts,
        samples_xy=samples_xy,
        kriging_variances=ok_vars,
        variance_threshold_measured=0.18,
        variance_threshold_indicated=0.25,
        max_radius_measured=85.0,
        max_radius_indicated=90.0,
        min_holes_measured=3,
        min_holes_indicated=2,
        is_interpolated=is_interp,
        smoothing_radius=20.0,
    )

    block_res_df = pd.DataFrame({
        "category": block_cats,
        "grade": ok_estimates,
        "tonnes": block_tonnes,
        "x": grid_pts[:, 0],
        "y": grid_pts[:, 1],
        "domain": grid_domains,
    })

    # Mineral Resource Statement
    res_stmt = format_resource_statement(
        block_res_df,
        cutoff_grade=cog,
        commodity_price="$3.80/lb Cu",
        metallurgical_recovery=88.0,
        rpeee_constraint="Constrained within Lerchs-Grossmann optimized pit shell",
    )
    print("\n--- Mineral Resource Statement ---")
    print(res_stmt.to_string(index=False))

    # Reserve Conversion with Modifying Factors
    reserve_df = convert_resource_to_reserve(
        block_res_df,
        mining_dilution_pct=6.0,
        mining_recovery_pct=94.0,
        cutoff_grade=cog,
        dilution_grade=0.10,
    )

    res_stmt_table = format_reserve_statement(
        reserve_df,
        cutoff_grade=cog,
        mining_dilution_pct=6.0,
        mining_recovery_pct=94.0,
        commodity_price="$3.80/lb Cu",
        metallurgical_recovery=88.0,
    )
    print("\n--- Mineral Reserve Statement (Run-of-Mine Feed) ---")
    print(res_stmt_table.to_string(index=False))

    # Save Waterfall Bridge
    if not args.no_plot:
        fig_wf, _ = plot_resource_to_reserve_waterfall(
            block_res_df,
            reserve_df,
            cutoff_grade=cog,
            mining_dilution_pct=6.0,
            mining_recovery_pct=94.0,
            dilution_grade=0.10,
            grade_unit="% Cu",
        )
        wf_plot_path = plots_dir / "workflow_reserve_waterfall.png"
        fig_wf.savefig(wf_plot_path, dpi=180, bbox_inches="tight")
        plt.close(fig_wf)
        print(f"  • Reserve reconciliation waterfall saved to: {wf_plot_path}")

        # Stage 4 Plan Maps
        fig_res_map, _ = plot_resource_classification_map(
            block_res_df,
            boundary=concession_boundary,
            category_col="category",
            drillholes=dh_all,
            title="Stage 4: CIM / JORC Mineral Resource Classification Plan",
        )
        res_map_path = plots_dir / "workflow_resource_classification_map.png"
        fig_res_map.savefig(res_map_path, dpi=180, bbox_inches="tight")
        plt.close(fig_res_map)
        print(f"  • Resource classification map saved to: {res_map_path}")

        reserve_block_model = classify_reserve_status(
            block_res_df,
            cutoff_grade=cog,
            mining_dilution_pct=6.0,
            mining_recovery_pct=94.0,
            dilution_grade=0.10,
        )
        fig_rev_map, _ = plot_reserve_classification_map(
            reserve_block_model,
            boundary=concession_boundary,
            drillholes=dh_all,
            title="Stage 4: Mineral Reserve Status Map (Modifying Factors Applied)",
        )
        rev_map_path = plots_dir / "workflow_reserve_classification_map.png"
        fig_rev_map.savefig(rev_map_path, dpi=180, bbox_inches="tight")
        plt.close(fig_rev_map)
        print(f"  • Reserve classification map saved to: {rev_map_path}")

    # -------------------------------------------------------------------------
    # STAGE 4B: POLYMETALLIC VALUATION & NET SMELTER RETURN (CIM §7.2, JORC CL 50)
    # -------------------------------------------------------------------------
    print("\n--- Polymetallic Equivalency & Net Smelter Return Valuation ---")
    # Porphyry Cu-Au co-product: synthesize associated gold grades
    np.random.seed(99)
    au_grades = np.maximum(0.05, 0.35 * ok_estimates + np.random.normal(0.0, 0.04, len(ok_estimates)))
    block_res_df["grade_cu"] = ok_estimates
    block_res_df["grade_au"] = au_grades

    # 1. JORC Clause 50 Metal Equivalency (CuEq)
    secondary_cfg = {
        "Au": {
            "grade_col": "grade_au",
            "price": 1900.0,              # $/oz
            "recovery": 0.75,
            "conversion_factor": 0.0321507, # g/t to oz/t
        }
    }
    eq_block_df = calculate_equivalent_grade(
        block_model=block_res_df,
        primary_commodity="Cu",
        primary_grade_col="grade_cu",
        primary_price=3.80,
        primary_recovery=0.88,
        secondary_commodities=secondary_cfg,
        primary_unit_conversion=22.0462,
    )
    print(f"  • Primary Metal Grade (Cu) : {eq_block_df.attrs['mean_primary_grade']:.3f}% Cu")
    print(f"  • Secondary Metal Grade (Au): {block_res_df['grade_au'].mean():.3f} g/t Au")
    print(f"  • Equivalent Grade (CuEq)  : {eq_block_df.attrs['mean_equivalent_grade']:.3f}% CuEq")
    print(f"  • JORC Cl. 50 Disclosure   : {eq_block_df.attrs['formula_string']}")

    # 2. CIM MRMR §7.2 Net Smelter Return ($/t)
    commodities_cfg = {
        "Cu": {
            "grade_col": "grade_cu",
            "price": 3.80,
            "unit_conversion": 22.0462,
            "recovery": 0.88,
            "payability": 0.95,
            "refining_charge": 0.08,
            "treatment_charge_per_metal_unit": 0.05,
        },
        "Au": {
            "grade_col": "grade_au",
            "price": 1900.0,
            "unit_conversion": 0.0321507,
            "recovery": 0.75,
            "payability": 0.90,
            "refining_charge": 5.0,
        },
    }
    nsr_block_df = calculate_net_smelter_return(
        block_model=block_res_df,
        commodities_config=commodities_cfg,
        royalty_pct=2.0,
        offsite_costs_per_tonne=2.50,
        currency="$",
    )
    print(f"  • Mean Gross Realized Revenue: ${nsr_block_df.attrs['mean_gross_nsr']:.2f}/t")
    print(f"  • Mean Net Smelter Return (NSR): ${nsr_block_df.attrs['mean_nsr']:.2f}/t")
    shares_str = ", ".join([f"{c}: {s:.1f}%" for c, s in nsr_block_df.attrs["commodity_percentage_shares"].items()])
    print(f"  • Revenue Share by Metal      : {shares_str}")

    if not args.no_plot:
        fig_nsr, _ = plot_net_smelter_return_breakdown(
            nsr_block_df,
            title="Stage 4: Polymetallic Net Smelter Return Breakdown (Cu-Au Deposit)",
        )
        nsr_plot_path = plots_dir / "workflow_nsr_breakdown.png"
        fig_nsr.savefig(nsr_plot_path, dpi=180, bbox_inches="tight")
        plt.close(fig_nsr)
        print(f"  • NSR breakdown dashboard saved to: {nsr_plot_path}")

    # -------------------------------------------------------------------------
    # STAGE 5: PRODUCTION RECONCILIATION (PARKER F1, F2, F3 FACTORS)
    # -------------------------------------------------------------------------
    print("\n>>> STAGE 5: PRODUCTION RECONCILIATION (Mine-to-Mill Validation)")
    # 12-Month Historical Production Reconciliation
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    tot_rom_tonnes = reserve_df["rom_tonnes"].sum()
    monthly_rom_tonnes = tot_rom_tonnes / 12.0
    avg_rom_grade = reserve_df["rom_grade"].mean()

    # Synthetic monthly production logs simulating real operational dynamics
    prod_records = []
    for m in months:
        # Long-term reserve plan for the month
        res_t = monthly_rom_tonnes * np.random.uniform(0.95, 1.05)
        res_g = avg_rom_grade * np.random.uniform(0.96, 1.04)

        # Grade control model (blastholes): slight local variation
        gc_t = res_t * np.random.uniform(0.98, 1.04)
        gc_g = res_g * np.random.uniform(0.97, 1.03)

        # Operational intermediate ROM stockpile movements (buildup in dry months, drawdown in wet months)
        # Months 1-4: pit dumps ~0.02 Mt into ROM stockpile buffer
        # Months 7-9: mill reclaims ~0.02-0.03 Mt from ROM stockpile
        if m in ("Jan", "Feb", "Mar", "Apr"):
            sp_delta_t = 0.02 * 1e6
            sp_delta_g = gc_g
        elif m in ("Jul", "Aug", "Sep"):
            sp_delta_t = -0.025 * 1e6
            sp_delta_g = gc_g
        else:
            sp_delta_t = 0.00
            sp_delta_g = gc_g

        # Direct mill feed from pit = gc_t - sp_delta_t (plus minor milling operational noise)
        mill_t = (gc_t - sp_delta_t) * np.random.uniform(0.99, 1.01)
        mill_g = gc_g * np.random.uniform(0.98, 1.01)

        prod_records.append({
            "period": m,
            "res_t": res_t / 1e6,  # Mt
            "res_g": res_g,
            "gc_t": gc_t / 1e6,
            "gc_g": gc_g,
            "mill_t": mill_t / 1e6,
            "mill_g": mill_g,
            "sp_delta_t": sp_delta_t / 1e6,
            "sp_delta_g": sp_delta_g,
        })
    p_df = pd.DataFrame(prod_records)

    reconcile_df = reconcile_production_to_reserve(
        reserve_data=p_df[["period", "res_t", "res_g"]].rename(columns={"res_t": "tonnes", "res_g": "grade"}),
        plant_data=p_df[["period", "mill_t", "mill_g"]].rename(columns={"mill_t": "tonnes", "mill_g": "grade"}),
        grade_control_data=p_df[["period", "gc_t", "gc_g"]].rename(columns={"gc_t": "tonnes", "gc_g": "grade"}),
        stockpile_data=p_df[["period", "sp_delta_t", "sp_delta_g"]].rename(columns={"sp_delta_t": "delta_tonnes", "sp_delta_g": "delta_grade"}),
        period_col="period",
        grade_unit="% Cu",
    )

    print("\n--- Harry Parker (2012) Mine-to-Mill Reconciliation Summary ---")
    cols_display = [
        "period",
        "f1_metal_factor",
        "f2_metal_factor", "f2_adj_metal_factor",
        "f3_metal_factor", "f3_adj_metal_factor",
    ]
    print(reconcile_df[cols_display].round(3).to_string(index=False))
    print(f"\n  • Stockpile Accounting   : {reconcile_df.attrs['stockpile_mode']}")
    print(f"  • System Health Diagnosis: {reconcile_df.attrs['health_status']}")
    print(f"  • Cumulative F1 (Model to Mine)     : {reconcile_df.attrs['f1_factor']:.3f}")
    print(f"  • Cumulative F2 (Direct Delivery)   : {reconcile_df.attrs['f2_unadjusted_factor']:.3f}")
    print(f"  • Cumulative F2 (Stockpile-Adjusted): {reconcile_df.attrs['f2_adjusted_factor']:.3f}")
    print(f"  • Cumulative F3 (Total Realization) : {reconcile_df.attrs['f3_factor']:.3f}")

    if not args.no_plot:
        fig_rec, _ = plot_production_reconciliation(
            reconcile_df,
            grade_unit="% Cu",
            tonnage_unit="Mt",
            metal_unit="kt",
            title="12-Month Mine-to-Mill Production Reconciliation Dashboard (Parker F-Factors & Stockpile Accounting)",
        )
        rec_plot_path = plots_dir / "workflow_production_reconciliation.png"
        fig_rec.savefig(rec_plot_path, dpi=180, bbox_inches="tight")
        plt.close(fig_rec)
        print(f"  • Reconciliation dashboard saved to: {rec_plot_path}")

    print("\n" + "=" * 75)
    print("                 WORKFLOW EXECUTION COMPLETE")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
