"""Example: 2D Block Model Estimation using Simple and Ordinary Kriging.

Demonstrates geostatistical spatial interpolation of exploration drillholes across
a regular mine block grid:
1. Defines exploration drillhole assay samples and concession boundary.
2. Generates a regular 2D block grid across the deposit.
3. Compares Geostatistical Estimators:
   - Simple Kriging (SK): Uses known global prior mean (gracefully reverts in un-drilled zones).
   - Ordinary Kriging (OK): Enforces local unbiasedness (sum of weights = 1).
   - Kriging Estimation Variance (sigma^2): Maps spatial uncertainty for resource classification.
   - Inverse Distance Squared (IDW^2): Classical benchmark comparison.
4. Performs Spatial Audit: Interpolation vs. Extrapolation (Convex Hull).
5. Computes Grade-Tonnage curves across economic cutoff grades for Ordinary Kriging.
6. Generates high-resolution 4-panel plan maps (Grades, Variances, and Extrapolation Masking).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure repository root is on sys.path for direct script execution
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, KDTree

from drs_mining.components.estimation import (
    calculate_experimental_semivariogram,
    calculate_directional_semivariograms,
    calculate_variogram_map,
    plot_variogram_map,
    fit_1d_variogram_model,
    plot_1d_variogram_model,
    simple_kriging_grid_estimation,
    ordinary_kriging_grid_estimation,
    inverse_distance_weighting,
    nearest_neighbor_grid_estimation,
    kriging_cross_validation,
    plot_cross_validation_diagnostics,
    compare_model_estimation_methods,
    is_within_convex_hull,
    grade_tonnage_table,
    plot_grade_tonnage_curve,
    weighted_cell_declustering,
    plot_cell_declustering_curve,
    plot_swath_analysis,
    classify_resources_by_drill_spacing,
    format_resource_statement,
    calculate_cut_off_grade,
    convert_resource_to_reserve,
    classify_reserve_status,
    format_reserve_statement,
    plot_resource_to_reserve_waterfall,
    plot_reserve_classification_map,
    plot_resource_classification_map,
    plot_in_situ_vs_diluted_curves,
)


def create_sample_deposit(seed: int = 42) -> tuple[pd.DataFrame, list[tuple[float, float]]]:
    """Sample copper porphyry exploration drillholes and concession perimeter.

    Simulates a realistic 56-hole delineation drilling campaign on a ~60m grid
    penetrating a zoned porphyry copper deposit (high-grade core decaying to waste halo).
    """
    rng = np.random.default_rng(seed)
    gx = np.linspace(130.0, 570.0, 8)
    gy = np.linspace(110.0, 480.0, 7)
    gxx, gyy = np.meshgrid(gx, gy)
    hx = gxx.ravel() + rng.uniform(-12.0, 12.0, gxx.size)
    hy = gyy.ravel() + rng.uniform(-12.0, 12.0, gyy.size)

    # Core centered at (360, 290) with anisotropic elongation
    d_core = np.sqrt(((hx - 360.0) / 130.0) ** 2 + ((hy - 290.0) / 95.0) ** 2)
    base_grades = 0.22 + 2.15 * np.exp(-0.5 * (d_core ** 2))
    noise = rng.lognormal(mean=0.0, sigma=0.16, size=len(hx))
    grades = np.clip(np.round(base_grades * noise, 3), 0.08, 3.50)

    drillholes = pd.DataFrame(
        {
            "hole_id": [f"DH{i+1:02d}" for i in range(len(hx))],
            "x": np.round(hx, 1),
            "y": np.round(hy, 1),
            "grade": grades,
        }
    )

    boundary = [
        (80.0, 70.0),
        (620.0, 80.0),
        (640.0, 530.0),
        (380.0, 550.0),
        (90.0, 510.0),
    ]

    return drillholes, boundary


def generate_grid_points(
    boundary: list[tuple[float, float]],
    grid_resolution: float = 10.0,
) -> tuple[
    np.ndarray,
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[float, float, float, float],
]:
    """Generates regular 2D grid nodes clipped within the concession boundary."""
    b_arr = np.array(boundary)
    min_x, max_x = b_arr[:, 0].min(), b_arr[:, 0].max()
    min_y, max_y = b_arr[:, 1].min(), b_arr[:, 1].max()

    xs = np.arange(min_x, max_x + grid_resolution, grid_resolution)
    ys = np.arange(min_y, max_y + grid_resolution, grid_resolution)
    xx, yy = np.meshgrid(xs, ys)

    all_grid_points = np.column_stack([xx.ravel(), yy.ravel()])

    # Clip points to concession boundary polygon
    poly_path = MplPath(boundary)
    inside_mask = poly_path.contains_points(all_grid_points)
    clipped_grid = all_grid_points[inside_mask]

    extent = (float(min_x), float(max_x), float(min_y), float(max_y))
    return clipped_grid, (xx, yy, inside_mask), extent


def main():
    parser = argparse.ArgumentParser(
        description="2D Kriging Geostatistical Estimation Demo"
    )
    parser.add_argument(
        "--grid-res",
        type=float,
        default=10.0,
        help="Block model grid resolution in meters (default: 10m x 10m)",
    )
    parser.add_argument(
        "--max-radius",
        type=float,
        default=135.0,
        help="Maximum search neighborhood radius in meters (default: 135m)",
    )
    parser.add_argument(
        "--variogram",
        type=str,
        default="spherical",
        choices=["spherical", "exponential", "gaussian"],
        help="Theoretical variogram model (default: spherical)",
    )
    parser.add_argument(
        "--nugget",
        type=float,
        default=0.08,
        help="Nugget variance c0 (micro-scale noise/sampling error, default: 0.08)",
    )
    parser.add_argument(
        "--sill",
        type=float,
        default=0.25,
        help="Partial sill variance c (default: 0.25)",
    )
    parser.add_argument(
        "--range",
        type=float,
        default=180.0,
        help="Spatial correlation range a in meters (default: 180m)",
    )
    parser.add_argument(
        "--k-neighbors",
        type=int,
        default=12,
        help="Number of nearest drillhole neighbors to query per block (default: 12)",
    )
    parser.add_argument(
        "--fit-variogram",
        action="store_true",
        default=True,
        help="Fit variogram model directly from empirical drillhole assays (default: True)",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=str(REPO_ROOT / "plots" / "kriging_estimation_comparison.png"),
        help="Output image path for multi-panel comparison figure",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable figure rendering",
    )
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("      2D GEOSTATISTICAL ESTIMATION: SIMPLE VS. ORDINARY KRIGING")
    print("=" * 70)

    # 1. Load drillhole data and define grid
    drillholes, boundary = create_sample_deposit()
    samples_xy = drillholes[["x", "y"]].to_numpy()
    sample_grades = drillholes["grade"].to_numpy()
    global_mean = float(sample_grades.mean())

    grid_points, grid_info, extent = generate_grid_points(
        boundary, grid_resolution=args.grid_res
    )

    bench_height = 12.0  # meters
    bulk_density = 2.7  # t/m^3
    block_tonnes = (args.grid_res**2) * bench_height * bulk_density

    print(f"\nLoaded {len(drillholes)} exploration drillholes.")
    print(
        f"Assays: Min={sample_grades.min():.2f}%, Max={sample_grades.max():.2f}%, Naive Mean={global_mean:.3f}% Cu, Variance={sample_grades.var():.3f}"
    )
    print(
        f"Variogram: Model={args.variogram.title()}, Nugget={args.nugget:.2f}, Sill={args.sill:.2f}, Range={args.range:.1f}m"
    )
    print(
        f"Block Model: {len(grid_points):,} blocks ({args.grid_res:.0f}m x {args.grid_res:.0f}m x {bench_height:.0f}m), Total Tonnage: {len(grid_points) * block_tonnes:,.0f} tonnes."
    )

    # 2. Cell Declustering Analysis (SME Handbook Section 4.3 & Deutsch & Journel 1998)
    declust_weights, declust_df, opt_cell_size = weighted_cell_declustering(
        drillholes,
        grade_col="grade",
        x_col="x",
        y_col="y",
        min_mean=True,
    )
    opt_declust_mean = float(
        declust_df.loc[
            declust_df["cell_size"] == opt_cell_size, "declustered_mean"
        ].iloc[0]
    )
    opt_declust_var = float(
        declust_df.loc[
            declust_df["cell_size"] == opt_cell_size, "declustered_variance"
        ].iloc[0]
    )
    bias_removed_pct = ((global_mean - opt_declust_mean) / global_mean) * 100.0

    print("\n--- Cell Declustering Analysis (SME Handbook Section 4.3) ---")
    print(
        f"Optimal Declustering Cell Size : {opt_cell_size:.1f} m (Minimum Declustered Mean)"
    )
    print(
        f"Naive (Unweighted) Mean Assay  : {global_mean:.3f}% Cu  (Variance: {sample_grades.var():.3f})"
    )
    print(
        f"Representative Declustered Mean: {opt_declust_mean:.3f}% Cu  (Variance: {opt_declust_var:.3f})"
    )
    print(f"High-Grade Drilling Bias Removed: {bias_removed_pct:+.1f}%")

    # 3. Exploratory Variogram Analysis & Curve Fitting (SME Handbook §4.3 / Stage 6)
    print("\n--- Exploratory Variography & Model Fitting (SME §4.3 / Stage 6) ---")
    # 2D Variogram Surface Map (contour map of variance to find principal axes of continuity)
    vmap_2d = calculate_variogram_map(
        coords=samples_xy,
        grades=sample_grades,
        lag_distance=60.0,
        n_lags=6,
        plane="xy",
    )
    print(
        f"  • Variogram Surface Map (Stage 6.1): Estimated Major Azimuth = {vmap_2d['estimated_major_azimuth']:.1f}°, Anisotropy Ratio = {vmap_2d['estimated_anisotropy_ratio']:.2f}"
    )

    exp_var_df = calculate_experimental_semivariogram(
        coords=samples_xy,
        grades=sample_grades,
        lag_distance=60.0,
        n_lags=6,
    )
    directional_vars = calculate_directional_semivariograms(
        coords=samples_xy,
        grades=sample_grades,
        directions=[0.0, 45.0, 90.0, 135.0],
        lag_distance=60.0,
        n_lags=6,
    )
    if args.fit_variogram:
        fitted_var = fit_1d_variogram_model(
            experimental_df=exp_var_df,
            model=args.variogram,
            fix_total_sill=float(opt_declust_var) if opt_declust_var > 0 else None,
            weighting_scheme="cressie",
        )
        args.nugget = max(0.01, float(fitted_var["nugget"]))
        args.sill = max(0.01, float(fitted_var["sill"]))
        args.range = max(20.0, float(fitted_var["range"]))
        print(
            f"Fitted Empirical Variogram ({args.variogram.title()}): c0={args.nugget:.3f}, c={args.sill:.3f}, a={args.range:.1f}m (R²={fitted_var['r2']:.3f}, RMSE={fitted_var['rmse']:.4f})"
        )
    else:
        fitted_var = None
        print(f"User-specified Variogram: c0={args.nugget:.3f}, c={args.sill:.3f}, a={args.range:.1f}m")

    if not args.no_plot:
        plots_dir = REPO_ROOT / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        fig_vmap, _ = plot_variogram_map(
            vmap_2d,
            title="Drillhole 2D Variogram Surface Map (Stage 6.1)",
            overlay_ellipse=True,
        )
        vmap_path = plots_dir / "kriging_variogram_surface_map.png"
        fig_vmap.savefig(vmap_path, dpi=180, bbox_inches="tight")
        plt.close(fig_vmap)
        print(f"Variogram surface map saved to: {vmap_path}")

        fig_var, _ = plot_1d_variogram_model(
            experimental_data=directional_vars,
            fitted_model=fitted_var,
            grade_unit="% Cu",
            title=f"Drillhole Experimental Semivariograms & Fitted {args.variogram.title()} Model (SME §4.3)",
        )
        var_path = plots_dir / "kriging_variogram_model.png"
        fig_var.savefig(var_path, dpi=180, bbox_inches="tight")
        plt.close(fig_var)
        print(f"Directional variogram suite & model chart saved to: {var_path}")

    # 4. Spatial Audit: Interpolation vs. Extrapolation
    is_interpolated = is_within_convex_hull(samples_xy, grid_points)
    n_interpolated = int(is_interpolated.sum())
    n_extrapolated = len(grid_points) - n_interpolated

    print("\n--- Spatial Audit: Interpolation vs. Extrapolation (Convex Hull) ---")
    print(
        f"Interpolated Blocks (Inside Convex Hull)  : {n_interpolated:,d} ({n_interpolated / len(grid_points) * 100:.1f}%) -> {n_interpolated * block_tonnes:,.0f} tonnes [High Confidence / Measured]"
    )
    print(
        f"Extrapolated Blocks (Outside Convex Hull) : {n_extrapolated:,d} ({n_extrapolated / len(grid_points) * 100:.1f}%) -> {n_extrapolated * block_tonnes:,.0f} tonnes [Exploration Risk / Inferred]"
    )

    # 4. Estimator 1: Ordinary Kriging (OK) - Full Domain
    print(f"\n[1/4] Running Ordinary Kriging (OK, k={args.k_neighbors})...")
    ok_grades, ok_variances = ordinary_kriging_grid_estimation(
        samples_xy,
        sample_grades,
        grid_points,
        variogram_model=args.variogram,
        nugget=args.nugget,
        sill=args.sill,
        range_param=args.range,
        k_neighbors=args.k_neighbors,
        max_radius=args.max_radius,
        mask_extrapolation=False,
    )

    # 5. Estimator 2: Ordinary Kriging (OK) - Strict Interpolation Only
    print(
        f"[2/4] Running Ordinary Kriging with Extrapolation Masked (Strict Interpolation)..."
    )
    ok_strict_grades, ok_strict_variances = ordinary_kriging_grid_estimation(
        samples_xy,
        sample_grades,
        grid_points,
        variogram_model=args.variogram,
        nugget=args.nugget,
        sill=args.sill,
        range_param=args.range,
        k_neighbors=args.k_neighbors,
        max_radius=args.max_radius,
        mask_extrapolation=True,
    )

    # 6. Estimator 3: Simple Kriging (SK) - Full Domain (Using Unbiased Declustered Mean)
    print(
        f"[3/4] Running Simple Kriging (SK, declustered prior mean={opt_declust_mean:.3f}%)..."
    )
    sk_grades, sk_variances = simple_kriging_grid_estimation(
        samples_xy,
        sample_grades,
        grid_points,
        mean=opt_declust_mean,
        variogram_model=args.variogram,
        nugget=args.nugget,
        sill=args.sill,
        range_param=args.range,
        k_neighbors=args.k_neighbors,
        max_radius=args.max_radius,
        mask_extrapolation=False,
    )

    # 7. Estimator 4: Inverse Distance Squared (IDW^2) - Benchmark
    print(f"[4/5] Running Inverse Distance Squared (IDW^2, power=2.0)...")
    idw_grades, _ = inverse_distance_weighting(
        samples_xy,
        sample_grades,
        grid_points,
        power=2.0,
        k_neighbors=args.k_neighbors,
        max_radius=args.max_radius,
        mask_extrapolation=False,
    )

    # 8. Estimator 5: Nearest Neighbor (NN) - Declustered Polygonal Benchmark
    print(f"[5/5] Running Nearest Neighbor (NN, Unbiased Global Benchmark)...")
    nn_grades, _ = nearest_neighbor_grid_estimation(
        samples_xy,
        sample_grades,
        grid_points,
        max_radius=args.max_radius,
        mask_extrapolation=False,
    )

    # Model Comparative Statistics
    models = {
        "Ordinary Kriging (OK)": (ok_grades, ok_variances),
        "Ordinary Kriging (Strict Interp)": (ok_strict_grades, ok_strict_variances),
        "Simple Kriging (SK)": (sk_grades, sk_variances),
        "Inverse Distance Squared (IDW²)": (idw_grades, None),
        "Nearest Neighbor (NN)": (nn_grades, None),
    }

    print("\n--- Model Comparative Statistics (Estimates & Kriging Variances) ---")
    stats_rows = []
    for name, (g, v) in models.items():
        valid_g = g[~np.isnan(g)]
        v_mean_str = f"{v[~np.isnan(v)].mean():.3f}" if v is not None else "N/A"
        stats_rows.append(
            {
                "Model": name,
                "Mean (% Cu)": f"{valid_g.mean():.3f}",
                "Std Dev": f"{valid_g.std():.3f}",
                "Min (%)": f"{valid_g.min():.3f}",
                "Max (%)": f"{valid_g.max():.3f}",
                "Mean Variance": v_mean_str,
                "Estimated Blocks": f"{len(valid_g):,d} ({len(valid_g) / len(g) * 100.0:.1f}%)",
            }
        )
    print(pd.DataFrame(stats_rows).to_string(index=False))

    # =========================================================================
    # Kriging Model Cross-Validation (CIM MRMR §6.10, SME Ch. 4.5)
    # =========================================================================
    print("\n--- Kriging Model Cross-Validation (Leave-One-Out Jackknife) ---")
    cv_df = kriging_cross_validation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        variogram_model=args.variogram,
        sill=args.sill,
        range_param=args.range,
        nugget=args.nugget,
        method="ordinary",
        min_neighbors=1,
        max_neighbors=args.k_neighbors,
        search_radius=args.max_radius,
    )
    print(f"  • Cross-Validated Samples  : {cv_df.attrs['estimated_samples']} / {cv_df.attrs['total_samples']}")
    print(f"  • Mean Error (Bias)        : {cv_df.attrs['mean_error']:+.4f}% Cu  (Target: ~0.0)")
    print(f"  • Mean Absolute Error (MAE): {cv_df.attrs['mean_absolute_error']:.4f}% Cu")
    print(f"  • Root Mean Sq Error (RMSE): {cv_df.attrs['root_mean_square_error']:.4f}% Cu")
    print(f"  • Mean Std Error (MSE)     : {cv_df.attrs['mean_standardized_error']:+.4f}  (Target: ~0.0)")
    print(f"  • Var Std Error (Var(SE))  : {cv_df.attrs['variance_standardized_error']:.4f}  (Target: ~1.0)")
    print(f"  • Pearson Correlation r    : {cv_df.attrs['pearson_correlation']:.3f}")
    print(f"  • Slope of Regression (SoR): {cv_df.attrs['slope_of_regression']:.3f}  (Target: ~1.0)")

    # =========================================================================
    # Multi-Method Global Comparison & Bias Audit (CIM MRMR §6.10)
    # =========================================================================
    cutoffs = [0.0, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5]
    comp_block_model = pd.DataFrame(
        {
            "x": grid_points[:, 0],
            "y": grid_points[:, 1],
            "tonnes": block_tonnes,
            "nn_grade": nn_grades,
            "ok_grade": ok_grades,
            "sk_grade": sk_grades,
            "idw_grade": idw_grades,
        }
    )
    comp_table = compare_model_estimation_methods(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        block_model=comp_block_model,
        cutoff_grades=cutoffs,
        grade_cols={
            "Nearest Neighbor": "nn_grade",
            "Ordinary Kriging": "ok_grade",
            "Simple Kriging": "sk_grade",
            "IDW²": "idw_grade",
        },
        sample_weights=None,
        grade_unit="% Cu",
        tonnes_col="tonnes",
    )

    print("\n--- Method Comparison vs. Nearest Neighbor Benchmark (CIM MRMR §6.10) ---")
    comp_disp = comp_table[comp_table["cutoff"].isin([0.0, 0.4, 0.6, 0.8, 1.0])].copy()
    comp_disp["ore_tonnes"] = (comp_disp["ore_tonnes"] / 1e6).map(lambda x: f"{x:.2f} Mt")
    comp_disp["mean_grade"] = comp_disp["mean_grade"].map(lambda x: f"{x:.3f}%")
    comp_disp["contained_metal"] = (comp_disp["contained_metal"] / 1e3).map(lambda x: f"{x:.1f} kt")
    comp_disp["tonnes_diff_pct_vs_nn"] = comp_disp["tonnes_diff_pct_vs_nn"].map(
        lambda x: f"{x:+.1f}%" if pd.notna(x) else "N/A"
    )
    comp_disp["grade_diff_pct_vs_nn"] = comp_disp["grade_diff_pct_vs_nn"].map(
        lambda x: f"{x:+.1f}%" if pd.notna(x) else "N/A"
    )
    print(comp_disp.to_string(index=False))

    print("\nGlobal Bias at Zero Cut-off (vs. Declustered Sample Mean):")
    for m_name, b_val in comp_table.attrs["global_bias_pct"].items():
        flag = "PASSED (within +/-5%)" if abs(b_val) <= 5.0 else "WARNING (>5%)"
        print(f"  • {m_name:20s}: {b_val:+.2f}% bias [{flag}]")

    # 8. Grade-Tonnage Sensitivity for All Models (Model Audit)
    cutoffs = [0.0, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5]
    gt_models = {}
    for name, (g, _) in models.items():
        block_df = pd.DataFrame(
            {
                "grade": g[~np.isnan(g)],
                "tonnes": block_tonnes,
            }
        )
        gt_models[name] = grade_tonnage_table(block_df, cutoffs=cutoffs)

    print("\n--- Ordinary Kriging Grade–Tonnage Sensitivity Curve ---")
    gt_disp = gt_models["Ordinary Kriging (OK)"].copy()
    gt_disp["ore_tonnes"] = gt_disp["ore_tonnes"].map(lambda x: f"{x:,.0f}")
    gt_disp["ore_grade"] = gt_disp["ore_grade"].map(lambda x: f"{x:.3f}%")
    gt_disp["internal_waste_tonnes"] = gt_disp["internal_waste_tonnes"].map(lambda x: f"{x:,.0f}")
    gt_disp["internal_waste_ratio"] = gt_disp["internal_waste_ratio"].map(lambda x: f"{x:.2f}")
    gt_disp["ore_recovery_pct"] = gt_disp["ore_recovery_pct"].map(lambda x: f"{x:.1f}%")
    gt_disp["metal_recovery_pct"] = gt_disp["metal_recovery_pct"].map(
        lambda x: f"{x:.1f}%"
    )
    print(
        gt_disp[
            [
                "ore_tonnes",
                "ore_grade",
                "internal_waste_tonnes",
                "internal_waste_ratio",
                "ore_recovery_pct",
                "metal_recovery_pct",
            ]
        ].to_string()
    )

    # 9. Official Mineral Resource Statement (NI 43-101 / JORC Code Compliant)
    # Assign confidence categories based on spatial audit & drill spacing
    categories = classify_resources_by_drill_spacing(
        grid_points=grid_points,
        samples_xy=samples_xy,
        max_radius_measured=60.0,
        max_radius_indicated=1e9,
        min_holes_measured=1,
        min_holes_indicated=1,
        is_interpolated=is_interpolated,
    )

    block_class_df = pd.DataFrame(
        {
            "x": grid_points[:, 0],
            "y": grid_points[:, 1],
            "category": categories,
            "grade": ok_grades,
            "tonnes": block_tonnes,
        }
    )

    base_cutoff = 0.50
    resource_stmt = format_resource_statement(
        block_class_df,
        cutoff_grade=base_cutoff,
        grade_unit="% Cu",
        tonnage_unit="Mt",
        metal_unit="kt",
        commodity_price="$3.80/lb Cu",
        metallurgical_recovery=88.0,
        rpeee_constraint="Constrained within Lerchs-Grossmann optimized pit shell",
    )

    print(
        f"\n--- Official Mineral Resource Statement (Base Cutoff: {base_cutoff:.2f}% Cu) ---"
    )
    print(resource_stmt.to_string(index=False))
    print("\nCompliance Footnotes:")
    for fn in resource_stmt.attrs.get("footnotes", []):
        print(f"  {fn}")

    # 10. Mineral Reserve Delineation: Applying Modifying Factors (CIM / NI 43-101)
    # Explicit deposit-specific engineering cost and recovery structure (zero hidden defaults)
    proc_cost = 11.50   # $/t ore processing
    ga_cost = 2.20      # $/t ore G&A
    mining_cost = 2.40  # $/t rock mining
    cu_price = 3.80     # $/lb Cu base commodity price
    selling_cost = 0.35 # $/lb Cu deductions (smelting, refining, transport)
    royalty_pct = 2.0   # 2% Net Smelter Return (NSR) royalty
    met_rec = 88.0      # 88% plant recovery
    pay_factor = 95.0   # 95% smelter payable metal factor (copper benchmark)
    lbs_per_pct_t = 22.0462  # 1% Cu = 22.0462 lbs Cu per metric tonne

    # Calculate engineering cut-off grades
    co_breakeven = calculate_cut_off_grade(
        processing_cost=proc_cost,
        ga_cost=ga_cost,
        mining_cost=mining_cost,
        commodity_price=cu_price,
        payable_metal_factor=pay_factor,
        selling_cost=selling_cost,
        royalty_pct=royalty_pct,
        metallurgical_recovery=met_rec,
        metal_conversion_factor=lbs_per_pct_t,
    )
    co_marginal = calculate_cut_off_grade(
        processing_cost=proc_cost,
        ga_cost=ga_cost,
        mining_cost=None,
        commodity_price=cu_price,
        payable_metal_factor=pay_factor,
        selling_cost=selling_cost,
        royalty_pct=royalty_pct,
        metallurgical_recovery=met_rec,
        metal_conversion_factor=lbs_per_pct_t,
    )

    print("\n--- Engineering Cut-Off Grade Determination (Modifying Factors) ---")
    print(f"Breakeven Economic Cut-Off : {co_breakeven:.3f}% Cu (Covers Mining, Processing, G&A, Royalties, 95% Payability)")
    print(f"Marginal / Internal Cut-Off: {co_marginal:.3f}% Cu (Covers Processing, G&A, Royalties; Sunk Mining)")

    # Site-specific mining modifying factors
    dilution_pct = 5.0    # 5% unplanned wall rock dilution
    dilution_grade = 0.05 # 0.05% Cu grade in diluting contact rock
    recovery_pct = 95.0   # 95% mining extraction recovery (5% ore loss)

    reserve_df = convert_resource_to_reserve(
        block_class_df,
        mining_dilution_pct=dilution_pct,
        mining_recovery_pct=recovery_pct,
        cutoff_grade=base_cutoff,
        dilution_grade=dilution_grade,
    )

    reserve_stmt = format_reserve_statement(
        reserve_df,
        cutoff_grade=base_cutoff,
        mining_dilution_pct=dilution_pct,
        mining_recovery_pct=recovery_pct,
        commodity_price=f"${cu_price:.2f}/lb Cu",
        metallurgical_recovery=met_rec,
        tonnage_unit="Mt",
        grade_unit="% Cu",
        metal_unit="kt",
        rpeee_constraint="Constrained within Phase 3 engineered final pit design",
    )

    print(f"\n--- Official Mineral Reserve Statement (Run-of-Mine Feed, Cutoff: {base_cutoff:.2f}% Cu) ---")
    print(reserve_stmt.to_string(index=False))
    print("\nCompliance Footnotes:")
    for fn in reserve_stmt.attrs.get("footnotes", []):
        print(f"  {fn}")

    # 11. Spatial Visualization & Dedicated Grade-Tonnage Plots (One per Model)
    if not args.no_plot:
        plots_dir = Path(args.save_plot).parent
        plots_dir.mkdir(parents=True, exist_ok=True)
        xx, yy, inside_mask = grid_info

        # A. 5-Panel Spatial Comparison Map
        fig, axes = plt.subplots(1, 5, figsize=(30, 6), sharey=True)
        v_min, v_max = float(sample_grades.min()), float(sample_grades.max())

        b_poly = np.array(list(boundary) + [boundary[0]])

        # Compute convex hull for outline
        hull = ConvexHull(samples_xy)
        hull_pts = np.vstack([samples_xy[hull.vertices], samples_xy[hull.vertices[0]]])

        spatial_configs = [
            (
                axes[0],
                "Ordinary Kriging (OK)",
                ok_grades,
                "viridis",
                v_min,
                v_max,
                "Grade (% Cu)",
            ),
            (
                axes[1],
                "Simple Kriging (SK)",
                sk_grades,
                "viridis",
                v_min,
                v_max,
                "Grade (% Cu)",
            ),
            (
                axes[2],
                "Inverse Distance Squared (IDW²)",
                idw_grades,
                "viridis",
                v_min,
                v_max,
                "Grade (% Cu)",
            ),
            (
                axes[3],
                "OK Estimation Variance (σ²)",
                ok_variances,
                "magma",
                0.0,
                float(args.nugget + args.sill),
                "Variance (σ²)",
            ),
            (
                axes[4],
                "OK (Strict Interpolation)",
                ok_strict_grades,
                "viridis",
                v_min,
                v_max,
                "Grade (% Cu)",
            ),
        ]

        for ax, title, values, cmap, c_min, c_max, label in spatial_configs:
            img_flat = np.full(xx.size, np.nan)
            img_flat[inside_mask] = values
            img_grid = img_flat.reshape(xx.shape)

            im = ax.imshow(
                img_grid,
                origin="lower",
                extent=extent,
                cmap=cmap,
                vmin=c_min,
                vmax=c_max,
                alpha=0.9,
            )

            # Overlay concession boundary
            ax.plot(
                b_poly[:, 0],
                b_poly[:, 1],
                "r--",
                linewidth=1.5,
                label="Concession Boundary",
            )

            # Overlay drillhole convex hull
            ax.plot(
                hull_pts[:, 0],
                hull_pts[:, 1],
                color="cyan",
                linestyle="-.",
                linewidth=2.0,
                label="Drillhole Convex Hull",
            )

            # Overlay drillhole collars
            ax.scatter(
                samples_xy[:, 0],
                samples_xy[:, 1],
                c=sample_grades,
                cmap="viridis",
                vmin=v_min,
                vmax=v_max,
                edgecolors="white",
                linewidth=1.2,
                s=55,
                zorder=5,
                label="Drillhole Collars",
            )

            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xlabel("Easting (m)", fontsize=10)
            ax.grid(True, linestyle=":", alpha=0.5)

            cbar = fig.colorbar(
                im, ax=ax, orientation="horizontal", pad=0.10, shrink=0.8
            )
            cbar.set_label(label, fontsize=9)

        axes[0].set_ylabel("Northing (m)", fontsize=10)
        axes[0].legend(loc="upper left", fontsize=8)

        plt.suptitle(
            f"Geostatistical Resource Evaluation: Spatial Estimates & Uncertainty (Variance)\n"
            f"Variogram: {args.variogram.title()} (c0={args.nugget:.2f}, c={args.sill:.2f}, a={args.range:.0f}m)",
            fontsize=14,
            fontweight="bold",
        )
        plt.tight_layout()
        plt.savefig(args.save_plot, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSpatial comparison map saved to: {args.save_plot}")

        # B. Individual Grade-Tonnage Curves (One Dedicated Dual-Axis Plot per Model)
        gt_file_map = {
            "Ordinary Kriging (OK)": "kriging_ok_grade_tonnage.png",
            "Simple Kriging (SK)": "kriging_sk_grade_tonnage.png",
            "Inverse Distance Squared (IDW²)": "kriging_idw_grade_tonnage.png",
        }

        print("\nGenerating individual Grade–Tonnage plots for each estimator...")
        for model_name, filename in gt_file_map.items():
            fig_gt, ax_gt = plot_grade_tonnage_curve(
                gt_models[model_name],
                grade_unit="% Cu",
                tonnage_unit="Mt",
                title=f"Grade–Tonnage Sensitivity Curve - {model_name}",
                show_metal=True,
            )
            out_file = str(plots_dir / filename)
            fig_gt.savefig(out_file, dpi=180, bbox_inches="tight")
            plt.close(fig_gt)
            print(f"  • {model_name}: saved to {out_file}")

        # C. Cell Declustering Optimization Curve (SME Handbook & NI 43-101 Standard)
        declust_plot_file = str(plots_dir / "kriging_cell_declustering_curve.png")
        fig_dec, ax_dec = plot_cell_declustering_curve(
            declust_df,
            naive_mean=global_mean,
            optimal_cell_size=opt_cell_size,
            grade_unit="% Cu",
            title=f"Cell Declustering Sensitivity Curve (Optimal: {opt_cell_size:.1f}m)",
        )
        fig_dec.savefig(declust_plot_file, dpi=180, bbox_inches="tight")
        plt.close(fig_dec)
        print(f"  • Cell Declustering curve: saved to {declust_plot_file}")

        # D0. Point Cross-Validation Diagnostics Dashboard (CIM MRMR §6.10 & SME Ch. 4.5)
        cv_plot_file = str(plots_dir / "kriging_cross_validation_diagnostics.png")
        fig_cv, _ = plot_cross_validation_diagnostics(
            cv_df,
            grade_unit="% Cu",
            title="Ordinary Kriging Cross-Validation Diagnostics (CIM MRMR §6.10)",
        )
        fig_cv.savefig(cv_plot_file, dpi=180, bbox_inches="tight")
        plt.close(fig_cv)
        print(f"  • Cross-Validation Diagnostics: saved to {cv_plot_file}")

        # D. Directional Swath Plots (Local Drift Analysis - NI 43-101 / JORC Standard)
        block_model_df = pd.DataFrame(
            {
                "x": grid_points[:, 0],
                "y": grid_points[:, 1],
                "ok_grade": ok_grades,
                "idw_grade": idw_grades,
                "tonnes": block_tonnes,
            }
        )

        swath_x_file = str(plots_dir / "kriging_swath_easting.png")
        fig_swath_x, _ = plot_swath_analysis(
            block_model_df,
            drillholes=drillholes,
            axis="x",
            bin_width=40.0,
            grade_col="ok_grade",
            validation_grade_col="idw_grade",
            drillhole_grade_col="grade",
            model_name="Ordinary Kriging",
            validation_model_name="IDW² (Validation Benchmark)",
            tonnes_col="tonnes",
            grade_unit="% Cu",
            tonnage_unit="Mt",
            title="Swath Plot (Local Drift Analysis) Along Easting (X)",
        )
        fig_swath_x.savefig(swath_x_file, dpi=180, bbox_inches="tight")
        plt.close(fig_swath_x)
        print(f"  • Swath Plot (Easting): saved to {swath_x_file}")

        swath_y_file = str(plots_dir / "kriging_swath_northing.png")
        fig_swath_y, _ = plot_swath_analysis(
            block_model_df,
            drillholes=drillholes,
            axis="y",
            bin_width=40.0,
            grade_col="ok_grade",
            validation_grade_col="idw_grade",
            drillhole_grade_col="grade",
            model_name="Ordinary Kriging",
            validation_model_name="IDW² (Validation Benchmark)",
            tonnes_col="tonnes",
            grade_unit="% Cu",
            tonnage_unit="Mt",
            title="Swath Plot (Local Drift Analysis) Along Northing (Y)",
        )
        fig_swath_y.savefig(swath_y_file, dpi=180, bbox_inches="tight")
        plt.close(fig_swath_y)
        print(f"  • Swath Plot (Northing): saved to {swath_y_file}")

        # E. Resource-to-Reserve Waterfall Reconciliation (Bridge)
        waterfall_file = str(plots_dir / "kriging_reserve_waterfall.png")
        fig_wf, _ = plot_resource_to_reserve_waterfall(
            block_class_df,
            reserve_df,
            cutoff_grade=base_cutoff,
            mining_dilution_pct=dilution_pct,
            mining_recovery_pct=recovery_pct,
            dilution_grade=dilution_grade,
            grade_unit="% Cu",
            tonnage_unit="Mt",
            metal_unit="kt",
            title="Executive Resource-to-Reserve Bridge (Modifying Factors Reconciliation)",
        )
        fig_wf.savefig(waterfall_file, dpi=180, bbox_inches="tight")
        plt.close(fig_wf)
        print(f"  • Resource-to-Reserve Waterfall: saved to {waterfall_file}")

        # F. Spatial Reserve & Resource Classification Map
        map_blocks_df = classify_reserve_status(
            block_class_df,
            cutoff_grade=base_cutoff,
            mining_dilution_pct=dilution_pct,
            mining_recovery_pct=recovery_pct,
            dilution_grade=dilution_grade,
        )

        # Resource Classification Map (In-Situ Confidence)
        res_blocks_df = pd.DataFrame(
            {
                "x": grid_points[:, 0],
                "y": grid_points[:, 1],
                "category": categories,
            }
        )
        res_map_file = str(plots_dir / "kriging_resource_classification_map.png")
        fig_res_map, _ = plot_resource_classification_map(
            res_blocks_df,
            boundary=boundary,
            drillholes=drillholes,
            title="Ordinary Kriging: In-Situ Mineral Resource Classification Map (CIM / JORC)",
        )
        fig_res_map.savefig(res_map_file, dpi=180, bbox_inches="tight")
        plt.close(fig_res_map)
        print(f"  • Resource Classification Map: saved to {res_map_file}")

        class_map_file = str(plots_dir / "kriging_reserve_classification_map.png")
        fig_map, _ = plot_reserve_classification_map(
            map_blocks_df,
            boundary=boundary,
            drillholes=drillholes,
            title="Spatial Mineral Reserve & Resource Classification Plan Map",
        )
        fig_map.savefig(class_map_file, dpi=180, bbox_inches="tight")
        plt.close(fig_map)
        print(f"  • Reserve Classification Map: saved to {class_map_file}")

        # G. In-Situ Resource vs. Diluted Reserve Grade-Tonnage Shift Curve
        cutoffs_eval = [
            0.0,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            1.0,
            1.2,
            1.4,
            1.6,
        ]
        is_mi_mask = (categories == "Measured") | (categories == "Indicated")
        insitu_mi_df = pd.DataFrame(
            {
                "grade": ok_grades[is_mi_mask],
                "tonnes": block_tonnes,
            }
        )
        insitu_gt = grade_tonnage_table(insitu_mi_df, cutoffs=cutoffs_eval)

        dil_mi_tonnes = (
            block_tonnes * (1.0 + dilution_pct / 100.0) * (recovery_pct / 100.0)
        )
        dil_mi_grades = (
            ok_grades[is_mi_mask] + (dilution_pct / 100.0) * dilution_grade
        ) / (1.0 + dilution_pct / 100.0)
        dil_res_df = pd.DataFrame(
            {
                "grade": dil_mi_grades,
                "tonnes": dil_mi_tonnes,
            }
        )
        diluted_gt = grade_tonnage_table(dil_res_df, cutoffs=cutoffs_eval)

        gt_shift_file = str(plots_dir / "kriging_in_situ_vs_diluted_gt.png")
        fig_shift, _ = plot_in_situ_vs_diluted_curves(
            insitu_gt,
            diluted_gt,
            grade_unit="% Cu",
            tonnage_unit="Mt",
            title="Grade–Tonnage Operational Shift: In-Situ Resource vs. Diluted Reserve",
        )
        fig_shift.savefig(gt_shift_file, dpi=180, bbox_inches="tight")
        plt.close(fig_shift)
        print(f"  • In-Situ vs Diluted Shift Curve: saved to {gt_shift_file}")

    print("\n" + "=" * 70)
    print("                    ESTIMATION RUN COMPLETE")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
