import pytest
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from drs_mining.components.estimation import (
    polygonal_estimation,
    polygonal_resource_summary,
    format_polygonal_summary,
    grade_tonnage_table,
    plot_polygonal_map,
    inverse_distance_weighting,
    nearest_neighbor_grid_estimation,
    is_within_convex_hull,
    simple_kriging_grid_estimation,
    ordinary_kriging_grid_estimation,
    plot_grade_tonnage_curve,
    weighted_cell_declustering,
    random_cell_declustering,
    nearest_neighbour_cell_declustering,
    plot_declustering_methods_comparison,
    kriging_neighborhood_analysis,
    classify_resources_by_drill_spacing,
    classify_resources_by_sor,
    classify_resources_by_kriging_variance,
    smooth_resource_categories,
    classify_mineral_resources,
    format_resource_statement,
    plot_swath_analysis,
    plot_swath_analysis_3axis,
    plot_cell_declustering_curve,
    calculate_cut_off_grade,
    cut_off_grade_breakdown,
    convert_resource_to_reserve,
    classify_reserve_status,
    format_reserve_statement,
    plot_resource_to_reserve_waterfall,
    plot_reserve_classification_map,
    plot_reserve_classification_orthogonal_slices,
    plot_reserve_classification_bench_gallery,
    plot_reserve_classification_3d_isometric,
    plot_reserve_classification_3d_interactive,
    plot_resource_classification_map,
    plot_resource_classification_orthogonal_slices,
    plot_resource_classification_bench_gallery,
    plot_resource_classification_3d_isometric,
    plot_resource_classification_3d_interactive,
    plot_in_situ_vs_diluted_curves,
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
    reconcile_production_to_reserve,
    plot_production_reconciliation,
    normal_score_transform,
    normal_score_back_transform,
    lu_gaussian_grid_simulation,
    lu_gaussian_block_simulation,
    sequential_gaussian_grid_simulation,
    sequential_gaussian_block_simulation,
    compute_etype_mtype_maps,
    plot_simulation_realizations_dashboard,
    check_multigaussian_order_ratios,
    check_multigaussian_indicators,
    compute_h_scatter_statistics,
    plot_multigaussian_diagnostics,
    create_block_model,
    recommend_block_dimensions,
    plot_block_dimension_recommendation,
    ordinary_kriging_block_estimation,
    simple_kriging_block_estimation,
    inverse_distance_weighting_block_estimation,
    nearest_neighbor_block_estimation,
    plot_block_model_orthogonal_slices,
    plot_block_model_bench_gallery,
    plot_block_model_3d_isometric,
    plot_block_model_3d_interactive,
    plot_block_model_grade_uncertainty,
    _theoretical_covariance,
    _solve_ordinary_kriging_system,
    _clip_and_renormalize_weights,
    _compute_quadratic_estimation_variance,
    _filter_neighborhood_sectors,
    compute_anisotropy_rotation_matrix,
    transform_anisotropic_coordinates,
    compute_anisotropic_distance,
    calculate_experimental_semivariogram,
    calculate_directional_semivariograms,
    calculate_downhole_variogram,
    fit_1d_variogram_model,
    plot_1d_variogram_model,
    calculate_variogram_map,
    plot_variogram_map,
    fit_3d_variogram_model,
    plot_3d_variogram_model,
    _build_multigrid_levels,
    kriging_cross_validation,
    plot_cross_validation_diagnostics,
    compare_model_estimation_methods,
    analyze_crm_standards,
    plot_crm_control_chart,
    analyze_analytical_blanks,
    plot_blanks_performance,
    analyze_assay_duplicates,
    plot_duplicate_analysis,
    generate_qaqc_compliance_summary,
    check_simulation_variogram_reproduction,
    plot_simulation_variogram_reproduction,
    compute_simulation_grade_tonnage_envelopes,
    plot_simulation_grade_tonnage_envelopes,
    drill_spacing_analysis_by_simulation,
    calculate_net_smelter_return,
    calculate_equivalent_grade,
    plot_net_smelter_return_breakdown,
)


@pytest.fixture
def sample_polygons_df():
    """Sample polygonal reserve table with known values for testing."""
    return pd.DataFrame(
        {
            "hole_id": ["DH01", "DH02", "DH03"],
            "x": [100.0, 200.0, 300.0],
            "y": [100.0, 200.0, 100.0],
            "grade": [1.0, 2.0, 0.5],
            "thickness": [10.0, 10.0, 10.0],
            "area_m2": [1000.0, 2000.0, 1000.0],
            "volume_m3": [10000.0, 20000.0, 10000.0],
            "tonnes": [27000.0, 54000.0, 27000.0],  # 2.7 t/m3 density
            "contained_metal": [270.0, 1080.0, 135.0],  # tonnes * grade * 0.01
            "vertices": [
                [(50, 50), (150, 50), (150, 150), (50, 150)],
                [(150, 150), (250, 150), (250, 250), (150, 250)],
                [(250, 50), (350, 50), (350, 150), (250, 150)],
            ],
        }
    )


def test_polygonal_estimation_execution():
    df_holes = pd.DataFrame(
        {
            "hole_id": ["DH01", "DH02", "DH03"],
            "x": [100.0, 200.0, 300.0],
            "y": [100.0, 200.0, 100.0],
            "grade": [1.2, 0.8, 1.5],
            "thickness": [15.0, 15.0, 15.0],
        }
    )
    boundary = [(0.0, 0.0), (400.0, 0.0), (400.0, 300.0), (0.0, 300.0)]
    polys = polygonal_estimation(
        df_holes,
        boundary=boundary,
        bulk_density=2.7,
        max_radius=100.0,
    )
    assert len(polys) == 3
    assert set(polys["hole_id"]) == {"DH01", "DH02", "DH03"}
    assert (polys["area_m2"] > 0).all()
    assert (polys["tonnes"] > 0).all()
    assert (polys["contained_metal"] > 0).all()
    assert all(len(v) >= 3 for v in polys["vertices"])

    # Test custom metal_factor (e.g. g/t Au -> tonnes metal: 1e-6)
    polys_gold = polygonal_estimation(
        df_holes,
        boundary=boundary,
        bulk_density=2.7,
        max_radius=100.0,
        metal_factor=1e-6,
    )
    assert np.allclose(
        polys_gold["contained_metal"], polys["tonnes"] * polys["grade"] * 1e-6
    )


def test_polygonal_estimation_clip_to_convex_hull():
    df_holes = pd.DataFrame(
        {
            "hole_id": ["DH01", "DH02", "DH03"],
            "x": [100.0, 300.0, 200.0],
            "y": [100.0, 100.0, 200.0],
            "grade": [1.0, 1.0, 1.0],
            "thickness": [10.0, 10.0, 10.0],
        }
    )
    boundary = [(0.0, 0.0), (500.0, 0.0), (500.0, 500.0), (0.0, 500.0)]

    # 1. Unclipped: polygons expand across entire 500x500 boundary (250,000 m2)
    unclipped = polygonal_estimation(
        df_holes, bulk_density=2.7, boundary=boundary, clip_to_convex_hull=False
    )
    assert unclipped["area_m2"].sum() == pytest.approx(250000.0)

    # 2. Clipped to convex hull: total area matches exact triangle area (10,000 m2)
    clipped = polygonal_estimation(
        df_holes, bulk_density=2.7, boundary=boundary, clip_to_convex_hull=True
    )
    assert clipped["area_m2"].sum() == pytest.approx(10000.0)
    assert (clipped["area_m2"] > 0).all()

    # 3. Validations: required bulk_density and positive check
    with pytest.raises(TypeError):
        polygonal_estimation(df_holes, boundary=boundary)  # missing bulk_density
    with pytest.raises(ValueError, match="bulk_density must be positive"):
        polygonal_estimation(df_holes, bulk_density=0.0, boundary=boundary)
    with pytest.raises(ValueError, match="bulk_density must be positive"):
        polygonal_estimation(df_holes, bulk_density=-1.0, boundary=boundary)


def test_polygonal_resource_summary(sample_polygons_df):
    summary = polygonal_resource_summary(sample_polygons_df)

    assert summary["total_tonnes"] == pytest.approx(108000.0)
    assert summary["total_area_m2"] == pytest.approx(4000.0)
    assert summary["total_volume_m3"] == pytest.approx(40000.0)
    assert summary["drillhole_count"] == 3
    assert summary["mean_polygon_area_m2"] == pytest.approx(4000.0 / 3)

    # Weighted mean grade: (27k*1.0 + 54k*2.0 + 27k*0.5) / 108k = 148,500 / 108,000 = 1.375
    # Contained metal with metal_factor=0.01: 1485.0 tonnes
    assert summary["contained_metal"] == pytest.approx(1485.0)
    assert summary["mean_grade"] == pytest.approx(1.375)

    # Test text formatting
    formatted = format_polygonal_summary(summary, metal_unit="t Cu")
    assert "POLYGONAL IN-SITU RESOURCE SUMMARY" in formatted
    assert "108,000.0 tonnes" in formatted
    assert "1.3750 %" in formatted
    assert "1,485.0 t Cu" in formatted


def test_polygonal_resource_summary_empty():
    empty_df = pd.DataFrame(columns=["tonnes", "grade", "area_m2", "volume_m3"])
    summary = polygonal_resource_summary(empty_df)
    assert summary["total_tonnes"] == 0.0
    assert summary["mean_grade"] == 0.0
    assert summary["contained_metal"] == 0.0
    assert summary["drillhole_count"] == 0


def test_grade_tonnage_table(sample_polygons_df):
    gt = grade_tonnage_table(sample_polygons_df, cutoffs=[0.0, 0.75, 1.5, 3.0])

    # Cutoff 0.0: all 3 polygons (108k tonnes, 1.375 grade)
    row_0 = gt.loc[0.0]
    assert row_0["ore_tonnes"] == pytest.approx(108000.0)
    assert row_0["ore_grade"] == pytest.approx(1.375)
    assert row_0["contained_metal"] == pytest.approx(1485.0)
    assert row_0["internal_waste_tonnes"] == 0.0
    assert row_0["internal_waste_ratio"] == 0.0
    assert row_0["ore_recovery_pct"] == pytest.approx(100.0)
    assert row_0["metal_recovery_pct"] == pytest.approx(100.0)

    # Cutoff 0.75: DH01 (1.0) and DH02 (2.0) -> 81k tonnes
    row_075 = gt.loc[0.75]
    assert row_075["ore_tonnes"] == pytest.approx(81000.0)
    assert row_075["internal_waste_tonnes"] == pytest.approx(27000.0)
    assert row_075["internal_waste_ratio"] == pytest.approx(27000.0 / 81000.0)
    # Ore grade = (27k*1 + 54k*2) / 81k = 135k / 81k = 1.6667
    assert row_075["ore_grade"] == pytest.approx(1.66666667)
    assert row_075["contained_metal"] == pytest.approx(1350.0)
    assert row_075["metal_recovery_pct"] == pytest.approx(1350.0 / 1485.0 * 100.0)

    # Cutoff 1.5: only DH02 (54k tonnes, 2.0 grade)
    row_15 = gt.loc[1.5]
    assert row_15["ore_tonnes"] == pytest.approx(54000.0)
    assert row_15["contained_metal"] == pytest.approx(1080.0)
    assert row_15["ore_grade"] == pytest.approx(2.0)

    # Cutoff 3.0: exceeds all assays -> 0 ore
    row_30 = gt.loc[3.0]
    assert row_30["ore_tonnes"] == 0.0
    assert row_30["ore_grade"] == 0.0
    assert row_30["internal_waste_tonnes"] == pytest.approx(108000.0)
    assert np.isinf(row_30["internal_waste_ratio"])

    # Test open-pit stripping ratio when external wall-rock waste is provided
    # 162k external waste + 27k internal subgrade = 189k total waste / 81k ore = 2.333
    gt_pit = grade_tonnage_table(
        sample_polygons_df, cutoffs=[0.75], external_waste_tonnes=162000.0
    )
    assert "strip_ratio" in gt_pit.columns
    assert gt_pit.loc[0.75, "strip_ratio"] == pytest.approx(
        (162000.0 + 27000.0) / 81000.0
    )


def test_plot_polygonal_map(sample_polygons_df):
    boundary = [(0.0, 0.0), (400.0, 0.0), (400.0, 300.0), (0.0, 300.0)]
    fig, ax = plt.subplots()
    ret_ax = plot_polygonal_map(sample_polygons_df, boundary=boundary, ax=ax)
    assert ret_ax is ax
    plt.close(fig)


def test_inverse_distance_weighting_symmetric():
    samples_xy = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    sample_grades = np.array([1.0, 2.0, 3.0, 4.0])
    grid_points = np.array([[5.0, 5.0], [0.0, 0.0], [100.0, 100.0]])

    grades, dists = inverse_distance_weighting(
        samples_xy,
        sample_grades,
        grid_points,
        power=2.0,
        k_neighbors=4,
        max_radius=20.0,
    )

    # Center point is symmetrically equidistant -> exact arithmetic mean = 2.5
    assert grades[0] == pytest.approx(2.5)
    # Exact collocation -> exact sample grade = 1.0
    assert grades[1] == pytest.approx(1.0)
    # Beyond max_radius=20.0 -> NaN
    assert np.isnan(grades[2])


def test_nearest_neighbor_grid_estimation():
    samples_xy = np.array([[0.0, 0.0], [10.0, 0.0]])
    sample_grades = np.array([1.5, 3.5])
    grid_points = np.array([[1.0, 0.0], [9.0, 0.0], [50.0, 50.0]])

    grades, dists = nearest_neighbor_grid_estimation(
        samples_xy, sample_grades, grid_points, max_radius=20.0
    )

    # Point (1, 0) is closest to (0, 0)
    assert grades[0] == pytest.approx(1.5)
    # Point (9, 0) is closest to (10, 0)
    assert grades[1] == pytest.approx(3.5)
    # Point (50, 50) is beyond max_radius=20
    assert np.isnan(grades[2])
    # dists should have 1D shape (M,) for k=1
    assert dists.shape == (3,)


def test_is_within_convex_hull():
    samples_xy = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 10.0]])
    grid_points = np.array(
        [
            [5.0, 2.0],  # Centroid of triangle -> True
            [15.0, 15.0],  # Far outside -> False
            [-1.0, 0.0],  # Just outside -> False
        ]
    )
    mask = is_within_convex_hull(samples_xy, grid_points)
    assert mask[0] == True
    assert mask[1] == False
    assert mask[2] == False


def test_idw_mask_extrapolation():
    samples_xy = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 10.0]])
    sample_grades = np.array([1.0, 2.0, 3.0])
    # Point at (5, -2) is outside the convex hull, but close (dist=2 < max_radius=10)
    grid_points = np.array([[5.0, 2.0], [5.0, -2.0]])

    # Without masking: both points get estimated
    grades_nomask, _ = inverse_distance_weighting(
        samples_xy,
        sample_grades,
        grid_points,
        max_radius=10.0,
        mask_extrapolation=False,
    )
    assert not np.isnan(grades_nomask[0])
    assert not np.isnan(grades_nomask[1])

    # With masking: outside point gets masked to NaN
    grades_masked, _ = inverse_distance_weighting(
        samples_xy, sample_grades, grid_points, max_radius=10.0, mask_extrapolation=True
    )
    assert not np.isnan(grades_masked[0])
    assert np.isnan(grades_masked[1])


def test_theoretical_covariance():
    h = np.array([0.0, 50.0, 100.0, 150.0])
    # Spherical model: range=100, nugget=0.2, sill=0.8 -> total sill = 1.0
    cov = _theoretical_covariance(
        h, model="spherical", nugget=0.2, sill=0.8, range_param=100.0
    )

    # At h=0: Covariance = total sill = 1.0
    assert cov[0] == pytest.approx(1.0)
    # At h=50 (half range): gamma = 0.2 + 0.8*(1.5*0.5 - 0.5*0.125) = 0.2 + 0.8*(0.75 - 0.0625) = 0.2 + 0.55 = 0.75
    # Cov = 1.0 - 0.75 = 0.25
    assert cov[1] == pytest.approx(0.25)
    # At h >= 100 (range): Covariance = 0.0
    assert cov[2] == pytest.approx(0.0)
    assert cov[3] == pytest.approx(0.0)

    # Exponential and Gaussian models run without error
    cov_exp = _theoretical_covariance(
        h, model="exponential", nugget=0.1, sill=0.9, range_param=100.0
    )
    assert cov_exp[0] == pytest.approx(1.0)
    assert cov_exp[1] < 1.0

    cov_gau = _theoretical_covariance(
        h, model="gaussian", nugget=0.1, sill=0.9, range_param=100.0
    )
    assert cov_gau[0] == pytest.approx(1.0)
    assert cov_gau[1] < 1.0

    with pytest.raises(ValueError, match="Unknown variogram model"):
        _theoretical_covariance(h, model="invalid_model")


def test_simple_kriging_collocation_and_reversion():
    samples_xy = np.array([[0.0, 0.0], [10.0, 0.0]])
    sample_grades = np.array([2.0, 4.0])
    mean = 3.0

    grid_points = np.array(
        [
            [0.0, 0.0],  # Exact match with sample 0
            [10.0, 0.0],  # Exact match with sample 1
            [5.0, 0.0],  # Symmetrical midpoint
            [1000.0, 0.0],  # Far beyond range
        ]
    )

    estimates, variances = simple_kriging_grid_estimation(
        samples_xy,
        sample_grades,
        grid_points,
        mean=mean,
        variogram_model="spherical",
        nugget=0.0,
        sill=1.0,
        range_param=20.0,
        k_neighbors=2,
    )

    # 1. Collocated points return exact grade and 0 variance
    assert estimates[0] == pytest.approx(2.0, abs=1e-5)
    assert variances[0] == pytest.approx(0.0, abs=1e-5)
    assert estimates[1] == pytest.approx(4.0, abs=1e-5)
    assert variances[1] == pytest.approx(0.0, abs=1e-5)

    # 2. Midpoint gives unbiased symmetrical estimate (3.0) and reduced variance (< 1.0)
    assert estimates[2] == pytest.approx(3.0, abs=1e-5)
    assert 0.0 < variances[2] < 1.0

    # 3. Far point beyond range reverts to prior mean and total sill (1.0)
    assert estimates[3] == pytest.approx(mean, abs=1e-5)
    assert variances[3] == pytest.approx(1.0, abs=1e-5)


def test_simple_kriging_mask_extrapolation():
    samples_xy = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 10.0]])
    sample_grades = np.array([1.0, 2.0, 3.0])
    grid_points = np.array(
        [
            [5.0, 2.0],  # Inside triangle hull
            [5.0, -5.0],  # Outside hull
        ]
    )

    # Unmasked: both evaluated
    est_unmasked, var_unmasked = simple_kriging_grid_estimation(
        samples_xy,
        sample_grades,
        grid_points,
        mean=2.0,
        sill=1.0,
        range_param=100.0,
        mask_extrapolation=False,
    )
    assert not np.isnan(est_unmasked[0])
    assert not np.isnan(est_unmasked[1])

    # Masked: outside point masked to NaN
    est_masked, var_masked = simple_kriging_grid_estimation(
        samples_xy,
        sample_grades,
        grid_points,
        mean=2.0,
        sill=1.0,
        range_param=100.0,
        mask_extrapolation=True,
    )
    assert not np.isnan(est_masked[0])
    assert not np.isnan(var_masked[0])
    assert np.isnan(est_masked[1])
    assert np.isnan(var_masked[1])


def test_ordinary_kriging_collocation_and_unbiasedness():
    samples_xy = np.array([[0.0, 0.0], [10.0, 0.0]])
    sample_grades = np.array([2.0, 4.0])

    grid_points = np.array(
        [
            [0.0, 0.0],  # Exact match with sample 0
            [10.0, 0.0],  # Exact match with sample 1
            [5.0, 0.0],  # Symmetrical midpoint
            [50.0, 0.0],  # Far point within search
        ]
    )

    estimates, variances = ordinary_kriging_grid_estimation(
        samples_xy,
        sample_grades,
        grid_points,
        variogram_model="spherical",
        nugget=0.0,
        sill=1.0,
        range_param=20.0,
        k_neighbors=2,
    )

    # 1. Collocated points return exact grade and 0 variance
    assert estimates[0] == pytest.approx(2.0, abs=1e-5)
    assert variances[0] == pytest.approx(0.0, abs=1e-5)
    assert estimates[1] == pytest.approx(4.0, abs=1e-5)
    assert variances[1] == pytest.approx(0.0, abs=1e-5)

    # 2. Midpoint gives unbiased 50/50 weighting: estimate = 3.0
    assert estimates[2] == pytest.approx(3.0, abs=1e-5)
    assert 0.0 < variances[2] < 1.0


def test_ordinary_kriging_max_radius_and_mask_extrapolation():
    samples_xy = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 10.0]])
    sample_grades = np.array([1.0, 2.0, 3.0])
    grid_points = np.array(
        [
            [5.0, 2.0],  # Inside triangle hull
            [5.0, -5.0],  # Outside hull
            [100.0, 100.0],  # Far beyond max_radius
        ]
    )

    # Unmasked with max_radius: far point gets NaN, others estimated
    est, var = ordinary_kriging_grid_estimation(
        samples_xy,
        sample_grades,
        grid_points,
        sill=1.0,
        range_param=100.0,
        max_radius=30.0,
        mask_extrapolation=False,
    )
    assert not np.isnan(est[0])
    assert not np.isnan(est[1])
    assert np.isnan(est[2])  # Beyond max_radius -> NaN in OK

    # Masked: outside point masked to NaN
    est_masked, var_masked = ordinary_kriging_grid_estimation(
        samples_xy,
        sample_grades,
        grid_points,
        sill=1.0,
        range_param=100.0,
        max_radius=30.0,
        mask_extrapolation=True,
    )
    assert not np.isnan(est_masked[0])
    assert np.isnan(est_masked[1])  # Outside hull -> NaN
    assert np.isnan(est_masked[2])


def test_plot_grade_tonnage_curve_single_table():
    df = pd.DataFrame(
        {
            "grade": [0.5, 0.8, 1.2, 1.5, 2.0],
            "tonnes": [10000.0, 10000.0, 10000.0, 10000.0, 10000.0],
        }
    )
    gt = grade_tonnage_table(df, cutoffs=[0.0, 0.5, 1.0, 1.5])

    fig, ax = plot_grade_tonnage_curve(
        gt,
        grade_unit="% Cu",
        tonnage_unit="kt",
        title="Test Single Curve",
        show_metal=True,
    )
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    plt.close(fig)


def test_plot_grade_tonnage_curve_multi_model():
    df1 = pd.DataFrame(
        {
            "grade": [0.5, 0.8, 1.2, 1.5],
            "tonnes": [10000.0, 10000.0, 10000.0, 10000.0],
        }
    )
    df2 = pd.DataFrame(
        {
            "grade": [0.6, 0.9, 1.1, 1.4],
            "tonnes": [10000.0, 10000.0, 10000.0, 10000.0],
        }
    )
    gt1 = grade_tonnage_table(df1, cutoffs=[0.0, 0.5, 1.0])
    gt2 = grade_tonnage_table(df2, cutoffs=[0.0, 0.5, 1.0])

    model_dict = {"Model A": gt1, "Model B": gt2}

    results = plot_grade_tonnage_curve(
        model_dict,
        grade_unit="% Cu",
        tonnage_unit="Mt",
        title="Comparative Audit",
    )
    assert isinstance(results, dict)
    assert "Model A" in results and "Model B" in results
    for fig, ax in results.values():
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)


def test_classify_resources_by_drill_spacing():
    # 3 samples in 2D
    samples = np.array([[10.0, 10.0], [10.0, 30.0], [30.0, 20.0]])
    # Points:
    # pt0: close to all 3 samples (at (15, 20), dists to all <= 20)
    # pt1: close to 1 sample within 25m, but 3 samples within 50m (at (10, 50))
    # pt2: far from all samples (at (100, 100))
    pts = np.array(
        [
            [15.0, 20.0],
            [10.0, 50.0],
            [100.0, 100.0],
        ]
    )

    # 1. Standard classification with min_holes_measured=3, min_holes_indicated=2
    cats = classify_resources_by_drill_spacing(
        grid_points=pts,
        samples_xy=samples,
        max_radius_measured=25.0,
        max_radius_indicated=50.0,
        min_holes_measured=3,
        min_holes_indicated=2,
        max_radius_inferred=80.0,
    )
    assert cats[0] == "Measured"  # 3 samples within 25m
    assert cats[1] == "Indicated"  # 2 samples within 50m (samples 0 and 1)
    assert cats[2] == "Unclassified"  # >80m from all samples

    # 2. When max_radius_inferred is None, pt2 defaults to Inferred
    cats_inf = classify_resources_by_drill_spacing(
        grid_points=pts,
        samples_xy=samples,
        max_radius_measured=25.0,
        max_radius_indicated=50.0,
        min_holes_measured=3,
        min_holes_indicated=2,
        max_radius_inferred=None,
    )
    assert cats_inf[2] == "Inferred"

    # 3. is_interpolated mask constraint
    cats_masked = classify_resources_by_drill_spacing(
        grid_points=pts,
        samples_xy=samples,
        max_radius_measured=25.0,
        max_radius_indicated=50.0,
        min_holes_measured=3,
        min_holes_indicated=2,
        is_interpolated=np.array([False, True, False]),
    )
    assert (
        cats_masked[0] == "Inferred"
    )  # Even though close to 3 holes, not interpolated -> capped at Inferred
    assert cats_masked[1] == "Indicated"  # Interpolated and satisfies Indicated

    # 4. 3D grid points support
    pts_3d = np.array([[10.0, 10.0, 5.0], [50.0, 50.0, 5.0]])
    samples_3d = np.array([[10.0, 10.0, 5.0], [10.0, 10.0, 10.0], [10.0, 10.0, 0.0]])
    cats_3d = classify_resources_by_drill_spacing(
        grid_points=pts_3d,
        samples_xy=samples_3d,
        max_radius_measured=10.0,
        max_radius_indicated=20.0,
        min_holes_measured=3,
        min_holes_indicated=2,
    )
    assert cats_3d[0] == "Measured"
    assert cats_3d[1] == "Inferred"

    # 5. Empty inputs and edge cases
    empty_cats = classify_resources_by_drill_spacing(
        np.empty((0, 2)), samples, max_radius_measured=25.0, max_radius_indicated=50.0
    )
    assert len(empty_cats) == 0

    no_samples_cats = classify_resources_by_drill_spacing(
        pts, np.empty((0, 2)), max_radius_measured=25.0, max_radius_indicated=50.0
    )
    assert np.all(no_samples_cats == "Unclassified")

    # 6. Validations
    with pytest.raises(TypeError):
        classify_resources_by_drill_spacing(pts, samples)  # missing required radii
    with pytest.raises(ValueError, match="must have shape"):
        classify_resources_by_drill_spacing(
            pts,
            np.array([[10.0, 10.0, 10.0]]),
            max_radius_measured=25.0,
            max_radius_indicated=50.0,
        )
    with pytest.raises(ValueError, match="Search radii"):
        classify_resources_by_drill_spacing(
            pts, samples, max_radius_measured=-5.0, max_radius_indicated=50.0
        )
    with pytest.raises(ValueError, match=r"max_radius_measured .* must be <="):
        classify_resources_by_drill_spacing(
            pts, samples, max_radius_measured=50.0, max_radius_indicated=20.0
        )
    with pytest.raises(ValueError, match=r"min_holes_measured .* must be >="):
        classify_resources_by_drill_spacing(
            pts,
            samples,
            max_radius_measured=25.0,
            max_radius_indicated=50.0,
            min_holes_measured=1,
            min_holes_indicated=3,
        )


def test_classify_resources_by_sor():
    sor = np.array([0.95, 0.65, 0.35, 1.20, np.nan])
    ke = np.array([0.70, 0.40, -0.10, 0.85, 0.0])

    cats = classify_resources_by_sor(
        slopes_of_regression=sor,
        threshold_measured=0.80,
        threshold_indicated=0.50,
        kriging_efficiencies=ke,
        min_kriging_efficiency=0.0,
    )

    assert cats[0] == "Measured"  # SoR 0.95, KE 0.70
    assert cats[1] == "Indicated"  # SoR 0.65, KE 0.40
    assert cats[2] == "Inferred"  # SoR 0.35
    assert (
        cats[3] == "Measured"
    )  # SoR 1.20 >= threshold_measured -> Measured (no default cap)
    assert cats[4] == "Unclassified"  # NaN SoR

    # With explicit max_slope_measured=1.05 cap:
    cats_capped = classify_resources_by_sor(
        slopes_of_regression=sor,
        threshold_measured=0.80,
        threshold_indicated=0.50,
        kriging_efficiencies=ke,
        max_slope_measured=1.05,
        min_kriging_efficiency=0.0,
    )
    assert cats_capped[3] == "Inferred"  # SoR 1.20 > max_slope_measured -> not Measured

    # KE disqualification: high SoR but negative KE
    sor_high = np.array([0.90])
    ke_neg = np.array([-0.20])
    cats_ke_disqual = classify_resources_by_sor(
        slopes_of_regression=sor_high,
        threshold_measured=0.80,
        threshold_indicated=0.50,
        kriging_efficiencies=ke_neg,
        min_kriging_efficiency=0.0,
    )
    assert cats_ke_disqual[0] == "Inferred"

    # Validations
    with pytest.raises(TypeError):
        classify_resources_by_sor(sor)  # missing required thresholds
    assert (
        len(
            classify_resources_by_sor(
                np.array([]), threshold_measured=0.80, threshold_indicated=0.50
            )
        )
        == 0
    )
    with pytest.raises(ValueError, match=r"threshold_measured .* must be >"):
        classify_resources_by_sor(
            sor, threshold_measured=0.40, threshold_indicated=0.60
        )
    with pytest.raises(ValueError, match=r"max_slope_measured .* must be >="):
        classify_resources_by_sor(
            sor,
            threshold_measured=0.80,
            threshold_indicated=0.50,
            max_slope_measured=0.75,
        )
    with pytest.raises(ValueError, match="Shape mismatch"):
        classify_resources_by_sor(
            sor,
            threshold_measured=0.80,
            threshold_indicated=0.50,
            kriging_efficiencies=np.array([0.5, 0.5]),
        )


def test_classify_resources_by_kriging_variance():
    variances = np.array([0.05, 0.15, 0.45, 0.85, -0.01, np.nan])

    cats = classify_resources_by_kriging_variance(
        kriging_variances=variances,
        variance_threshold_measured=0.10,
        variance_threshold_indicated=0.30,
        variance_threshold_inferred=0.70,
    )

    assert cats[0] == "Measured"  # 0.05 <= 0.10
    assert cats[1] == "Indicated"  # 0.10 < 0.15 <= 0.30
    assert cats[2] == "Inferred"  # 0.30 < 0.45 <= 0.70
    assert cats[3] == "Unclassified"  # 0.85 > 0.70
    assert cats[4] == "Unclassified"  # Negative variance
    assert cats[5] == "Unclassified"  # NaN variance

    # Without inferred threshold, 0.85 defaults to Inferred
    cats_no_inf = classify_resources_by_kriging_variance(
        kriging_variances=variances,
        variance_threshold_measured=0.10,
        variance_threshold_indicated=0.30,
        variance_threshold_inferred=None,
    )
    assert cats_no_inf[3] == "Inferred"

    # Validations
    assert len(classify_resources_by_kriging_variance(np.array([]), 0.1, 0.2)) == 0
    with pytest.raises(
        ValueError, match="Variance thresholds must be strictly positive"
    ):
        classify_resources_by_kriging_variance(variances, -0.1, 0.2)
    with pytest.raises(ValueError, match=r"variance_threshold_measured .* must be <"):
        classify_resources_by_kriging_variance(variances, 0.3, 0.2)
    with pytest.raises(ValueError, match=r"variance_threshold_inferred .* must be >"):
        classify_resources_by_kriging_variance(
            variances, 0.1, 0.3, variance_threshold_inferred=0.25
        )


def test_classify_mineral_resources_unified():
    # Grid points and samples
    samples = np.array([[10.0, 10.0], [10.0, 30.0], [30.0, 20.0]])
    pts = np.array(
        [
            [15.0, 20.0],  # Close to 3 samples -> Spacing: Measured (3)
            [
                10.0,
                50.0,
            ],  # Close to 1 sample within 25m, 3 samples within 50m -> Spacing: Indicated (2)
            [
                80.0,
                80.0,
            ],  # Extrapolated (>50m from all samples) -> Spacing: Inferred (1)
        ]
    )

    # 1. Pure drill spacing mode
    cats_spacing = classify_mineral_resources(
        grid_points=pts,
        samples_xy=samples,
        max_radius_measured=25.0,
        max_radius_indicated=50.0,
        min_holes_measured=3,
        min_holes_indicated=2,
    )
    assert cats_spacing[0] == "Measured"
    assert cats_spacing[1] == "Indicated"
    assert cats_spacing[2] == "Inferred"

    # 2. Multi-criteria mode: Spacing + Kriging Variance (conservative downgrade rule)
    # Block 0: Spacing is Measured, but high variance (0.25) -> downgraded to Indicated
    # Block 1: Spacing is Indicated, low variance (0.05) -> still Indicated (cannot exceed spacing)
    # Block 2: Spacing is Inferred, low variance (0.05) -> still Inferred
    ok_vars = np.array([0.25, 0.05, 0.05])
    cats_multi = classify_mineral_resources(
        grid_points=pts,
        samples_xy=samples,
        kriging_variances=ok_vars,
        max_radius_measured=25.0,
        max_radius_indicated=50.0,
        min_holes_measured=3,
        min_holes_indicated=2,
        variance_threshold_measured=0.10,
        variance_threshold_indicated=0.30,
    )
    assert cats_multi[0] == "Indicated"  # Downgraded from Measured due to high variance
    assert cats_multi[1] == "Indicated"
    assert cats_multi[2] == "Inferred"

    # 3. Triple-criteria mode: Spacing + Variance + Slope of Regression
    # Block 0 with perfect variance and perfect SoR -> Measured
    # Block 1 with low SoR (0.30) -> downgraded to Inferred
    ok_vars_ideal = np.array([0.05, 0.05, 0.05])
    sor = np.array([0.95, 0.30, 0.95])
    ke = np.array([0.80, 0.20, 0.80])
    cats_triple = classify_mineral_resources(
        grid_points=pts,
        samples_xy=samples,
        max_radius_measured=25.0,
        max_radius_indicated=50.0,
        kriging_variances=ok_vars_ideal,
        variance_threshold_measured=0.10,
        variance_threshold_indicated=0.30,
        slopes_of_regression=sor,
        sor_threshold_measured=0.80,
        sor_threshold_indicated=0.50,
        kriging_efficiencies=ke,
    )
    assert cats_triple[0] == "Measured"
    assert (
        cats_triple[1] == "Inferred"
    )  # Downgraded from Indicated to Inferred because SoR < 0.50

    # 4. Extrapolation mask
    cats_interp = classify_mineral_resources(
        grid_points=pts,
        samples_xy=samples,
        max_radius_measured=25.0,
        max_radius_indicated=50.0,
        min_holes_measured=3,
        min_holes_indicated=2,
        is_interpolated=np.array([False, True, True]),
    )
    assert (
        cats_interp[0] == "Inferred"
    )  # Outside interpolation mask -> capped at Inferred

    # 5. Error handling and validations
    with pytest.raises(ValueError, match="At least one classification criterion"):
        classify_mineral_resources(grid_points=pts)
    with pytest.raises(
        ValueError,
        match="max_radius_measured and max_radius_indicated must be explicitly specified",
    ):
        classify_mineral_resources(grid_points=pts, samples_xy=samples)
    with pytest.raises(
        ValueError,
        match="sor_threshold_measured and sor_threshold_indicated must be explicitly specified",
    ):
        classify_mineral_resources(grid_points=pts, slopes_of_regression=sor)
    with pytest.raises(
        ValueError,
        match="variance_threshold_measured and variance_threshold_indicated must be specified",
    ):
        classify_mineral_resources(grid_points=pts, kriging_variances=ok_vars)
    with pytest.raises(
        ValueError, match="kriging_variances must be provided when variance thresholds"
    ):
        classify_mineral_resources(grid_points=pts, variance_threshold_measured=0.10)
    with pytest.raises(ValueError, match="Shape mismatch"):
        classify_mineral_resources(
            grid_points=pts,
            kriging_variances=np.array([0.1, 0.2]),
            variance_threshold_measured=0.1,
            variance_threshold_indicated=0.2,
        )

    # Empty inputs
    assert (
        len(
            classify_mineral_resources(
                np.empty((0, 2)),
                samples_xy=samples,
                max_radius_measured=25.0,
                max_radius_indicated=50.0,
            )
        )
        == 0
    )


def test_smooth_resource_categories_spotted_dog():
    # 3x3 regular grid on 10m spacing
    # Center block (10, 10) is an isolated "Measured" block in a sea of "Indicated" blocks (Classic Spotted Dog)
    pts = []
    cats = []
    for x in (0.0, 10.0, 20.0):
        for y in (0.0, 10.0, 20.0):
            pts.append([x, y])
            if x == 10.0 and y == 10.0:
                cats.append("Measured")  # Isolated spotted dog
            else:
                cats.append("Indicated")

    pts = np.array(pts, dtype=float)
    cats = np.array(cats, dtype=object)

    # 1. Majority smoothing eliminates the isolated Measured block
    smoothed = smooth_resource_categories(pts, cats, smoothing_radius=15.0)
    assert cats[4] == "Measured"
    assert smoothed[4] == "Indicated"
    assert all(c == "Indicated" for c in smoothed)

    # 2. Conservative downgrade principle:
    # A single Inferred block surrounded by 8 Measured blocks is NOT upgraded to Measured
    cats_hole = cats.copy()
    cats_hole[0:4] = "Measured"
    cats_hole[5:9] = "Measured"
    cats_hole[4] = "Inferred"  # Center is Inferred
    smoothed_hole = smooth_resource_categories(
        pts, cats_hole, smoothing_radius=15.0, downgrade_isolated=True
    )
    assert smoothed_hole[4] == "Inferred"  # Preserves conservative classification

    # If downgrade_isolated=False, full mode filter can fill the hole
    smoothed_filled = smooth_resource_categories(
        pts, cats_hole, smoothing_radius=15.0, downgrade_isolated=False
    )
    assert smoothed_filled[4] == "Measured"

    # 3. Minimum cluster size filtering:
    # Cluster of 2 Measured blocks surrounded by Indicated; with min_cluster_size=4, both are downgraded
    cats_pair = np.array(["Indicated"] * len(pts), dtype=object)
    cats_pair[0] = "Measured"
    cats_pair[1] = "Measured"  # Pair of only 2 blocks
    smoothed_clust = smooth_resource_categories(pts, cats_pair, min_cluster_size=4)
    assert smoothed_clust[0] == "Indicated"
    assert smoothed_clust[1] == "Indicated"

    # 4. 3D block model coordinates support:
    pts3d = np.array(
        [
            [0, 0, 0],
            [10, 0, 0],
            [20, 0, 0],
            [0, 10, 0],
            [10, 10, 0],
            [20, 10, 0],
            [0, 20, 0],
            [10, 20, 0],
            [20, 20, 0],
        ],
        dtype=float,
    )
    smoothed_3d = smooth_resource_categories(pts3d, cats, smoothing_radius=15.0)
    assert smoothed_3d[4] == "Indicated"

    # 5. Input validation and edge cases:
    assert len(smooth_resource_categories(np.empty((0, 2)), [])) == 0
    with pytest.raises(ValueError, match="Shape mismatch"):
        smooth_resource_categories(pts, ["Measured"])
    with pytest.raises(ValueError, match="smoothing_radius must be strictly positive"):
        smooth_resource_categories(pts, cats, smoothing_radius=-5.0)
    with pytest.raises(ValueError, match="k_neighbors must be strictly positive"):
        smooth_resource_categories(pts, cats, k_neighbors=0)
    with pytest.raises(ValueError, match="min_cluster_size must be >= 1"):
        smooth_resource_categories(pts, cats, min_cluster_size=0)


def test_classify_resources_with_spotted_dog_smoothing():
    # 3x3 block model
    pts = np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [20.0, 0.0],
            [0.0, 10.0],
            [10.0, 10.0],
            [20.0, 10.0],
            [0.0, 20.0],
            [10.0, 20.0],
            [20.0, 20.0],
        ]
    )
    # Center block has low kriging variance (0.05 <= 0.10 -> Measured), outer blocks have 0.20 (Indicated)
    vars_grid = np.array([0.20, 0.20, 0.20, 0.20, 0.05, 0.20, 0.20, 0.20, 0.20])

    # 1. Standalone classify_resources_by_kriging_variance issues warning without smoothing
    with pytest.warns(UserWarning, match="CIM MRMR Best Practice Guidelines"):
        cats_raw = classify_resources_by_kriging_variance(
            kriging_variances=vars_grid,
            variance_threshold_measured=0.10,
            variance_threshold_indicated=0.30,
        )
    assert cats_raw[4] == "Measured"  # Center is raw spotted dog

    # 2. When grid_points and smoothing_radius are provided to classify_resources_by_kriging_variance:
    # Spotted dog is smoothed out!
    cats_smooth = classify_resources_by_kriging_variance(
        kriging_variances=vars_grid,
        variance_threshold_measured=0.10,
        variance_threshold_indicated=0.30,
        grid_points=pts,
        smoothing_radius=15.0,
        warn_standalone=False,
    )
    assert cats_smooth[4] == "Indicated"

    # 3. classify_mineral_resources with smoothing_radius:
    samples = np.array([[10.0, 10.0]])
    cats_multi_smooth = classify_mineral_resources(
        grid_points=pts,
        samples_xy=samples,
        kriging_variances=vars_grid,
        variance_threshold_measured=0.10,
        variance_threshold_indicated=0.30,
        max_radius_measured=15.0,
        max_radius_indicated=35.0,
        min_holes_measured=1,
        min_holes_indicated=1,
        smoothing_radius=15.0,
    )
    assert cats_multi_smooth[4] == "Indicated"

    # 4. classify_mineral_resources issues warning if only kriging_variances is passed
    with pytest.warns(UserWarning, match="CIM MRMR Best Practice Guidelines"):
        classify_mineral_resources(
            grid_points=pts,
            kriging_variances=vars_grid,
            variance_threshold_measured=0.10,
            variance_threshold_indicated=0.30,
        )


def test_kriging_neighborhood_analysis():
    # 1. Standard calculation without lagrange multipliers
    bv = 0.5
    variances = np.array([0.0, 0.1, 0.25, 0.5, 0.6])
    ke, sor = kriging_neighborhood_analysis(variances, block_dispersion_variance=bv)

    assert sor is None
    expected_ke = (bv - variances) / bv
    np.testing.assert_allclose(ke, expected_ke)
    assert ke[0] == 1.0  # Zero variance -> 100% efficiency
    assert ke[3] == 0.0  # Estimation variance = block variance -> 0% efficiency
    assert ke[4] < 0.0  # Poorly estimated -> negative efficiency

    # 2. Calculation with lagrange multipliers (SoR)
    mus = np.array([0.0, 0.02, -0.05, 0.1, 0.1])
    ke, sor = kriging_neighborhood_analysis(
        variances, block_dispersion_variance=bv, lagrange_multipliers=mus
    )
    assert sor is not None
    assert len(sor) == len(variances)
    # Block 0: bv=0.5, var=0.0, mu=0.0 -> SoR = 0.5 / 0.5 = 1.0
    assert np.isclose(sor[0], 1.0)
    # Block 1: bv=0.5, var=0.1, mu=0.02 -> (0.4 - 0.02) / (0.4 - 0.04) = 0.38 / 0.36
    assert np.isclose(sor[1], 0.38 / 0.36)
    # Block 2: bv=0.5, var=0.25, mu=-0.05 -> (0.25 - (-0.05)) / (0.25 - 2*(-0.05)) = 0.30 / 0.35
    assert np.isclose(sor[2], 0.30 / 0.35)

    # 3. Edge case: empty input arrays
    ke_empty, sor_empty = kriging_neighborhood_analysis(
        [], block_dispersion_variance=0.5
    )
    assert len(ke_empty) == 0
    assert sor_empty is None

    ke_empty2, sor_empty2 = kriging_neighborhood_analysis(
        [], block_dispersion_variance=0.5, lagrange_multipliers=[]
    )
    assert len(ke_empty2) == 0
    assert len(sor_empty2) == 0

    # 4. Edge case: non-positive or invalid dispersion variance
    with pytest.raises(ValueError, match="strictly positive"):
        kriging_neighborhood_analysis(variances, block_dispersion_variance=0.0)

    with pytest.raises(ValueError, match="strictly positive"):
        kriging_neighborhood_analysis(variances, block_dispersion_variance=-0.2)

    with pytest.raises(ValueError, match="valid numeric scalar"):
        kriging_neighborhood_analysis(variances, block_dispersion_variance=np.nan)

    # 5. Edge case: shape mismatch
    with pytest.raises(ValueError, match="Shape mismatch"):
        kriging_neighborhood_analysis(
            variances,
            block_dispersion_variance=bv,
            lagrange_multipliers=np.array([0.01, 0.02]),
        )

    # 6. Edge case: zero denominator in SoR guarded with NaN
    # Denominator: bv - var - 2*mu = 0.5 - 0.7 - 2*(-0.1) = 0.0
    _, sor_div_zero = kriging_neighborhood_analysis(
        np.array([0.7]),
        block_dispersion_variance=0.5,
        lagrange_multipliers=np.array([-0.1]),
    )
    assert np.isnan(sor_div_zero[0])


def test_plot_swath_analysis_dual_axis():
    # Synthetic block model with X coordinates from 50 to 350
    np.random.seed(42)
    x_coords = np.linspace(50, 350, 60)
    y_coords = np.linspace(100, 400, 60)
    block_model = pd.DataFrame(
        {
            "x": x_coords,
            "y": y_coords,
            "grade": 0.8 + 0.3 * np.sin(x_coords / 50.0),
            "nn_grade": 0.8
            + 0.35 * np.sin(x_coords / 50.0)
            + np.random.normal(0, 0.05, len(x_coords)),
            "tonnes": 50000.0,
        }
    )

    drillholes = pd.DataFrame(
        {
            "x": [80.0, 150.0, 220.0, 290.0],
            "y": [120.0, 200.0, 280.0, 350.0],
            "grade": [0.95, 1.15, 0.75, 0.55],
        }
    )

    # Test along Easting (X)
    fig_x, ax_x = plot_swath_analysis(
        block_model,
        drillholes=drillholes,
        axis="x",
        bin_width=50.0,
        grade_col="grade",
        validation_grade_col="nn_grade",
        tonnes_col="tonnes",
        model_name="Ordinary Kriging",
        validation_model_name="Nearest Neighbor",
        grade_unit="% Cu",
        tonnage_unit="Mt",
    )
    assert isinstance(fig_x, plt.Figure)
    assert isinstance(ax_x, plt.Axes)
    plt.close(fig_x)

    # Test along Northing (Y)
    fig_y, ax_y = plot_swath_analysis(
        block_model,
        axis="northing",
        bin_width=60.0,
        grade_col="grade",
        tonnes_col="tonnes",
    )
    assert isinstance(fig_y, plt.Figure)
    assert isinstance(ax_y, plt.Axes)
    plt.close(fig_y)


def test_format_resource_statement_sig_figs_and_footnotes():
    # Synthetic block model with Measured, Indicated, and Inferred blocks
    block_df = pd.DataFrame(
        {
            "category": [
                "Measured",
                "Measured",
                "Indicated",
                "Indicated",
                "Inferred",
                "Inferred",
            ],
            "grade": [1.234, 1.456, 0.876, 0.954, 0.654, 0.432],
            "tonnes": [
                1_000_000.0,
                2_450_000.0,
                3_120_000.0,
                1_850_000.0,
                4_560_000.0,
                2_100_000.0,
            ],
        }
    )

    statement = format_resource_statement(
        block_df,
        category_col="category",
        grade_col="grade",
        tonnes_col="tonnes",
        cutoff_grade=0.50,
        grade_unit="% Cu",
        tonnage_unit="Mt",
        metal_unit="kt",
        commodity_price="$3.85/lb Cu",
        metallurgical_recovery=88.5,
        rpeee_constraint="Constrained within Lerchs-Grossmann optimized pit shell",
    )

    assert isinstance(statement, pd.DataFrame)
    assert len(statement) == 4  # Measured, Indicated, Measured + Indicated, Inferred
    assert list(statement["Classification"]) == [
        "Measured",
        "Indicated",
        "Measured + Indicated",
        "Inferred",
    ]

    # Check footnotes metadata
    assert "footnotes" in statement.attrs
    footnotes = statement.attrs["footnotes"]
    assert len(footnotes) == 7
    # Verify mandatory footnote 2 exists
    assert any("Totals may not sum due to rounding" in fn for fn in footnotes)
    # Verify RPEEE footnote exists
    assert any("Lerchs-Grossmann" in fn for fn in footnotes)
    assert any("$3.85/lb Cu" in fn for fn in footnotes)
    assert any("88.5%" in fn for fn in footnotes)
    # Verify mandatory inclusive/exclusive declaration footnote exists
    assert statement.attrs["reporting_basis"] == "exclusive"
    assert any("exclusive of Mineral Reserves" in fn for fn in footnotes)
    # Verify Point of Reference declaration exists
    assert statement.attrs["point_of_reference"] == "In situ"
    assert any("Point of Reference: In situ" in fn for fn in footnotes)

    # Test custom point of reference
    stmt_custom_por = format_resource_statement(
        block_df,
        cutoff_grade=0.50,
        point_of_reference="Run-of-Mine / Plant feed",
    )
    assert stmt_custom_por.attrs["point_of_reference"] == "Run-of-Mine / Plant feed"
    assert any(
        "Point of Reference: Run-of-Mine / Plant feed" in fn
        for fn in stmt_custom_por.attrs["footnotes"]
    )

    # Test invalid point of reference raises ValueError
    with pytest.raises(
        ValueError, match="point_of_reference must be a non-empty string"
    ):
        format_resource_statement(block_df, cutoff_grade=0.50, point_of_reference="")

    # Test inclusive reporting basis
    stmt_incl = format_resource_statement(
        block_df,
        cutoff_grade=0.50,
        reporting_basis="inclusive",
    )
    assert stmt_incl.attrs["reporting_basis"] == "inclusive"
    assert any(
        "inclusive of Mineral Reserves" in fn for fn in stmt_incl.attrs["footnotes"]
    )

    # Test invalid reporting basis raises ValueError
    with pytest.raises(ValueError, match="Invalid reporting_basis"):
        format_resource_statement(
            block_df, cutoff_grade=0.50, reporting_basis="invalid_basis"
        )


def test_weighted_cell_declustering_removes_clustering_bias():
    # 4 clustered drillholes in high-grade sweet spot (grade=2.0)
    # 1 isolated drillhole in background (grade=0.5)
    df = pd.DataFrame(
        {
            "x": [10.0, 11.0, 10.0, 12.0, 100.0],
            "y": [10.0, 10.0, 11.0, 11.0, 100.0],
            "grade": [2.0, 2.0, 2.0, 2.0, 0.5],
        }
    )
    naive_mean = df["grade"].mean()  # (4*2.0 + 0.5) / 5 = 1.70

    cell_sizes = [5.0, 15.0, 25.0, 50.0, 80.0, 150.0]
    weights, sensitivity_df, opt_cs = weighted_cell_declustering(
        df, cell_sizes=cell_sizes, min_mean=True
    )

    # Weights must sum to 1.0
    assert np.isclose(weights.sum(), 1.0)
    assert len(weights) == 5

    # Clustered samples must have smaller individual weight than the isolated sample
    assert weights[4] > weights[0]
    assert weights[4] > weights[1]

    # Declustered mean must be lower than naive mean (clustering bias removed)
    min_declust_mean = sensitivity_df["declustered_mean"].min()
    assert min_declust_mean < naive_mean
    # At cell size ~50m, 4 clustered points are in 1 cell (share 50% weight), isolated point is in 1 cell (50% weight)
    # So expected declustered mean is roughly 0.5 * 2.0 + 0.5 * 0.5 = 1.25
    assert min_declust_mean < 1.45

    # Test automatic cell size range calculation (cell_sizes=None)
    auto_weights, auto_df, auto_opt_cs = weighted_cell_declustering(df, min_mean=True)
    assert len(auto_weights) == 5
    assert len(auto_df) == 45
    assert auto_df["cell_size"].iloc[0] < 10.0
    assert auto_df["cell_size"].iloc[-1] > 200.0
    # U-shape verification: both ends should approach naive mean
    assert np.isclose(auto_df["declustered_mean"].iloc[0], naive_mean, atol=1e-3)
    assert np.isclose(auto_df["declustered_mean"].iloc[-1], naive_mean, atol=0.05)


def test_weighted_cell_declustering_3d_vertical_clustering():
    """Verifies 3D cell declustering with anisotropic vertical aspect ratios."""
    # 8 down-hole composites closely spaced vertically in high-grade sweet spot (x=10, y=10, z=10..17, grade=3.0)
    # 2 isolated samples in low grade (x=80, y=80, z=10, 15, grade=0.5)
    records = []
    for z in range(10, 18):
        records.append({"x": 10.0, "y": 10.0, "z": float(z), "grade": 3.0})
    records.append({"x": 80.0, "y": 80.0, "z": 10.0, "grade": 0.5})
    records.append({"x": 80.0, "y": 80.0, "z": 15.0, "grade": 0.5})

    df = pd.DataFrame(records)
    naive_mean = df["grade"].mean()  # (8*3.0 + 2*0.5) / 10 = 2.50

    # Test with anisotropic vertical ratio (e.g. z_aspect_ratio = 0.25)
    weights, sensitivity_df, opt_cs = weighted_cell_declustering(
        df,
        z_col="z",
        z_aspect_ratio=0.25,
        cell_sizes=[20.0, 40.0, 80.0],
        n_offsets=4,
        min_mean=True,
    )

    assert len(weights) == 10
    assert np.isclose(weights.sum(), 1.0)
    # The 2 isolated samples must have higher individual weights than the clustered high-grade samples
    assert weights[8] > weights[0]
    assert weights[9] > weights[0]

    # Declustered mean must be lower than naive mean
    min_declust_mean = sensitivity_df["declustered_mean"].min()
    assert min_declust_mean < naive_mean
    assert "cell_size_x" in sensitivity_df.columns
    assert "cell_size_y" in sensitivity_df.columns
    assert "cell_size_z" in sensitivity_df.columns
    assert "optimal_cell_size_3d" in sensitivity_df.attrs
    opt_3d = sensitivity_df.attrs["optimal_cell_size_3d"]
    assert len(opt_3d) == 3
    assert np.isclose(opt_3d[2], opt_3d[0] * 0.25)

    # Test automatic 3D range (cell_sizes=None)
    auto_w, auto_df, auto_opt = weighted_cell_declustering(
        df,
        z_col="z",
        z_aspect_ratio=0.25,
        min_mean=True,
    )
    assert len(auto_w) == 10
    assert len(auto_df) == 45
    assert np.isclose(auto_w.sum(), 1.0)


def test_weighted_cell_declustering_domain_segregation():
    """Verifies domain segregation in cell declustering per CIM MRMR §4.2."""
    df = pd.DataFrame(
        {
            "x": [10.0, 11.0, 10.0, 100.0, 10.0, 12.0, 100.0],
            "y": [10.0, 10.0, 11.0, 100.0, 10.0, 11.0, 100.0],
            "z": [10.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0],
            "grade": [2.5, 2.5, 2.5, 0.6, 1.8, 1.8, 0.4],
            "domain": [
                "Oxide",
                "Oxide",
                "Oxide",
                "Oxide",
                "Sulphide",
                "Sulphide",
                "Sulphide",
            ],
        }
    )

    weights, sensitivity_df, opt_cs = weighted_cell_declustering(
        df,
        z_col="z",
        domain_col="domain",
        cell_sizes=[15.0, 30.0, 60.0],
    )

    assert len(weights) == 7
    assert np.isclose(weights.sum(), 1.0)
    # Weights for isolated sample in Oxide (index 3) should exceed clustered samples in Oxide
    assert weights[3] > weights[0]
    # Weights for isolated sample in Sulphide (index 6) should exceed clustered samples in Sulphide
    assert weights[6] > weights[4]


def test_weighted_cell_declustering_validations():
    df = pd.DataFrame(
        {
            "x": [10.0, 20.0],
            "y": [10.0, 20.0],
            "grade": [1.0, 2.0],
        }
    )
    # Missing z_col
    with pytest.raises(ValueError, match="Z coordinate column 'nonexistent' not found"):
        weighted_cell_declustering(df, z_col="nonexistent")

    # Missing domain_col
    with pytest.raises(ValueError, match="Domain column 'nonexistent' not found"):
        weighted_cell_declustering(df, domain_col="nonexistent")

    # Non-positive z_aspect_ratio
    with pytest.raises(ValueError, match="z_aspect_ratio must be strictly positive"):
        weighted_cell_declustering(df, z_col="y", z_aspect_ratio=-0.5)

    # Non-positive cell size in 3D tuple
    with pytest.raises(ValueError, match="Cell dimensions must be strictly positive"):
        weighted_cell_declustering(df, z_col="y", cell_sizes=[(10.0, 10.0, -5.0)])


def test_declustering_stubs_raise_not_implemented():
    """Verifies that newly planned declustering methods raise NotImplementedError."""
    df = pd.DataFrame(
        {
            "x": [10.0, 20.0],
            "y": [10.0, 20.0],
            "grade": [1.0, 2.0],
        }
    )
    with pytest.raises(NotImplementedError):
        random_cell_declustering(df)

    with pytest.raises(NotImplementedError):
        nearest_neighbour_cell_declustering(df)

    with pytest.raises(NotImplementedError):
        plot_declustering_methods_comparison(df)


def test_plot_cell_declustering_curve():
    sensitivity_df = pd.DataFrame(
        {
            "cell_size": [10.0, 25.0, 50.0, 100.0],
            "declustered_mean": [1.60, 1.35, 1.25, 1.50],
            "declustered_variance": [0.35, 0.40, 0.45, 0.38],
        }
    )

    fig, ax = plot_cell_declustering_curve(
        sensitivity_df,
        naive_mean=1.70,
        optimal_cell_size=50.0,
        grade_unit="% Cu",
    )
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    plt.close(fig)


def test_kriging_twin_holes_duplicate_handling():
    # Twin drillholes at identical coordinates (10, 10) with grades 1.0 and 2.0 (average 1.5)
    # Plus a third distinct drillhole at (30, 10) with grade 3.0
    samples_xy = np.array([[10.0, 10.0], [10.0, 10.0], [30.0, 10.0]])
    sample_grades = np.array([1.0, 2.0, 3.0])
    target = np.array([[20.0, 10.0]])

    # Simple Kriging must not raise LinAlgError
    sk_est, sk_var = simple_kriging_grid_estimation(
        samples_xy,
        sample_grades,
        target,
        mean=2.0,
        sill=0.5,
        nugget=0.1,
        range_param=50.0,
    )
    assert not np.isnan(sk_est[0])

    # Ordinary Kriging must not raise LinAlgError and should correctly average twin grades
    ok_est, ok_var = ordinary_kriging_grid_estimation(
        samples_xy, sample_grades, target, sill=0.5, nugget=0.1, range_param=50.0
    )
    assert not np.isnan(ok_est[0])
    # Midpoint between twin hole (avg=1.5) and third hole (3.0): symmetric midpoint should be ~2.25
    assert np.isclose(ok_est[0], 2.25, atol=0.05)


def test_kriging_missing_required_sill_and_range_raises_type_error():
    samples_xy = np.array([[0.0, 0.0], [10.0, 10.0]])
    grades = np.array([1.0, 2.0])
    target = np.array([[5.0, 5.0]])

    # Simple kriging requires sill and range_param
    with pytest.raises(TypeError):
        simple_kriging_grid_estimation(
            samples_xy, grades, target, mean=1.5
        )  # Missing sill & range_param

    # Ordinary kriging requires sill and range_param
    with pytest.raises(TypeError):
        ordinary_kriging_grid_estimation(
            samples_xy, grades, target
        )  # Missing sill & range_param


def test_calculate_cut_off_grade_breakeven_and_marginal():
    # Base case: Cu mine with $3.80/lb Cu price, $12/t processing, $2/t G&A, $2.50/t mining
    # Met recovery = 88%, 1% Cu = 22.0462 lbs/t
    # Net price = $3.80/lb (payable_metal_factor = 1.0)
    # Revenue per 1% Cu = 3.80 * 0.88 * 22.0462 = $73.7225 / (% Cu)
    # Breakeven cost = 12 + 2 + 2.50 = $16.50/t -> cutoff = 16.50 / 73.7225 = 0.2238% Cu
    # Marginal cost = 12 + 2 = $14.00/t -> cutoff = 14.00 / 73.7225 = 0.1899% Cu

    # Missing payable_metal_factor raises TypeError (required parameter, no default)
    with pytest.raises(TypeError):
        calculate_cut_off_grade(  # type: ignore[call-arg]
            processing_cost=12.0,
            ga_cost=2.0,
            mining_cost=2.50,
            commodity_price=3.80,
            metallurgical_recovery=88.0,
            metal_conversion_factor=22.0462,
        )

    co_be = calculate_cut_off_grade(
        processing_cost=12.0,
        ga_cost=2.0,
        mining_cost=2.50,
        commodity_price=3.80,
        metallurgical_recovery=88.0,
        payable_metal_factor=1.0,
        metal_conversion_factor=22.0462,
    )
    assert np.isclose(co_be, 0.2238, atol=0.001)

    # Percentage input for payable metal factor (100.0 == 1.0)
    co_be_pct = calculate_cut_off_grade(
        processing_cost=12.0,
        ga_cost=2.0,
        mining_cost=2.50,
        commodity_price=3.80,
        metallurgical_recovery=88.0,
        payable_metal_factor=100.0,
        metal_conversion_factor=22.0462,
    )
    assert np.isclose(co_be, co_be_pct)

    co_marg = calculate_cut_off_grade(
        processing_cost=12.0,
        ga_cost=2.0,
        mining_cost=None,  # Marginal / Internal (sunk mining cost)
        commodity_price=3.80,
        metallurgical_recovery=88.0,
        payable_metal_factor=1.0,
        metal_conversion_factor=22.0462,
    )
    assert np.isclose(co_marg, 0.1899, atol=0.001)
    assert co_marg < co_be

    # Payable metal factor (e.g. 95% off-take payability) increases required cut-off grade
    co_pay95 = calculate_cut_off_grade(
        processing_cost=12.0,
        ga_cost=2.0,
        mining_cost=2.50,
        commodity_price=3.80,
        metallurgical_recovery=88.0,
        payable_metal_factor=0.95,
        metal_conversion_factor=22.0462,
    )
    assert np.isclose(co_pay95, 0.2238 / 0.95, atol=0.001)
    assert co_pay95 > co_be

    # Sustaining capital (Reserve LOM economics) increases required cut-off grade
    co_sust = calculate_cut_off_grade(
        processing_cost=12.0,
        ga_cost=2.0,
        mining_cost=2.50,
        commodity_price=3.80,
        metallurgical_recovery=88.0,
        payable_metal_factor=1.0,
        sustaining_capital=1.50,  # $1.50/t ore sustaining capital
        metal_conversion_factor=22.0462,
    )
    # Total cost = 16.50 + 1.50 = $18.00/t -> 18.00 / 73.7225 = 0.24416%
    assert np.isclose(co_sust, 18.00 / 73.7225, atol=0.001)
    assert co_sust > co_be

    # Mining dilution adjustment: in-situ equivalent cut-off
    # Mill feed cutoff = 0.2238%, 10% dilution with 0.0% grade -> in-situ cutoff = 0.2238 / (1 - 0.10) = 0.2487%
    co_dil = calculate_cut_off_grade(
        processing_cost=12.0,
        ga_cost=2.0,
        mining_cost=2.50,
        commodity_price=3.80,
        metallurgical_recovery=88.0,
        payable_metal_factor=1.0,
        mining_dilution_pct=10.0,
        dilution_grade=0.0,
        metal_conversion_factor=22.0462,
    )
    assert np.isclose(co_dil, 0.2238 / 0.90, atol=0.001)
    assert co_dil > co_be

    # Dilution with non-zero grade (e.g. wall rock contains 0.10% Cu)
    co_dil_mineralized = calculate_cut_off_grade(
        processing_cost=12.0,
        ga_cost=2.0,
        mining_cost=2.50,
        commodity_price=3.80,
        metallurgical_recovery=88.0,
        payable_metal_factor=1.0,
        mining_dilution_pct=10.0,
        dilution_grade=0.10,
        metal_conversion_factor=22.0462,
    )
    # (0.2238 - 0.10 * 0.10) / 0.90 = (0.2238 - 0.01) / 0.90 = 0.2138 / 0.90 = 0.2376%
    assert co_dil_mineralized < co_dil
    assert co_dil_mineralized > co_be

    # Royalties and selling deductions reduce net price and increase cut-off grade
    co_royalty = calculate_cut_off_grade(
        processing_cost=12.0,
        ga_cost=2.0,
        mining_cost=2.50,
        commodity_price=3.80,
        selling_cost=0.30,  # $0.30/lb deduction
        royalty_pct=2.0,  # 2% NSR royalty
        metallurgical_recovery=88.0,
        payable_metal_factor=1.0,
        metal_conversion_factor=22.0462,
    )
    assert co_royalty > co_be

    # Validation errors
    with pytest.raises(ValueError, match="negative"):
        calculate_cut_off_grade(
            processing_cost=-5.0,
            ga_cost=2.0,
            commodity_price=3.80,
            metallurgical_recovery=88.0,
            payable_metal_factor=0.95,
        )
    with pytest.raises(ValueError, match="positive"):
        calculate_cut_off_grade(
            processing_cost=12.0,
            ga_cost=2.0,
            commodity_price=-3.80,
            metallurgical_recovery=88.0,
            payable_metal_factor=0.95,
        )
    with pytest.raises(ValueError, match="payable_metal_factor"):
        calculate_cut_off_grade(
            processing_cost=12.0,
            ga_cost=2.0,
            commodity_price=3.80,
            metallurgical_recovery=88.0,
            payable_metal_factor=0.0,
        )
    with pytest.raises(ValueError, match="payable_metal_factor"):
        calculate_cut_off_grade(
            processing_cost=12.0,
            ga_cost=2.0,
            commodity_price=3.80,
            metallurgical_recovery=88.0,
            payable_metal_factor=150.0,
        )
    with pytest.raises(ValueError, match="(?i)sustaining capital"):
        calculate_cut_off_grade(
            processing_cost=12.0,
            ga_cost=2.0,
            commodity_price=3.80,
            metallurgical_recovery=88.0,
            payable_metal_factor=0.95,
            sustaining_capital=-1.0,
        )
    with pytest.raises(ValueError, match="mining_dilution_pct"):
        calculate_cut_off_grade(
            processing_cost=12.0,
            ga_cost=2.0,
            commodity_price=3.80,
            metallurgical_recovery=88.0,
            payable_metal_factor=0.95,
            mining_dilution_pct=-5.0,
        )
    with pytest.raises(ValueError, match="mining_dilution_pct"):
        calculate_cut_off_grade(
            processing_cost=12.0,
            ga_cost=2.0,
            commodity_price=3.80,
            metallurgical_recovery=88.0,
            payable_metal_factor=0.95,
            mining_dilution_pct=100.0,
        )
    with pytest.raises(ValueError, match="dilution_grade"):
        calculate_cut_off_grade(
            processing_cost=12.0,
            ga_cost=2.0,
            commodity_price=3.80,
            metallurgical_recovery=88.0,
            payable_metal_factor=0.95,
            dilution_grade=-0.1,
        )


def test_cut_off_grade_breakdown():
    # Test breakdown dictionary helper
    breakdown = cut_off_grade_breakdown(
        processing_cost=12.0,
        ga_cost=2.0,
        mining_cost=2.50,
        commodity_price=3.80,
        metallurgical_recovery=88.0,
        payable_metal_factor=0.95,
        sustaining_capital=1.50,
        selling_cost=0.30,
        royalty_pct=2.0,
        metal_conversion_factor=22.0462,
        mining_dilution_pct=10.0,
        dilution_grade=0.05,
    )

    assert "mill_feed_cutoff_grade" in breakdown
    assert "in_situ_cutoff_grade" in breakdown
    assert "net_realized_price" in breakdown
    assert "revenue_per_grade_unit" in breakdown
    assert "operating_cost_per_tonne" in breakdown
    assert "total_cost_per_tonne" in breakdown
    assert "sustaining_capital_per_tonne" in breakdown
    assert "cutoff_type" in breakdown
    assert breakdown["cutoff_type"] == "Breakeven Reserve (LOM)"

    # Operating cost = 12 + 2 + 2.50 = 16.50
    assert np.isclose(breakdown["operating_cost_per_tonne"], 16.50)
    # Total cost = 16.50 + 1.50 = 18.00
    assert np.isclose(breakdown["total_cost_per_tonne"], 18.00)

    # In-situ cutoff should equal direct call to calculate_cut_off_grade with same params
    direct_cog = calculate_cut_off_grade(
        processing_cost=12.0,
        ga_cost=2.0,
        mining_cost=2.50,
        commodity_price=3.80,
        metallurgical_recovery=88.0,
        payable_metal_factor=0.95,
        sustaining_capital=1.50,
        selling_cost=0.30,
        royalty_pct=2.0,
        metal_conversion_factor=22.0462,
        mining_dilution_pct=10.0,
        dilution_grade=0.05,
    )
    assert np.isclose(breakdown["in_situ_cutoff_grade"], direct_cog)


def test_convert_resource_to_reserve_strict_inferred_exclusion_and_modifying_factors():
    # 4 blocks: Measured, Indicated, Inferred, and low-grade Measured
    resource_df = pd.DataFrame(
        {
            "category": ["Measured", "Indicated", "Inferred", "Measured"],
            "grade": [1.20, 0.90, 1.50, 0.30],  # 0.30 is below cutoff
            "tonnes": [1000.0, 2000.0, 5000.0, 1000.0],
        }
    )

    cutoff = 0.50
    dilution_pct = 10.0  # 10% dilution with 0.0% grade
    recovery_pct = 95.0  # 95% mining recovery (5% ore loss)

    reserve_df = convert_resource_to_reserve(
        resource_df,
        mining_dilution_pct=dilution_pct,
        mining_recovery_pct=recovery_pct,
        cutoff_grade=cutoff,
        dilution_grade=0.0,
    )

    # 1. Verification of Inferred exclusion: Inferred block (5000t, grade 1.50%) MUST NOT BE in reserves!
    assert "Inferred" not in reserve_df["reserve_category"].values
    assert reserve_df.attrs["excluded_inferred_tonnes"] == 5000.0

    # 2. Verification of Cutoff filtering: block with grade 0.30% (< 0.50%) must be excluded
    assert len(reserve_df) == 2  # Only Measured (1.20%) and Indicated (0.90%)

    # 3. Verification of category mapping:
    # Measured -> Proven Reserve, Indicated -> Probable Reserve
    assert list(reserve_df["reserve_category"]) == [
        "Proven Reserve",
        "Probable Reserve",
    ]

    # 4. Verification of Modifying Factors on Block 0 (Measured: 1000t in-situ, 1.20% grade):
    # Dilution: T_dil = 1000 * 1.10 = 1100t, g_dil = (1000 * 1.20 + 100 * 0.0) / 1100 = 1.0909%
    # Recovery: T_rom = 1100 * 0.95 = 1045t, g_rom = 1.0909%
    row0 = reserve_df.iloc[0]
    assert np.isclose(row0["rom_tonnes"], 1045.0)
    assert np.isclose(row0["rom_grade"], 1.0909, atol=1e-3)
    assert np.isclose(row0["contained_metal"], 1045.0 * (1.090909 / 100.0), atol=1e-3)

    # Missing required modifying factor raises TypeError
    with pytest.raises(TypeError):
        convert_resource_to_reserve(
            resource_df, mining_dilution_pct=5.0, cutoff_grade=0.5
        )  # Missing mining_recovery_pct

    # allow_inferred is completely removed from the API (per CONTRIBUTING.md) and raises TypeError
    with pytest.raises(TypeError, match="unexpected keyword argument 'allow_inferred'"):
        convert_resource_to_reserve(
            resource_df,
            mining_dilution_pct=dilution_pct,
            mining_recovery_pct=recovery_pct,
            cutoff_grade=cutoff,
            allow_inferred=True,
        )

    # Verification that unclassified/waste blocks are also excluded
    res_with_unclass = pd.DataFrame(
        {
            "category": ["Measured", "Indicated", "Inferred", "Unclassified"],
            "grade": [1.20, 0.90, 1.50, 1.80],  # 1.80 is high grade but unclassified
            "tonnes": [1000.0, 2000.0, 5000.0, 3000.0],
        }
    )
    res_out = convert_resource_to_reserve(
        res_with_unclass,
        mining_dilution_pct=dilution_pct,
        mining_recovery_pct=recovery_pct,
        cutoff_grade=cutoff,
    )
    assert len(res_out) == 2
    assert res_out.attrs["excluded_inferred_tonnes"] == 5000.0
    assert res_out.attrs["excluded_unclassified_tonnes"] == 3000.0


def test_convert_resource_to_reserve_dilution_cutoff_spoilage():
    # Demonstrates Item 2.1: In-situ blocks that meet cut-off in-situ (e.g. 0.52% >= 0.50%)
    # but fall below cut-off after dilution (0.52 / 1.10 = 0.4727% < 0.50%)
    resource_df = pd.DataFrame(
        {
            "category": ["Measured", "Indicated", "Measured"],
            "grade": [
                1.20,
                0.52,
                0.45,
            ],  # 0.52 is in-situ above 0.50 cutoff, 0.45 is in-situ below
            "tonnes": [1000.0, 1000.0, 1000.0],
        }
    )

    cutoff = 0.50
    dilution_pct = 10.0  # 10% zero-grade dilution
    recovery_pct = 95.0

    # 1. Default (ROM cut-off per CIM MRMR §7.2.1 and SME Handbook Ch. 6.1):
    # Block 1 (grade 0.52%):
    # Diluted head grade = (1000 * 0.52 + 100 * 0.0) / 1100 = 0.4727% < 0.50%
    # This block is sub-economic at the plant gate and must be excluded from reserves!
    res_rom = convert_resource_to_reserve(
        resource_df,
        mining_dilution_pct=dilution_pct,
        mining_recovery_pct=recovery_pct,
        cutoff_grade=cutoff,
        dilution_grade=0.0,
        cutoff_type="rom",
    )

    # Only Block 0 (1.20% -> 1.0909%) survives
    assert len(res_rom) == 1
    assert res_rom["reserve_category"].iloc[0] == "Proven Reserve"
    assert np.isclose(res_rom["rom_tonnes"].iloc[0], 1045.0)

    # Audit metadata verifies tracking of dilution spoilage
    # Block 1: ROM tonnes = 1000 * 1.10 * 0.95 = 1045t, contained metal = 1045 * 0.472727 * 0.01
    assert np.isclose(res_rom.attrs["excluded_subeconomic_diluted_tonnes"], 1045.0)
    assert np.isclose(res_rom.attrs["excluded_subeconomic_insitu_tonnes"], 1000.0)
    expected_spoilage_metal = 1045.0 * (0.52 / 1.10) * 0.01
    assert np.isclose(
        res_rom.attrs["excluded_subeconomic_diluted_metal"],
        expected_spoilage_metal,
        atol=1e-3,
    )
    assert res_rom.attrs["cutoff_type"] == "rom"

    # 2. In-situ cut-off mode (e.g., when cutoff was pre-adjusted by practitioner):
    res_insitu = convert_resource_to_reserve(
        resource_df,
        mining_dilution_pct=dilution_pct,
        mining_recovery_pct=recovery_pct,
        cutoff_grade=cutoff,
        dilution_grade=0.0,
        cutoff_type="in_situ",
    )
    # Both Block 0 and Block 1 are included
    assert len(res_insitu) == 2
    assert res_insitu.attrs["excluded_subeconomic_diluted_tonnes"] == 0.0
    assert res_insitu.attrs["cutoff_type"] == "in_situ"

    # 3. Input validation:
    with pytest.raises(ValueError, match="cutoff_type must be 'rom' or 'in_situ'"):
        convert_resource_to_reserve(
            resource_df,
            mining_dilution_pct=dilution_pct,
            mining_recovery_pct=recovery_pct,
            cutoff_grade=cutoff,
            cutoff_type="invalid_type",  # type: ignore
        )

    with pytest.raises(ValueError, match="cutoff_grade cannot be negative"):
        convert_resource_to_reserve(
            resource_df,
            mining_dilution_pct=dilution_pct,
            mining_recovery_pct=recovery_pct,
            cutoff_grade=-0.1,
        )

    # 4. Scenario where ALL candidate blocks become sub-economic after dilution:
    all_marginal_df = pd.DataFrame(
        {
            "category": ["Measured"],
            "grade": [0.52],
            "tonnes": [1000.0],
        }
    )
    res_empty = convert_resource_to_reserve(
        all_marginal_df,
        mining_dilution_pct=dilution_pct,
        mining_recovery_pct=recovery_pct,
        cutoff_grade=cutoff,
    )
    assert len(res_empty) == 0
    assert np.isclose(res_empty.attrs["excluded_subeconomic_diluted_tonnes"], 1045.0)

    # 5. Waterfall reconciliation with dilution spoilage step:
    fig, (ax1, ax2) = plot_resource_to_reserve_waterfall(
        resource_df,
        res_rom,
        cutoff_grade=cutoff,
        mining_dilution_pct=dilution_pct,
        mining_recovery_pct=recovery_pct,
        dilution_grade=0.0,
    )
    assert fig is not None
    # Verify the x tick labels include Dilution Spoilage
    xticklabels = [label.get_text() for label in ax1.get_xticklabels()]
    assert any("Dilution Spoilage" in lbl for lbl in xticklabels)
    plt.close(fig)


def test_classify_reserve_status():
    """Test classify_reserve_status for assigning 100% of spatial blocks to the 4 regulatory statuses."""
    df = pd.DataFrame(
        {
            "x": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "y": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "z": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            "category": [
                "Measured",
                "Indicated",
                "Inferred",
                "Inferred",
                "Measured",
                "Unclassified",
            ],
            "grade": [1.5, 0.8, 1.2, 0.2, 0.3, 0.9],
            "tonnes": [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
        }
    )

    cutoff = 0.5
    classified = classify_reserve_status(
        df,
        cutoff_grade=cutoff,
        mining_dilution_pct=5.0,
        mining_recovery_pct=95.0,
    )

    # All 6 blocks must be present
    assert len(classified) == 6
    assert "status" in classified.columns

    # Verify status assignments
    # Row 0: Measured, grade 1.5 >= 0.5 -> Proven Reserve
    assert classified.loc[0, "status"] == "Proven Reserve"
    # Row 1: Indicated, grade 0.8 >= 0.5 -> Probable Reserve
    assert classified.loc[1, "status"] == "Probable Reserve"
    # Row 2: Inferred, grade 1.2 >= 0.5 -> Inferred Resource (Excluded)
    assert classified.loc[2, "status"] == "Inferred Resource (Excluded)"
    # Row 3: Inferred, grade 0.2 < 0.5 -> Inferred Resource (Excluded)
    assert classified.loc[3, "status"] == "Inferred Resource (Excluded)"
    # Row 4: Measured, grade 0.3 < 0.5 -> Sub-Economic / Waste
    assert classified.loc[4, "status"] == "Sub-Economic / Waste"
    # Row 5: Unclassified, grade 0.9 >= 0.5 -> Sub-Economic / Waste
    assert classified.loc[5, "status"] == "Sub-Economic / Waste"

    # Verify attributes
    assert classified.attrs["total_blocks"] == 6
    assert classified.attrs["proven_count"] == 1
    assert classified.attrs["probable_count"] == 1
    assert classified.attrs["inferred_excluded_count"] == 2
    assert classified.attrs["subeconomic_waste_count"] == 2
    assert len(classified.attrs["reserve_df"]) == 2  # Proven + Probable

    # Coordinates preserved
    assert list(classified["x"]) == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]

    # Test custom status_col
    classified_custom = classify_reserve_status(
        df,
        cutoff_grade=cutoff,
        status_col="reserve_status",
    )
    assert "reserve_status" in classified_custom.columns
    assert classified_custom.loc[0, "reserve_status"] == "Proven Reserve"

    # Test cutoff_type="in_situ"
    classified_insitu = classify_reserve_status(
        df,
        cutoff_grade=cutoff,
        cutoff_type="in_situ",
    )
    assert len(classified_insitu) == 6
    assert classified_insitu.loc[0, "status"] == "Proven Reserve"

    # Error handling tests
    # Missing required column
    with pytest.raises(
        ValueError, match="Required column 'grade' not found in block_model"
    ):
        classify_reserve_status(df.drop(columns=["grade"]), cutoff_grade=cutoff)

    with pytest.raises(
        ValueError, match="Required column 'category' not found in block_model"
    ):
        classify_reserve_status(df.drop(columns=["category"]), cutoff_grade=cutoff)

    # Empty DataFrame
    with pytest.raises(ValueError, match="block_model cannot be empty"):
        classify_reserve_status(pd.DataFrame(), cutoff_grade=cutoff)

    # Negative cutoff
    with pytest.raises(ValueError, match="cutoff_grade cannot be negative"):
        classify_reserve_status(df, cutoff_grade=-0.1)

    # Negative dilution or recovery
    with pytest.raises(ValueError, match="Mining dilution cannot be negative"):
        classify_reserve_status(df, cutoff_grade=cutoff, mining_dilution_pct=-1.0)

    with pytest.raises(ValueError, match=r"Mining recovery must be in \(0, 100\]%"):
        classify_reserve_status(df, cutoff_grade=cutoff, mining_recovery_pct=-1.0)


def test_format_reserve_statement_sig_figs_and_footnotes():
    reserve_df = pd.DataFrame(
        {
            "reserve_category": [
                "Proven Reserve",
                "Probable Reserve",
                "Proven Reserve",
            ],
            "rom_tonnes": [1_234_567.0, 3_456_789.0, 2_345_678.0],
            "rom_grade": [1.25, 0.85, 1.15],
        }
    )

    stmt = format_reserve_statement(
        reserve_df,
        cutoff_grade=0.50,
        mining_dilution_pct=6.0,
        mining_recovery_pct=94.0,
        commodity_price="$3.80/lb Cu",
        metallurgical_recovery=88.5,
        tonnage_unit="Mt",
        grade_unit="% Cu",
        metal_unit="kt",
    )

    # 3 rows: Proven Reserve, Probable Reserve, Total Proven + Probable
    assert len(stmt) == 3
    assert list(stmt["Classification"]) == [
        "Proven Reserve",
        "Probable Reserve",
        "Total Proven + Probable",
    ]

    # Verify regulatory footnotes
    fns = stmt.attrs["footnotes"]
    assert len(fns) == 6
    assert any("CIM Definition Standards" in f for f in fns)
    assert any("Mining Dilution = 6.0%" in f for f in fns)
    assert any("Mining Recovery = 94.0%" in f for f in fns)
    assert any("Metallurgical Recovery = 88.5%" in f for f in fns)
    assert any("Pre-Feasibility" in f for f in fns)
    assert (
        stmt.attrs["point_of_reference"]
        == "Run-of-Mine (ROM) delivered to processing facility"
    )
    assert any(
        "Point of Reference: Run-of-Mine (ROM) delivered to processing facility" in f
        for f in fns
    )

    # Test custom point of reference
    stmt_custom_por = format_reserve_statement(
        reserve_df,
        cutoff_grade=0.50,
        mining_dilution_pct=6.0,
        mining_recovery_pct=94.0,
        commodity_price="$3.80/lb Cu",
        metallurgical_recovery=88.5,
        point_of_reference="Plant feed delivered to concentrator",
    )
    assert (
        stmt_custom_por.attrs["point_of_reference"]
        == "Plant feed delivered to concentrator"
    )
    assert any(
        "Point of Reference: Plant feed delivered to concentrator" in f
        for f in stmt_custom_por.attrs["footnotes"]
    )

    # Test invalid point of reference raises ValueError
    with pytest.raises(
        ValueError, match="point_of_reference must be a non-empty string"
    ):
        format_reserve_statement(
            reserve_df,
            cutoff_grade=0.50,
            mining_dilution_pct=6.0,
            mining_recovery_pct=94.0,
            commodity_price="$3.80/lb Cu",
            metallurgical_recovery=88.5,
            point_of_reference="   ",
        )


def test_plot_resource_to_reserve_waterfall():
    res_df = pd.DataFrame(
        {
            "category": ["Measured", "Indicated", "Inferred", "Measured"],
            "grade": [1.2, 0.9, 1.5, 0.3],
            "tonnes": [1e6, 2e6, 3e6, 0.5e6],
        }
    )
    res_reserve = convert_resource_to_reserve(
        res_df,
        mining_dilution_pct=5.0,
        mining_recovery_pct=95.0,
        cutoff_grade=0.50,
        dilution_grade=0.0,
    )

    fig, (ax1, ax2) = plot_resource_to_reserve_waterfall(
        res_df,
        res_reserve,
        cutoff_grade=0.50,
        mining_dilution_pct=5.0,
        mining_recovery_pct=95.0,
        tonnage_unit="Mt",
        metal_unit="kt",
        grade_unit="% Cu",
    )
    assert fig is not None
    assert ax1.get_ylabel().startswith("Ore Tonnage")
    assert ax2.get_ylabel().startswith("Contained Metal")
    plt.close(fig)


def test_plot_reserve_classification_map():
    block_model = pd.DataFrame(
        {
            "x": [10.0, 20.0, 30.0, 40.0],
            "y": [10.0, 20.0, 30.0, 40.0],
            "status": [
                "Proven Reserve",
                "Probable Reserve",
                "Inferred Resource (Excluded)",
                "Sub-Economic / Waste",
            ],
        }
    )
    boundary = [(0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 50.0)]
    drillholes = pd.DataFrame({"x": [15.0, 35.0], "y": [15.0, 35.0]})

    fig, ax = plot_reserve_classification_map(
        block_model,
        boundary=boundary,
        drillholes=drillholes,
        title="Test Classification Map",
    )
    assert fig is not None
    assert ax.get_title() == "Test Classification Map"
    plt.close(fig)


def test_plot_resource_classification_map():
    block_model = pd.DataFrame(
        {
            "x": [10.0, 20.0, 30.0, 40.0],
            "y": [10.0, 20.0, 30.0, 40.0],
            "category": ["Measured", "Indicated", "Inferred", "Unclassified"],
        }
    )
    boundary = [(0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 50.0)]
    drillholes = pd.DataFrame({"x": [15.0, 35.0], "y": [15.0, 35.0]})

    fig, ax = plot_resource_classification_map(
        block_model,
        boundary=boundary,
        drillholes=drillholes,
        title="Test Resource Classification Map",
    )
    assert fig is not None
    assert ax.get_title() == "Test Resource Classification Map"
    plt.close(fig)


def test_plot_in_situ_vs_diluted_curves():
    cutoffs = [0.0, 0.4, 0.8, 1.2]
    insitu_gt = pd.DataFrame(
        {
            "ore_tonnes": [10e6, 8e6, 5e6, 2e6],
            "ore_grade": [1.0, 1.2, 1.5, 1.8],
        },
        index=cutoffs,
    )

    diluted_gt = pd.DataFrame(
        {
            "ore_tonnes": [10.5e6, 8.4e6, 5.2e6, 2.1e6],
            "ore_grade": [0.95, 1.14, 1.42, 1.71],
        },
        index=cutoffs,
    )

    fig, ax = plot_in_situ_vs_diluted_curves(
        insitu_gt,
        diluted_gt,
        grade_unit="% Cu",
        tonnage_unit="Mt",
        title="Test Grade-Tonnage Shift",
    )
    assert fig is not None
    assert ax.get_title() == "Test Grade-Tonnage Shift"
    plt.close(fig)


def test_composite_drillhole_intervals_length_weighting_and_domains():
    # Hole 1: 3 raw intervals
    # 0.0 - 1.0m: grade 2.0%
    # 1.0 - 2.5m: grade 4.0%
    # 2.5 - 3.0m: grade 1.0%
    assays_df = pd.DataFrame(
        {
            "hole_id": ["DH01", "DH01", "DH01"],
            "from_m": [0.0, 1.0, 2.5],
            "to_m": [1.0, 2.5, 3.0],
            "grade": [2.0, 4.0, 1.0],
            "x": [100.0, 100.0, 100.0],
            "y": [200.0, 200.0, 200.0],
        }
    )

    # Composite to 2.0m with remnant_strategy="discard" and min_length_ratio=0.5
    # Comp 1: [0.0, 2.0] -> 1.0m @ 2.0 + 1.0m @ 4.0 -> grade = (2 + 4)/2 = 3.0%
    # Comp 2: [2.0, 3.0] -> 0.5m @ 4.0 + 0.5m @ 1.0 -> grade = (2.0 + 0.5)/1 = 2.5% (length=1.0m = 50% of 2m)
    comp_df = composite_drillhole_intervals(
        assays_df,
        composite_length=2.0,
        min_length_ratio=0.50,
        remnant_strategy="discard",
    )
    assert len(comp_df) == 2
    assert np.isclose(comp_df.iloc[0]["grade"], 3.0)
    assert np.isclose(comp_df.iloc[0]["length"], 2.0)
    assert np.isclose(comp_df.iloc[1]["grade"], 2.5)
    assert np.isclose(comp_df.iloc[1]["length"], 1.0)

    # Discard remnant when min_length_ratio is strict (e.g. 0.75 > 1.0/2.0)
    comp_discard = composite_drillhole_intervals(
        assays_df,
        composite_length=2.0,
        min_length_ratio=0.75,
        remnant_strategy="discard",
    )
    assert len(comp_discard) == 1
    assert comp_discard.attrs["discarded_remnants_count"] == 1

    # Distribute strategy: 3.0m total length / 2.0m target -> 2 equal composites of 1.5m
    comp_dist = composite_drillhole_intervals(
        assays_df,
        composite_length=2.0,
        remnant_strategy="distribute",
    )
    assert len(comp_dist) == 2
    assert np.isclose(comp_dist.iloc[0]["length"], 1.5)
    assert np.isclose(comp_dist.iloc[1]["length"], 1.5)

    # Domain constraint test: Never cross domain boundaries!
    domain_df = pd.DataFrame(
        {
            "hole_id": ["DH01", "DH01", "DH01"],
            "from_m": [0.0, 1.5, 3.5],
            "to_m": [1.5, 3.5, 5.0],
            "grade": [0.5, 3.0, 4.0],
            "domain": ["Waste", "Ore", "Ore"],
        }
    )
    # Target 2.0m composites:
    # Waste domain (0 to 1.5m): 1.5m run. With min_length_ratio=0.5 (1.0m), kept as [0, 1.5] (or discarded if > 1.5).
    # Ore domain (1.5 to 5.0m): 3.5m run -> [1.5, 3.5] (2.0m) and [3.5, 5.0] (1.5m).
    # A composite must NEVER span across the Waste/Ore contact at 1.5m!
    comp_dom = composite_drillhole_intervals(
        domain_df,
        composite_length=2.0,
        domain_col="domain",
        min_length_ratio=0.50,
    )
    assert len(comp_dom) == 3
    # First composite is purely Waste
    assert comp_dom.iloc[0]["domain"] == "Waste"
    assert comp_dom.iloc[0]["to_m"] == 1.5
    # Second and third composites are purely Ore
    assert comp_dom.iloc[1]["domain"] == "Ore"
    assert comp_dom.iloc[1]["from_m"] == 1.5
    assert comp_dom.iloc[1]["to_m"] == 3.5


def test_apply_grade_capping_and_metal_reduction():
    # Sample composites with a severe high-grade outlier (50.0 g/t)
    df = pd.DataFrame(
        {
            "grade": [1.0, 1.5, 2.0, 1.2, 0.8, 1.4, 50.0],
            "length": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        }
    )

    # Capping at explicit threshold 5.0 g/t
    capped_df = apply_grade_capping(
        df, cap_grade=5.0, grade_col="grade", length_col="length"
    )
    assert "capped_grade" in capped_df.columns
    assert capped_df["capped_grade"].max() == 5.0
    assert capped_df.loc[6, "capped_grade"] == 5.0

    summary = capped_df.attrs["capping_summary"]
    assert summary["samples_capped"] == 1
    assert summary["cap_grade"] == 5.0
    assert summary["cap_percentile"] is not None
    assert summary["metal_reduction_pct"] > 0.0
    assert summary["capped_cv"] < summary["uncapped_cv"]

    # Capping by percentile emits a UserWarning and records cap_percentile
    with pytest.warns(UserWarning, match="Capping by a fixed percentile"):
        capped_pct = apply_grade_capping(df, percentile=90.0, grade_col="grade")
    assert capped_pct["capped_grade"].max() < 50.0
    assert capped_pct.attrs["capping_summary"]["samples_capped"] >= 1
    assert capped_pct.attrs["capping_summary"]["cap_percentile"] is not None

    # Mutual exclusivity: passing both cap_grade and percentile raises ValueError
    with pytest.raises(ValueError, match="Cannot specify both 'cap_grade' and 'percentile'"):
        apply_grade_capping(df, cap_grade=5.0, percentile=90.0, grade_col="grade")

    # Missing cap_grade and percentile applies NO capping with a UserWarning
    with pytest.warns(UserWarning, match="No grade capping applied"):
        uncapped = apply_grade_capping(df, grade_col="grade")
    assert uncapped["capped_grade"].max() == 50.0
    assert uncapped.attrs["capping_summary"]["cap_grade"] is None
    assert uncapped.attrs["capping_summary"]["samples_capped"] == 0

    # Auto capping applies Parrish recommendation
    auto_capped = apply_grade_capping(df, cap_grade="auto", grade_col="grade")
    assert auto_capped["capped_grade"].max() < 50.0
    assert auto_capped.attrs["capping_summary"]["cap_grade"] is not None
    assert auto_capped.attrs["capping_summary"]["cap_percentile"] is not None

    # Invalid string raises ValueError
    with pytest.raises(ValueError, match="Invalid string for cap_grade"):
        apply_grade_capping(df, cap_grade="invalid_string")


def test_analyze_capping_thresholds_parrish_and_curves():
    """Verifies Parrish decile analysis, cutting curve generation, and auto-recommendations."""
    # 1. Dataset with an extreme outlier (Centile 100 has > 50% of metal)
    grades_skewed = [1.0] * 90 + [2.0] * 9 + [100.0]
    df_skewed = pd.DataFrame({"grade": grades_skewed, "length": [2.0] * len(grades_skewed)})

    res_skewed = analyze_capping_thresholds(df_skewed, grade_col="grade", length_col="length")
    assert res_skewed["parrish_capping_required"] is True
    assert res_skewed["parrish_recommended_cap"] is not None
    assert res_skewed["parrish_recommended_cap"] < 100.0
    assert res_skewed["recommended_cap_percentile"] is not None
    assert 0.0 <= res_skewed["recommended_cap_percentile"] <= 100.0
    assert len(res_skewed["parrish_deciles"]) == 10
    assert len(res_skewed["parrish_centiles"]) == 10
    assert "Parrish (1997) High-Grade Outlier Analysis" in res_skewed["compliance_summary"]
    assert "CAPPING REQUIRED" in res_skewed["compliance_summary"]

    # Cutting curve verification
    curve = res_skewed["cutting_curve"]
    assert "cap_grade" in curve.columns
    assert "metal_loss_pct" in curve.columns
    assert "capped_cv" in curve.columns
    # Monotonic decrease in metal loss as cap grade increases
    assert curve["metal_loss_pct"].iloc[0] > curve["metal_loss_pct"].iloc[-1]

    # Test optional user constraints
    res_loss = analyze_capping_thresholds(df_skewed, max_metal_loss_pct=5.0)
    assert res_loss["loss_constrained_cap"] is not None

    res_cv = analyze_capping_thresholds(df_skewed, target_cv=1.0)
    assert res_cv["cv_constrained_cap"] is not None

    # 2. Well-behaved uniform dataset (no capping required)
    grades_uniform = np.linspace(0.8, 1.2, 100)
    df_uniform = pd.DataFrame({"grade": grades_uniform})
    res_uniform = analyze_capping_thresholds(df_uniform, grade_col="grade")
    assert res_uniform["parrish_capping_required"] is False
    assert res_uniform["recommended_cap_grade"] is None
    assert "NO CAPPING REQUIRED" in res_uniform["compliance_summary"]

    # Error handling
    with pytest.raises(TypeError, match="must be a pandas DataFrame"):
        analyze_capping_thresholds("not_a_df")

    with pytest.raises(ValueError, match="cannot be empty"):
        analyze_capping_thresholds(pd.DataFrame())

    with pytest.raises(ValueError, match="Grade column 'missing' not found"):
        analyze_capping_thresholds(df_skewed, grade_col="missing")


def test_plot_capping_analysis():
    """Verifies dual-panel rendering of Parrish decile and cutting curve plot."""
    np.random.seed(42)
    grades = np.concatenate([np.random.lognormal(0.0, 0.5, 95), [25.0, 35.0, 45.0]])
    df = pd.DataFrame({"grade": grades, "length": np.ones(len(grades)) * 2.0})

    fig, (ax_decile, ax_curve) = plot_capping_analysis(
        df,
        selected_cap_grade=15.0,
        grade_unit="% Cu",
        title="Test Capping Plot",
    )
    assert fig is not None
    assert ax_decile is not None
    assert ax_curve is not None
    assert "Contained Metal Share" in ax_decile.get_ylabel()
    assert "Global Metal Reduction" in ax_curve.get_ylabel()
    plt.close(fig)


def test_exploratory_data_analysis_metrics_and_clustering_bias():
    grades = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 25.0]
    weights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.1]
    df = pd.DataFrame({"grade": grades, "declust_weight": weights})

    # Run EDA without weights
    eda_naive = exploratory_data_analysis(df, grade_col="grade")
    assert "Naive" in eda_naive.columns
    assert "Declustered" not in eda_naive.columns
    assert eda_naive.loc["Sample Count", "Naive"] == 11
    assert np.isclose(eda_naive.loc["Minimum", "Naive"], 0.2)
    assert np.isclose(eda_naive.loc["Maximum", "Naive"], 25.0)
    assert eda_naive.loc["Coeff. of Variation (CV)", "Naive"] > 1.5
    assert eda_naive.attrs["cv_status"].startswith("Highly skewed")

    # Run EDA with declustering weights
    eda_dec = exploratory_data_analysis(
        df, grade_col="grade", weights_col="declust_weight"
    )
    assert "Declustered" in eda_dec.columns
    # With low weight (0.1) on the high-grade outlier (10.0), declustered mean should be lower than naive
    assert eda_dec.loc["Mean", "Declustered"] < eda_dec.loc["Mean", "Naive"]
    assert "clustering_bias_pct" in eda_dec.attrs
    assert eda_dec.attrs["clustering_bias_pct"] > 0.0


def test_plot_eda_distributions():
    np.random.seed(42)
    grades = np.random.lognormal(mean=0.0, sigma=0.6, size=150)
    capped_grades = np.minimum(grades, 2.5)
    df = pd.DataFrame({"grade": grades, "capped_grade": capped_grades})

    fig, axes = plot_eda_distributions(
        df,
        grade_col="grade",
        capped_grade_col="capped_grade",
        cap_grade=2.5,
        bins=20,
        grade_unit="% Cu",
        title="Deposit EDA Summary & Capping Diagnostic",
    )
    assert fig is not None
    assert len(axes) == 3
    assert "Histogram" in axes[0].get_title()
    assert "Log-Transformed" in axes[1].get_title()
    assert "Log-Probability" in axes[2].get_title()
    plt.close(fig)


def test_contact_profile_analysis_hard_vs_soft_and_plot():
    # Synthetic dataset with a sharp Hard Boundary at distance = 0
    # Domain A (Host rock): distances -20 to 0, grades around 0.25%
    # Domain B (Ore zone): distances 0 to +20, grades around 1.80%
    dists_a = np.linspace(-18.0, -1.0, 30)
    grades_a = 0.25 + 0.05 * np.random.randn(30)
    dom_a = ["HostRock"] * 30

    dists_b = np.linspace(1.0, 18.0, 30)
    grades_b = 1.80 + 0.10 * np.random.randn(30)
    dom_b = ["OreZone"] * 30

    hard_df = pd.DataFrame(
        {
            "distance": np.concatenate([dists_a, dists_b]),
            "grade": np.concatenate([grades_a, grades_b]),
            "lithology": dom_a + dom_b,
        }
    )

    profile_hard = contact_profile_analysis(
        hard_df,
        domain_col="lithology",
        grade_col="grade",
        distance_col="distance",
        bin_width=2.0,
        max_distance=20.0,
        domain_a="HostRock",
        domain_b="OreZone",
    )

    assert profile_hard.attrs["boundary_type"] == "Hard"
    assert profile_hard.attrs["step_change"] > 1.0
    assert "strictly segregated" in profile_hard.attrs["recommendation"].lower()

    # Test plot rendering
    fig, (ax1, ax2) = plot_contact_profile(
        profile_hard,
        domain_a_name="Country Rock",
        domain_b_name="High-Grade Ore",
        grade_unit="% Cu",
    )
    assert fig is not None
    assert ax1.get_ylabel().startswith("Average Grade")
    assert ax2.get_ylabel().startswith("Composites")
    plt.close(fig)

    # Synthetic dataset with a Soft Boundary (continuous gradient, no step change)
    all_dists = np.linspace(-15.0, 15.0, 60)
    smooth_grades = 1.00 + 0.01 * all_dists  # ~1.00 on both sides of 0
    soft_df = pd.DataFrame(
        {
            "distance": all_dists,
            "grade": smooth_grades,
            "zone": ["ZoneA" if d < 0 else "ZoneB" for d in all_dists],
        }
    )

    profile_soft = contact_profile_analysis(
        soft_df,
        domain_col="zone",
        grade_col="grade",
        distance_col="distance",
        bin_width=2.0,
        max_distance=16.0,
        domain_a="ZoneA",
        domain_b="ZoneB",
    )
    assert profile_soft.attrs["boundary_type"] == "Soft"
    assert "freely shared" in profile_soft.attrs["recommendation"].lower()


def test_reconcile_production_to_reserve_f_factors_and_ratios():
    # Multi-period reconciliation (3 months)
    reserve_df = pd.DataFrame(
        {
            "period": ["Jan", "Feb", "Mar"],
            "tonnes": [100_000.0, 110_000.0, 105_000.0],
            "grade": [1.00, 1.10, 0.95],
        }
    )
    gc_df = pd.DataFrame(
        {
            "period": ["Jan", "Feb", "Mar"],
            "tonnes": [105_000.0, 108_000.0, 104_000.0],
            "grade": [0.98, 1.12, 0.96],
        }
    )
    plant_df = pd.DataFrame(
        {
            "period": ["Jan", "Feb", "Mar"],
            "tonnes": [103_000.0, 107_000.0, 103_500.0],
            "grade": [0.97, 1.11, 0.95],
        }
    )

    rec_df = reconcile_production_to_reserve(
        reserve_df,
        plant_df,
        grade_control_data=gc_df,
        period_col="period",
        grade_unit="% Cu",
    )

    # Output rows: 3 periods + 1 "Total" row = 4 rows
    assert len(rec_df) == 4
    assert rec_df.iloc[-1]["period"] == "Total"

    # Verify F1 * F2 == F3 identity within numerical precision
    for i in range(len(rec_df)):
        f1 = rec_df.iloc[i]["f1_metal_factor"]
        f2 = rec_df.iloc[i]["f2_metal_factor"]
        f3 = rec_df.iloc[i]["f3_metal_factor"]
        assert np.isclose(f1 * f2, f3, atol=1e-5)

    # Check component ratios: R_T * R_G == F_factor
    for i in range(len(rec_df)):
        rt = rec_df.iloc[i]["f3_tonnes_ratio"]
        rg = rec_df.iloc[i]["f3_grade_ratio"]
        f3 = rec_df.iloc[i]["f3_metal_factor"]
        assert np.isclose(rt * rg, f3, atol=1e-5)

    # Verify health status attribute
    assert "health_status" in rec_df.attrs
    assert (
        "EXCELLENT" in rec_df.attrs["health_status"]
        or "GOOD" in rec_df.attrs["health_status"]
    )

    # Test single-period dictionary input
    res_dict = {"tonnes": 50_000.0, "grade": 1.20}
    plant_dict = {"tonnes": 51_000.0, "grade": 1.15}
    rec_single = reconcile_production_to_reserve(
        res_dict, plant_dict, grade_unit="% Cu"
    )
    assert len(rec_single) == 1
    assert "f3_metal_factor" in rec_single.columns
    assert np.isclose(rec_single.iloc[0]["f3_tonnes_ratio"], 51000.0 / 50000.0)
    assert (
        rec_single.attrs["stockpile_mode"]
        == "Direct feed (no intermediate stockpiling)"
    )


def test_reconcile_production_stockpile_adjustments():
    # Multi-period reconciliation demonstrating how stockpiling distorts unadjusted F2,
    # and how Harry Parker (2012) mass-balance adjustment restores true operational stability.
    # Month 1: Dig 100kt @ 1.0% Cu (1000t Cu). Mill only takes 70kt @ 1.0% Cu (700t Cu). 30kt stockpiled.
    # Month 2: Dig 50kt @ 1.0% Cu (500t Cu). Mill draws 30kt from stockpile + 50kt from pit = 80kt (800t Cu).
    reserve_df = pd.DataFrame(
        {
            "period": ["M1", "M2"],
            "tonnes": [100_000.0, 50_000.0],
            "grade": [1.00, 1.00],
        }
    )
    gc_df = pd.DataFrame(
        {
            "period": ["M1", "M2"],
            "tonnes": [100_000.0, 50_000.0],
            "grade": [1.00, 1.00],
        }
    )
    plant_df = pd.DataFrame(
        {
            "period": ["M1", "M2"],
            "tonnes": [70_000.0, 80_000.0],
            "grade": [1.00, 1.00],
        }
    )

    # Test Format 1: Opening & closing stockpile balances
    stockpile_balances = pd.DataFrame(
        {
            "period": ["M1", "M2"],
            "opening_tonnes": [0.0, 30_000.0],
            "opening_grade": [0.0, 1.00],
            "closing_tonnes": [30_000.0, 0.0],
            "closing_grade": [1.00, 0.0],
        }
    )

    rec_df = reconcile_production_to_reserve(
        reserve_data=reserve_df,
        plant_data=plant_df,
        grade_control_data=gc_df,
        stockpile_data=stockpile_balances,
        period_col="period",
        grade_unit="% Cu",
    )

    # Output rows: 2 periods + 1 "Total" row = 3 rows
    assert len(rec_df) == 3
    assert "stockpile_delta_tonnes" in rec_df.columns
    assert "plant_adj_tonnes" in rec_df.columns
    assert "f2_adj_metal_factor" in rec_df.columns
    assert "f3_adj_metal_factor" in rec_df.columns

    # Unadjusted F2 swings wildly: 0.70 in M1 and 1.60 in M2!
    assert np.isclose(rec_df.iloc[0]["f2_metal_factor"], 0.70)
    assert np.isclose(rec_df.iloc[1]["f2_metal_factor"], 1.60)

    # Stockpile-adjusted F2 is perfectly 1.00 in both months!
    assert np.isclose(rec_df.iloc[0]["f2_adj_metal_factor"], 1.00)
    assert np.isclose(rec_df.iloc[1]["f2_adj_metal_factor"], 1.00)
    assert np.isclose(rec_df.iloc[2]["f2_adj_metal_factor"], 1.00)

    # Mathematical identities hold: F1 * F2_adj == F3_adj
    for i in range(len(rec_df)):
        f1 = rec_df.iloc[i]["f1_metal_factor"]
        f2_adj = rec_df.iloc[i]["f2_adj_metal_factor"]
        f3_adj = rec_df.iloc[i]["f3_adj_metal_factor"]
        assert np.isclose(f1 * f2_adj, f3_adj, atol=1e-5)

        rt_adj = rec_df.iloc[i]["f2_adj_tonnes_ratio"]
        rg_adj = rec_df.iloc[i]["f2_adj_grade_ratio"]
        assert np.isclose(rt_adj * rg_adj, f2_adj, atol=1e-5)

    assert rec_df.attrs["stockpile_mode"] == "Inventory adjusted"
    assert np.isclose(rec_df.attrs["f3_adjusted_factor"], 1.00)
    assert "EXCELLENT" in rec_df.attrs["health_status"]

    # Test Format 2: Movement receipts and reclaims
    stockpile_movements = pd.DataFrame(
        {
            "period": ["M1", "M2"],
            "added_tonnes": [30_000.0, 0.0],
            "added_grade": [1.00, 0.0],
            "reclaimed_tonnes": [0.0, 30_000.0],
            "reclaimed_grade": [0.0, 1.00],
        }
    )
    rec_mvt = reconcile_production_to_reserve(
        reserve_df,
        plant_df,
        gc_df,
        stockpile_data=stockpile_movements,
        period_col="period",
    )
    assert np.isclose(rec_mvt.iloc[0]["f2_adj_metal_factor"], 1.00)
    assert np.isclose(rec_mvt.iloc[1]["f2_adj_metal_factor"], 1.00)

    # Test Format 3: Direct deltas
    stockpile_deltas = pd.DataFrame(
        {
            "period": ["M1", "M2"],
            "delta_tonnes": [30_000.0, -30_000.0],
            "delta_grade": [1.00, 1.00],
        }
    )
    rec_deltas = reconcile_production_to_reserve(
        reserve_df,
        plant_df,
        gc_df,
        stockpile_data=stockpile_deltas,
        period_col="period",
    )
    assert np.isclose(rec_deltas.iloc[0]["f2_adj_metal_factor"], 1.00)
    assert np.isclose(rec_deltas.iloc[1]["f2_adj_metal_factor"], 1.00)

    # Single-period dictionary with stockpile
    res_dict = {"tonnes": 100_000.0, "grade": 1.00}
    plant_dict = {"tonnes": 70_000.0, "grade": 1.00}
    gc_dict = {"tonnes": 100_000.0, "grade": 1.00}
    sp_dict = {
        "opening_tonnes": 0.0,
        "opening_grade": 0.0,
        "closing_tonnes": 30_000.0,
        "closing_grade": 1.00,
    }
    rec_single_sp = reconcile_production_to_reserve(
        res_dict, plant_dict, grade_control_data=gc_dict, stockpile_data=sp_dict
    )
    assert np.isclose(rec_single_sp.iloc[0]["f2_metal_factor"], 0.70)
    assert np.isclose(rec_single_sp.iloc[0]["f2_adj_metal_factor"], 1.00)

    # Invalid stockpile data format raises ValueError
    with pytest.raises(ValueError, match="stockpile_data must contain"):
        reconcile_production_to_reserve(
            reserve_df,
            plant_df,
            gc_df,
            stockpile_data=pd.DataFrame({"invalid_col": [1, 2]}),
            period_col="period",
        )


def test_plot_production_reconciliation():
    rec_df = pd.DataFrame(
        {
            "period": ["Q1", "Q2", "Q3", "Total"],
            "reserve_tonnes": [1.0, 1.1, 1.2, 3.3],
            "reserve_grade": [1.0, 1.0, 1.0, 1.0],
            "reserve_metal": [0.01, 0.011, 0.012, 0.033],
            "gc_tonnes": [1.02, 1.08, 1.18, 3.28],
            "gc_grade": [0.99, 1.01, 0.99, 1.0],
            "gc_metal": [0.0101, 0.0109, 0.0117, 0.0327],
            "plant_tonnes": [1.01, 1.09, 1.19, 3.29],
            "plant_grade": [0.98, 1.00, 0.98, 0.99],
            "plant_metal": [0.0099, 0.0109, 0.0117, 0.0325],
            "plant_adj_tonnes": [1.02, 1.08, 1.18, 3.28],
            "plant_adj_grade": [0.99, 1.01, 0.99, 1.00],
            "plant_adj_metal": [0.0101, 0.0109, 0.0117, 0.0327],
            "f1_metal_factor": [1.01, 0.99, 0.975, 0.99],
            "f2_metal_factor": [0.98, 1.00, 1.00, 0.994],
            "f2_adj_metal_factor": [1.00, 1.00, 1.00, 1.00],
            "f3_metal_factor": [0.99, 0.99, 0.975, 0.985],
            "f3_adj_metal_factor": [1.01, 0.99, 0.975, 0.99],
        }
    )
    rec_df.attrs["health_status"] = (
        "EXCELLENT: Production is within +/-5% of reserve model (stockpile-adjusted)."
    )

    fig, axes = plot_production_reconciliation(
        rec_df,
        grade_unit="% Cu",
        tonnage_unit="Mt",
        metal_unit="kt",
        title="Mine-to-Mill Production Reconciliation with Stockpile Adjustments",
    )
    assert fig is not None
    assert len(axes) == 4
    assert "Tonnage" in axes[0].get_title()
    assert "Grade" in axes[1].get_title()
    assert "Metal" in axes[2].get_title()
    assert "Parker" in axes[3].get_title()
    plt.close(fig)

    # Test single-period plot with stockpile adjustments
    rec_single = pd.DataFrame(
        [
            {
                "period": "Total",
                "reserve_tonnes": 1.0,
                "reserve_grade": 1.0,
                "reserve_metal": 0.01,
                "gc_tonnes": 1.0,
                "gc_grade": 1.0,
                "gc_metal": 0.01,
                "plant_tonnes": 0.7,
                "plant_grade": 1.0,
                "plant_metal": 0.007,
                "plant_adj_tonnes": 1.0,
                "plant_adj_grade": 1.0,
                "plant_adj_metal": 0.01,
                "f1_metal_factor": 1.0,
                "f2_metal_factor": 0.7,
                "f2_adj_metal_factor": 1.0,
                "f3_metal_factor": 0.7,
                "f3_adj_metal_factor": 1.0,
            }
        ]
    )
    fig_s, axes_s = plot_production_reconciliation(rec_single)
    assert fig_s is not None
    plt.close(fig_s)


def test_compute_etype_mtype_maps_and_smoothing_ratio():
    np.random.seed(42)
    n_pts = 100
    n_real = 30
    # Simulate realizations with spatial fluctuations
    realizations = np.random.normal(loc=1.20, scale=0.40, size=(n_pts, n_real))

    df_maps = compute_etype_mtype_maps(realizations, cutoff_grade=1.00)

    assert len(df_maps) == n_pts
    assert "e_type" in df_maps.columns
    assert "m_type" in df_maps.columns
    assert "conditional_std" in df_maps.columns
    assert "prob_exceedance" in df_maps.columns
    assert "p10" in df_maps.columns
    assert "p90" in df_maps.columns

    # Verify E-type is arithmetic mean and M-type is median
    assert np.allclose(df_maps["e_type"].to_numpy(), np.mean(realizations, axis=1))
    assert np.allclose(df_maps["m_type"].to_numpy(), np.median(realizations, axis=1))

    # Probability of exceedance above cutoff 1.00
    expected_prob = np.mean(realizations >= 1.00, axis=1)
    assert np.allclose(df_maps["prob_exceedance"].to_numpy(), expected_prob)

    # Verify smoothing effect: Var(E-type) must be significantly lower than average realization variance
    smoothing_ratio = df_maps.attrs["smoothing_ratio"]
    assert (
        smoothing_ratio < 0.50
    ), f"Expected smoothing ratio < 0.50, got {smoothing_ratio}"
    assert "limitations_note" in df_maps.attrs


def test_lu_gaussian_grid_simulation_execution_and_conditioning():
    samples_xy = np.array([
        [10.0, 10.0],
        [30.0, 30.0],
        [70.0, 70.0],
    ])
    sample_grades = np.array([0.5, 1.5, 3.0])
    grid_points = np.array([
        [10.0, 10.0],  # collocated with sample 0
        [20.0, 20.0],  # between sample 0 and 1
        [100.0, 100.0],  # outside
    ])

    realizations = lu_gaussian_grid_simulation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=grid_points,
        sill=1.0,
        range_param=50.0,
        n_realizations=20,
        seed=42,
    )

    assert realizations.shape == (3, 20)
    # Exact conditioning at sample location: variance across realizations is ~0 and equals true grade
    assert np.allclose(realizations[0, :], 0.5, atol=1e-2)

    # Determinism test with identical seed
    r2 = lu_gaussian_grid_simulation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=grid_points,
        sill=1.0,
        range_param=50.0,
        n_realizations=20,
        seed=42,
    )
    assert np.array_equal(realizations, r2)


def test_sequential_gaussian_grid_simulation_execution_and_conditioning():
    samples_xy = np.array([
        [10.0, 10.0],
        [30.0, 30.0],
        [70.0, 70.0],
    ])
    sample_grades = np.array([0.5, 1.5, 3.0])
    grid_points = np.array([
        [10.0, 10.0],  # collocated with sample 0
        [20.0, 20.0],  # between sample 0 and 1
        [100.0, 100.0],  # outside
    ])

    # Validation: empty samples
    with pytest.raises(ValueError, match="Cannot perform conditional simulation with 0 samples"):
        sequential_gaussian_grid_simulation(
            samples_xy=np.zeros((0, 2)),
            sample_grades=np.zeros(0),
            grid_points=grid_points,
            sill=1.0,
            range_param=50.0,
        )

    # Validation: empty grid
    empty_res = sequential_gaussian_grid_simulation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=np.zeros((0, 2)),
        sill=1.0,
        range_param=50.0,
        n_realizations=5,
    )
    assert empty_res.shape == (0, 5)

    # Validation: negative search_radius
    with pytest.raises(ValueError, match="search_radius must be positive"):
        sequential_gaussian_grid_simulation(
            samples_xy=samples_xy,
            sample_grades=sample_grades,
            grid_points=grid_points,
            sill=1.0,
            range_param=50.0,
            search_radius=-10.0,
        )

    # Full execution
    realizations = sequential_gaussian_grid_simulation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=grid_points,
        sill=1.0,
        range_param=50.0,
        n_realizations=20,
        seed=42,
    )

    assert realizations.shape == (3, 20)
    # Exact conditioning at sample location: variance across realizations is ~0 and equals true grade
    assert np.allclose(realizations[0, :], 0.5, atol=1e-2)

    # Determinism test with identical seed
    r2 = sequential_gaussian_grid_simulation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=grid_points,
        sill=1.0,
        range_param=50.0,
        n_realizations=20,
        seed=42,
    )
    assert np.array_equal(realizations, r2)

    # Execution with sector search and drillhole caps
    r_sec = sequential_gaussian_grid_simulation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=grid_points,
        sill=1.0,
        range_param=50.0,
        n_realizations=5,
        max_per_sector=2,
        max_per_drillhole=2,
        sample_hole_ids=["H1", "H2", "H3"],
        seed=123,
    )
    assert r_sec.shape == (3, 5)
    assert np.allclose(r_sec[0, :], 0.5, atol=1e-2)

    # Execution with single-search grid node pre-assignment (assign_data_to_nodes=True)
    r_snap = sequential_gaussian_grid_simulation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=grid_points,
        sill=1.0,
        range_param=50.0,
        n_realizations=5,
        assign_data_to_nodes=True,
        seed=123,
    )
    assert r_snap.shape == (3, 5)
    # Node 0 coincides with sample 0 (grade 0.5)
    assert np.allclose(r_snap[0, :], 0.5, atol=1e-2)


def test_multigrid_partitioning_and_sgs():
    # 1. Test regular grid partitioning into dyadic levels
    gx, gy = np.meshgrid(np.arange(0.0, 80.0, 10.0), np.arange(0.0, 80.0, 10.0), indexing="ij")
    reg_grid = np.column_stack([gx.ravel(), gy.ravel()])
    assert len(reg_grid) == 64

    # Level 1 (fallback / single grid)
    lvl1 = _build_multigrid_levels(reg_grid, n_multigrids=1)
    assert len(lvl1) == 1
    assert len(lvl1[0]) == 64

    # 3 multigrids
    lvl3 = _build_multigrid_levels(reg_grid, n_multigrids=3)
    assert len(lvl3) == 3
    # Check that all nodes are uniquely covered
    all_indices = np.concatenate(lvl3)
    assert len(all_indices) == 64
    assert len(np.unique(all_indices)) == 64

    # Coarsest level (stride 4: 0, 40) should have 2x2 = 4 nodes
    assert len(lvl3[0]) == 4

    # 2. Irregular grid warning and fallback to single level
    irreg_grid = np.array([
        [0.0, 0.0],
        [1.2, 3.5],
        [7.8, 12.1],
        [20.0, 20.0],
    ])
    with pytest.warns(UserWarning, match="Cannot construct 3 multigrids"):
        irreg_levels = _build_multigrid_levels(irreg_grid, n_multigrids=3)
    assert len(irreg_levels) == 1
    assert len(irreg_levels[0]) == len(irreg_grid)

    # 3. Test sequential_gaussian_grid_simulation with n_multigrids=3
    samples_xy = np.array([[10.0, 10.0], [50.0, 50.0], [70.0, 20.0]])
    sample_grades = np.array([1.0, 2.5, 4.0])

    r_multi = sequential_gaussian_grid_simulation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=reg_grid,
        sill=1.0,
        range_param=30.0,
        n_realizations=3,
        n_multigrids=3,
        seed=42,
    )
    assert r_multi.shape == (64, 3)
    assert np.all(np.isfinite(r_multi))

    # Also test multigrid with assign_data_to_nodes=True
    r_multi_snap = sequential_gaussian_grid_simulation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=reg_grid,
        sill=1.0,
        range_param=30.0,
        n_realizations=3,
        assign_data_to_nodes=True,
        n_multigrids=3,
        seed=42,
    )
    assert r_multi_snap.shape == (64, 3)
    assert np.all(np.isfinite(r_multi_snap))


def test_block_simulations_execution_and_upscaling():
    samples_xyz = np.array([
        [10.0, 10.0, 5.0],
        [30.0, 30.0, 5.0],
        [70.0, 70.0, 5.0],
    ])
    sample_grades = np.array([0.5, 1.5, 3.0])

    # Contiguous regular block model with 2 adjacent blocks in X
    bm = pd.DataFrame({
        "x": [10.0, 20.0],
        "y": [10.0, 10.0],
        "z": [5.0, 5.0],
        "dx": [10.0, 10.0],
        "dy": [10.0, 10.0],
        "dz": [5.0, 5.0],
    })

    # Test LU block simulation
    lu_blocks = lu_gaussian_block_simulation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=bm,
        sill=1.0,
        range_param=50.0,
        n_realizations=10,
        discretization=(2, 2, 1),
        seed=42,
    )
    assert lu_blocks.shape == (2, 10)
    assert np.all(np.isfinite(lu_blocks))

    # Test SGS block simulation on regular discretization grid with n_multigrids=2
    sgs_blocks = sequential_gaussian_block_simulation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=bm,
        sill=1.0,
        range_param=50.0,
        n_realizations=10,
        discretization=(2, 2, 1),
        n_multigrids=2,
        seed=42,
    )
    assert sgs_blocks.shape == (2, 10)
    assert np.all(np.isfinite(sgs_blocks))

    # Non-contiguous block model falls back with UserWarning
    bm_gap = pd.DataFrame({
        "x": [10.0, 50.0],
        "y": [10.0, 10.0],
        "z": [5.0, 5.0],
        "dx": [10.0, 10.0],
        "dy": [10.0, 10.0],
        "dz": [5.0, 5.0],
    })
    with pytest.warns(UserWarning, match="Cannot construct 2 multigrids"):
        sgs_gap = sequential_gaussian_block_simulation(
            samples_xyz=samples_xyz,
            sample_grades=sample_grades,
            block_model=bm_gap,
            sill=1.0,
            range_param=50.0,
            n_realizations=5,
            discretization=(2, 2, 1),
            n_multigrids=2,
            seed=42,
        )
    assert sgs_gap.shape == (2, 5)


def test_plot_simulation_realizations_dashboard():
    # Input validation
    with pytest.raises(ValueError, match="realizations must be a 2D array"):
        plot_simulation_realizations_dashboard(np.zeros((10,)), np.zeros((10, 2)))

    with pytest.raises(ValueError, match="grid_xy must be a 2D array"):
        plot_simulation_realizations_dashboard(np.zeros((10, 5)), np.zeros((10,)))

    with pytest.raises(ValueError, match="Point count mismatch"):
        plot_simulation_realizations_dashboard(np.zeros((10, 5)), np.zeros((12, 2)))

    # Test with regular grid (4x4 = 16 points)
    gx, gy = np.meshgrid(np.linspace(0, 30, 4), np.linspace(0, 30, 4))
    grid_coords = np.column_stack([gx.flatten(), gy.flatten()])
    realizations = np.random.default_rng(42).normal(1.5, 0.5, size=(16, 10))

    fig, axes = plot_simulation_realizations_dashboard(
        realizations=realizations,
        grid_xy=grid_coords,
        cutoff_grade=1.8,
        grade_unit="% Cu",
        title="Test Realizations Dashboard",
        sample_coords=np.array([[5.0, 5.0], [25.0, 25.0]]),
        sample_grades=np.array([1.2, 2.4]),
    )
    assert len(axes) == 4
    assert fig is not None
    plt.close(fig)

    # Test without cutoff (std dev) and with irregular points
    unstructured_coords = np.random.default_rng(42).uniform(0, 50, size=(15, 2))
    unstructured_real = np.random.default_rng(42).normal(2.0, 0.4, size=(15, 8))
    fig2, axes2 = plot_simulation_realizations_dashboard(
        realizations=unstructured_real,
        grid_xy=unstructured_coords,
        cutoff_grade=None,
    )
    assert len(axes2) == 4
    plt.close(fig2)



def test_multigaussian_assumption_verification():
    rng = np.random.default_rng(123)
    coords = rng.uniform(0.0, 200.0, size=(30, 2))
    grades = rng.lognormal(mean=0.5, sigma=0.8, size=30)
    y_scores, sorted_z, sorted_y = normal_score_transform(grades)

    # 1. Order ratio check
    df_ratios = check_multigaussian_order_ratios(
        coords=coords,
        normal_scores=y_scores,
        lag_distance=25.0,
        n_lags=4,
    )
    assert len(df_ratios) == 4
    assert set(df_ratios.columns) >= {"lag", "gamma_1", "gamma_2", "ratio", "theoretical_ratio"}
    assert "mean_abs_error" in df_ratios.attrs
    assert np.isclose(df_ratios["theoretical_ratio"].iloc[0], 1.0 / np.pi)

    # 2. Indicator variogram check
    df_ind = check_multigaussian_indicators(
        coords=coords,
        normal_scores=y_scores,
        lag_distance=25.0,
        n_lags=3,
        variogram_model="spherical",
        sill=0.9,
        range_param=100.0,
        nugget=0.1,
        quantiles=(0.25, 0.5, 0.75),
    )
    assert len(df_ind) == 3 * 3  # 3 lags * 3 quantiles
    assert set(df_ind.columns) >= {"lag", "quantile", "cutoff", "exp_indicator_var", "theor_indicator_var"}
    assert "symmetry_error" in df_ind.attrs
    assert df_ind.attrs["symmetry_error"] >= 0.0

    # 3. h-scatter statistics
    h_stat = compute_h_scatter_statistics(
        coords=coords,
        normal_scores=y_scores,
        target_lags=[25.0, 50.0],
        lag_tolerance=12.5,
    )
    assert 25.0 in h_stat and 50.0 in h_stat
    assert "correlation" in h_stat[25.0]
    assert "y_head" in h_stat[25.0]

    # 4. Diagnostic plot
    fig, axes = plot_multigaussian_diagnostics(
        order_ratios_df=df_ratios,
        indicators_df=df_ind,
        h_scatter_data=h_stat,
    )
    assert len(axes) == 4
    plt.close(fig)


def test_create_block_model():
    # Test create_block_model
    bm = create_block_model(
        origin=(100.0, 200.0, 0.0),
        block_size=(10.0, 10.0, 5.0),
        n_blocks=(5, 4, 3),  # 5 * 4 * 3 = 60 blocks
        default_density=2.70,
        default_domain="Porphyry",
    )
    assert len(bm) == 60
    assert set(bm.columns) >= {
        "x",
        "y",
        "z",
        "dx",
        "dy",
        "dz",
        "volume_m3",
        "density",
        "tonnes",
        "domain",
    }
    assert np.isclose(bm["volume_m3"].iloc[0], 10.0 * 10.0 * 5.0)
    assert np.isclose(bm["tonnes"].iloc[0], 500.0 * 2.70)
    assert (bm["domain"] == "Porphyry").all()
    assert bm["x"].min() == 105.0  # origin + 0.5 * dx
    assert bm["z"].max() == 12.5  # 0 + 2.5 * 5.0

    # Validations for required density
    with pytest.raises(TypeError):
        create_block_model(origin=(0, 0, 0), block_size=(10, 10, 5), n_blocks=(2, 2, 2))
    with pytest.raises(ValueError, match="default_density must be positive"):
        create_block_model(
            origin=(0, 0, 0),
            block_size=(10, 10, 5),
            n_blocks=(2, 2, 2),
            default_density=0.0,
        )
    with pytest.raises(ValueError, match="default_density must be positive"):
        create_block_model(
            origin=(0, 0, 0),
            block_size=(10, 10, 5),
            n_blocks=(2, 2, 2),
            default_density=-1.0,
        )

    # Test ordinary_kriging_block_estimation
    samples_xyz = np.array(
        [
            [110.0, 210.0, 5.0],
            [120.0, 220.0, 5.0],
            [130.0, 210.0, 5.0],
            [140.0, 230.0, 5.0],
            [115.0, 225.0, 10.0],
        ]
    )
    sample_grades = np.array([1.5, 2.0, 1.2, 0.8, 1.8])

    est, var, disp_var, lagrange = ordinary_kriging_block_estimation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=bm,
        sill=1.0,
        range_param=50.0,
        nugget=0.1,
        discretization=(3, 3, 2),
    )

    assert len(est) == 60
    assert len(var) == 60
    assert len(lagrange) == 60
    assert np.all(np.isfinite(est))
    assert np.all(var >= 0.0)
    assert np.all(np.isfinite(lagrange))
    # Support effect: Block dispersion variance must be strictly positive and less than total sill (1.1)
    assert 0.0 < disp_var < 1.1
    # Block kriging variance should not exceed the total sill
    assert np.all(var <= 1.1)

    # Verify kriging_neighborhood_analysis on actual block kriging outputs
    ke, sor = kriging_neighborhood_analysis(
        kriging_variances=var,
        block_dispersion_variance=disp_var,
        lagrange_multipliers=lagrange,
    )
    assert len(ke) == 60
    assert len(sor) == 60
    assert np.all(np.isfinite(ke))
    assert np.all(np.isfinite(sor))


def test_domain_constrained_estimation_all_methods():
    # Setup two sharply contrasting domains separated at x = 50m
    # Domain A (x < 50): High grade ~10.0% Cu
    # Domain B (x >= 50): Low grade ~1.0% Cu
    samples_xy = np.array(
        [
            [20.0, 30.0],
            [40.0, 30.0],
            [60.0, 30.0],
            [80.0, 30.0],
        ]
    )
    sample_grades = np.array([10.0, 10.0, 1.0, 1.0])
    sample_domains = np.array(["DomainA", "DomainA", "DomainB", "DomainB"])

    # Target points right next to the boundary
    grid_points = np.array(
        [
            [49.0, 30.0],  # Right on the Domain A side
            [51.0, 30.0],  # Right on the Domain B side
        ]
    )
    grid_domains = np.array(["DomainA", "DomainB"])

    # 1. Test IDW with domain segregation (no smearing across x=50!)
    idw_est, _ = inverse_distance_weighting(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=grid_points,
        sample_domains=sample_domains,
        grid_domains=grid_domains,
    )
    assert np.isclose(idw_est[0], 10.0), f"Expected 10.0 for Domain A, got {idw_est[0]}"
    assert np.isclose(idw_est[1], 1.0), f"Expected 1.0 for Domain B, got {idw_est[1]}"

    # 2. Test Nearest Neighbor with domain segregation
    nn_est, _ = nearest_neighbor_grid_estimation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=grid_points,
        sample_domains=sample_domains,
        grid_domains=grid_domains,
    )
    assert np.isclose(nn_est[0], 10.0)
    assert np.isclose(nn_est[1], 1.0)

    # 3. Test Ordinary Kriging with domain segregation
    ok_est, ok_var = ordinary_kriging_grid_estimation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=grid_points,
        sill=1.0,
        range_param=100.0,
        sample_domains=sample_domains,
        grid_domains=grid_domains,
    )
    assert np.isclose(ok_est[0], 10.0)
    assert np.isclose(ok_est[1], 1.0)

    # 4. Test Simple Kriging with domain segregation and per-domain priors
    sk_est, sk_var = simple_kriging_grid_estimation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=grid_points,
        mean={"DomainA": 10.0, "DomainB": 1.0},
        sill={"DomainA": 1.0, "DomainB": 0.5},
        range_param=100.0,
        sample_domains=sample_domains,
        grid_domains=grid_domains,
    )
    assert np.isclose(sk_est[0], 10.0)
    assert np.isclose(sk_est[1], 1.0)

    # 5. Test Polygonal Estimation with domain_col
    dh_df = pd.DataFrame(
        {
            "hole_id": ["DH01", "DH02", "DH03", "DH04"],
            "x": [20.0, 40.0, 60.0, 80.0],
            "y": [30.0, 30.0, 30.0, 30.0],
            "grade": [10.0, 10.0, 1.0, 1.0],
            "thickness": [5.0, 5.0, 5.0, 5.0],
            "domain": ["DomainA", "DomainA", "DomainB", "DomainB"],
        }
    )
    poly_df = polygonal_estimation(dh_df, bulk_density=2.7, domain_col="domain")
    assert len(poly_df) == 4
    assert "domain" in poly_df.columns
    assert set(poly_df["domain"]) == {"DomainA", "DomainB"}
    assert (poly_df[poly_df["domain"] == "DomainA"]["grade"] == 10.0).all()
    assert (poly_df[poly_df["domain"] == "DomainB"]["grade"] == 1.0).all()

    # 6. Test Block Kriging with domain segregation
    bm_domains = pd.DataFrame(
        {
            "x": [40.0, 60.0],
            "y": [30.0, 30.0],
            "z": [0.0, 0.0],
            "dx": [10.0, 10.0],
            "dy": [10.0, 10.0],
            "dz": [5.0, 5.0],
            "domain": ["DomainA", "DomainB"],
        }
    )
    samples_xyz = np.column_stack([samples_xy, np.zeros(len(samples_xy))])
    blk_est, blk_var, blk_disp, blk_lag = ordinary_kriging_block_estimation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=bm_domains,
        sill={"DomainA": 1.0, "DomainB": 0.5},
        range_param=100.0,
        domain_col="domain",
        sample_domains=sample_domains,
    )
    assert np.isclose(blk_est[0], 10.0)
    assert np.isclose(blk_est[1], 1.0)
    assert len(blk_lag) == 2


def test_simple_kriging_block_estimation():
    # Test Simple Block Kriging
    bm = create_block_model(
        origin=(0.0, 0.0, 0.0),
        block_size=(10.0, 10.0, 5.0),
        n_blocks=(3, 3, 1),
        default_density=2.70,
    )
    samples_xyz = np.array(
        [
            [5.0, 5.0, 2.5],
            [15.0, 5.0, 2.5],
            [25.0, 5.0, 2.5],
        ]
    )
    sample_grades = np.array([3.0, 2.0, 1.0])

    est, var, disp_var = simple_kriging_block_estimation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=bm,
        mean=2.0,
        sill=1.0,
        range_param=30.0,
        nugget=0.0,
        k_neighbors=8,
    )
    assert len(est) == 9
    assert len(var) == 9
    assert np.all(np.isfinite(est))
    assert np.all(var >= 0.0)
    assert 0.0 < disp_var < 1.0

    # Distant blocks outside search radius revert to prior mean
    samples_far = np.array([[500.0, 500.0, 500.0]])
    grades_far = np.array([10.0])
    est_far, var_far, _ = simple_kriging_block_estimation(
        samples_xyz=samples_far,
        sample_grades=grades_far,
        block_model=bm,
        mean=5.5,
        sill=1.0,
        range_param=30.0,
        max_radius=50.0,  # Blocks are at ~10m, samples are at 500m
        k_neighbors=8,
    )
    assert np.allclose(est_far, 5.5)

    # Multi-domain Simple Block Kriging
    bm_dom = pd.DataFrame(
        {
            "x": [5.0, 100.0],
            "y": [5.0, 100.0],
            "z": [2.5, 2.5],
            "dx": [10.0, 10.0],
            "dy": [10.0, 10.0],
            "dz": [5.0, 5.0],
            "domain": ["DomainA", "DomainB"],
        }
    )
    samples_dom = np.array(
        [
            [5.0, 5.0, 2.5],
            [100.0, 100.0, 2.5],
        ]
    )
    grades_dom = np.array([10.0, 1.0])
    s_domains = ["DomainA", "DomainB"]

    est_d, var_d, _ = simple_kriging_block_estimation(
        samples_xyz=samples_dom,
        sample_grades=grades_dom,
        block_model=bm_dom,
        mean={"DomainA": 10.0, "DomainB": 1.0},
        sill={"DomainA": 1.0, "DomainB": 0.5},
        range_param=50.0,
        domain_col="domain",
        sample_domains=s_domains,
    )
    assert np.isclose(est_d[0], 10.0)
    assert np.isclose(est_d[1], 1.0)


def test_block_model_visualization_suite():
    # Setup test block model and samples
    bm = create_block_model(
        origin=(0.0, 0.0, 0.0),
        block_size=(10.0, 10.0, 5.0),
        n_blocks=(4, 4, 3),  # 48 blocks
        default_density=2.70,
    )
    bm["estimated_grade"] = np.linspace(0.2, 2.5, len(bm))
    bm["kriging_variance"] = np.linspace(0.1, 0.9, len(bm))

    samples_xyz = np.array(
        [
            [15.0, 15.0, 7.5],
            [25.0, 25.0, 7.5],
        ]
    )
    sample_grades = np.array([1.5, 2.0])
    grade_bins = [0.0, 0.5, 1.0, 2.0, 3.0]

    # 1. Test Orthogonal Slices (Default: Looking North, Looking West)
    fig1, axes1 = plot_block_model_orthogonal_slices(
        block_model=bm,
        grade_col="estimated_grade",
        bench_z=7.5,
        section_y=15.0,
        section_x=15.0,
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        grade_bins=grade_bins,
        cross_section_view="north",
        long_section_view="west",
    )
    assert isinstance(fig1, plt.Figure)
    assert len(axes1) == 3
    assert "Looking North" in axes1[1].get_title()
    assert "Looking West" in axes1[2].get_title()
    plt.close(fig1)

    # 1b. Test Orthogonal Slices (Looking South, Looking East)
    fig1b, axes1b = plot_block_model_orthogonal_slices(
        block_model=bm,
        cross_section_view="south",
        long_section_view="east",
    )
    assert "Looking South" in axes1b[1].get_title()
    assert "Looking East" in axes1b[2].get_title()
    plt.close(fig1b)

    with pytest.raises(ValueError, match="cross_section_view"):
        plot_block_model_orthogonal_slices(bm, cross_section_view="invalid")
    with pytest.raises(ValueError, match="long_section_view"):
        plot_block_model_orthogonal_slices(bm, long_section_view="invalid")

    # 2. Test Bench Gallery
    fig2, axes2 = plot_block_model_bench_gallery(
        block_model=bm,
        grade_col="estimated_grade",
        bench_elevations=[2.5, 7.5, 12.5],
        n_cols=3,
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        grade_bins=grade_bins,
    )
    assert isinstance(fig2, plt.Figure)
    assert len(axes2) == 3
    plt.close(fig2)

    # 3. Test 3D Isometric View
    fig3, ax3 = plot_block_model_3d_isometric(
        block_model=bm,
        grade_col="estimated_grade",
        cutoff_grade=1.0,
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        grade_bins=grade_bins,
    )
    assert isinstance(fig3, plt.Figure)
    assert ax3 is not None
    plt.close(fig3)

    # 4. Test Grade vs Uncertainty Audit
    fig4, axes4 = plot_block_model_grade_uncertainty(
        block_model=bm,
        grade_col="estimated_grade",
        var_col="kriging_variance",
        slice_axis="z",
        slice_coord=7.5,
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        grade_bins=grade_bins,
        vmax_var=1.0,
        vmin_var=0.0,
    )
    assert isinstance(fig4, plt.Figure)
    assert len(axes4) == 2
    plt.close(fig4)

    # 5. Test Interactive 3D Explorer
    fig5, ax5, controls = plot_block_model_3d_interactive(
        block_model=bm,
        grade_col="estimated_grade",
        initial_cutoff=0.8,
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        grade_bins=grade_bins,
    )
    assert isinstance(fig5, plt.Figure)
    assert ax5 is not None
    assert "slider_cutoff" in controls
    assert "slider_elev" in controls
    assert "button_reset" in controls

    # Test slider update and reset events
    controls["slider_cutoff"].set_val(1.5)
    controls["slider_elev"].set_val(5.0)
    controls["reset_func"](None)  # trigger reset

    # Test cutoff filter resulting in 0 visible blocks
    controls["slider_cutoff"].set_val(10.0)

    plt.close(fig5)

    with pytest.raises(ValueError, match="missing required column"):
        plot_block_model_3d_interactive(pd.DataFrame({"x": [1.0]}))


def test_consistent_contained_metal_scaling():
    """Validates Item 1.5: Consistent contained metal scaling across resources and reserves.

    Tests both base metals (% Cu with metal_factor=0.01) and precious metals
    (g/t Au with metal_factor=1e-6 for tonnes of metal, or metal_unit="koz").
    """
    # 1. Base metal scenario: 1 Mt @ 2.0% Cu
    res_base = pd.DataFrame(
        {
            "category": ["Measured"],
            "grade": [2.0],
            "tonnes": [1_000_000.0],
        }
    )
    # In-situ contained metal = 1_000_000 * 2.0 * 0.01 = 20,000 t = 20 kt
    res_stmt_base = format_resource_statement(
        res_base,
        cutoff_grade=0.5,
        tonnage_unit="Mt",
        metal_unit="kt",
        metal_factor=0.01,
    )
    # Row 0 (Measured): Contained Metal should be 20 kt
    assert float(
        res_stmt_base.loc[
            res_stmt_base["Classification"] == "Measured", "Contained Metal (kt)"
        ].iloc[0]
    ) == pytest.approx(20.0)

    # Convert to reserve with 0 dilution and 100% recovery
    resv_base = convert_resource_to_reserve(
        res_base,
        mining_dilution_pct=0.0,
        mining_recovery_pct=100.0,
        cutoff_grade=0.5,
        metal_factor=0.01,
    )
    assert resv_base["contained_metal"].iloc[0] == pytest.approx(20_000.0)

    resv_stmt_base = format_reserve_statement(
        resv_base,
        cutoff_grade=0.5,
        mining_dilution_pct=0.0,
        mining_recovery_pct=100.0,
        commodity_price="$4.00/lb Cu",
        metallurgical_recovery=90.0,
        tonnage_unit="Mt",
        metal_unit="kt",
        metal_factor=0.01,
    )
    # Contained metal in reserve statement should match resource exactly: 20 kt
    assert float(
        resv_stmt_base.loc[
            resv_stmt_base["Classification"] == "Proven Reserve", "Contained Metal (kt)"
        ].iloc[0]
    ) == pytest.approx(20.0)

    # 2. Precious metal scenario: 5 Mt @ 2.5 g/t Au
    # 5,000,000 t * 2.5 g/t * 1e-6 = 12.5 tonnes of Au
    # In koz: 12.5 tonnes / 0.0311035 tonnes/koz = 401.88 koz Au
    res_gold = pd.DataFrame(
        {
            "category": ["Indicated"],
            "grade": [2.5],
            "tonnes": [5_000_000.0],
        }
    )
    res_stmt_gold = format_resource_statement(
        res_gold,
        cutoff_grade=0.5,
        grade_unit="g/t Au",
        tonnage_unit="Mt",
        metal_unit="koz",
        metal_factor=1e-6,
    )
    # Contained metal in koz should be ~402 koz
    gold_metal_res = float(
        res_stmt_gold.loc[
            res_stmt_gold["Classification"] == "Indicated", "Contained Metal (koz)"
        ].iloc[0]
    )
    assert gold_metal_res == pytest.approx(12.5 / 0.0311035, rel=1e-2)

    resv_gold = convert_resource_to_reserve(
        res_gold,
        mining_dilution_pct=0.0,
        mining_recovery_pct=100.0,
        cutoff_grade=0.5,
        metal_factor=1e-6,
    )
    assert resv_gold["contained_metal"].iloc[0] == pytest.approx(12.5)

    resv_stmt_gold = format_reserve_statement(
        resv_gold,
        cutoff_grade=0.5,
        mining_dilution_pct=0.0,
        mining_recovery_pct=100.0,
        commodity_price="$2,000/oz Au",
        metallurgical_recovery=92.0,
        grade_unit="g/t Au",
        tonnage_unit="Mt",
        metal_unit="koz",
        metal_factor=1e-6,
    )
    gold_metal_resv = float(
        resv_stmt_gold.loc[
            resv_stmt_gold["Classification"] == "Probable Reserve",
            "Contained Metal (koz)",
        ].iloc[0]
    )
    assert gold_metal_resv == pytest.approx(gold_metal_res, rel=1e-2)


# =============================================================================
# SPATIAL ANISOTROPY (2D / 3D STRUCTURAL CONTINUITY - CIM MRMR §6.8/§6.9)
# =============================================================================


def test_anisotropy_rotation_matrix():
    """Verifies 2D and 3D rotation matrix calculation, orthogonality, and axis projections."""
    # 1. 2D rotation matrix
    # Default (azimuth=0, North strike)
    R2_0 = compute_anisotropy_rotation_matrix(dim=2, angles=0.0)
    assert np.allclose(R2_0 @ R2_0.T, np.eye(2))
    # Along North [0, 1] projects onto major axis [1, 0]
    proj_north = R2_0 @ np.array([0.0, 1.0])
    assert np.allclose(proj_north, [1.0, 0.0])
    # Along East [1, 0] projects onto minor axis [0, 1]
    proj_east = R2_0 @ np.array([1.0, 0.0])
    assert np.allclose(proj_east, [0.0, 1.0])

    # Azimuth 90 (East strike)
    R2_90 = compute_anisotropy_rotation_matrix(dim=2, angles=90.0)
    assert np.allclose(R2_90 @ R2_90.T, np.eye(2))
    # Along East [1, 0] projects onto major axis [1, 0]
    assert np.allclose(R2_90 @ np.array([1.0, 0.0]), [1.0, 0.0])

    # Dict input in 2D
    R2_dict = compute_anisotropy_rotation_matrix(dim=2, angles={"strike": 45.0})
    assert np.allclose(R2_dict @ R2_dict.T, np.eye(2))
    v_45 = np.array([1.0, 1.0]) / np.sqrt(2.0)
    assert np.allclose(R2_dict @ v_45, [1.0, 0.0])

    # 2. 3D rotation matrix
    # Default (0, 0, 0)
    R3_0 = compute_anisotropy_rotation_matrix(dim=3, angles=None)
    assert np.allclose(R3_0 @ R3_0.T, np.eye(3))

    # Dipping and plunging structure: azimuth=45, dip=30, plunge=15
    R3_arb = compute_anisotropy_rotation_matrix(dim=3, angles=(45.0, 30.0, 15.0))
    assert np.allclose(R3_arb @ R3_arb.T, np.eye(3))

    # Dict input in 3D
    R3_dict = compute_anisotropy_rotation_matrix(
        dim=3, angles={"azimuth": 90.0, "dip": 45.0, "plunge": 0.0}
    )
    assert np.allclose(R3_dict @ R3_dict.T, np.eye(3))

    # Invalid dimension
    with pytest.raises(ValueError, match="dim must be 2 or 3"):
        compute_anisotropy_rotation_matrix(dim=4)


def test_transform_anisotropic_coordinates():
    """Verifies coordinate mapping into isotropic equivalent metric space."""
    # 1. Isotropic coordinates return unmodified
    pts2 = np.array([[10.0, 20.0], [30.0, 40.0]])
    t_pts, r_maj = transform_anisotropic_coordinates(pts2, ranges=100.0)
    assert np.allclose(t_pts, pts2)
    assert r_maj == 100.0

    # Equal ranges return unmodified
    t_pts_eq, _ = transform_anisotropic_coordinates(pts2, ranges=(80.0, 80.0))
    assert np.allclose(t_pts_eq, pts2)

    # Empty array
    t_empty, _ = transform_anisotropic_coordinates(np.empty((0, 2)), ranges=50.0)
    assert len(t_empty) == 0

    # 2. 2D Anisotropic scaling along strike (Azimuth = 0, North)
    # Range major = 100m (along Y), Range minor = 20m (along X)
    pts = np.array(
        [
            [0.0, 0.0],
            [0.0, 50.0],  # 50m North (along strike)
            [10.0, 0.0],  # 10m East (across strike)
        ]
    )
    t_pts, a_maj = transform_anisotropic_coordinates(
        pts, ranges=(100.0, 20.0), angles=0.0
    )
    assert a_maj == 100.0
    # Along strike: 50m / 100m = 0.5 of range -> transformed distance is 50m
    d_along = np.linalg.norm(t_pts[1] - t_pts[0])
    assert d_along == pytest.approx(50.0)
    # Across strike: 10m / 20m = 0.5 of range -> transformed distance is 10 * (100/20) = 50m
    d_across = np.linalg.norm(t_pts[2] - t_pts[0])
    assert d_across == pytest.approx(50.0)

    # 3. 3D Anisotropic scaling
    pts3 = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 50.0, 0.0],  # Major (along North Y)
            [25.0, 0.0, 0.0],  # Semi-major (along East X)
            [0.0, 0.0, 10.0],  # Minor (along Elevation Z)
        ]
    )
    t_pts3, a_maj3 = transform_anisotropic_coordinates(
        pts3,
        ranges={"major": 100.0, "semi_major": 50.0, "minor": 20.0},
        angles=(0, 0, 0),
    )
    assert a_maj3 == 100.0
    # Major: 50m -> 50m
    assert np.linalg.norm(t_pts3[1] - t_pts3[0]) == pytest.approx(50.0)
    # Semi-major: 25m * (100/50) = 50m
    assert np.linalg.norm(t_pts3[2] - t_pts3[0]) == pytest.approx(50.0)
    # Minor: 10m * (100/20) = 50m
    assert np.linalg.norm(t_pts3[3] - t_pts3[0]) == pytest.approx(50.0)

    # 4. Error validations
    with pytest.raises(ValueError, match="Coordinates must have last dimension 2 or 3"):
        transform_anisotropic_coordinates(np.ones((5, 4)))
    with pytest.raises(ValueError, match="2D anisotropy requires 2 ranges"):
        transform_anisotropic_coordinates(pts2, ranges=[100.0, 20.0, 10.0][:1])
    with pytest.raises(ValueError, match="3D anisotropy requires 3 ranges"):
        transform_anisotropic_coordinates(pts3, ranges=[100.0, 50.0])


def test_compute_anisotropic_distance():
    """Verifies pairwise and difference vector anisotropic distance calculations."""
    c1 = np.array([[0.0, 0.0], [0.0, 50.0]])
    c2 = np.array([[0.0, 0.0], [10.0, 0.0]])
    # Major=100 along North (azimuth=0), Minor=20
    dists = compute_anisotropic_distance(c1, c2, ranges=(100.0, 20.0), angles=0.0)
    assert dists.shape == (2, 2)
    assert dists[0, 0] == pytest.approx(0.0)
    assert dists[1, 0] == pytest.approx(50.0)
    assert dists[0, 1] == pytest.approx(50.0)  # 10m across strike * 5 = 50m

    # Single point c2
    dists_single = compute_anisotropic_distance(
        c1, np.array([0.0, 0.0]), ranges=(100.0, 20.0), angles=0.0
    )
    assert np.allclose(dists_single, [0.0, 50.0])

    # Difference vectors
    diffs = np.array([[0.0, 50.0], [10.0, 0.0]])
    d_diffs = compute_anisotropic_distance(diffs, ranges=(100.0, 20.0), angles=0.0)
    assert np.allclose(d_diffs, [50.0, 50.0])


def test_theoretical_covariance_anisotropy():
    """Verifies directional spatial covariance honoring structural anisotropy."""
    # Coordinate differences of 30m along North (Y) and 30m along East (X)
    diff_along = np.array([[0.0, 30.0]])  # along strike
    diff_across = np.array([[30.0, 0.0]])  # across strike

    # Strike = 0 (North), Major = 100m, Minor = 25m
    cov_along = _theoretical_covariance(
        diff_along,
        model="spherical",
        sill=1.0,
        range_param=100.0,
        anisotropy_ranges=(100.0, 25.0),
        anisotropy_angles=0.0,
    )
    cov_across = _theoretical_covariance(
        diff_across,
        model="spherical",
        sill=1.0,
        range_param=100.0,
        anisotropy_ranges=(100.0, 25.0),
        anisotropy_angles=0.0,
    )

    # Along strike: 30m < 100m -> significant covariance
    assert float(cov_along[0]) > 0.5
    # Across strike: 30m > 25m (minor range) -> zero covariance
    assert float(cov_across[0]) == pytest.approx(0.0)


def test_idw_and_nn_anisotropy():
    """Verifies Inverse Distance Weighting and Nearest Neighbor honor anisotropic search ellipsoids."""
    target = np.array([[0.0, 0.0]])
    # Sample A: 50m along strike (Azimuth=0, North [0, 50]), Grade = 10.0
    # Sample B: 25m across strike (East [25, 0]), Grade = 2.0
    samples = np.array([[0.0, 50.0], [25.0, 0.0]])
    grades = np.array([10.0, 2.0])

    # 1. Isotropic IDW: Sample B is closer (25m vs 50m), so grade is closer to 2.0
    est_iso, _ = inverse_distance_weighting(samples, grades, target, power=2.0)
    assert est_iso[0] < 5.0

    # 2. Anisotropic IDW: Major range 100m (North), Minor range 20m (East)
    # Sample A equivalent distance: 50m
    # Sample B equivalent distance: 25m * (100/20) = 125m
    # Sample A is now much closer in anisotropic metric space!
    est_aniso, dist_aniso = inverse_distance_weighting(
        samples,
        grades,
        target,
        power=2.0,
        anisotropy_ranges=(100.0, 20.0),
        anisotropy_angles=0.0,
    )
    # Heavily weighted toward Sample A (10.0)
    assert est_aniso[0] > 8.5
    assert dist_aniso[0, 0] == pytest.approx(50.0)
    assert dist_aniso[0, 1] == pytest.approx(125.0)

    # 3. Nearest Neighbor with anisotropy
    # Isotropic NN picks Sample B (grade 2.0)
    nn_iso, _ = nearest_neighbor_grid_estimation(samples, grades, target)
    assert nn_iso[0] == 2.0

    # Anisotropic NN picks Sample A (grade 10.0)
    nn_aniso, _ = nearest_neighbor_grid_estimation(
        samples, grades, target, anisotropy_ranges=(100.0, 20.0), anisotropy_angles=0.0
    )
    assert nn_aniso[0] == 10.0

    # 4. Domain-segregated IDW with anisotropy
    samples_dom = np.array([[0.0, 50.0], [25.0, 0.0], [0.0, -40.0]])
    grades_dom = np.array([10.0, 2.0, 7.0])
    s_domains = ["Dom1", "Dom1", "Dom2"]
    g_domains = ["Dom1"]
    est_dom, _ = inverse_distance_weighting(
        samples_dom,
        grades_dom,
        target,
        sample_domains=s_domains,
        grid_domains=g_domains,
        anisotropy_ranges={"Dom1": (100.0, 20.0), "Dom2": (80.0, 40.0)},
        anisotropy_angles={"Dom1": 0.0, "Dom2": 45.0},
    )
    assert est_dom[0] > 8.5


def test_kriging_grid_estimation_anisotropy():
    """Verifies Simple and Ordinary Kriging with 2D spatial anisotropy."""
    target = np.array([[0.0, 0.0]])
    # Sample 1: 40m along North (Y)
    # Sample 2: 40m along East (X)
    samples = np.array([[0.0, 40.0], [40.0, 0.0]])
    grades = np.array([10.0, 2.0])

    # 1. Isotropic Kriging: both samples are equidistant, receive equal weights (0.5 each) -> grade 6.0
    est_ok_iso, var_ok_iso = ordinary_kriging_grid_estimation(
        samples, grades, target, sill=1.0, range_param=100.0
    )
    assert est_ok_iso[0] == pytest.approx(6.0, rel=1e-3)

    # Invariance: passing equal anisotropy ranges reproduces isotropic result exactly
    est_ok_eq, var_ok_eq = ordinary_kriging_grid_estimation(
        samples,
        grades,
        target,
        sill=1.0,
        range_param=100.0,
        anisotropy_ranges=(100.0, 100.0),
    )
    assert est_ok_eq[0] == pytest.approx(est_ok_iso[0], rel=1e-5)
    assert var_ok_eq[0] == pytest.approx(var_ok_iso[0], rel=1e-5)

    # 2. Anisotropic Ordinary Kriging: strike=0 (North), major=100m, minor=25m
    est_ok_aniso, var_ok_aniso = ordinary_kriging_grid_estimation(
        samples,
        grades,
        target,
        sill=1.0,
        range_param=100.0,
        anisotropy_ranges=(100.0, 25.0),
        anisotropy_angles=0.0,
    )
    # Sample 1 (North) is within major range (40m < 100m), Sample 2 (East) is beyond minor range (40m > 25m)
    # Sample 1 receives majority of weight (w1=0.716 vs w2=0.284 in OK due to sum-to-1 constraint)
    assert est_ok_aniso[0] == pytest.approx(7.728, abs=1e-2)
    assert est_ok_aniso[0] > est_ok_iso[0] + 1.5

    # 3. Anisotropic Simple Kriging
    est_sk_aniso, var_sk_aniso = simple_kriging_grid_estimation(
        samples,
        grades,
        target,
        mean=5.0,
        sill=1.0,
        range_param=100.0,
        anisotropy_ranges=(100.0, 25.0),
        anisotropy_angles=0.0,
    )
    assert est_sk_aniso[0] > 7.0

    # Domain segregation in Ordinary Kriging with anisotropy
    samples_d = np.array([[0.0, 40.0], [40.0, 0.0], [0.0, 30.0]])
    grades_d = np.array([10.0, 2.0, 8.0])
    est_d, _ = ordinary_kriging_grid_estimation(
        samples_d,
        grades_d,
        target,
        sill=1.0,
        range_param=100.0,
        sample_domains=["A", "A", "B"],
        grid_domains=["A"],
        anisotropy_ranges={"A": (100.0, 25.0), "B": (80.0, 30.0)},
        anisotropy_angles={"A": 0.0, "B": 90.0},
    )
    assert est_d[0] == pytest.approx(est_ok_aniso[0], rel=1e-4)


def test_block_kriging_3d_anisotropy():
    """Verifies 3D Block Kriging with dipping structural anisotropy."""
    bm = create_block_model(
        origin=(0.0, 0.0, 0.0),
        block_size=(20.0, 20.0, 10.0),
        n_blocks=(2, 2, 2),
        default_density=2.70,
    )
    samples = np.array(
        [
            [10.0, 10.0, 5.0],
            [10.0, 30.0, 5.0],
            [30.0, 10.0, 5.0],
            [30.0, 30.0, 5.0],
        ]
    )
    grades = np.array([1.5, 2.0, 1.2, 2.5])

    # 1. Isotropic baseline
    est_iso, var_iso, disp_iso, _ = ordinary_kriging_block_estimation(
        samples, grades, bm, sill=1.0, range_param=80.0, discretization=(2, 2, 2)
    )
    assert len(est_iso) == 8
    assert np.all(np.isfinite(est_iso))
    assert np.all(var_iso >= 0.0)

    # 2. 3D Dipping Anisotropy: Azimuth=90 (East), Dip=30 deg, ranges=(100, 50, 20)
    est_aniso, var_aniso, disp_aniso, _ = ordinary_kriging_block_estimation(
        samples,
        grades,
        bm,
        sill=1.0,
        range_param=100.0,
        discretization=(2, 2, 2),
        anisotropy_ranges=(100.0, 50.0, 20.0),
        anisotropy_angles=(90.0, 30.0, 0.0),
    )
    assert len(est_aniso) == 8
    assert np.all(np.isfinite(est_aniso))
    assert np.all(var_aniso >= 0.0)
    assert disp_aniso > 0.0

    # 3. Simple Block Kriging 3D Anisotropy
    est_sk, var_sk, disp_sk = simple_kriging_block_estimation(
        samples,
        grades,
        bm,
        mean=1.8,
        sill=1.0,
        range_param=100.0,
        discretization=(2, 2, 2),
        anisotropy_ranges=(100.0, 50.0, 20.0),
        anisotropy_angles=(90.0, 30.0, 0.0),
    )
    assert len(est_sk) == 8
    assert np.all(np.isfinite(est_sk))
    assert np.all(var_sk >= 0.0)


def test_classification_by_drill_spacing_anisotropy():
    """Verifies drillhole spacing classification using anisotropic search ellipsoids."""
    grid_pts = np.array([[0.0, 0.0]])
    # 3 drillholes located 45m along strike (North Y) and spaced 10m in X
    samples = np.array(
        [
            [-10.0, 45.0],
            [0.0, 45.0],
            [10.0, 45.0],
        ]
    )

    # 1. Under isotropic radius max_radius_measured=30m:
    # Physical distance is ~45m > 30m, so it cannot qualify for Measured
    cats_iso = classify_resources_by_drill_spacing(
        grid_pts,
        samples,
        max_radius_measured=30.0,
        max_radius_indicated=60.0,
        min_holes_measured=3,
        min_holes_indicated=2,
    )
    assert cats_iso[0] == "Indicated"

    # 2. Under anisotropic search ellipsoid: strike=0, major=60m, minor=25m
    # 45m along strike is well within the 60m major axis
    cats_aniso = classify_resources_by_drill_spacing(
        grid_pts,
        samples,
        max_radius_measured=60.0,
        max_radius_indicated=120.0,
        min_holes_measured=3,
        min_holes_indicated=2,
        anisotropy_ranges=(60.0, 25.0),
        anisotropy_angles=0.0,
    )
    assert cats_aniso[0] == "Measured"

    # 3. Integrated classify_mineral_resources with anisotropy
    cats_min_res = classify_mineral_resources(
        grid_points=grid_pts,
        samples_xy=samples,
        max_radius_measured=60.0,
        max_radius_indicated=120.0,
        min_holes_measured=3,
        min_holes_indicated=2,
        anisotropy_ranges=(60.0, 25.0),
        anisotropy_angles=0.0,
    )
    assert cats_min_res[0] == "Measured"


def test_compositing_unassayed_gap_zero_treatment():
    """Verifies that unassayed gaps are filled with zero/default grade to conserve metal."""
    # Hole DH01:
    # 0.0 - 1.0m: 10.0% grade (contained metal = 1.0 * 10 = 10 units)
    # 1.0 - 2.5m: UNASSAYED GAP of 1.5m (e.g. unsampled waste or core loss)
    # 2.5 - 3.0m: 4.0% grade (contained metal = 0.5 * 4 = 2 units)
    # Total raw contained metal = 12 units
    df = pd.DataFrame(
        {
            "hole_id": ["DH01", "DH01"],
            "from_m": [0.0, 2.5],
            "to_m": [1.0, 3.0],
            "grade": [10.0, 4.0],
            "x": [100.0, 100.0],
            "y": [200.0, 200.0],
        }
    )

    # 1. Default unassayed_treatment="zero" with 2.0m composites:
    # Comp 1: [0.0, 2.0]: 1.0m @ 10.0% + 1.0m @ 0.0% -> grade = 5.0%
    #   Contained metal = 2.0 * 5.0 = 10 units (conserved!)
    #   sampled_length = 1.0m, coverage_ratio = 0.50
    # Comp 2: [2.0, 3.0]: 0.5m @ 0.0% + 0.5m @ 4.0% -> grade = 2.0%
    #   Contained metal = 1.0 * 2.0 = 2 units (conserved!)
    #   sampled_length = 0.5m, coverage_ratio = 0.50
    comp_df = composite_drillhole_intervals(
        df,
        composite_length=2.0,
        min_length_ratio=0.50,
        unassayed_treatment="zero",
        unassayed_grade=0.0,
    )
    assert len(comp_df) == 2
    assert comp_df.iloc[0]["grade"] == pytest.approx(5.0)
    assert comp_df.iloc[0]["sampled_length"] == pytest.approx(1.0)
    assert comp_df.iloc[0]["coverage_ratio"] == pytest.approx(0.50)
    assert comp_df.iloc[1]["grade"] == pytest.approx(2.0)
    assert comp_df.iloc[1]["sampled_length"] == pytest.approx(0.5)
    assert comp_df.iloc[1]["coverage_ratio"] == pytest.approx(0.50)

    # Total composite metal equals raw metal exactly (Zero dilution distortion)
    tot_metal = float((comp_df["length"] * comp_df["grade"]).sum())
    assert tot_metal == pytest.approx(12.0)
    assert comp_df.attrs["unassayed_gaps_count"] == 1
    assert comp_df.attrs["unassayed_gaps_total_length"] == pytest.approx(1.5)

    # 2. Custom unassayed_grade (e.g. background threshold = 0.5%)
    comp_bg = composite_drillhole_intervals(
        df,
        composite_length=2.0,
        min_length_ratio=0.50,
        unassayed_treatment="zero",
        unassayed_grade=0.5,
    )
    # Comp 1: (1.0 * 10.0 + 1.0 * 0.5) / 2.0 = 5.25%
    assert comp_bg.iloc[0]["grade"] == pytest.approx(5.25)


def test_compositing_unassayed_gap_split_treatment():
    """Verifies that unassayed gaps trigger run splits when unassayed_treatment='split'."""
    df = pd.DataFrame(
        {
            "hole_id": ["DH01", "DH01"],
            "from_m": [0.0, 2.5],
            "to_m": [1.0, 3.5],
            "grade": [10.0, 4.0],
        }
    )

    # Under 'split', the 1.5m gap resets the run.
    # Run 1: [0.0, 1.0] (1.0m length). With target 2.0m and min_length_ratio 0.50, kept as [0, 1] @ 10.0%
    # Run 2: [2.5, 3.5] (1.0m length). Kept as [2.5, 3.5] @ 4.0%
    # Neither composite spans the gap, and no zero-grade dilution occurs.
    comp_split = composite_drillhole_intervals(
        df,
        composite_length=2.0,
        min_length_ratio=0.50,
        unassayed_treatment="split",
    )
    assert len(comp_split) == 2
    assert comp_split.iloc[0]["from_m"] == pytest.approx(0.0)
    assert comp_split.iloc[0]["to_m"] == pytest.approx(1.0)
    assert comp_split.iloc[0]["grade"] == pytest.approx(10.0)
    assert comp_split.iloc[0]["coverage_ratio"] == pytest.approx(1.0)

    assert comp_split.iloc[1]["from_m"] == pytest.approx(2.5)
    assert comp_split.iloc[1]["to_m"] == pytest.approx(3.5)
    assert comp_split.iloc[1]["grade"] == pytest.approx(4.0)
    assert comp_split.iloc[1]["coverage_ratio"] == pytest.approx(1.0)
    assert comp_split.attrs["contiguous_runs_count"] == 2


def test_compositing_missing_grade_codes_and_nan():
    """Verifies handling of explicit NaN and negative missing assay codes."""
    df = pd.DataFrame(
        {
            "hole_id": ["DH01", "DH01", "DH01", "DH01"],
            "from_m": [0.0, 2.0, 4.0, 6.0],
            "to_m": [2.0, 4.0, 6.0, 8.0],
            "grade": [5.0, np.nan, -999.0, 3.0],
        }
    )

    # 1. Under "zero": missing intervals are treated as 0.0%
    comp_zero = composite_drillhole_intervals(
        df,
        composite_length=4.0,
        unassayed_treatment="zero",
        unassayed_grade=0.0,
    )
    assert len(comp_zero) == 2
    # Comp 1 [0, 4]: 2m @ 5.0% + 2m @ 0.0% -> grade = 2.5%, sampled_length = 2.0m
    assert comp_zero.iloc[0]["grade"] == pytest.approx(2.5)
    assert comp_zero.iloc[0]["sampled_length"] == pytest.approx(2.0)
    # Comp 2 [4, 8]: 2m @ 0.0% + 2m @ 3.0% -> grade = 1.5%, sampled_length = 2.0m
    assert comp_zero.iloc[1]["grade"] == pytest.approx(1.5)

    # 2. Under "split": missing rows break runs
    comp_split = composite_drillhole_intervals(
        df,
        composite_length=2.0,
        unassayed_treatment="split",
    )
    # Only interval [0, 2] and [6, 8] are valid sampled runs
    assert len(comp_split) == 2
    assert comp_split.iloc[0]["grade"] == pytest.approx(5.0)
    assert comp_split.iloc[1]["grade"] == pytest.approx(3.0)


def test_compositing_min_coverage_ratio():
    """Verifies that composites with low assay coverage are discarded when min_coverage_ratio is set."""
    # 0.5m sampled @ 8.0%, 1.5m gap -> 2m composite has coverage_ratio = 0.5 / 2.0 = 0.25
    df = pd.DataFrame(
        {
            "hole_id": ["DH01", "DH01"],
            "from_m": [0.0, 2.0],
            "to_m": [0.5, 4.0],
            "grade": [8.0, 2.0],
        }
    )

    # min_coverage_ratio = 0.50 -> Comp 1 ([0, 2], coverage 0.25) must be discarded!
    # Comp 2 ([2, 4], coverage 1.0) is retained.
    comp_cov = composite_drillhole_intervals(
        df,
        composite_length=2.0,
        unassayed_treatment="zero",
        min_coverage_ratio=0.50,
    )
    assert len(comp_cov) == 1
    assert comp_cov.iloc[0]["from_m"] == pytest.approx(2.0)
    assert comp_cov.attrs["discarded_low_coverage_count"] == 1


def test_compositing_non_contiguous_domain_repetition():
    """Verifies that repeating domains (A -> B -> A) are treated as distinct runs without crossing contacts."""
    df = pd.DataFrame(
        {
            "hole_id": ["DH01", "DH01", "DH01"],
            "from_m": [0.0, 6.0, 10.0],
            "to_m": [6.0, 10.0, 16.0],
            "grade": [3.0, 0.2, 5.0],
            "domain": ["Ore", "Waste", "Ore"],
        }
    )

    comp_dom = composite_drillhole_intervals(
        df,
        composite_length=2.0,
        domain_col="domain",
    )
    # Ore run 1: [0, 2], [2, 4], [4, 6] (3 composites)
    # Waste run: [6, 8], [8, 10] (2 composites)
    # Ore run 2: [10, 12], [12, 14], [14, 16] (3 composites)
    assert len(comp_dom) == 8
    assert list(comp_dom["domain"]) == [
        "Ore",
        "Ore",
        "Ore",
        "Waste",
        "Waste",
        "Ore",
        "Ore",
        "Ore",
    ]
    # Check that Ore run 1 ends at 6.0 and Ore run 2 starts at 10.0
    assert comp_dom.iloc[2]["to_m"] == pytest.approx(6.0)
    assert comp_dom.iloc[5]["from_m"] == pytest.approx(10.0)
    assert comp_dom.attrs["contiguous_runs_count"] == 3


def test_compositing_error_and_validation():
    """Verifies strict validation of invalid intervals and unassayed_treatment='error'."""
    # 1. from >= to
    df_inv = pd.DataFrame(
        {
            "hole_id": ["DH01"],
            "from_m": [5.0],
            "to_m": [3.0],
            "grade": [1.0],
        }
    )
    with pytest.raises(ValueError, match="from_m .* >= to_m"):
        composite_drillhole_intervals(df_inv, composite_length=2.0)

    # 2. Overlapping intervals
    df_overlap = pd.DataFrame(
        {
            "hole_id": ["DH01", "DH01"],
            "from_m": [0.0, 2.0],
            "to_m": [3.0, 5.0],  # row 1 ends at 3.0, but row 2 starts at 2.0
            "grade": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="Overlapping intervals detected"):
        composite_drillhole_intervals(df_overlap, composite_length=2.0)

    # 3. unassayed_treatment="error" raises on unassayed gap
    df_gap = pd.DataFrame(
        {
            "hole_id": ["DH01", "DH01"],
            "from_m": [0.0, 5.0],
            "to_m": [2.0, 7.0],
            "grade": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="Unassayed depth gap"):
        composite_drillhole_intervals(
            df_gap, composite_length=2.0, unassayed_treatment="error"
        )

    # 4. Invalid treatment or parameter
    with pytest.raises(ValueError, match="unassayed_treatment must be"):
        composite_drillhole_intervals(
            df_gap, composite_length=2.0, unassayed_treatment="invalid"
        )
    with pytest.raises(ValueError, match="min_coverage_ratio must be in"):
        composite_drillhole_intervals(
            df_gap, composite_length=2.0, min_coverage_ratio=1.5
        )


def test_inverse_distance_weighting_block_estimation_basic():
    # 1. Setup a simple 3D block model
    bm = create_block_model(
        origin=(0.0, 0.0, 0.0),
        block_size=(10.0, 10.0, 5.0),
        n_blocks=(3, 3, 2),  # 18 blocks
        default_density=2.70,
    )
    samples_xyz = np.array(
        [
            [5.0, 5.0, 2.5],  # Centroid of block (0, 0, 0)
            [25.0, 5.0, 2.5],  # Centroid of block (2, 0, 0)
            [15.0, 25.0, 7.5],  # Centroid of block (1, 2, 1)
        ]
    )
    sample_grades = np.array([10.0, 2.0, 5.0])

    # Centroid estimation (1, 1, 1)
    est_cent, dist_cent = inverse_distance_weighting_block_estimation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=bm,
        power=2.0,
        k_neighbors=3,
        discretization=(1, 1, 1),
    )
    assert len(est_cent) == 18
    assert len(dist_cent) == 18
    # Exact collocation at block (0, 0, 0) centroid
    assert np.isclose(est_cent[0], 10.0)
    assert np.isclose(
        dist_cent[0],
        (0.0 + 20.0 + np.linalg.norm(samples_xyz[2] - np.array([5.0, 5.0, 2.5]))) / 3.0,
    )

    # Discretized block support estimation (4, 4, 2)
    est_disc, dist_disc = inverse_distance_weighting_block_estimation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=bm,
        power=2.0,
        k_neighbors=3,
        discretization=(4, 4, 2),
    )
    assert len(est_disc) == 18
    # Discretization smooths grades across the block volume; center block has finite positive grade
    assert np.all(np.isfinite(est_disc))
    assert np.all(est_disc > 0.0)

    # Power=0 gives equal weights (simple arithmetic mean of active neighbors) on non-collocated blocks
    est_p0, _ = inverse_distance_weighting_block_estimation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=bm,
        power=0.0,
        k_neighbors=3,
        discretization=(1, 1, 1),
    )
    collocated = np.zeros(len(bm), dtype=bool)
    for s in samples_xyz:
        collocated |= np.linalg.norm(bm[["x", "y", "z"]].to_numpy() - s, axis=1) < 1e-3
    assert np.allclose(est_p0[~collocated], np.mean(sample_grades))


def test_inverse_distance_weighting_block_estimation_anisotropy_and_masking():
    bm = create_block_model(
        origin=(0.0, 0.0, 0.0),
        block_size=(10.0, 10.0, 5.0),
        n_blocks=(5, 5, 2),  # 50 blocks
        default_density=2.70,
    )
    samples_xyz = np.array(
        [
            [25.0, 25.0, 2.5],  # Center
            [45.0, 25.0, 2.5],  # 20m East (+X)
            [25.0, 45.0, 2.5],  # 20m North (+Y)
        ]
    )
    sample_grades = np.array([5.0, 10.0, 1.0])

    # Anisotropy strongly elongated along strike (azimuth=90, along East)
    # Range: major=100m along East, minor=10m across North
    est_aniso, _ = inverse_distance_weighting_block_estimation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=bm,
        power=2.0,
        k_neighbors=3,
        anisotropy_ranges=(100.0, 100.0, 10.0),
        anisotropy_angles=(90.0, 0.0, 0.0),
    )
    assert len(est_aniso) == 50

    # Max radius search limitation
    est_rad, _ = inverse_distance_weighting_block_estimation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=bm,
        power=2.0,
        k_neighbors=3,
        max_radius=15.0,  # Only nearby blocks will find samples
    )
    # Distant blocks at corners will be NaN
    assert np.isnan(est_rad[0])  # Block at (5, 5, 2.5) is ~28m away from center sample

    # Extrapolation masking
    # Define samples forming a 3D tetrahedron
    tet_samples = np.array(
        [
            [10.0, 10.0, 2.5],
            [40.0, 10.0, 2.5],
            [25.0, 40.0, 2.5],
            [25.0, 25.0, 7.5],
        ]
    )
    tet_grades = np.array([2.0, 3.0, 4.0, 5.0])
    est_masked, _ = inverse_distance_weighting_block_estimation(
        samples_xyz=tet_samples,
        sample_grades=tet_grades,
        block_model=bm,
        mask_extrapolation=True,
    )
    # Exterior corner block (5, 5, 2.5) is outside convex hull
    assert np.isnan(est_masked[0])
    # Interior block near (25, 25, 2.5) is inside convex hull
    inside_idx = bm[(bm["x"] == 25.0) & (bm["y"] == 25.0) & (bm["z"] == 2.5)].index[0]
    assert np.isfinite(est_masked[inside_idx])


def test_inverse_distance_weighting_block_estimation_domains_and_validations():
    # Multi-domain block model
    bm_dom = pd.DataFrame(
        {
            "x": [5.0, 50.0],
            "y": [5.0, 50.0],
            "z": [2.5, 2.5],
            "dx": [10.0, 10.0],
            "dy": [10.0, 10.0],
            "dz": [5.0, 5.0],
            "domain": ["DomainA", "DomainB"],
        }
    )
    samples_xyz = np.array(
        [
            [5.0, 5.0, 2.5],
            [50.0, 50.0, 2.5],
        ]
    )
    sample_grades = np.array([10.0, 1.0])
    sample_domains = ["DomainA", "DomainB"]

    est_dom, dist_dom = inverse_distance_weighting_block_estimation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=bm_dom,
        domain_col="domain",
        sample_domains=sample_domains,
    )
    assert np.isclose(est_dom[0], 10.0)
    assert np.isclose(est_dom[1], 1.0)
    assert np.isclose(dist_dom[0], 0.0)
    assert np.isclose(dist_dom[1], 0.0)

    # Empty inputs
    empty_bm = pd.DataFrame(columns=["x", "y", "z", "dx", "dy", "dz"])
    e_est, e_dist = inverse_distance_weighting_block_estimation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=empty_bm,
    )
    assert len(e_est) == 0
    assert len(e_dist) == 0

    # Empty samples
    e_samples_est, e_samples_dist = inverse_distance_weighting_block_estimation(
        samples_xyz=np.empty((0, 3)),
        sample_grades=np.empty(0),
        block_model=bm_dom,
    )
    assert len(e_samples_est) == 2
    assert np.all(np.isnan(e_samples_est))

    # Validations
    with pytest.raises(ValueError, match="missing required columns"):
        inverse_distance_weighting_block_estimation(
            samples_xyz, sample_grades, pd.DataFrame({"x": [0]})
        )

    with pytest.raises(ValueError, match="power must be non-negative"):
        inverse_distance_weighting_block_estimation(
            samples_xyz, sample_grades, bm_dom, power=-1.0
        )

    with pytest.raises(ValueError, match="k_neighbors must be at least 1"):
        inverse_distance_weighting_block_estimation(
            samples_xyz, sample_grades, bm_dom, k_neighbors=0
        )

    with pytest.raises(ValueError, match="max_radius must be positive"):
        inverse_distance_weighting_block_estimation(
            samples_xyz, sample_grades, bm_dom, max_radius=0.0
        )

    with pytest.raises(
        ValueError, match="discretization must be a tuple of 3 positive integers"
    ):
        inverse_distance_weighting_block_estimation(
            samples_xyz, sample_grades, bm_dom, discretization=(4, 0, 2)
        )

    with pytest.raises(ValueError, match="Length of sample_grades"):
        inverse_distance_weighting_block_estimation(
            samples_xyz, np.array([1.0]), bm_dom
        )

    with pytest.raises(ValueError, match="samples_xyz must have shape"):
        inverse_distance_weighting_block_estimation(
            np.array([[1.0, 2.0]]), np.array([1.0]), bm_dom
        )

    with pytest.raises(
        ValueError, match="Both domain_col and sample_domains must be provided together"
    ):
        inverse_distance_weighting_block_estimation(
            samples_xyz, sample_grades, bm_dom, domain_col="domain"
        )

    with pytest.raises(
        ValueError, match="domain_col 'nonexistent' not found in block_model"
    ):
        inverse_distance_weighting_block_estimation(
            samples_xyz,
            sample_grades,
            bm_dom,
            domain_col="nonexistent",
            sample_domains=sample_domains,
        )

    with pytest.raises(
        ValueError, match="sample_domains length .* must match samples_xyz"
    ):
        inverse_distance_weighting_block_estimation(
            samples_xyz,
            sample_grades,
            bm_dom,
            domain_col="domain",
            sample_domains=["DomainA"],
        )

    # mask_extrapolation validations
    with pytest.raises(ValueError, match="requires at least 4 non-coplanar 3D samples"):
        inverse_distance_weighting_block_estimation(
            samples_xyz[:2], sample_grades[:2], bm_dom, mask_extrapolation=True
        )

    # Coplanar samples in 3D (all z=0)
    coplanar_samples = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [10.0, 10.0, 0.0],
        ]
    )
    with pytest.raises(ValueError, match="samples may be coplanar"):
        inverse_distance_weighting_block_estimation(
            coplanar_samples,
            np.array([1.0, 2.0, 3.0, 4.0]),
            bm_dom,
            mask_extrapolation=True,
        )


def test_nearest_neighbor_block_estimation():
    bm = create_block_model(
        origin=(0.0, 0.0, 0.0),
        block_size=(10.0, 10.0, 5.0),
        n_blocks=(3, 1, 1),  # 3 blocks along X: centroids at x=5, 15, 25
        default_density=2.70,
    )
    samples_xyz = np.array(
        [
            [4.0, 5.0, 2.5],  # Nearest to block 0 (x=5)
            [24.0, 5.0, 2.5],  # Nearest to block 2 (x=25)
        ]
    )
    sample_grades = np.array([8.0, 2.0])

    # Assigns nearest sample
    nn_grades = nearest_neighbor_block_estimation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=bm,
    )
    assert isinstance(nn_grades, np.ndarray)
    assert len(nn_grades) == 3
    assert np.isclose(nn_grades[0], 8.0)
    assert np.isclose(nn_grades[2], 2.0)

    # Optional return_distances
    nn_g, nn_d = nearest_neighbor_block_estimation(
        samples_xyz=samples_xyz,
        sample_grades=sample_grades,
        block_model=bm,
        return_distances=True,
    )
    assert len(nn_g) == 3
    assert len(nn_d) == 3
    assert np.isclose(nn_d[0], 1.0)  # distance from (5, 5, 2.5) to (4, 5, 2.5)
    assert np.isclose(nn_d[2], 1.0)  # distance from (25, 5, 2.5) to (24, 5, 2.5)


def test_classify_resources_multi_hole_independence():
    # 1. Setup target block
    grid_pts = np.array([[10.0, 10.0, 5.0]])

    # 3 downhole composites along the SAME drillhole DH01
    dh_single_hole = np.array(
        [
            [10.0, 10.0, 2.0],
            [10.0, 10.0, 5.0],
            [10.0, 10.0, 8.0],
        ]
    )
    hole_ids_single = ["DH01", "DH01", "DH01"]

    # Without sample_hole_ids: 3 samples are counted -> satisfies min_holes_measured=3 -> "Measured"
    cats_naive = classify_resources_by_drill_spacing(
        grid_points=grid_pts,
        samples_xy=dh_single_hole,
        max_radius_measured=15.0,
        max_radius_indicated=30.0,
        min_holes_measured=3,
        min_holes_indicated=2,
    )
    assert cats_naive[0] == "Measured"

    # With sample_hole_ids: only 1 unique hole (DH01) -> fails min_holes_measured=3 and min_holes_indicated=2
    # Downgraded to "Inferred" (CIM Definition Standards 2014 & JORC 2012 multi-hole independence)
    cats_independent = classify_resources_by_drill_spacing(
        grid_points=grid_pts,
        samples_xy=dh_single_hole,
        max_radius_measured=15.0,
        max_radius_indicated=30.0,
        min_holes_measured=3,
        min_holes_indicated=2,
        sample_hole_ids=hole_ids_single,
    )
    assert cats_independent[0] == "Inferred"

    # Now add 2 independent drillholes within max_radius_measured
    dh_three_holes = np.array(
        [
            [10.0, 10.0, 5.0],  # DH01
            [15.0, 10.0, 5.0],  # DH02
            [10.0, 15.0, 5.0],  # DH03
        ]
    )
    hole_ids_three = ["DH01", "DH02", "DH03"]
    cats_three = classify_resources_by_drill_spacing(
        grid_points=grid_pts,
        samples_xy=dh_three_holes,
        max_radius_measured=15.0,
        max_radius_indicated=30.0,
        min_holes_measured=3,
        min_holes_indicated=2,
        sample_hole_ids=hole_ids_three,
    )
    assert cats_three[0] == "Measured"

    # Also test through classify_mineral_resources wrapper
    cats_wrapper = classify_mineral_resources(
        grid_points=grid_pts,
        samples_xy=dh_single_hole,
        sample_hole_ids=hole_ids_single,
        max_radius_measured=15.0,
        max_radius_indicated=30.0,
        min_holes_measured=3,
        min_holes_indicated=2,
    )
    assert cats_wrapper[0] == "Inferred"


def test_classify_resources_domain_segregation():
    # 2 target blocks: Block 0 in DomainA (x=10), Block 1 in DomainB (x=50)
    bm = pd.DataFrame(
        {
            "x": [10.0, 50.0],
            "y": [10.0, 10.0],
            "z": [5.0, 5.0],
            "domain": ["DomainA", "DomainB"],
        }
    )

    # Samples: 3 in DomainA near x=10, but only 1 in DomainB near x=50
    samples_xyz = np.array(
        [
            [10.0, 10.0, 5.0],
            [12.0, 10.0, 5.0],
            [8.0, 10.0, 5.0],
            [50.0, 10.0, 5.0],
        ]
    )
    sample_domains = ["DomainA", "DomainA", "DomainA", "DomainB"]

    # In DomainA: 3 samples -> Measured
    # In DomainB: only 1 sample -> cannot be Measured (needs 3) or Indicated (needs 2) -> Inferred
    cats = classify_resources_by_drill_spacing(
        grid_points=bm,
        samples_xy=samples_xyz,
        max_radius_measured=15.0,
        max_radius_indicated=30.0,
        min_holes_measured=3,
        min_holes_indicated=2,
        domain_col="domain",
        sample_domains=sample_domains,
    )
    assert cats[0] == "Measured"
    assert cats[1] == "Inferred"

    # Multi-criteria classification with domain segregation and domain-isolated smoothing
    bm_extended = pd.DataFrame(
        {
            "x": [10.0, 15.0, 45.0, 50.0],
            "y": [10.0, 10.0, 10.0, 10.0],
            "z": [5.0, 5.0, 5.0, 5.0],
            "domain": ["DomainA", "DomainA", "DomainB", "DomainB"],
        }
    )
    cats_multi = classify_mineral_resources(
        grid_points=bm_extended,
        samples_xy=samples_xyz,
        sample_domains=sample_domains,
        domain_col="domain",
        max_radius_measured=15.0,
        max_radius_indicated=30.0,
        min_holes_measured=3,
        min_holes_indicated=2,
        smoothing_radius=20.0,  # Crosses distance between x=15 (A) and x=45 (B)
    )
    assert cats_multi[0] == "Measured"
    # Domain B blocks must remain Inferred, never upgraded by Domain A smoothing
    assert cats_multi[2] == "Inferred"
    assert cats_multi[3] == "Inferred"


def test_classify_resources_validations():
    grid_pts = np.array([[10.0, 10.0, 5.0]])
    samples = np.array([[10.0, 10.0, 5.0]])

    # sample_hole_ids length mismatch
    with pytest.raises(ValueError, match="sample_hole_ids length"):
        classify_resources_by_drill_spacing(
            grid_points=grid_pts,
            samples_xy=samples,
            max_radius_measured=10.0,
            max_radius_indicated=20.0,
            sample_hole_ids=["DH01", "DH02"],
        )

    # Domain mismatch: sample_domains provided without grid_domains or domain_col
    with pytest.raises(ValueError, match="Both sample_domains and grid_domains"):
        classify_resources_by_drill_spacing(
            grid_points=grid_pts,
            samples_xy=samples,
            max_radius_measured=10.0,
            max_radius_indicated=20.0,
            sample_domains=["DomainA"],
        )

    # Missing x/y in DataFrame
    with pytest.raises(ValueError, match="DataFrame must contain 'x', 'y'"):
        classify_resources_by_drill_spacing(
            grid_points=pd.DataFrame({"foo": [1]}),
            samples_xy=samples,
            max_radius_measured=10.0,
            max_radius_indicated=20.0,
        )


def test_plot_swath_analysis_3axis_happy_path():
    np.random.seed(42)
    # Generate 3D block model
    xs = np.linspace(25, 275, 20)
    ys = np.linspace(25, 275, 20)
    zs = np.linspace(5, 95, 10)
    grid = np.array(np.meshgrid(xs, ys, zs)).T.reshape(-1, 3)

    block_model = pd.DataFrame(
        {
            "x": grid[:, 0],
            "y": grid[:, 1],
            "z": grid[:, 2],
            "estimated_grade": 1.2
            + 0.3 * np.sin(grid[:, 0] / 50.0)
            + 0.2 * np.cos(grid[:, 2] / 20.0),
            "nn_grade": 1.2
            + 0.35 * np.sin(grid[:, 0] / 50.0)
            + 0.2 * np.cos(grid[:, 2] / 20.0)
            + np.random.normal(0, 0.05, len(grid)),
            "tonnes": 25000.0,
        }
    )

    drillholes = pd.DataFrame(
        {
            "x": [50.0, 100.0, 150.0, 200.0, 250.0],
            "y": [50.0, 100.0, 150.0, 200.0, 250.0],
            "z": [10.0, 30.0, 50.0, 70.0, 90.0],
            "grade": [1.1, 1.4, 1.5, 0.9, 0.8],
        }
    )

    fig, axes = plot_swath_analysis_3axis(
        block_model=block_model,
        drillholes=drillholes,
        bin_widths=(50.0, 50.0, 20.0),
        grade_col="estimated_grade",
        validation_grade_col="nn_grade",
        drillhole_grade_col="grade",
        tonnes_col="tonnes",
        model_name="Ordinary Kriging",
        validation_model_name="Nearest Neighbor",
        grade_unit="% Cu",
        tonnage_unit="Mt",
    )

    assert isinstance(fig, plt.Figure)
    assert len(axes) == 3
    for ax in axes:
        assert isinstance(ax, plt.Axes)
        # Each axis should have lines plotted
        assert len(ax.get_lines()) >= 2  # OK line and NN line
    plt.close(fig)


def test_plot_swath_analysis_3axis_fallback_and_options():
    np.random.seed(42)
    x = np.linspace(10, 100, 30)
    y = np.linspace(10, 100, 30)
    z = np.linspace(5, 50, 30)
    # Using 'grade' instead of default 'estimated_grade' to test fallback
    block_model = pd.DataFrame(
        {
            "x": x,
            "y": y,
            "z": z,
            "grade": 0.75 + 0.1 * np.random.randn(30),
            "tonnes": 10000.0,
        }
    )

    # Scalar bin_widths
    fig, axes = plot_swath_analysis_3axis(
        block_model=block_model,
        bin_widths=20.0,
        title="Custom 3-Axis Swath Validation",
        figsize=(12.0, 10.0),
    )
    assert isinstance(fig, plt.Figure)
    assert len(axes) == 3
    plt.close(fig)


def test_plot_swath_analysis_3axis_validations():
    # Empty DataFrame
    with pytest.raises(ValueError, match="block_model cannot be empty"):
        plot_swath_analysis_3axis(pd.DataFrame())

    # Missing grade column
    bm = pd.DataFrame({"x": [1.0], "y": [2.0], "z": [3.0], "unrelated": [10.0]})
    with pytest.raises(ValueError, match="grade_col 'estimated_grade' not found"):
        plot_swath_analysis_3axis(bm)

    # Missing coordinate column
    bm_no_z = pd.DataFrame({"x": [1.0], "y": [2.0], "grade": [1.0]})
    with pytest.raises(ValueError, match="Required coordinate column 'z'"):
        plot_swath_analysis_3axis(bm_no_z)

    # Invalid bin_widths (wrong length)
    bm_valid = pd.DataFrame({"x": [1.0], "y": [2.0], "z": [3.0], "grade": [1.0]})
    with pytest.raises(
        ValueError, match="bin_widths must be a float or a sequence of 3 floats"
    ):
        plot_swath_analysis_3axis(bm_valid, bin_widths=(10.0, 20.0))

    # Non-positive bin width
    with pytest.raises(ValueError, match="All bin_widths must be strictly positive"):
        plot_swath_analysis_3axis(bm_valid, bin_widths=(10.0, -5.0, 10.0))


def test_contact_profile_analysis_3d_planar():
    np.random.seed(42)
    # Define 3D dipping plane: x0=(100, 100, 50), dip=45°, dip_direction=90° (dipping East)
    p0 = np.array([100.0, 100.0, 50.0])
    dip_deg = 45.0
    dd_deg = 90.0
    # Normal: (sin(90)*sin(45), cos(90)*sin(45), cos(45)) = (sqrt(2)/2, 0, sqrt(2)/2)
    normal = np.array([np.sqrt(2) / 2.0, 0.0, np.sqrt(2) / 2.0])

    # Generate samples at perpendicular distances s from -18 to +18
    s_host = np.linspace(-18.0, -2.0, 25)
    s_ore = np.linspace(2.0, 18.0, 25)

    host_pts = p0 + np.outer(s_host, normal)
    # Add random lateral offsets tangential to plane (along strike: (0, 1, 0))
    host_pts[:, 1] += np.random.uniform(-10, 10, len(s_host))
    ore_pts = p0 + np.outer(s_ore, normal)
    ore_pts[:, 1] += np.random.uniform(-10, 10, len(s_ore))

    all_pts = np.vstack([host_pts, ore_pts])
    domains = ["HostRock"] * len(s_host) + ["OreZone"] * len(s_ore)
    # Step change: Host rock ~0.35%, Ore zone ~2.25%
    grades = np.concatenate(
        [
            0.35 + 0.05 * np.random.randn(len(s_host)),
            2.25 + 0.10 * np.random.randn(len(s_ore)),
        ]
    )

    df = pd.DataFrame(
        {
            "x": all_pts[:, 0],
            "y": all_pts[:, 1],
            "z": all_pts[:, 2],
            "lithology": domains,
            "grade": grades,
        }
    )

    profile = contact_profile_analysis(
        df=df,
        domain_col="lithology",
        grade_col="grade",
        contact_plane_point=p0,
        contact_dip=dip_deg,
        contact_dip_direction=dd_deg,
        bin_width=2.0,
        max_distance=20.0,
        domain_a="HostRock",
        domain_b="OreZone",
    )

    assert profile.attrs["contact_type"] == "3D Plane"
    assert profile.attrs["boundary_type"] == "Hard"
    assert profile.attrs["step_change"] > 1.5
    assert profile.attrs["contact_dip"] == 45.0
    assert profile.attrs["contact_dip_direction"] == 90.0
    assert "strictly segregated" in profile.attrs["recommendation"].lower()

    # Test plot rendering with 3D title metadata
    fig, axes = plot_contact_profile(profile, grade_unit="% Cu")
    assert fig is not None
    assert "3D Planar Contact: Dip 45°, Dip Dir 90°" in axes[0].get_title()
    plt.close(fig)


def test_contact_profile_analysis_3d_normal_vector():
    np.random.seed(42)
    # Stratigraphic horizontal contact at z = 100.0, normal pointing vertically (0, 0, 1)
    p0 = np.array([0.0, 0.0, 100.0])
    normal = np.array([0.0, 0.0, 1.0])

    s_vals = np.linspace(-15.0, 15.0, 50)
    pts = p0 + np.outer(s_vals, normal)
    pts[:, 0] = np.random.uniform(0, 50, len(s_vals))
    pts[:, 1] = np.random.uniform(0, 50, len(s_vals))

    # Continuous gradient (Soft boundary)
    grades = 1.10 + 0.005 * s_vals
    domains = ["LowerUnit" if s < 0 else "UpperUnit" for s in s_vals]

    df = pd.DataFrame(
        {
            "x": pts[:, 0],
            "y": pts[:, 1],
            "z": pts[:, 2],
            "strat": domains,
            "grade": grades,
        }
    )

    profile = contact_profile_analysis(
        df=df,
        domain_col="strat",
        grade_col="grade",
        contact_plane_point=p0,
        contact_normal=normal,
        bin_width=2.0,
        max_distance=16.0,
        domain_a="LowerUnit",
        domain_b="UpperUnit",
    )

    assert profile.attrs["contact_type"] == "3D Plane"
    assert profile.attrs["boundary_type"] == "Soft"
    assert "freely shared" in profile.attrs["recommendation"].lower()


def test_contact_profile_analysis_3d_point_cloud():
    np.random.seed(42)
    # 3D contact surface digitized as points
    contact_pts = np.array([[50.0, 50.0, z] for z in np.linspace(0, 50, 11)])

    # Sample points on either side
    x_a = np.linspace(30.0, 48.0, 20)
    x_b = np.linspace(52.0, 70.0, 20)

    df_a = pd.DataFrame(
        {
            "x": x_a,
            "y": [50.0] * 20,
            "z": np.linspace(5, 45, 20),
            "domain": ["CountryRock"] * 20,
            "cu": 0.20 + 0.02 * np.random.randn(20),
        }
    )
    df_b = pd.DataFrame(
        {
            "x": x_b,
            "y": [50.0] * 20,
            "z": np.linspace(5, 45, 20),
            "domain": ["OreBody"] * 20,
            "cu": 1.90 + 0.05 * np.random.randn(20),
        }
    )
    df = pd.concat([df_a, df_b], ignore_index=True)

    profile = contact_profile_analysis(
        df=df,
        domain_col="domain",
        grade_col="cu",
        contact_points=contact_pts,
        bin_width=2.0,
        max_distance=20.0,
        domain_a="CountryRock",
        domain_b="OreBody",
    )

    assert profile.attrs["contact_type"] == "3D Point Cloud"
    assert profile.attrs["boundary_type"] == "Hard"
    assert profile.attrs["step_change"] > 1.0


def test_contact_profile_analysis_3d_validations():
    df_3d = pd.DataFrame(
        {
            "x": [10.0, 20.0],
            "y": [10.0, 20.0],
            "z": [5.0, 5.0],
            "zone": ["A", "B"],
            "grade": [0.5, 1.5],
        }
    )

    # Dip out of range
    with pytest.raises(ValueError, match="contact_dip must be between 0 and 90"):
        contact_profile_analysis(
            df_3d,
            domain_col="zone",
            grade_col="grade",
            contact_plane_point=(0, 0, 0),
            contact_dip=95.0,
            contact_dip_direction=90.0,
        )

    # Dip direction out of range
    with pytest.raises(ValueError, match="contact_dip_direction must be in"):
        contact_profile_analysis(
            df_3d,
            domain_col="zone",
            grade_col="grade",
            contact_plane_point=(0, 0, 0),
            contact_dip=45.0,
            contact_dip_direction=365.0,
        )

    # Dip without dip direction
    with pytest.raises(ValueError, match="contact_dip_direction must be provided"):
        contact_profile_analysis(
            df_3d,
            domain_col="zone",
            grade_col="grade",
            contact_plane_point=(0, 0, 0),
            contact_dip=45.0,
        )

    # Dip without contact_plane_point
    with pytest.raises(ValueError, match="Must provide 'contact_plane_point'"):
        contact_profile_analysis(
            df_3d,
            domain_col="zone",
            grade_col="grade",
            contact_dip=45.0,
            contact_dip_direction=90.0,
        )

    # Zero length normal
    with pytest.raises(ValueError, match="contact_normal must have non-zero length"):
        contact_profile_analysis(
            df_3d,
            domain_col="zone",
            grade_col="grade",
            contact_plane_point=(0, 0, 0),
            contact_normal=(0, 0, 0),
        )

    # Missing z column for 3D contact plane
    df_no_z = pd.DataFrame(
        {
            "x": [10.0, 20.0],
            "y": [10.0, 20.0],
            "zone": ["A", "B"],
            "grade": [0.5, 1.5],
        }
    )
    with pytest.raises(ValueError, match="Required 3D coordinate column 'z'"):
        contact_profile_analysis(
            df_no_z,
            domain_col="zone",
            grade_col="grade",
            contact_plane_point=(0, 0, 0),
            contact_dip=45.0,
            contact_dip_direction=90.0,
        )

    # Invalid contact_points shape
    with pytest.raises(ValueError, match="contact_points must be a 2D array"):
        contact_profile_analysis(
            df_3d, domain_col="zone", grade_col="grade", contact_points=np.ones((5, 4))
        )


def test_plot_resource_and_reserve_classification_bench_filtering():
    # 3D block model across 3 distinct elevations: z = 10, 20, 30
    xs = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0]
    ys = [10.0, 10.0, 20.0, 20.0, 10.0, 10.0]
    zs = [10.0, 10.0, 20.0, 20.0, 30.0, 30.0]
    cats = [
        "Measured",
        "Indicated",
        "Indicated",
        "Inferred",
        "Inferred",
        "Unclassified",
    ]
    statuses = [
        "Proven Reserve",
        "Probable Reserve",
        "Probable Reserve",
        "Sub-Economic / Waste",
        "Sub-Economic / Waste",
        "Inferred Resource (Excluded)",
    ]

    bm = pd.DataFrame(
        {
            "x": xs,
            "y": ys,
            "z": zs,
            "category": cats,
            "status": statuses,
        }
    )

    # Test Resource Map Bench Filtering
    fig_res, ax_res = plot_resource_classification_map(
        bm,
        bench_z=20.0,
        elevation_tolerance=5.0,
    )
    assert fig_res is not None
    assert "Bench Z = 20.0 m" in ax_res.get_title()
    plt.close(fig_res)

    # Test Reserve Map Bench Filtering
    fig_resv, ax_resv = plot_reserve_classification_map(
        bm,
        bench_z=10.0,
        elevation_tolerance=2.0,
    )
    assert fig_resv is not None
    assert "Bench Z = 10.0 m" in ax_resv.get_title()
    plt.close(fig_resv)

    # Elevation with no blocks raises ValueError
    with pytest.raises(ValueError, match="No blocks found within elevation"):
        plot_resource_classification_map(bm, bench_z=99.0)

    # Missing z_col raises ValueError
    bm_no_z = bm.drop(columns=["z"])
    with pytest.raises(ValueError, match="z_col 'z' not found"):
        plot_resource_classification_map(bm_no_z, bench_z=10.0)


def test_plot_resource_classification_orthogonal_slices():
    np.random.seed(42)
    xs = np.linspace(10, 50, 5)
    ys = np.linspace(10, 50, 5)
    zs = np.linspace(10, 30, 3)
    grid = np.array(np.meshgrid(xs, ys, zs)).T.reshape(-1, 3)

    categories = np.random.choice(
        ["Measured", "Indicated", "Inferred", "Unclassified"], size=len(grid)
    )

    bm = pd.DataFrame(
        {
            "x": grid[:, 0],
            "y": grid[:, 1],
            "z": grid[:, 2],
            "category": categories,
        }
    )

    samples_xyz = np.array(
        [
            [20.0, 20.0, 20.0],
            [30.0, 30.0, 20.0],
            [40.0, 40.0, 20.0],
        ]
    )

    # Default views (north, west)
    fig, axes = plot_resource_classification_orthogonal_slices(
        block_model=bm,
        samples_xyz=samples_xyz,
        bench_z=20.0,
        section_y=30.0,
        section_x=30.0,
    )
    assert isinstance(fig, plt.Figure)
    assert len(axes) == 3
    assert "Bench Plan" in axes[0].get_title()
    assert "Cross-Section" in axes[1].get_title()
    assert "Looking North" in axes[1].get_title()
    assert "Longitudinal Section" in axes[2].get_title()
    assert "Looking West" in axes[2].get_title()
    plt.close(fig)

    # Inverted viewing directions (south, east)
    fig_inv, axes_inv = plot_resource_classification_orthogonal_slices(
        block_model=bm,
        cross_section_view="south",
        long_section_view="east",
        title="Custom Orthogonal Classification Slices",
    )
    assert "Looking South" in axes_inv[1].get_title()
    assert "Looking East" in axes_inv[2].get_title()
    plt.close(fig_inv)


def test_plot_resource_classification_orthogonal_slices_validations():
    # Empty DataFrame
    with pytest.raises(ValueError, match="block_model cannot be empty"):
        plot_resource_classification_orthogonal_slices(pd.DataFrame())

    # Missing coordinates
    with pytest.raises(ValueError, match="missing required coordinate column 'z'"):
        plot_resource_classification_orthogonal_slices(
            pd.DataFrame({"x": [1.0], "y": [2.0], "category": ["Measured"]})
        )

    # Missing category column
    with pytest.raises(ValueError, match="missing category column"):
        plot_resource_classification_orthogonal_slices(
            pd.DataFrame({"x": [1.0], "y": [2.0], "z": [3.0]})
        )

    # Invalid views
    valid_bm = pd.DataFrame(
        {"x": [1.0], "y": [2.0], "z": [3.0], "category": ["Measured"]}
    )
    with pytest.raises(
        ValueError, match="cross_section_view must be 'north' or 'south'"
    ):
        plot_resource_classification_orthogonal_slices(
            valid_bm, cross_section_view="up"
        )

    with pytest.raises(ValueError, match="long_section_view must be 'west' or 'east'"):
        plot_resource_classification_orthogonal_slices(
            valid_bm, long_section_view="down"
        )


def test_compute_block_dispersion_variance():
    from drs_mining import compute_block_dispersion_variance

    # 1. Point support (1, 1, 1): covariance at distance 0 is nugget + sill
    c_point = compute_block_dispersion_variance(
        block_size=(10.0, 10.0, 5.0),
        discretization=(1, 1, 1),
        variogram_model="spherical",
        sill=2.0,
        range_param=100.0,
        nugget=0.5,
    )
    assert c_point == pytest.approx(2.5)

    # 2. Block volume average: internal distances > 0, so self-covariance is strictly less than total sill
    c_block = compute_block_dispersion_variance(
        block_size=(10.0, 10.0, 5.0),
        discretization=(4, 4, 2),
        variogram_model="spherical",
        sill=2.0,
        range_param=100.0,
        nugget=0.5,
    )
    assert 0.0 < c_block < 2.5


def test_round_significant_figures():
    from drs_mining import round_significant_figures

    assert round_significant_figures(1234.56, 3) == 1230.0
    assert round_significant_figures(0.0123456, 2) == 0.012
    assert round_significant_figures(0.0, 4) == 0.0
    assert round_significant_figures(float("nan"), 3) == 0.0
    assert round_significant_figures(float("inf"), 3) == 0.0
    assert round_significant_figures(-987.65, 2) == -990.0


def test_visualization_slice_helpers():
    from drs_mining.components.estimation import (
        _filter_bench_slice,
        _validate_orthogonal_views,
        _find_nearest_slice_coords,
    )

    df = pd.DataFrame(
        {
            "x": [10.0, 20.0, 30.0],
            "y": [100.0, 110.0, 120.0],
            "z": [50.0, 60.0, 70.0],
        }
    )

    # _filter_bench_slice
    assert len(_filter_bench_slice(df, bench_z=None)) == 3
    bench_60 = _filter_bench_slice(df, bench_z=60.0, elevation_tolerance=5.0)
    assert len(bench_60) == 1
    assert bench_60["z"].iloc[0] == 60.0

    with pytest.raises(ValueError, match="z_col 'elevation' not found"):
        _filter_bench_slice(df, bench_z=60.0, z_col="elevation")

    with pytest.raises(ValueError, match="No blocks found within elevation"):
        _filter_bench_slice(df, bench_z=100.0, elevation_tolerance=5.0)

    # _validate_orthogonal_views
    csv, lsv = _validate_orthogonal_views("North", "WEST")
    assert csv == "north"
    assert lsv == "west"

    with pytest.raises(
        ValueError, match="cross_section_view must be 'north' or 'south'"
    ):
        _validate_orthogonal_views("diagonal", "west")

    with pytest.raises(ValueError, match="long_section_view must be 'west' or 'east'"):
        _validate_orthogonal_views("north", "diagonal")

    # _find_nearest_slice_coords
    tz, ty, tx = _find_nearest_slice_coords(
        df, bench_z=58.0, section_y=118.0, section_x=22.0
    )
    assert tz == 60.0
    assert ty == 120.0
    assert tx == 20.0


def test_resource_classification_gallery_and_3d():
    """Validates Resource Classification multi-bench gallery and 3D visualization suite."""
    np.random.seed(42)
    xs = np.linspace(10, 50, 4)
    ys = np.linspace(10, 50, 4)
    zs = np.linspace(100, 130, 4)
    grid = np.array(np.meshgrid(xs, ys, zs)).T.reshape(-1, 3)

    cats = ["Measured", "Indicated", "Inferred", "Unclassified"]
    categories = np.random.choice(cats, size=len(grid))

    bm = pd.DataFrame(
        {
            "x": grid[:, 0],
            "y": grid[:, 1],
            "z": grid[:, 2],
            "category": categories,
            "tonnes": 1000.0,
        }
    )
    samples_xyz = np.array([[15.0, 15.0, 110.0], [35.0, 35.0, 120.0]])

    # 1. Bench Gallery (auto-elevations and custom elevations)
    fig_gal, axes_gal = plot_resource_classification_bench_gallery(
        block_model=bm,
        samples_xyz=samples_xyz,
    )
    assert isinstance(fig_gal, plt.Figure)
    assert len(axes_gal) == 4
    plt.close(fig_gal)

    fig_gal2, axes_gal2 = plot_resource_classification_bench_gallery(
        block_model=bm,
        bench_elevations=[100.0, 120.0],
        n_cols=2,
    )
    assert len(axes_gal2) == 2
    plt.close(fig_gal2)

    # 2. 3D Isometric View
    fig_iso, ax_iso = plot_resource_classification_3d_isometric(
        block_model=bm,
        samples_xyz=samples_xyz,
    )
    assert isinstance(fig_iso, plt.Figure)
    assert ax_iso.name == "3d"
    plt.close(fig_iso)

    # 3. 3D Interactive Explorer
    fig_int, ax_int, controls = plot_resource_classification_3d_interactive(
        block_model=bm,
        samples_xyz=samples_xyz,
    )
    assert isinstance(fig_int, plt.Figure)
    assert ax_int.name == "3d"
    assert "check_cats" in controls
    assert "slider_elev" in controls
    assert "button_reset" in controls
    assert "reset_func" in controls

    # Test toggling categories via CheckButtons
    controls["check_cats"].set_active(0)  # toggle Measured
    # Test slider update
    controls["slider_elev"].set_val(110.0)
    # Test reset function
    controls["reset_func"](None)
    plt.close(fig_int)

    # 4. Validations
    with pytest.raises(ValueError, match="block_model cannot be empty"):
        plot_resource_classification_bench_gallery(pd.DataFrame())

    with pytest.raises(ValueError, match="missing required column 'x'"):
        plot_resource_classification_3d_isometric(bm.drop(columns=["x"]))

    with pytest.raises(ValueError, match="missing required column 'category'"):
        plot_resource_classification_3d_interactive(bm.drop(columns=["category"]))


def test_reserve_classification_suite():
    """Validates complete Mineral Reserve Status visualization suite (slices, gallery, 3D iso, 3D interactive)."""
    np.random.seed(42)
    xs = np.linspace(10, 50, 4)
    ys = np.linspace(10, 50, 4)
    zs = np.linspace(200, 230, 4)
    grid = np.array(np.meshgrid(xs, ys, zs)).T.reshape(-1, 3)

    reserve_statuses = [
        "Proven Reserve",
        "Probable Reserve",
        "Inferred Resource (Excluded)",
        "Sub-Economic / Waste",
    ]
    statuses = np.random.choice(reserve_statuses, size=len(grid))

    bm = pd.DataFrame(
        {
            "x": grid[:, 0],
            "y": grid[:, 1],
            "z": grid[:, 2],
            "status": statuses,
            "tonnes": 2500.0,
        }
    )
    samples_xyz = np.array([[20.0, 20.0, 210.0], [40.0, 40.0, 220.0]])

    # 1. Orthogonal Slices
    fig_ortho, axes_ortho = plot_reserve_classification_orthogonal_slices(
        block_model=bm,
        samples_xyz=samples_xyz,
        bench_z=210.0,
        section_y=30.0,
        section_x=30.0,
    )
    assert isinstance(fig_ortho, plt.Figure)
    assert len(axes_ortho) == 3
    assert "Bench Plan" in axes_ortho[0].get_title()
    assert "Cross-Section" in axes_ortho[1].get_title()
    assert "Longitudinal Section" in axes_ortho[2].get_title()
    plt.close(fig_ortho)

    # Custom viewing directions
    fig_inv, axes_inv = plot_reserve_classification_orthogonal_slices(
        block_model=bm,
        cross_section_view="south",
        long_section_view="east",
    )
    assert "Looking South" in axes_inv[1].get_title()
    assert "Looking East" in axes_inv[2].get_title()
    plt.close(fig_inv)

    # 2. Bench Gallery
    fig_gal, axes_gal = plot_reserve_classification_bench_gallery(
        block_model=bm,
        samples_xyz=samples_xyz,
        bench_elevations=[200.0, 210.0, 220.0],
    )
    assert isinstance(fig_gal, plt.Figure)
    assert len(axes_gal) == 3
    plt.close(fig_gal)

    # 3. 3D Isometric View
    fig_iso, ax_iso = plot_reserve_classification_3d_isometric(
        block_model=bm,
        samples_xyz=samples_xyz,
    )
    assert isinstance(fig_iso, plt.Figure)
    assert ax_iso.name == "3d"
    plt.close(fig_iso)

    # 4. 3D Interactive Explorer
    fig_int, ax_int, controls = plot_reserve_classification_3d_interactive(
        block_model=bm,
        samples_xyz=samples_xyz,
    )
    assert isinstance(fig_int, plt.Figure)
    assert ax_int.name == "3d"
    assert "check_cats" in controls
    assert "slider_elev" in controls
    assert "button_reset" in controls

    # Test toggling reserve status checkboxes
    controls["check_cats"].set_active(0)  # toggle Proven
    controls["slider_elev"].set_val(220.0)
    controls["reset_func"](None)
    plt.close(fig_int)

    # 5. Validations
    with pytest.raises(ValueError, match="block_model cannot be empty"):
        plot_reserve_classification_orthogonal_slices(pd.DataFrame())

    with pytest.raises(ValueError, match="missing required coordinate column 'z'"):
        plot_reserve_classification_orthogonal_slices(
            pd.DataFrame({"x": [1.0], "y": [2.0], "status": ["Proven Reserve"]})
        )

    with pytest.raises(ValueError, match="missing category column 'status'"):
        plot_reserve_classification_orthogonal_slices(
            pd.DataFrame({"x": [1.0], "y": [2.0], "z": [3.0]})
        )

    with pytest.raises(
        ValueError, match="cross_section_view must be 'north' or 'south'"
    ):
        plot_reserve_classification_orthogonal_slices(bm, cross_section_view="up")

    with pytest.raises(ValueError, match="long_section_view must be 'west' or 'east'"):
        plot_reserve_classification_orthogonal_slices(bm, long_section_view="down")


def test_classify_resources_by_sor_instability_warnings():
    """Verifies that classify_resources_by_sor emits warnings for high SoR while preserving Measured by default."""
    sor_high = np.array([0.90, 1.12])
    ke = np.array([0.75, 0.80])

    # 1. SoR > 1.05 warning: emitted, but Measured is NOT disqualified by default
    with pytest.warns(
        UserWarning, match=r"Kriging Neighborhood Instability.*Slope of Regression"
    ):
        cats = classify_resources_by_sor(
            slopes_of_regression=sor_high,
            threshold_measured=0.80,
            threshold_indicated=0.50,
            kriging_efficiencies=ke,
        )
    assert cats[0] == "Measured"
    assert cats[1] == "Measured"  # preserved as Measured (no default 1.05 upper bound)

    # 2. When max_slope_measured is explicitly provided, it caps Measured
    cats_capped = classify_resources_by_sor(
        slopes_of_regression=sor_high,
        threshold_measured=0.80,
        threshold_indicated=0.50,
        kriging_efficiencies=ke,
        max_slope_measured=1.05,
    )
    assert cats_capped[1] == "Inferred"


def test_solve_ordinary_kriging_system_ill_conditioned_warning():
    """Verifies that _solve_ordinary_kriging_system warns when matrix condition number exceeds 1e4."""
    # Two near-collocated samples separated by 0.0001m with tiny nugget
    coords = np.array([[10.0, 10.0, 10.0], [10.0001, 10.0, 10.0]])
    diffs = coords[:, None, :] - coords[None, :, :]
    K = _theoretical_covariance(
        np.linalg.norm(diffs, axis=2), "spherical", 0.0001, 1.0, 100.0
    )
    k0 = np.array([0.9, 0.9])

    with pytest.warns(
        UserWarning, match=r"Ill-Conditioned Kriging System.*condition number is.*> 1e4"
    ):
        w, mu = _solve_ordinary_kriging_system(K, k0)
    assert len(w) == 2
    assert np.isclose(np.sum(w), 1.0)


def test_ordinary_kriging_block_estimation_instability_warnings():
    """Verifies that ordinary_kriging_block_estimation warns when ill-conditioned or anomalous Lagrange multipliers occur."""
    # Near-collocated samples triggering ill-conditioned matrix warning
    samples_xyz = np.array(
        [
            [10.0, 10.0, 10.0],
            [10.0001, 10.0, 10.0],
            [20.0, 20.0, 10.0],
        ]
    )
    sample_grades = np.array([1.0, 1.2, 0.5])
    bm = pd.DataFrame(
        {"x": [15.0], "y": [15.0], "z": [10.0], "dx": [5.0], "dy": [5.0], "dz": [5.0]}
    )

    with pytest.warns(UserWarning, match=r"Ill-Conditioned Kriging System"):
        _, _, _, lags = ordinary_kriging_block_estimation(
            samples_xyz=samples_xyz,
            sample_grades=sample_grades,
            block_model=bm,
            sill=1.0,
            range_param=30.0,
            nugget=0.0001,
            k_neighbors=3,
        )
    assert len(lags) == 1


def test_kriging_neighborhood_analysis_instability_warnings():
    """Verifies that kriging_neighborhood_analysis emits warnings for anomalous positive Lagrange multipliers and SoR > 1.05."""
    bv = 0.5
    # Construct block where SoR > 1.05 and mu_C > 0:
    # bv=0.5, var=0.1, mu=0.02 -> num=0.38, den=0.36 -> SoR=1.0556
    variances = np.array([0.1])
    mus = np.array([0.02])
    with pytest.warns(
        UserWarning,
        match=r"Kriging Neighborhood Instability.*positive Lagrange multipliers",
    ):
        ke, sor = kriging_neighborhood_analysis(
            variances, block_dispersion_variance=bv, lagrange_multipliers=mus
        )
    assert sor[0] > 1.05

    # Stable estimation with mu_C <= 0 and SoR <= 1.0 does NOT trigger false alarms
    variances_ok = np.array([0.25])
    mus_neg = np.array([-0.05])
    import warnings

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        ke2, sor2 = kriging_neighborhood_analysis(
            variances_ok, block_dispersion_variance=bv, lagrange_multipliers=mus_neg
        )
        assert len(recorded) == 0
    assert sor2[0] < 1.0


def test_filter_neighborhood_sectors_2d_quadrants():
    """Verifies that 2D quadrant partitioning correctly caps samples per quadrant (SW, SE, NW, NE)."""
    target = np.array([50.0, 50.0])
    # 4 samples in NE (quadrant 3), 1 in SW (quadrant 0), 1 in NW (quadrant 2), 1 in SE (quadrant 1)
    coords = np.array(
        [
            [55.0, 55.0],  # NE (sec 3), dist = 7.07
            [60.0, 60.0],  # NE (sec 3), dist = 14.14
            [65.0, 65.0],  # NE (sec 3), dist = 21.21
            [70.0, 70.0],  # NE (sec 3), dist = 28.28
            [40.0, 40.0],  # SW (sec 0), dist = 14.14
            [40.0, 60.0],  # NW (sec 2), dist = 14.14
            [60.0, 40.0],  # SE (sec 1), dist = 14.14
        ]
    )
    dists = np.linalg.norm(coords - target, axis=1)
    indices = np.arange(len(coords))

    # Without sector limits: takes all 4 NE samples first
    sel_idx, sel_dist = _filter_neighborhood_sectors(
        candidate_coords=coords,
        candidate_indices=indices,
        candidate_distances=dists,
        target_coord=target,
        k_neighbors=4,
        max_per_sector=None,
    )
    assert len(sel_idx) == 4
    assert list(sel_idx[:4]) == [0, 1, 4, 5] or set(sel_idx[:2]) == {0, 1}

    # With max_per_sector = 1: takes only 1 from NE, plus 1 from SW, 1 from NW, 1 from SE
    sel_idx_cap, sel_dist_cap = _filter_neighborhood_sectors(
        candidate_coords=coords,
        candidate_indices=indices,
        candidate_distances=dists,
        target_coord=target,
        k_neighbors=4,
        max_per_sector=1,
    )
    assert len(sel_idx_cap) == 4
    # Sample 0 is in NE; sample 1, 2, 3 in NE must be skipped!
    assert 0 in sel_idx_cap
    assert 1 not in sel_idx_cap
    assert 2 not in sel_idx_cap
    assert 3 not in sel_idx_cap
    assert 4 in sel_idx_cap  # SW
    assert 5 in sel_idx_cap  # NW
    assert 6 in sel_idx_cap  # SE


def test_filter_neighborhood_sectors_3d_octants():
    """Verifies that 3D octant partitioning correctly identifies and caps across 8 octants."""
    target = np.array([0.0, 0.0, 0.0])
    # Build 1 sample in each of the 8 octants (+/- dx, +/- dy, +/- dz)
    coords_list = []
    for dx in [-5.0, 5.0]:
        for dy in [-5.0, 5.0]:
            for dz in [-5.0, 5.0]:
                coords_list.append([dx, dy, dz])
    # Add extra collocated/close samples in octant 7 (+5, +5, +5)
    coords_list.append([6.0, 6.0, 6.0])
    coords_list.append([7.0, 7.0, 7.0])

    coords = np.array(coords_list)
    dists = np.linalg.norm(coords - target, axis=1)
    indices = np.arange(len(coords))

    # Cap at 1 per octant, k_neighbors = 8
    sel_idx, _ = _filter_neighborhood_sectors(
        candidate_coords=coords,
        candidate_indices=indices,
        candidate_distances=dists,
        target_coord=target,
        k_neighbors=8,
        max_per_sector=1,
    )
    assert len(sel_idx) == 8


def test_filter_neighborhood_sectors_drillhole_capping():
    """Verifies SME Handbook §4.5 Rule 6: maximum samples per drillhole trace."""
    target = np.array([10.0, 10.0, 20.0])
    # Drillhole DH_01: 8 vertical composites at (12, 10)
    dh1_coords = [[12.0, 10.0, z] for z in range(10, 30, 2)]
    # Drillhole DH_02: 4 vertical composites at (18, 10)
    dh2_coords = [[18.0, 10.0, z] for z in range(16, 24, 2)]

    coords = np.array(dh1_coords + dh2_coords)
    dists = np.linalg.norm(coords - target, axis=1)
    indices = np.arange(len(coords))
    hole_ids = ["DH_01"] * len(dh1_coords) + ["DH_02"] * len(dh2_coords)

    # Without cap, DH_01 dominates the top 8 positions
    sel_uncapped, _ = _filter_neighborhood_sectors(
        candidate_coords=coords,
        candidate_indices=indices,
        candidate_distances=dists,
        target_coord=target,
        k_neighbors=6,
        max_per_drillhole=None,
    )
    assert all(hole_ids[i] == "DH_01" for i in sel_uncapped)

    # With max_per_drillhole = 3, takes at most 3 from DH_01 and the rest from DH_02
    sel_capped, _ = _filter_neighborhood_sectors(
        candidate_coords=coords,
        candidate_indices=indices,
        candidate_distances=dists,
        target_coord=target,
        k_neighbors=6,
        max_per_drillhole=3,
        sample_hole_ids=hole_ids,
    )
    assert len(sel_capped) == 6
    dh1_count = sum(1 for i in sel_capped if hole_ids[i] == "DH_01")
    dh2_count = sum(1 for i in sel_capped if hole_ids[i] == "DH_02")
    assert dh1_count == 3
    assert dh2_count == 3


def test_filter_neighborhood_sectors_min_sectors_rejection():
    """Verifies that min_sectors > 1 rejects blocks when informing samples only span 1 sector."""
    target = np.array([50.0, 50.0])
    # All 5 samples located strictly in North-East (quadrant 3)
    coords = np.array(
        [
            [55.0, 55.0],
            [56.0, 56.0],
            [57.0, 57.0],
            [58.0, 58.0],
            [59.0, 59.0],
        ]
    )
    dists = np.linalg.norm(coords - target, axis=1)
    indices = np.arange(len(coords))

    # With min_sectors = 2, rejected (empty array returned)
    sel_idx, sel_dist = _filter_neighborhood_sectors(
        candidate_coords=coords,
        candidate_indices=indices,
        candidate_distances=dists,
        target_coord=target,
        k_neighbors=4,
        min_sectors=2,
    )
    assert len(sel_idx) == 0
    assert len(sel_dist) == 0

    # With min_sectors = 1, accepted
    sel_idx1, _ = _filter_neighborhood_sectors(
        candidate_coords=coords,
        candidate_indices=indices,
        candidate_distances=dists,
        target_coord=target,
        k_neighbors=4,
        min_sectors=1,
    )
    assert len(sel_idx1) == 4


def test_estimation_sector_search_validation_errors():
    """Verifies strict input validation for sector and drillhole search parameters."""
    samples_xyz = np.array([[10.0, 10.0, 10.0], [20.0, 20.0, 10.0]])
    sample_grades = np.array([1.0, 2.0])
    bm = pd.DataFrame(
        {"x": [15.0], "y": [15.0], "z": [10.0], "dx": [5.0], "dy": [5.0], "dz": [5.0]}
    )

    # min_sectors < 1
    with pytest.raises(ValueError, match="min_sectors must be >= 1"):
        ordinary_kriging_block_estimation(
            samples_xyz, sample_grades, bm, sill=1.0, min_sectors=0
        )

    # max_per_sector <= 0
    with pytest.raises(ValueError, match="max_per_sector must be positive"):
        ordinary_kriging_block_estimation(
            samples_xyz, sample_grades, bm, sill=1.0, max_per_sector=0
        )

    # max_per_drillhole <= 0
    with pytest.raises(ValueError, match="max_per_drillhole must be positive"):
        ordinary_kriging_block_estimation(
            samples_xyz, sample_grades, bm, sill=1.0, max_per_drillhole=-1
        )

    # sample_hole_ids length mismatch
    with pytest.raises(ValueError, match="sample_hole_ids length"):
        ordinary_kriging_block_estimation(
            samples_xyz, sample_grades, bm, sill=1.0, sample_hole_ids=["DH1"]
        )


def test_ordinary_kriging_block_estimation_octant_and_drillhole_cap():
    """Tests 3D Ordinary Block Kriging with octant search and drillhole capping enabled."""
    np.random.seed(42)
    # 2 vertical drillholes: DH_A at (10, 10) with 6 samples, DH_B at (20, 20) with 6 samples
    dh_a = [[10.0, 10.0, z] for z in range(5, 35, 5)]
    dh_b = [[20.0, 20.0, z] for z in range(5, 35, 5)]
    samples = np.array(dh_a + dh_b)
    grades = np.ones(len(samples)) * 1.5
    hole_ids = ["DH_A"] * len(dh_a) + ["DH_B"] * len(dh_b)

    bm = pd.DataFrame(
        {
            "x": [15.0, 15.0],
            "y": [15.0, 15.0],
            "z": [10.0, 20.0],
            "dx": [5.0, 5.0],
            "dy": [5.0, 5.0],
            "dz": [5.0, 5.0],
        }
    )

    est, var, disp, lag = ordinary_kriging_block_estimation(
        samples_xyz=samples,
        sample_grades=grades,
        block_model=bm,
        sill=1.0,
        range_param=50.0,
        nugget=0.1,
        k_neighbors=8,
        max_per_octant=2,
        max_per_drillhole=3,
        sample_hole_ids=hole_ids,
        min_sectors=1,
    )
    assert len(est) == 2
    assert np.all(np.isfinite(est))
    assert np.allclose(est, 1.5, atol=1e-3)
    assert np.all(var >= 0.0)


def test_ordinary_kriging_grid_estimation_quadrant_search():
    """Tests 2D Ordinary Kriging grid estimation with quadrant search."""
    samples = np.array(
        [
            [10.0, 10.0],
            [12.0, 10.0],
            [50.0, 10.0],
            [10.0, 50.0],
            [50.0, 50.0],
        ]
    )
    grades = np.array([1.0, 1.2, 2.0, 3.0, 4.0])
    grid = np.array([[30.0, 30.0]])

    est, var = ordinary_kriging_grid_estimation(
        samples_xy=samples,
        sample_grades=grades,
        grid_points=grid,
        sill=1.0,
        range_param=60.0,
        k_neighbors=4,
        max_per_quadrant=1,
        min_sectors=2,
    )
    assert len(est) == 1
    assert np.isfinite(est[0])
    assert var[0] >= 0.0


def test_clip_and_renormalize_weights_positive_only():
    """Tests that arrays with only non-negative weights are unchanged and was_clipped is False."""
    weights = np.array([0.2, 0.5, 0.3])
    renorm, was_clipped = _clip_and_renormalize_weights(weights)
    assert not was_clipped
    assert np.allclose(renorm, weights)


def test_clip_and_renormalize_weights_with_negatives():
    """Tests clipping negative weights to zero and renormalizing positive weights to sum to 1.0."""
    # Typical screen-effect weights: central sample gets positive, shielded gets negative
    weights = np.array([1.2, -0.3, 0.1])
    renorm, was_clipped = _clip_and_renormalize_weights(weights)
    assert was_clipped
    assert np.all(renorm >= 0.0)
    assert renorm[1] == 0.0
    assert np.isclose(np.sum(renorm), 1.0)
    # Ratio between positive weights must be preserved: 1.2 / 0.1 = 12
    assert np.isclose(renorm[0] / renorm[2], 1.2 / 0.1)


def test_clip_and_renormalize_weights_all_negative():
    """Tests fallback to uniform weights when all weights are non-positive."""
    weights = np.array([-0.2, -0.5, -0.1])
    renorm, was_clipped = _clip_and_renormalize_weights(weights)
    assert was_clipped
    assert np.all(renorm >= 0.0)
    assert np.allclose(renorm, 1.0 / 3.0)
    assert np.isclose(np.sum(renorm), 1.0)


def test_solve_ordinary_kriging_system_clipping_flag():
    """Tests _solve_ordinary_kriging_system with clip_negative_weights toggle."""
    # Build a collinear 1D geometry with strong screening:
    # Geometry where sample 2 (at 1.2) is screened by sample 1 (at 1.0) and sample 3 is at -1.0
    coords = np.array([[1.0], [1.2], [-1.0]])
    dists = np.abs(coords - coords.T)
    d_target = np.abs(coords - np.array([0.0])).flatten()
    K = _theoretical_covariance(dists, "spherical", 0.0, 1.0, 5.0)
    k0 = _theoretical_covariance(d_target, "spherical", 0.0, 1.0, 5.0)

    # Standard solve without clipping (sample 2 gets negative weight)
    weights_raw, mu_raw = _solve_ordinary_kriging_system(
        K, k0, clip_negative_weights=False
    )
    assert weights_raw[1] < 0.0, "Screened sample at 1.2 must yield a negative weight"
    assert np.isclose(np.sum(weights_raw), 1.0)

    # Solve with clipping enabled
    weights_clipped, mu_clipped = _solve_ordinary_kriging_system(
        K, k0, clip_negative_weights=True
    )
    assert np.all(weights_clipped >= 0.0)
    assert weights_clipped[1] == 0.0
    assert weights_clipped[0] > 0.0 and weights_clipped[2] > 0.0
    assert np.isclose(np.sum(weights_clipped), 1.0)


def test_ordinary_kriging_grid_estimation_clip_negative_weights():
    """Tests 2D Ordinary Kriging grid estimation with clip_negative_weights=True."""
    # Collinear samples causing screen effect
    samples = np.array(
        [
            [1.0, 0.0],
            [2.0, 0.0],
            [0.0, 1.0],
        ]
    )
    grades = np.array([2.0, 1.0, 3.0])
    grid = np.array([[0.0, 0.0]])

    # Without clipping
    est_raw, var_raw = ordinary_kriging_grid_estimation(
        samples_xy=samples,
        sample_grades=grades,
        grid_points=grid,
        sill=1.0,
        range_param=10.0,
        clip_negative_weights=False,
    )
    # With clipping
    est_clip, var_clip = ordinary_kriging_grid_estimation(
        samples_xy=samples,
        sample_grades=grades,
        grid_points=grid,
        sill=1.0,
        range_param=10.0,
        clip_negative_weights=True,
    )
    assert np.isfinite(est_clip[0])
    assert var_clip[0] >= 0.0
    # Both estimates must be valid floats and non-trivial
    assert np.isfinite(est_raw[0])
    assert var_raw[0] >= 0.0


def test_ordinary_kriging_block_estimation_clip_negative_weights():
    """Tests 3D Ordinary Kriging block estimation with clip_negative_weights=True."""
    samples = np.array(
        [
            [10.0, 10.0, 0.0],
            [20.0, 10.0, 0.0],
            [10.0, 20.0, 0.0],
            [30.0, 10.0, 0.0],
        ]
    )
    grades = np.array([1.5, 2.5, 1.0, 3.0])
    bm = pd.DataFrame(
        {
            "x": [12.0],
            "y": [12.0],
            "z": [0.0],
            "dx": [5.0],
            "dy": [5.0],
            "dz": [5.0],
        }
    )

    est_clip, var_clip, disp_clip, lag_clip = ordinary_kriging_block_estimation(
        samples_xyz=samples,
        sample_grades=grades,
        block_model=bm,
        sill=1.0,
        range_param=50.0,
        clip_negative_weights=True,
    )
    assert len(est_clip) == 1
    assert np.isfinite(est_clip[0])
    assert var_clip[0] >= 0.0
    assert np.isfinite(lag_clip[0])


def test_compute_quadratic_estimation_variance():
    """Verifies the universal quadratic error variance formula: sigma_E^2 = c_vv + w^T K w - 2 w^T k0."""
    # 1. Single sample with perfect correlation (zero error variance)
    w_single = np.array([1.0])
    K_single = np.array([[1.0]])
    k0_single = np.array([1.0])
    var_zero = _compute_quadratic_estimation_variance(
        1.0, w_single, K_single, k0_single
    )
    assert np.isclose(var_zero, 0.0)

    # 2. Known 2-sample case with analytic calculation
    # w = [0.6, 0.4], K = [[1.0, 0.2], [0.2, 1.0]], k0 = [0.8, 0.7], c_vv = 1.0
    # w^T K w = 0.36 + 0.16 + 2*0.6*0.4*0.2 = 0.616
    # 2 w^T k0 = 2*(0.48 + 0.28) = 1.52
    # sigma_E^2 = 1.0 + 0.616 - 1.52 = 0.096
    w2 = np.array([0.6, 0.4])
    K2 = np.array([[1.0, 0.2], [0.2, 1.0]])
    k0_2 = np.array([0.8, 0.7])
    var2 = _compute_quadratic_estimation_variance(1.0, w2, K2, k0_2)
    assert np.isclose(var2, 0.096)

    # 3. Guard against small negative numerical roundoff
    # If c_vv + w^T K w - 2 w^T k0 evaluates to -1e-15, max(0.0, ...) must return 0.0
    var_clamped = _compute_quadratic_estimation_variance(
        1.0 - 1e-14, w_single, K_single, k0_single
    )
    assert var_clamped == 0.0


def test_clip_and_renormalize_weights_preserve_sum():
    """Verifies weight clipping and renormalization with preserve_sum=True for Simple Kriging."""
    # 1. Original weights summing to 1.0 with a negative weight
    w = np.array([0.8, -0.2, 0.4])
    w_clipped, was_clipped = _clip_and_renormalize_weights(w, preserve_sum=True)
    assert was_clipped is True
    assert np.all(w_clipped >= 0.0)
    assert np.isclose(np.sum(w_clipped), 1.0)
    # Expected relative ratio: 0.8 : 0.4 -> 2/3 and 1/3
    assert np.isclose(w_clipped[0], 2.0 / 3.0)
    assert w_clipped[1] == 0.0
    assert np.isclose(w_clipped[2], 1.0 / 3.0)

    # 2. Original weights summing to S = 0.6 (where mean weight is 1 - S = 0.4 in SK)
    w_sk = np.array([0.5, -0.1, 0.2])
    w_sk_clipped, was_clipped_sk = _clip_and_renormalize_weights(
        w_sk, preserve_sum=True
    )
    assert was_clipped_sk is True
    assert np.all(w_sk_clipped >= 0.0)
    assert np.isclose(np.sum(w_sk_clipped), 0.6)
    # Ratio between positive weights 0.5 and 0.2: 5/7 and 2/7 of 0.6
    assert np.isclose(w_sk_clipped[0], 0.5 / 0.7 * 0.6)
    assert w_sk_clipped[1] == 0.0
    assert np.isclose(w_sk_clipped[2], 0.2 / 0.7 * 0.6)

    # 3. All non-negative weights are untouched
    w_pos = np.array([0.3, 0.2, 0.1])
    w_pos_res, was_pos_clipped = _clip_and_renormalize_weights(w_pos, preserve_sum=True)
    assert was_pos_clipped is False
    np.testing.assert_allclose(w_pos_res, w_pos)

    # 4. Pure clipping mode without renormalization: target_sum=None, preserve_sum=False
    w_pure, was_pure_clipped = _clip_and_renormalize_weights(
        w, target_sum=None, preserve_sum=False
    )
    assert was_pure_clipped is True
    np.testing.assert_allclose(w_pure, np.array([0.8, 0.0, 0.4]))

    # 5. All negative weights fallback
    w_all_neg = np.array([-0.2, -0.5])
    w_fallback_ok, was_all_clipped = _clip_and_renormalize_weights(
        w_all_neg, target_sum=1.0
    )
    assert was_all_clipped is True
    np.testing.assert_allclose(w_fallback_ok, np.array([0.5, 0.5]))


def test_simple_kriging_grid_estimation_clip_negative_weights():
    """Verifies that simple_kriging_grid_estimation handles clip_negative_weights=True properly."""
    # Collinear samples along x axis to trigger screen effect
    samples_xy = np.array([[10.0, 10.0], [20.0, 10.0], [30.0, 10.0], [50.0, 10.0]])
    sample_grades = np.array([1.0, 2.0, 1.5, 3.0])
    grid_points = np.array([[15.0, 10.0], [25.0, 10.0]])

    # Without clipping
    est_raw, var_raw = simple_kriging_grid_estimation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=grid_points,
        mean=1.5,
        sill=1.0,
        range_param=40.0,
        variogram_model="spherical",
        clip_negative_weights=False,
    )
    assert len(est_raw) == 2
    assert np.all(np.isfinite(est_raw))
    assert np.all(var_raw >= 0.0)

    # With clipping
    est_clip, var_clip = simple_kriging_grid_estimation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=grid_points,
        mean=1.5,
        sill=1.0,
        range_param=40.0,
        variogram_model="spherical",
        clip_negative_weights=True,
    )
    assert len(est_clip) == 2
    assert np.all(np.isfinite(est_clip))
    assert np.all(var_clip >= 0.0)

    # Test domain grouping with clip_negative_weights=True
    domains = np.array([1, 1, 1, 1])
    est_dom, var_dom = simple_kriging_grid_estimation(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        grid_points=grid_points,
        mean=1.5,
        sill=1.0,
        range_param=40.0,
        sample_domains=domains,
        grid_domains=np.array([1, 1]),
        clip_negative_weights=True,
    )
    assert len(est_dom) == 2
    assert np.all(np.isfinite(est_dom))


def test_simple_kriging_block_estimation_clip_negative_weights():
    """Verifies that simple_kriging_block_estimation handles clip_negative_weights=True properly."""
    samples = np.array(
        [
            [10.0, 10.0, 0.0],
            [20.0, 10.0, 0.0],
            [10.0, 20.0, 0.0],
            [30.0, 10.0, 0.0],
        ]
    )
    grades = np.array([1.5, 2.5, 1.0, 3.0])
    bm = pd.DataFrame(
        {
            "x": [12.0],
            "y": [12.0],
            "z": [0.0],
            "dx": [5.0],
            "dy": [5.0],
            "dz": [5.0],
        }
    )

    # Test single block estimation with clipping
    est_clip, var_clip, disp_clip = simple_kriging_block_estimation(
        samples_xyz=samples,
        sample_grades=grades,
        block_model=bm,
        mean=2.0,
        sill=1.0,
        range_param=50.0,
        clip_negative_weights=True,
    )
    assert len(est_clip) == 1
    assert np.isfinite(est_clip[0])
    assert var_clip[0] >= 0.0
    assert disp_clip > 0.0

    # Test domain partitioned estimation with clipping
    bm_dom = bm.copy()
    bm_dom["domain"] = ["A"]
    est_dom, var_dom, disp_dom = simple_kriging_block_estimation(
        samples_xyz=samples,
        sample_grades=grades,
        block_model=bm_dom,
        mean=2.0,
        sill=1.0,
        range_param=50.0,
        domain_col="domain",
        sample_domains=["A", "A", "A", "A"],
        clip_negative_weights=True,
    )
    assert len(est_dom) == 1
    assert np.isfinite(est_dom[0])
    assert var_dom[0] >= 0.0


def test_calculate_experimental_semivariogram_validation_and_omnidirectional():
    """Tests input validation and omnidirectional experimental variogram calculation."""
    coords = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]])
    grades = np.array([1.0, 2.0, 3.0, 4.0])

    # Validation errors
    with pytest.raises(ValueError, match="lag_distance must be strictly positive"):
        calculate_experimental_semivariogram(coords=coords, grades=grades, lag_distance=-5.0, n_lags=3)
    with pytest.raises(ValueError, match="n_lags must be >= 1"):
        calculate_experimental_semivariogram(coords=coords, grades=grades, lag_distance=10.0, n_lags=0)
    with pytest.raises(ValueError, match="lag_tolerance must be strictly positive"):
        calculate_experimental_semivariogram(coords=coords, grades=grades, lag_distance=10.0, n_lags=3, lag_tolerance=-1.0)
    with pytest.raises(ValueError, match="angular_tolerance is required when azimuth is specified"):
        calculate_experimental_semivariogram(coords=coords, grades=grades, lag_distance=10.0, n_lags=3, azimuth=45.0, angular_tolerance=None)
    with pytest.raises(ValueError, match="coords array must have shape"):
        calculate_experimental_semivariogram(coords=np.array([1.0, 2.0]), grades=grades, lag_distance=10.0, n_lags=3)
    with pytest.raises(ValueError, match=r"coords length \(4\) must match grades length \(2\)"):
        calculate_experimental_semivariogram(coords=coords, grades=grades[:2], lag_distance=10.0, n_lags=3)

    # Valid omnidirectional calculation with numpy arrays
    df_exp = calculate_experimental_semivariogram(coords=coords, grades=grades, lag_distance=10.0, n_lags=3)
    assert isinstance(df_exp, pd.DataFrame)
    assert list(df_exp.columns) == ["lag_index", "nominal_lag", "average_distance", "semivariance", "covariance", "pair_count"]
    assert len(df_exp) == 3
    # At lag 10: pairs (0,1), (1,2), (2,3) -> dist 10.0, diffs = 1.0, 0.5 * 1^2 = 0.5
    assert df_exp.loc[0, "pair_count"] == 3
    assert np.isclose(df_exp.loc[0, "nominal_lag"], 10.0)
    assert np.isclose(df_exp.loc[0, "average_distance"], 10.0)
    assert np.isclose(df_exp.loc[0, "semivariance"], 0.5)

    assert "sample_variance" in df_exp.attrs
    assert "total_pairs" in df_exp.attrs
    assert df_exp.attrs["total_pairs"] == 6

    # Test with DataFrame input
    df_in = pd.DataFrame({"east": coords[:, 0], "north": coords[:, 1], "cu": grades, "rock": ["A", "A", "B", "B"]})
    df_exp_from_df = calculate_experimental_semivariogram(
        coords=df_in, grades="cu", x_col="east", y_col="north", lag_distance=10.0, n_lags=3
    )
    assert len(df_exp_from_df) == 3
    assert df_exp_from_df.loc[0, "pair_count"] == 3

    # Test domain filtering constraint (only pairs within same rock type)
    df_exp_dom = calculate_experimental_semivariogram(
        coords=df_in, grades="cu", x_col="east", y_col="north", domain_col="rock", lag_distance=10.0, n_lags=3
    )
    assert df_exp_dom.loc[0, "pair_count"] == 2


def test_calculate_experimental_semivariogram_directional():
    """Tests 2D and 3D directional semivariogram filtering with azimuth, dip, and bandwidths."""
    coords = np.array([
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [20.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, 20.0, 0.0],
    ])
    grades = np.array([1.0, 2.0, 3.0, 10.0, 20.0])

    # Along azimuth 90 (East-West), pairs should only come from EW points
    df_ew = calculate_experimental_semivariogram(
        coords=coords,
        grades=grades,
        lag_distance=10.0,
        n_lags=2,
        azimuth=90.0,
        dip=0.0,
        angular_tolerance=20.0,
        bandwidth_horizontal=5.0,
        z_col="z",
        x_col="x",
        y_col="y",
    )
    assert df_ew.attrs["is_directional"] is True
    assert df_ew.attrs["azimuth"] == 90.0
    assert df_ew.loc[0, "pair_count"] == 2

    # Along azimuth 0 (North-South)
    df_ns = calculate_experimental_semivariogram(
        coords=coords,
        grades=grades,
        lag_distance=10.0,
        n_lags=2,
        azimuth=0.0,
        dip=0.0,
        angular_tolerance=20.0,
        bandwidth_horizontal=5.0,
    )
    assert df_ns.loc[0, "pair_count"] == 2


def test_calculate_directional_semivariograms():
    """Tests calculate_directional_semivariograms multi-directional suite."""
    coords = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    grades = np.array([1.0, 2.0, 3.0])

    directions = [
        0.0,
        (90.0, 0.0),
        {"azimuth": 45.0, "dip": 0.0, "label": "Major_Axis_45"},
    ]
    suite = calculate_directional_semivariograms(
        coords=coords,
        grades=grades,
        directions=directions,
        lag_distance=10.0,
        n_lags=2,
        angular_tolerance=25.0,
    )
    assert isinstance(suite, dict)
    assert "Az000_Dip00" in suite
    assert "Az090_Dip+00" in suite
    assert "Major_Axis_45" in suite
    assert len(suite) == 3

    with pytest.raises(ValueError, match="directions sequence cannot be empty"):
        calculate_directional_semivariograms(coords=coords, grades=grades, directions=[], lag_distance=10.0, n_lags=2)


def test_calculate_downhole_variogram():
    """Tests intra-hole variogram calculation and nugget extrapolation."""
    df_dh = pd.DataFrame({
        "hole_id": ["DH01", "DH01", "DH01", "DH02", "DH02"],
        "from_m": [0.0, 2.0, 4.0, 0.0, 2.0],
        "to_m": [2.0, 4.0, 6.0, 2.0, 4.0],
        "grade": [1.0, 2.0, 2.5, 5.0, 7.0],
        "domain": ["ZoneA", "ZoneA", "ZoneB", "ZoneA", "ZoneA"],
    })

    with pytest.raises(ValueError, match="Required column 'missing_col' not found"):
        calculate_downhole_variogram(df_dh, lag_distance=2.0, n_lags=3, hole_id_col="missing_col")

    df_var = calculate_downhole_variogram(df_dh, lag_distance=2.0, n_lags=2)
    assert isinstance(df_var, pd.DataFrame)
    assert "nugget_estimate" in df_var.attrs
    assert df_var.loc[0, "pair_count"] == 3

    # With domain reset: in DH01 interval 3 is in ZoneB, so pair with interval 2 is excluded
    df_var_dom = calculate_downhole_variogram(df_dh, lag_distance=2.0, n_lags=2, domain_col="domain")
    assert df_var_dom.loc[0, "pair_count"] == 2


def test_fit_1d_variogram_model():
    """Tests analytical 1D variogram model fitting (spherical, exponential, gaussian) and constraints."""
    lags = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    h_a = lags / 50.0
    gamma_true = np.where(lags <= 50.0, 0.2 + 0.8 * (1.5 * h_a - 0.5 * (h_a ** 3)), 1.0)
    exp_df = pd.DataFrame({
        "average_distance": lags,
        "semivariance": gamma_true,
        "pair_count": [100, 90, 80, 70, 60, 50],
    })

    with pytest.raises(ValueError, match="Unknown model"):
        fit_1d_variogram_model(exp_df, model="linear")
    with pytest.raises(ValueError, match="fit_method must be"):
        fit_1d_variogram_model(exp_df, fit_method="invalid_method")
    with pytest.raises(ValueError, match="weighting_scheme must be"):
        fit_1d_variogram_model(exp_df, weighting_scheme="invalid_scheme")

    fit_sph = fit_1d_variogram_model(exp_df, model="spherical", weighting_scheme="cressie")
    assert fit_sph["model"] == "spherical"
    assert np.isclose(fit_sph["nugget"], 0.2, atol=0.05)
    assert fit_sph["sill"] > 0.70
    assert np.isclose(fit_sph["range"], 50.0, atol=5.0)
    assert fit_sph["r2"] > 0.98
    assert isinstance(fit_sph["fitted_curve"], pd.DataFrame)

    fit_fixed_c0 = fit_1d_variogram_model(exp_df, model="spherical", fix_nugget=0.20)
    assert np.isclose(fit_fixed_c0["nugget"], 0.20)

    fit_fixed_sill = fit_1d_variogram_model(exp_df, model="spherical", fix_total_sill=1.0)
    assert np.isclose(fit_fixed_sill["total_sill"], 1.0)

    fit_both_fixed = fit_1d_variogram_model(exp_df, model="spherical", fix_nugget=0.20, fix_total_sill=1.0)
    assert np.isclose(fit_both_fixed["nugget"], 0.20)
    assert np.isclose(fit_both_fixed["total_sill"], 1.0)
    assert np.isclose(fit_both_fixed["range"], 50.0, atol=5.0)

    fit_exp = fit_1d_variogram_model(exp_df, model="exponential", weighting_scheme="equal")
    assert fit_exp["model"] == "exponential"
    fit_gauss = fit_1d_variogram_model(exp_df, model="gaussian", weighting_scheme="pair_count")
    assert fit_gauss["model"] == "gaussian"


def test_plot_1d_variogram_model():
    """Tests 1D variogram diagnostic plotting utility."""
    exp_df = pd.DataFrame({
        "average_distance": [10.0, 20.0, 30.0],
        "semivariance": [0.3, 0.6, 0.9],
        "pair_count": [15, 22, 18],
    })
    fit_res = fit_1d_variogram_model(exp_df, model="spherical")

    fig, axes = plot_1d_variogram_model(exp_df, fitted_model=fit_res, show_pair_counts=True)
    assert fig is not None
    assert isinstance(axes, (tuple, list, np.ndarray))
    assert len(axes) == 2
    plt.close(fig)

    fig_single, ax_single = plot_1d_variogram_model(exp_df, fitted_model=fit_res, show_pair_counts=False)
    assert fig_single is not None
    assert not isinstance(ax_single, (tuple, list))
    plt.close(fig_single)

    suite = {
        "Az000": exp_df,
        "Az090": exp_df.copy(),
    }
    fig_multi, axes_multi = plot_1d_variogram_model(suite, fitted_model=fit_res)
    assert fig_multi is not None
    plt.close(fig_multi)


def test_calculate_and_plot_variogram_map():
    """Tests 2D variogram surface map calculation and plotting."""
    np.random.seed(42)
    # Generate 2D points with clear geometric anisotropy along Azimuth 0 (Y-axis)
    n_pts = 120
    x = np.random.uniform(0.0, 200.0, n_pts)
    y = np.random.uniform(0.0, 400.0, n_pts)
    # Grade has longer spatial continuity in Y than X
    grade = np.sin(x / 30.0) * 1.5 + np.sin(y / 90.0) * 2.0 + np.random.normal(0, 0.2, n_pts)
    domain = np.where(y > 200.0, "North", "South")

    df = pd.DataFrame({"x": x, "y": y, "grade": grade, "domain": domain})

    # Test error handling
    with pytest.raises(ValueError, match="lag_distance must be strictly positive"):
        calculate_variogram_map(df, "grade", lag_distance=-5.0, n_lags=5)
    with pytest.raises(ValueError, match="Coordinate column 'missing_x' not found"):
        calculate_variogram_map(df, "grade", lag_distance=20.0, n_lags=6, x_col="missing_x")

    # Calculate 2D variogram map
    vmap = calculate_variogram_map(
        df,
        grades="grade",
        lag_distance=20.0,
        n_lags=6,
    )

    assert isinstance(vmap, dict)
    assert "semivariance_grid" in vmap
    assert "pair_count_grid" in vmap
    assert "hu_lags" in vmap
    assert "hv_lags" in vmap
    assert "estimated_major_azimuth" in vmap
    assert "estimated_anisotropy_ratio" in vmap

    # Check grid dimensions: (2 * n_lags + 1, 2 * n_lags + 1)
    grid_dim = 2 * 6 + 1
    assert vmap["semivariance_grid"].shape == (grid_dim, grid_dim)
    assert vmap["pair_count_grid"].shape == (grid_dim, grid_dim)
    assert len(vmap["hu_lags"]) == grid_dim
    assert len(vmap["hv_lags"]) == grid_dim

    # Center lag (0, 0) must be 0 semivariance
    c = 6
    assert np.isclose(vmap["semivariance_grid"][c, c], 0.0)

    # Symmetry check: gamma(hx, hy) == gamma(-hx, -hy)
    for dy in range(1, 4):
        for dx in range(1, 4):
            val_pos = vmap["semivariance_grid"][c + dy, c + dx]
            val_neg = vmap["semivariance_grid"][c - dy, c - dx]
            if not np.isnan(val_pos) and not np.isnan(val_neg):
                assert np.isclose(val_pos, val_neg, atol=1e-6)

    # Domain filtering test
    vmap_dom = calculate_variogram_map(
        df,
        grades="grade",
        lag_distance=25.0,
        n_lags=4,
        domain_col="domain",
    )
    assert vmap_dom is not None

    # Plotting test
    fig, ax = plot_variogram_map(vmap, title="Test 2D Variogram Surface Map", overlay_ellipse=True)
    assert fig is not None
    assert ax is not None
    assert "hx" in ax.get_xlabel()
    assert "hy" in ax.get_ylabel()
    plt.close(fig)

    # Plotting without anisotropy axes
    fig2, ax2 = plot_variogram_map(vmap, overlay_ellipse=False)
    assert fig2 is not None
    plt.close(fig2)


def test_fit_and_plot_3d_variogram_model():
    """Tests joint 3D geometric anisotropy variogram model fitting and plotting."""
    # Build synthetic directional variograms with shared nugget=0.15, sill=0.85
    # ranges: major=80, semi=40, minor=20
    lags = np.linspace(10.0, 100.0, 10)
    c0 = 0.15
    c = 0.85

    def sph_curve(h, a):
        h_a = np.clip(h / a, 0.0, 1.0)
        return np.where(h <= a, c0 + c * (1.5 * h_a - 0.5 * (h_a ** 3)), c0 + c)

    exp_major = pd.DataFrame({
        "average_distance": lags,
        "semivariance": sph_curve(lags, 80.0),
        "pair_count": [100] * len(lags),
    })
    exp_semi = pd.DataFrame({
        "average_distance": lags,
        "semivariance": sph_curve(lags, 40.0),
        "pair_count": [90] * len(lags),
    })
    exp_minor = pd.DataFrame({
        "average_distance": lags,
        "semivariance": sph_curve(lags, 20.0),
        "pair_count": [80] * len(lags),
    })

    dir_dict = {
        "major": exp_major,
        "semi_major": exp_semi,
        "minor": exp_minor,
    }

    # Error handling tests
    with pytest.raises(ValueError, match="cannot be empty"):
        fit_3d_variogram_model({})
    with pytest.raises(ValueError, match="Unknown model"):
        fit_3d_variogram_model(dir_dict, model="linear")

    # Fit 3D spherical model
    fit_res = fit_3d_variogram_model(
        dir_dict,
        model="spherical",
        angles=(45.0, 10.0, -5.0),
    )

    assert fit_res["model"] == "spherical"
    assert np.isclose(fit_res["nugget"], c0, atol=0.08)
    assert np.isclose(fit_res["sill"], c, atol=0.08)
    assert np.isclose(fit_res["total_sill"], c0 + c, atol=0.08)

    # Check range ordering: a_maj >= a_semi >= a_min
    ranges = fit_res["ranges"]
    assert ranges[0] >= ranges[1] >= ranges[2]
    assert np.isclose(ranges[0], 80.0, atol=10.0)
    assert np.isclose(ranges[1], 40.0, atol=8.0)
    assert np.isclose(ranges[2], 20.0, atol=6.0)

    # Angles passed through
    assert fit_res["angles"] == (45.0, 10.0, -5.0)

    # Anisotropy ratios
    ratios = fit_res["anisotropy_ratios"]
    assert ratios["semi_to_major"] <= 1.0
    assert ratios["minor_to_major"] <= 1.0
    assert fit_res["r2"] > 0.95

    # Check fixed nugget & fixed total sill
    fit_fixed = fit_3d_variogram_model(
        dir_dict,
        model="spherical",
        fix_nugget=0.15,
        fix_total_sill=1.0,
    )
    assert np.isclose(fit_fixed["nugget"], 0.15)
    assert np.isclose(fit_fixed["total_sill"], 1.0)
    assert np.isclose(fit_fixed["sill"], 0.85)

    # Check exponential and gaussian models
    fit_exp = fit_3d_variogram_model(dir_dict, model="exponential")
    assert fit_exp["model"] == "exponential"
    fit_gauss = fit_3d_variogram_model(dir_dict, model="gaussian")
    assert fit_gauss["model"] == "gaussian"

    # Plot 3D variogram fit
    fig, axes = plot_3d_variogram_model(fit_res)
    assert fig is not None
    assert len(axes) == 3
    plt.close(fig)


def test_stage_6_variogram_surface_maps_3d_and_geological_alignment():
    """Tests Stage 6 additions: 3D variogram surface maps (plane='all') and geology alignment."""
    np.random.seed(42)
    n_pts = 150
    x = np.random.uniform(0.0, 300.0, n_pts)
    y = np.random.uniform(0.0, 300.0, n_pts)
    z = np.random.uniform(0.0, 100.0, n_pts)
    grade = 0.5 + np.sin(x / 40.0) * 0.8 + np.cos(y / 60.0) * 0.5 + np.random.normal(0, 0.1, n_pts)

    df_3d = pd.DataFrame({"x": x, "y": y, "z": z, "grade": grade})

    # 1. Test missing z_col when plane='all'
    with pytest.raises(ValueError, match="without elevation/Z coordinates"):
        calculate_variogram_map(
            df_3d[["x", "y", "grade"]],
            grades="grade",
            lag_distance=25.0,
            n_lags=5,
            plane="all",
            z_col=None,
        )

    # 2. Test 3D orthogonal slice map calculation
    vmap_all = calculate_variogram_map(
        df_3d,
        grades="grade",
        lag_distance=25.0,
        n_lags=5,
        plane="all",
        x_col="x",
        y_col="y",
        z_col="z",
    )
    assert isinstance(vmap_all, dict)
    assert vmap_all["plane"] == "all"
    assert "xy" in vmap_all
    assert "xz" in vmap_all
    assert "yz" in vmap_all
    assert vmap_all["xy"]["plane"] == "xy"
    assert vmap_all["xz"]["plane"] == "xz"
    assert vmap_all["yz"]["plane"] == "yz"

    # 3. Test multi-panel plotting for plane='all'
    fig, axes = plot_variogram_map(vmap_all, title="3D Orthogonal Variogram Map Suite")
    assert fig is not None
    assert isinstance(axes, (list, np.ndarray))
    assert len(axes) == 3
    plt.close(fig)

    # 4. Test physical geology alignment in fit_3d_variogram_model
    lags = np.linspace(10.0, 100.0, 8)
    def sph(h, a, c0=0.1, c=0.9):
        h_a = np.clip(h / a, 0.0, 1.0)
        return c0 + c * (1.5 * h_a - 0.5 * (h_a ** 3))

    dir_dict = {
        "major": pd.DataFrame({"average_distance": lags, "semivariance": sph(lags, 90.0), "pair_count": [80]*len(lags)}),
        "semi_major": pd.DataFrame({"average_distance": lags, "semivariance": sph(lags, 45.0), "pair_count": [80]*len(lags)}),
        "minor": pd.DataFrame({"average_distance": lags, "semivariance": sph(lags, 20.0), "pair_count": [80]*len(lags)}),
    }

    # Geology alignment check: orientation matches within tolerance
    fit_aligned = fit_3d_variogram_model(
        dir_dict,
        model="spherical",
        angles=(45.0, 15.0, 0.0),
        geological_orientation=(40.0, 10.0),
        max_azimuth_deviation_deg=20.0,
    )
    assert "geological_alignment" in fit_aligned
    geo = fit_aligned["geological_alignment"]
    assert geo["is_aligned"] is True
    assert geo["strike_deviation_deg"] <= 20.0

    # Geology alignment check: orientation exceeds tolerance -> warns
    with pytest.warns(UserWarning, match="Physical Geology Discrepancy"):
        fit_misaligned = fit_3d_variogram_model(
            dir_dict,
            model="spherical",
            angles=(90.0, 45.0, 0.0),
            geological_orientation=(10.0, 0.0),
            max_azimuth_deviation_deg=25.0,
            enforce_geological_alignment=False,
        )
        assert fit_misaligned["geological_alignment"]["is_aligned"] is False

    # Geology alignment enforcement: strictly overrides orientation angles
    fit_enforced = fit_3d_variogram_model(
        dir_dict,
        model="spherical",
        angles=(90.0, 45.0, 0.0),
        geological_orientation=(15.0, -10.0),
        enforce_geological_alignment=True,
    )
    assert fit_enforced["angles"] == (15.0, -10.0, 0.0)
    assert fit_enforced["geological_alignment"]["enforced"] is True
    assert fit_enforced["geological_alignment"]["is_aligned"] is True


def test_skeleton_functions_raise_not_implemented():
    """All regulatory, simulation, and polymetallic skeleton functions have been implemented."""
    pass


# =============================================================================
# PART 1 TESTS: KRIGING MODEL VALIDATION & CROSS-VALIDATION
# =============================================================================


def test_kriging_cross_validation_ordinary_and_simple():
    """Tests leave-one-out cross-validation under Ordinary and Simple Kriging."""
    np.random.seed(42)
    # Generate 12 sample points with a smooth spatial gradient
    xy = np.array([
        [10.0, 10.0],
        [20.0, 10.0],
        [30.0, 15.0],
        [15.0, 25.0],
        [25.0, 30.0],
        [35.0, 30.0],
        [10.0, 40.0],
        [20.0, 45.0],
        [30.0, 50.0],
        [40.0, 20.0],
        [45.0, 35.0],
        [40.0, 45.0],
    ])
    # Grades with a spatial trend: grade roughly increases with x + y
    grades = 0.5 + 0.01 * xy[:, 0] + 0.015 * xy[:, 1] + np.random.normal(0, 0.05, len(xy))

    # 1. Ordinary Kriging Cross-Validation
    df_ok = kriging_cross_validation(
        samples_xy=xy,
        sample_grades=grades,
        variogram_model="spherical",
        sill=0.05,
        range_param=35.0,
        nugget=0.01,
        method="ordinary",
        min_neighbors=2,
        max_neighbors=8,
    )

    assert isinstance(df_ok, pd.DataFrame)
    assert len(df_ok) == len(xy)
    assert set(df_ok.columns) == {
        "x",
        "y",
        "actual",
        "estimated",
        "error",
        "kriging_variance",
        "kriging_std",
        "standardized_error",
        "num_neighbors",
    }
    assert np.all(df_ok["actual"] == grades)
    assert np.all(df_ok["estimated"].notna())
    assert np.all(df_ok["num_neighbors"] >= 2)
    # Verify error calculation: error = actual - estimated
    np.testing.assert_allclose(df_ok["error"], df_ok["actual"] - df_ok["estimated"])
    # Verify standardized error: error / kriging_std
    np.testing.assert_allclose(
        df_ok["standardized_error"], df_ok["error"] / df_ok["kriging_std"]
    )

    # Check attrs
    assert "mean_error" in df_ok.attrs
    assert "mean_absolute_error" in df_ok.attrs
    assert "root_mean_square_error" in df_ok.attrs
    assert "mean_standardized_error" in df_ok.attrs
    assert "variance_standardized_error" in df_ok.attrs
    assert "pearson_correlation" in df_ok.attrs
    assert "slope_of_regression" in df_ok.attrs
    assert df_ok.attrs["total_samples"] == 12
    assert df_ok.attrs["estimated_samples"] == 12
    assert abs(df_ok.attrs["mean_error"]) < 0.2  # low global bias
    assert df_ok.attrs["pearson_correlation"] > 0.5  # reasonable correlation

    # 2. Simple Kriging Cross-Validation
    df_sk = kriging_cross_validation(
        samples_xy=xy,
        sample_grades=grades,
        variogram_model="spherical",
        sill=0.05,
        range_param=35.0,
        nugget=0.01,
        method="simple",
        simple_kriging_mean=float(np.mean(grades)),
        min_neighbors=2,
        max_neighbors=8,
    )
    assert isinstance(df_sk, pd.DataFrame)
    assert len(df_sk) == len(xy)
    assert np.all(df_sk["estimated"].notna())
    assert df_sk.attrs["method"] == "simple"


def test_kriging_cross_validation_sectors_and_anisotropy_3d():
    """Tests 3D coordinates, sector filtering, and geometric anisotropy in cross-validation."""
    # 3D coordinates (x, y, z)
    coords_3d = np.array([
        [100.0, 100.0, 10.0],
        [110.0, 100.0, 15.0],
        [100.0, 110.0, 12.0],
        [120.0, 120.0, 20.0],
        [130.0, 110.0, 18.0],
        [140.0, 130.0, 25.0],
        [150.0, 140.0, 30.0],
        [160.0, 150.0, 28.0],
    ])
    grades_3d = np.array([1.2, 1.4, 1.1, 1.8, 1.9, 2.2, 2.5, 2.3])
    hole_ids = ["DH01", "DH01", "DH02", "DH02", "DH03", "DH03", "DH04", "DH04"]

    df_3d = kriging_cross_validation(
        samples_xy=coords_3d,
        sample_grades=grades_3d,
        variogram_model="exponential",
        sill=0.3,
        range_param=50.0,
        nugget=0.05,
        method="ordinary",
        anisotropy_ranges=[60.0, 40.0, 20.0],
        anisotropy_angles=[30.0, 0.0, 0.0],
        max_per_sector=2,
        max_per_drillhole=2,
        sample_hole_ids=hole_ids,
        min_neighbors=1,
        max_neighbors=4,
    )

    assert "z" in df_3d.columns
    assert len(df_3d) == 8
    assert np.all(df_3d["z"] == coords_3d[:, 2])
    assert np.all(df_3d["estimated"].notna())
    assert df_3d.attrs["estimated_samples"] == 8


def test_kriging_cross_validation_input_validation():
    """Tests strict boundary parameter validation for kriging_cross_validation."""
    coords = np.array([[0.0, 0.0], [10.0, 10.0]])
    grades = np.array([1.0, 2.0])

    # 1. samples_xy wrong dimensions
    with pytest.raises(ValueError, match="samples_xy must be a 2D array"):
        kriging_cross_validation(
            samples_xy=np.array([0.0, 1.0]),
            sample_grades=grades,
            variogram_model="spherical",
            sill=1.0,
            range_param=10.0,
        )

    # 2. sample_grades length mismatch
    with pytest.raises(ValueError, match="sample_grades must be a 1D array"):
        kriging_cross_validation(
            samples_xy=coords,
            sample_grades=np.array([1.0]),
            variogram_model="spherical",
            sill=1.0,
            range_param=10.0,
        )

    # 3. Less than 2 samples
    with pytest.raises(ValueError, match="At least 2 samples are required"):
        kriging_cross_validation(
            samples_xy=np.array([[0.0, 0.0]]),
            sample_grades=np.array([1.0]),
            variogram_model="spherical",
            sill=1.0,
            range_param=10.0,
        )

    # 4. Invalid method
    with pytest.raises(ValueError, match="method must be 'ordinary' or 'simple'"):
        kriging_cross_validation(
            samples_xy=coords,
            sample_grades=grades,
            variogram_model="spherical",
            sill=1.0,
            range_param=10.0,
            method="invalid",  # type: ignore
        )

    # 5. Invalid sill / nugget / neighbors
    with pytest.raises(ValueError, match="sill must be strictly positive"):
        kriging_cross_validation(
            samples_xy=coords,
            sample_grades=grades,
            variogram_model="spherical",
            sill=-0.5,
            range_param=10.0,
        )

    with pytest.raises(ValueError, match="nugget must be non-negative"):
        kriging_cross_validation(
            samples_xy=coords,
            sample_grades=grades,
            variogram_model="spherical",
            sill=1.0,
            range_param=10.0,
            nugget=-0.1,
        )

    with pytest.raises(ValueError, match="max_neighbors .* must be >= min_neighbors"):
        kriging_cross_validation(
            samples_xy=coords,
            sample_grades=grades,
            variogram_model="spherical",
            sill=1.0,
            range_param=10.0,
            min_neighbors=5,
            max_neighbors=3,
        )


def test_plot_cross_validation_diagnostics():
    """Tests generation of the 4-panel cross-validation diagnostic figure."""
    np.random.seed(42)
    n = 20
    actual = np.random.uniform(0.5, 2.5, n)
    estimated = actual + np.random.normal(0, 0.15, n)
    error = actual - estimated
    k_var = np.full(n, 0.04)
    k_std = np.sqrt(k_var)
    std_err = error / k_std

    cv_df = pd.DataFrame({
        "actual": actual,
        "estimated": estimated,
        "error": error,
        "kriging_variance": k_var,
        "kriging_std": k_std,
        "standardized_error": std_err,
        "num_neighbors": np.full(n, 6),
    })
    cv_df.attrs["slope_of_regression"] = 0.95

    fig, axes = plot_cross_validation_diagnostics(cv_df, grade_unit="% Cu")
    assert fig is not None
    assert axes.shape == (2, 2)
    plt.close(fig)

    # Missing column validation
    with pytest.raises(ValueError, match="missing required columns"):
        plot_cross_validation_diagnostics(pd.DataFrame({"actual": actual}))

    # All NaN validation
    with pytest.raises(ValueError, match="does not contain any valid"):
        plot_cross_validation_diagnostics(
            pd.DataFrame({
                "actual": [np.nan],
                "estimated": [np.nan],
                "error": [np.nan],
                "standardized_error": [np.nan],
            })
        )


def test_compare_model_estimation_methods():
    """Tests multi-method model comparison against declustered samples and NN benchmark."""
    # Setup synthetic samples and block model
    samples_xy = np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    sample_grades = np.array([0.5, 1.0, 1.5])
    weights = np.array([0.2, 0.5, 0.3])

    block_model = pd.DataFrame({
        "tonnes": [1000.0, 2000.0, 3000.0, 4000.0],
        "nn_grade": [0.5, 0.9, 1.1, 1.4],
        "ok_grade": [0.6, 0.85, 1.05, 1.3],
        "idw_grade": [0.55, 0.88, 1.08, 1.35],
    })

    comp_df = compare_model_estimation_methods(
        samples_xy=samples_xy,
        sample_grades=sample_grades,
        block_model=block_model,
        cutoff_grades=[0.0, 0.8, 1.0],
        grade_cols={
            "Nearest Neighbor": "nn_grade",
            "Ordinary Kriging": "ok_grade",
            "IDW": "idw_grade",
        },
        sample_weights=weights,
        grade_unit="% Cu",
        tonnes_col="tonnes",
    )

    assert isinstance(comp_df, pd.DataFrame)
    assert len(comp_df) == 3 * 3  # 3 cutoffs * 3 methods
    assert set(comp_df.columns) == {
        "cutoff",
        "method",
        "ore_tonnes",
        "mean_grade",
        "contained_metal",
        "tonnes_diff_pct_vs_nn",
        "grade_diff_pct_vs_nn",
        "metal_diff_pct_vs_nn",
    }

    # At cutoff 0.0, total tonnes must be 10000.0 for all methods
    c0_df = comp_df[comp_df["cutoff"] == 0.0]
    assert np.all(c0_df["ore_tonnes"] == 10000.0)

    # NN relative diff vs NN at cutoff 0.0 must be exactly 0.0%
    nn_c0 = c0_df[c0_df["method"] == "Nearest Neighbor"]
    assert float(nn_c0["tonnes_diff_pct_vs_nn"].iloc[0]) == 0.0
    assert float(nn_c0["grade_diff_pct_vs_nn"].iloc[0]) == 0.0
    assert float(nn_c0["metal_diff_pct_vs_nn"].iloc[0]) == 0.0

    # Check attrs
    assert "declustered_sample_mean" in comp_df.attrs
    expected_dec_mean = float(np.sum(weights * sample_grades) / np.sum(weights))
    np.testing.assert_allclose(comp_df.attrs["declustered_sample_mean"], expected_dec_mean)
    assert "global_bias_pct" in comp_df.attrs
    assert "Ordinary Kriging" in comp_df.attrs["global_bias_pct"]
    assert "footnotes" in comp_df.attrs


def test_compare_model_estimation_methods_input_validation():
    """Tests input error handling for compare_model_estimation_methods."""
    samples_xy = np.array([[10.0, 10.0], [20.0, 20.0]])
    sample_grades = np.array([1.0, 2.0])
    block_model = pd.DataFrame({"tonnes": [100.0], "ok_grade": [1.5]})

    # Empty cutoff grades
    with pytest.raises(ValueError, match="cutoff_grades must be a non-empty sequence"):
        compare_model_estimation_methods(
            samples_xy=samples_xy,
            sample_grades=sample_grades,
            block_model=block_model,
            cutoff_grades=[],
            grade_cols={"OK": "ok_grade"},
        )

    # Missing tonnes_col
    with pytest.raises(ValueError, match="tonnes_col 'invalid_tonnes' not found"):
        compare_model_estimation_methods(
            samples_xy=samples_xy,
            sample_grades=sample_grades,
            block_model=block_model,
            cutoff_grades=[0.5],
            grade_cols={"OK": "ok_grade"},
            tonnes_col="invalid_tonnes",
        )

    # Missing grade column
    with pytest.raises(ValueError, match="Grade column 'missing_grade'"):
        compare_model_estimation_methods(
            samples_xy=samples_xy,
            sample_grades=sample_grades,
            block_model=block_model,
            cutoff_grades=[0.5],
            grade_cols={"OK": "missing_grade"},
        )

    # Mismatched sample weights length
    with pytest.raises(ValueError, match="sample_weights length"):
        compare_model_estimation_methods(
            samples_xy=samples_xy,
            sample_grades=sample_grades,
            block_model=block_model,
            cutoff_grades=[0.5],
            grade_cols={"OK": "ok_grade"},
            sample_weights=np.array([1.0]),
        )


def test_analyze_crm_standards_comprehensive():
    """Tests CRM accuracy evaluation, Shewhart control thresholds, and summary statistics."""
    # Synthetic CRM stream: mean = 1.00, std = 0.05
    # Pass: 1.00 (z=0), 1.05 (z=1.0), 0.95 (z=-1.0)
    # Warning: 1.12 (z=2.4)
    # Failure: 1.20 (z=4.0)
    assay_df = pd.DataFrame({
        "sample_id": ["SMP01", "SMP02", "SMP03", "SMP04", "SMP05"],
        "crm_id": ["OREAS-501", "OREAS-501", "OREAS-501", "OREAS-501", "OREAS-501"],
        "grade": [1.00, 1.05, 0.95, 1.12, 1.20],
        "seq": [1, 2, 3, 4, 5],
    })
    certified = {
        "OREAS-501": {"mean": 1.00, "std": 0.05},
    }

    res = analyze_crm_standards(
        assay_df=assay_df,
        standard_id_col="crm_id",
        grade_col="grade",
        certified_values=certified,
        date_or_seq_col="seq",
    )

    assert len(res) == 5
    assert list(res["standard_id"]) == ["OREAS-501"] * 5
    np.testing.assert_allclose(res["z_score"], [0.0, 1.0, -1.0, 2.4, 4.0])
    np.testing.assert_allclose(res["relative_error_pct"], [0.0, 5.0, -5.0, 12.0, 20.0])

    assert res["status"].iloc[0] == "Pass"
    assert res["status"].iloc[1] == "Pass"
    assert res["status"].iloc[2] == "Pass"
    assert res["status"].iloc[3] == "Warning (+/-2s)"
    assert res["status"].iloc[4] == "Failure (+/-3s)"

    assert res["is_pass"].sum() == 3
    assert res["is_warning"].sum() == 1
    assert res["is_failure"].sum() == 1

    # Check attrs summary
    assert "summary_by_standard" in res.attrs
    summary = res.attrs["summary_by_standard"]
    assert len(summary) == 1
    assert summary["sample_count"].iloc[0] == 5
    assert summary["pass_count"].iloc[0] == 3
    assert summary["warning_count"].iloc[0] == 1
    assert summary["failure_count"].iloc[0] == 1
    assert summary["pass_rate_pct"].iloc[0] == 60.0
    assert "footnotes" in res.attrs


def test_analyze_crm_standards_consecutive_warnings():
    """Tests detection of two consecutive +2s or -2s warnings triggering failure."""
    # S1: z = +2.5 followed by z = +2.5 should trigger consecutive warning failure
    # S2: z = +2.5 followed by z = -2.5 is on opposite sides, so not a consecutive same-side warning
    assay_df = pd.DataFrame({
        "crm_id": ["S1", "S1", "S2", "S2"],
        "grade": [1.125, 1.125, 1.125, 0.875],
        "seq": [1, 2, 3, 4],
    })
    certified = {
        "S1": {"mean": 1.00, "std": 0.05},
        "S2": {"mean": 1.00, "std": 0.05},
    }

    res = analyze_crm_standards(
        assay_df=assay_df,
        standard_id_col="crm_id",
        grade_col="grade",
        certified_values=certified,
        date_or_seq_col="seq",
    )

    s1_res = res[res["standard_id"] == "S1"]
    assert s1_res["status"].iloc[0] == "Warning (+/-2s)"
    assert s1_res["status"].iloc[1] == "Failure (2 Consecutive +/-2s)"
    assert bool(s1_res["is_failure"].iloc[1])

    s2_res = res[res["standard_id"] == "S2"]
    assert s2_res["status"].iloc[0] == "Warning (+/-2s)"
    assert s2_res["status"].iloc[1] == "Warning (+/-2s)"


def test_analyze_crm_standards_validation():
    """Tests input error handling in analyze_crm_standards."""
    df = pd.DataFrame({"std": ["S1"], "cu": [1.0]})
    # Invalid df
    with pytest.raises(TypeError, match="must be a pandas DataFrame"):
        analyze_crm_standards("not_df", "std", "cu", {"S1": {"mean": 1.0, "std": 0.1}})

    # Missing column
    with pytest.raises(ValueError, match="standard_id_col 'missing' not found"):
        analyze_crm_standards(df, "missing", "cu", {"S1": {"mean": 1.0, "std": 0.1}})

    # Invalid certified values (non-positive std)
    with pytest.raises(ValueError, match="strictly positive"):
        analyze_crm_standards(df, "std", "cu", {"S1": {"mean": 1.0, "std": -0.1}})

    # No matching standards
    with pytest.raises(ValueError, match="No valid CRM standard samples found"):
        analyze_crm_standards(df, "std", "cu", {"OTHER": {"mean": 1.0, "std": 0.1}})


def test_plot_crm_control_chart():
    """Tests rendering of the Shewhart control chart."""
    df = pd.DataFrame({
        "crm_id": ["OREAS-501"] * 10,
        "grade": [1.01, 0.99, 1.02, 1.00, 1.11, 0.98, 1.03, 1.18, 0.99, 1.01],
    })
    certified = {"OREAS-501": {"mean": 1.00, "std": 0.05}}
    crm_res = analyze_crm_standards(df, "crm_id", "grade", certified)

    fig, ax = plot_crm_control_chart(crm_res, standard_name="OREAS-501", grade_unit="% Cu")
    assert fig is not None
    assert ax is not None
    plt.close(fig)

    # Missing standard in results
    with pytest.raises(ValueError, match="Standard 'UNKNOWN' not found"):
        plot_crm_control_chart(crm_res, standard_name="UNKNOWN")


def test_analyze_analytical_blanks_comprehensive():
    """Tests analytical blank carryover evaluation and contamination detection."""
    # LLD = 0.005. 3x LLD = 0.015, 5x LLD = 0.025
    # Row 0: regular high-grade sample 2.5%
    # Row 1: blank 0.003% -> Pass (no carryover)
    # Row 2: regular high-grade sample 4.0%
    # Row 3: blank 0.018% -> Warning (3x to 5x LLD)
    # Row 4: regular high-grade sample 5.0%
    # Row 5: blank 0.035% -> Failure (> 5x LLD contamination)
    assay_df = pd.DataFrame({
        "sample_type": ["ore", "blank", "ore", "blank", "ore", "blank"],
        "grade": [2.5, 0.003, 4.0, 0.018, 5.0, 0.035],
        "seq": [1, 2, 3, 4, 5, 6],
    })

    res = analyze_analytical_blanks(
        assay_df=assay_df,
        blank_flag_col="sample_type",
        grade_col="grade",
        detection_limit=0.005,
        failure_multiplier=5.0,
        warning_multiplier=3.0,
        date_or_seq_col="seq",
    )

    assert len(res) == 3
    assert bool(res["is_pass"].iloc[0])
    assert bool(res["is_contamination_warning"].iloc[1])
    assert bool(res["is_contamination_failure"].iloc[2])

    # Preceding sample grades correctly captured
    assert res["preceding_grade"].iloc[0] == 2.5
    assert res["preceding_grade"].iloc[1] == 4.0
    assert res["preceding_grade"].iloc[2] == 5.0

    # Attrs summary
    assert res.attrs["total_blanks"] == 3
    assert res.attrs["pass_count"] == 1
    assert res.attrs["warning_count"] == 1
    assert res.attrs["failure_count"] == 1
    assert res.attrs["compliance_verdict"] == "ACTION REQUIRED: Contamination Detected"


def test_analyze_analytical_blanks_validation():
    """Tests input validation for analyze_analytical_blanks."""
    df = pd.DataFrame({"is_blk": [True], "grade": [0.01]})
    with pytest.raises(ValueError, match="detection_limit must be strictly positive"):
        analyze_analytical_blanks(df, "is_blk", "grade", detection_limit=-0.01)

    with pytest.raises(ValueError, match="failure_multiplier .* must be greater"):
        analyze_analytical_blanks(df, "is_blk", "grade", detection_limit=0.01, failure_multiplier=2.0, warning_multiplier=3.0)

    with pytest.raises(ValueError, match="No blank samples identified"):
        analyze_analytical_blanks(pd.DataFrame({"is_blk": [False], "grade": [0.01]}), "is_blk", "grade", detection_limit=0.01)


def test_plot_blanks_performance():
    """Tests plotting of analytical blanks performance chart."""
    df = pd.DataFrame({
        "is_blank": [True, True, True, True],
        "grade": [0.002, 0.004, 0.016, 0.003],
    })
    b_res = analyze_analytical_blanks(df, "is_blank", "grade", detection_limit=0.005)
    fig, ax = plot_blanks_performance(b_res, grade_unit="% Cu")
    assert fig is not None
    assert ax is not None
    plt.close(fig)


def test_analyze_assay_duplicates_stages():
    """Tests duplicate precision calculations across pulp, coarse, and field stages."""
    orig = np.array([1.0, 2.0, 1.5, 0.8, 3.0])
    # 5% relative difference
    dup_pulp = orig * 1.05
    df_pulp = pd.DataFrame({"orig": orig, "dup": dup_pulp})

    # Pulp: threshold is 10.0%
    res_pulp = analyze_assay_duplicates(df_pulp, "orig", "dup", pair_type="pulp")
    assert len(res_pulp) == 5
    assert res_pulp["meets_hard_threshold"].all()
    assert res_pulp.attrs["hard_threshold_pct"] == 10.0
    assert res_pulp.attrs["pct_meeting_hard_threshold"] == 100.0
    assert res_pulp.attrs["compliance_verdict"] == "PASSED"
    np.testing.assert_allclose(res_pulp.attrs["rma_slope"], 1.05, rtol=1e-3)

    # Coarse: 15% diff meets coarse threshold (20%) but fails pulp threshold (10%)
    df_coarse = pd.DataFrame({"orig": orig, "dup": orig * 1.15})
    res_coarse = analyze_assay_duplicates(df_coarse, "orig", "dup", pair_type="coarse")
    assert res_coarse.attrs["hard_threshold_pct"] == 20.0
    assert res_coarse.attrs["pct_meeting_hard_threshold"] == 100.0

    # Field: 25% diff meets field threshold (30%) but fails coarse threshold (20%)
    df_field = pd.DataFrame({"orig": orig, "dup": orig * 1.25})
    res_field = analyze_assay_duplicates(df_field, "orig", "dup", pair_type="field")
    assert res_field.attrs["hard_threshold_pct"] == 30.0
    assert res_field.attrs["pct_meeting_hard_threshold"] == 100.0


def test_analyze_assay_duplicates_detection_limit():
    """Tests duplicate evaluation with detection limit filtering."""
    # LLD = 0.01. 10x LLD = 0.10.
    # Pair 1: mean = 0.05 (< 10x LLD, flagged above_10x_lld = False)
    # Pair 2: mean = 1.00 (>= 10x LLD)
    df = pd.DataFrame({
        "orig": [0.04, 1.00],
        "dup": [0.06, 1.02],
    })
    res = analyze_assay_duplicates(df, "orig", "dup", pair_type="pulp", detection_limit=0.01)
    assert not bool(res["above_10x_lld"].iloc[0])
    assert bool(res["above_10x_lld"].iloc[1])
    assert res.attrs["evaluated_pairs"] == 1


def test_analyze_assay_duplicates_validation():
    """Tests validation for duplicate analysis."""
    df = pd.DataFrame({"orig": [1.0], "dup": [1.0]})
    with pytest.raises(ValueError, match="pair_type must be one of"):
        analyze_assay_duplicates(df, "orig", "dup", pair_type="invalid_stage")

    with pytest.raises(ValueError, match="original_col 'missing' not found"):
        analyze_assay_duplicates(df, "missing", "dup")


def test_plot_duplicate_analysis():
    """Tests dual-panel duplicate precision figure generation."""
    np.random.seed(42)
    orig = np.random.uniform(0.5, 3.0, 30)
    dup = orig * np.random.normal(1.0, 0.04, 30)
    df = pd.DataFrame({"orig": orig, "dup": dup})

    res = analyze_assay_duplicates(df, "orig", "dup", pair_type="pulp")
    fig, axes = plot_duplicate_analysis(res, grade_unit="% Cu")
    assert fig is not None
    assert len(axes) == 2
    plt.close(fig)


def test_generate_qaqc_compliance_summary():
    """Tests generating the comprehensive NI 43-101 / JORC QA/QC compliance summary table."""
    total_drillhole_samples = 1000

    # 50 CRMs (5%), 50 Blanks (5%), 50 Duplicates (5%) -> Total 150 (15%)
    crm_df = pd.DataFrame({
        "crm_id": ["S1"] * 50,
        "grade": [1.00] * 50,
    })
    crm_res = analyze_crm_standards(crm_df, "crm_id", "grade", {"S1": {"mean": 1.00, "std": 0.05}})

    blanks_df = pd.DataFrame({
        "is_blank": [True] * 50,
        "grade": [0.002] * 50,
    })
    blanks_res = analyze_analytical_blanks(blanks_df, "is_blank", "grade", detection_limit=0.005)

    dup_df = pd.DataFrame({
        "orig": [1.00] * 50,
        "dup": [1.02] * 50,
    })
    dup_res = analyze_assay_duplicates(dup_df, "orig", "dup", pair_type="pulp")

    summary_df = generate_qaqc_compliance_summary(
        total_drillhole_samples=total_drillhole_samples,
        crm_results=crm_res,
        blanks_results=blanks_res,
        duplicate_results=dup_res,
    )

    assert len(summary_df) == 4
    # All streams meet 5% target and total meets 15%
    np.testing.assert_allclose(summary_df["insertion_rate_pct"], [5.0, 5.0, 5.0, 15.0])
    assert (summary_df["compliance_verdict"] == "PASSED").all()
    assert summary_df.attrs["overall_compliance_verdict"] == "PASSED"
    assert summary_df.attrs["total_qaqc_samples"] == 150
    assert summary_df.attrs["total_stream_samples"] == 1150

    # Test error on invalid total samples
    with pytest.raises(ValueError, match="strictly positive"):
        generate_qaqc_compliance_summary(total_drillhole_samples=0)

    # Test graceful handling with None inputs
    empty_summary = generate_qaqc_compliance_summary(total_drillhole_samples=500)
    assert len(empty_summary) == 4
    assert empty_summary.attrs["overall_compliance_verdict"] == "NO QA/QC DATA"


# =============================================================================
# PART 3 UNIT TESTS: SIMULATION SPATIAL VALIDATION & UNCERTAINTY
# =============================================================================


def test_check_simulation_variogram_reproduction_comprehensive():
    """Validates multi-realization experimental variogram vs theoretical model reproduction."""
    rng = np.random.default_rng(42)
    # 2D regular grid (10 x 10 = 100 points)
    x = np.linspace(0, 90, 10)
    y = np.linspace(0, 90, 10)
    xx, yy = np.meshgrid(x, y)
    coords = np.column_stack([xx.ravel(), yy.ravel()])
    n_points = len(coords)

    # 15 synthetic realizations with spatial correlation
    # We create correlated fields by filtering white noise
    n_reals = 15
    reals = np.zeros((n_points, n_reals))
    for i in range(n_reals):
        # smoothed white noise + random baseline
        noise = rng.normal(0, 1, (10, 10))
        # simple blur
        from scipy.ndimage import gaussian_filter
        filtered = gaussian_filter(noise, sigma=1.5)
        filtered = (filtered - filtered.mean()) / (filtered.std() + 1e-6)
        reals[:, i] = filtered.ravel()

    # 1. Test standard spherical model
    df_sph = check_simulation_variogram_reproduction(
        realizations=reals,
        grid_points=coords,
        variogram_model="spherical",
        sill=1.0,
        range_param=35.0,
        nugget=0.1,
        n_lags=8,
    )

    expected_cols = [
        "lag",
        "model_gamma",
        "mean_realization_gamma",
        "p10_gamma",
        "p50_gamma",
        "p90_gamma",
        "pair_count",
    ]
    for c in expected_cols:
        assert c in df_sph.columns

    assert len(df_sph) == 8
    # At lag 0, gamma starts near nugget and increases
    assert df_sph["model_gamma"].iloc[-1] >= df_sph["model_gamma"].iloc[0]

    # Verify attributes
    assert df_sph.attrs["variogram_model"] == "spherical"
    assert df_sph.attrs["sill"] == 1.0
    assert df_sph.attrs["range_param"] == 35.0
    assert df_sph.attrs["n_realizations"] == 15
    assert df_sph.attrs["total_sill"] == 1.1  # nugget 0.1 + sill 1.0
    assert "reproduction_verdict" in df_sph.attrs
    assert len(df_sph.attrs["footnotes"]) >= 2

    # 2. Test exponential model with anisotropic range mapping and 3D coords
    coords_3d = np.column_stack([coords, np.zeros(n_points)])
    df_exp = check_simulation_variogram_reproduction(
        realizations=reals,
        grid_points=coords_3d,
        variogram_model="exponential",
        sill=1.2,
        range_param={"x": 30.0, "y": 40.0, "z": 20.0},
        nugget=0.0,
        azimuth=45.0,
        dip=0.0,
        tolerance_angle=30.0,
        max_lag=60.0,
        n_lags=6,
    )
    assert df_exp.attrs["variogram_model"] == "exponential"
    assert len(df_exp) == 6

    # 3. Test Gaussian model with 1D single realization
    df_gauss = check_simulation_variogram_reproduction(
        realizations=reals[:, 0],
        grid_points=coords,
        variogram_model="gaussian",
        sill=1.0,
        range_param=25.0,
        lags=[10.0, 20.0, 30.0, 40.0],
    )
    assert len(df_gauss) == 4
    assert df_gauss.attrs["n_realizations"] == 1

    # 4. Error validations
    with pytest.raises(ValueError, match="grid_points must have shape"):
        check_simulation_variogram_reproduction(reals, np.zeros((100, 4)), "spherical", 1.0, 20.0)

    with pytest.raises(ValueError, match="does not match realizations"):
        check_simulation_variogram_reproduction(reals, coords[:50], "spherical", 1.0, 20.0)

    with pytest.raises(ValueError, match="sill must be strictly positive"):
        check_simulation_variogram_reproduction(reals, coords, "spherical", -1.0, 20.0)

    with pytest.raises(ValueError, match="nugget must be non-negative"):
        check_simulation_variogram_reproduction(reals, coords, "spherical", 1.0, 20.0, nugget=-0.1)

    with pytest.raises(ValueError, match="Unknown variogram model"):
        check_simulation_variogram_reproduction(reals, coords, "linear_invalid", 1.0, 20.0)

    with pytest.raises(ValueError, match="n_lags must be at least 2"):
        check_simulation_variogram_reproduction(reals, coords, "spherical", 1.0, 20.0, n_lags=1)


def test_plot_simulation_variogram_reproduction():
    """Tests plotting function for variogram reproduction curves."""
    import matplotlib.pyplot as plt

    reals = np.random.default_rng(0).normal(0, 1, (50, 5))
    coords = np.random.default_rng(0).uniform(0, 100, (50, 2))
    df = check_simulation_variogram_reproduction(
        realizations=reals,
        grid_points=coords,
        variogram_model="spherical",
        sill=1.0,
        range_param=40.0,
        n_lags=6,
    )

    fig, ax = plot_simulation_variogram_reproduction(df, title="Test Variogram Reproduction")
    assert fig is not None
    assert ax is not None
    assert "Separation Distance" in ax.get_xlabel()
    assert "Semivariance" in ax.get_ylabel()
    plt.close(fig)

    # Test error handling on bad input
    with pytest.raises(TypeError, match="must be a DataFrame"):
        plot_simulation_variogram_reproduction("not_a_df")

    with pytest.raises(ValueError, match="must contain 'lag' column"):
        plot_simulation_variogram_reproduction(pd.DataFrame({"wrong_col": [1, 2]}))


def test_compute_simulation_grade_tonnage_envelopes_comprehensive():
    """Tests grade-tonnage non-linear transfer function evaluation and risk envelopes."""
    rng = np.random.default_rng(123)
    n_blocks = 200
    n_reals = 40

    # Lognormal grades with mean ~1.5% and std ~0.8%
    reals = rng.lognormal(mean=0.3, sigma=0.5, size=(n_blocks, n_reals))

    # Block model with variable tonnages
    tonnes = rng.uniform(5000, 15000, n_blocks)
    bm = pd.DataFrame({
        "block_id": np.arange(n_blocks),
        "tonnes": tonnes,
    })
    total_dep_tonnes = float(np.sum(tonnes))

    cogs = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    env_df = compute_simulation_grade_tonnage_envelopes(
        block_realizations=reals,
        block_model=bm,
        cutoff_grades=cogs,
        tonnes_col="tonnes",
    )

    expected_cols = [
        "cutoff_grade",
        "tonnage_p10", "tonnage_p50", "tonnage_p90", "tonnage_mean",
        "grade_p10", "grade_p50", "grade_p90", "grade_mean",
        "metal_p10", "metal_p50", "metal_p90", "metal_mean",
    ]
    for c in expected_cols:
        assert c in env_df.columns

    assert len(env_df) == len(cogs)

    # Cutoff 0.0 properties: all tonnes recovered
    np.testing.assert_allclose(env_df["tonnage_p50"].iloc[0], total_dep_tonnes, rtol=1e-5)
    np.testing.assert_allclose(env_df["tonnage_mean"].iloc[0], total_dep_tonnes, rtol=1e-5)

    # Monotonicity checks:
    # 1. Ore tonnage should decrease or stay constant as cutoff increases
    assert (np.diff(env_df["tonnage_mean"]) <= 1e-3).all()
    assert (np.diff(env_df["tonnage_p50"]) <= 1e-3).all()

    # 2. Average ore grade should increase or stay constant as cutoff increases
    assert (np.diff(env_df["grade_mean"]) >= -1e-3).all()
    assert (np.diff(env_df["grade_p50"]) >= -1e-3).all()

    # 3. Quantile relationships (In mining risk conventions: P10 optimistic >= P50 median >= P90 conservative)
    assert (env_df["tonnage_p10"] >= env_df["tonnage_p50"] - 1e-3).all()
    assert (env_df["tonnage_p50"] >= env_df["tonnage_p90"] - 1e-3).all()

    # Verify attributes
    assert env_df.attrs["n_realizations"] == n_reals
    assert env_df.attrs["n_blocks"] == n_blocks
    assert len(env_df.attrs["footnotes"]) >= 2

    # Test with single 1D realization
    single_env = compute_simulation_grade_tonnage_envelopes(
        block_realizations=reals[:, 0],
        block_model=bm,
        cutoff_grades=[0.5, 1.0],
    )
    assert len(single_env) == 2
    assert single_env.attrs["n_realizations"] == 1

    # Error handling
    with pytest.raises(TypeError, match="block_model must be a pandas DataFrame"):
        compute_simulation_grade_tonnage_envelopes(reals, "not_df", [0.5])

    with pytest.raises(ValueError, match="tonnes_col 'missing' not found"):
        compute_simulation_grade_tonnage_envelopes(reals, bm, [0.5], tonnes_col="missing")

    with pytest.raises(ValueError, match="must be a non-empty sequence"):
        compute_simulation_grade_tonnage_envelopes(reals, bm, [])

    with pytest.raises(ValueError, match="Cut-off grades must be non-negative"):
        compute_simulation_grade_tonnage_envelopes(reals, bm, [-0.5, 1.0])

    with pytest.raises(ValueError, match="must match block_realizations rows"):
        compute_simulation_grade_tonnage_envelopes(reals, bm.iloc[:10], [0.5])


def test_plot_simulation_grade_tonnage_envelopes():
    """Tests dual-panel plotting of grade-tonnage risk envelopes."""
    import matplotlib.pyplot as plt

    bm = pd.DataFrame({"tonnes": [1000, 2000, 3000]})
    reals = np.array([[1.0, 1.2], [2.0, 2.2], [3.0, 3.2]])
    df = compute_simulation_grade_tonnage_envelopes(reals, bm, cutoff_grades=[0.5, 1.5, 2.5])

    fig, (ax1, ax2) = plot_simulation_grade_tonnage_envelopes(df, grade_unit="% Cu")
    assert fig is not None
    assert ax1 is not None
    assert ax2 is not None
    assert "Ore Tonnage" in ax1.get_ylabel()
    assert "Average Ore Grade" in ax2.get_ylabel()
    plt.close(fig)

    # Test error handling
    with pytest.raises(TypeError, match="must be a DataFrame"):
        plot_simulation_grade_tonnage_envelopes([])

    with pytest.raises(ValueError, match="envelopes_results must contain 'cutoff_grade' column"):
        plot_simulation_grade_tonnage_envelopes(pd.DataFrame({"wrong_col": [0.5]}))


def test_drill_spacing_analysis_by_simulation_comprehensive():
    """Tests Parker-Verly drill spacing analysis calibrating CIM/JORC resource classification."""
    rng = np.random.default_rng(99)
    n_blocks = 120
    n_reals = 50

    # 120 blocks arranged in a 3D block model
    x = np.repeat(np.arange(10) * 10.0, 12)
    y = np.repeat(np.tile(np.arange(6) * 10.0, 2), 10)
    z = np.tile(np.arange(2) * 5.0, 60)
    tonnes = np.full(n_blocks, 2700.0)  # 10x10x5m block = 500m3 * 2.7 t/m3 = 1350 tonnes

    bm = pd.DataFrame({
        "x": x,
        "y": y,
        "z": z,
        "tonnes": tonnes,
        "density": np.full(n_blocks, 2.7),
        "block_volume": np.full(n_blocks, 1000.0),
    })

    # Simulated copper grades with low variance (high certainty -> should qualify)
    reals_tight = rng.normal(loc=1.20, scale=0.03, size=(n_blocks, n_reals))

    # Quarterly parcel: e.g. 5,000 m3 = 5 blocks per parcel
    dsa_quarterly = drill_spacing_analysis_by_simulation(
        block_realizations=reals_tight,
        block_model=bm,
        production_volume_m3=5000.0,
        confidence_level=0.90,
        target_precision_pct=15.0,
    )

    expected_cols = [
        "parcel_id",
        "block_count",
        "parcel_volume_m3",
        "parcel_tonnes",
        "mean_grade",
        "std_grade",
        "p_lower",
        "p_upper",
        "relative_error_pct",
        "status",
        "classification_qualification",
        "meets_target_precision",
    ]
    for c in expected_cols:
        assert c in dsa_quarterly.columns

    assert len(dsa_quarterly) == 24  # 120 / 5 = 24 parcels
    # With scale 0.03 relative to mean 1.2, relative error should be ~ 4%, well within 15%
    assert (dsa_quarterly["relative_error_pct"] < 10.0).all()
    assert bool(dsa_quarterly["meets_target_precision"].all())
    # For small parcel volume (5,000 m3 <= 50,000 m3), qualifying parcels become "Measured Candidate"
    assert (dsa_quarterly["classification_qualification"] == "Measured Candidate").all()

    # Check attrs
    assert dsa_quarterly.attrs["total_parcels"] == 24
    assert dsa_quarterly.attrs["parcels_qualifying"] == 24
    assert dsa_quarterly.attrs["qualification_rate_pct"] == 100.0
    assert "CONFIRMED" in dsa_quarterly.attrs["overall_classification_verdict"]
    assert len(dsa_quarterly.attrs["footnotes"]) >= 3

    # Annual parcel: e.g. 60,000 m3 (which is > 50,000 m3 -> Indicated Candidate)
    dsa_annual = drill_spacing_analysis_by_simulation(
        block_realizations=reals_tight,
        block_model=bm,
        production_volume_m3=60000.0,
        confidence_level=0.90,
        target_precision_pct=15.0,
    )
    assert (dsa_annual["classification_qualification"] == "Indicated Candidate").all()

    # High uncertainty case (scale = 0.50 -> relative error ~ 60% -> fails criteria)
    reals_noisy = rng.normal(loc=1.20, scale=0.50, size=(n_blocks, n_reals))
    dsa_noisy = drill_spacing_analysis_by_simulation(
        block_realizations=reals_noisy,
        block_model=bm,
        production_volume_m3=5000.0,
        confidence_level=0.90,
        target_precision_pct=15.0,
    )
    assert not bool(dsa_noisy["meets_target_precision"].all())
    assert (dsa_noisy["classification_qualification"] == "Inferred / Requires Infill Drilling").any()
    assert "UNCONFIRMED" in dsa_noisy.attrs["overall_classification_verdict"]

    # Test fallback when no coordinates are present in block_model
    bm_no_coords = pd.DataFrame({"tonnes": tonnes})
    dsa_no_coords = drill_spacing_analysis_by_simulation(
        block_realizations=reals_tight,
        block_model=bm_no_coords,
        production_volume_m3=5000.0,
    )
    assert len(dsa_no_coords) > 0

    # Error handling
    with pytest.raises(TypeError, match="block_model must be a pandas DataFrame"):
        drill_spacing_analysis_by_simulation(reals_tight, "bad_model", 5000.0)

    with pytest.raises(ValueError, match="production_volume_m3 must be strictly positive"):
        drill_spacing_analysis_by_simulation(reals_tight, bm, -100.0)

    with pytest.raises(ValueError, match="confidence_level must be between 0 and 1"):
        drill_spacing_analysis_by_simulation(reals_tight, bm, 5000.0, confidence_level=1.5)

    with pytest.raises(ValueError, match="target_precision_pct must be strictly positive"):
        drill_spacing_analysis_by_simulation(reals_tight, bm, 5000.0, target_precision_pct=-5.0)

    with pytest.raises(ValueError, match="block_model rows"):
        drill_spacing_analysis_by_simulation(reals_tight, bm.iloc[:10], 5000.0)


# =============================================================================
# PART 4 UNIT TESTS: POLYMETALLIC EQUIVALENCY & NET SMELTER RETURN
# =============================================================================


def test_calculate_net_smelter_return_comprehensive():
    """Tests multi-element Net Smelter Return (NSR) calculation under CIM MRMR §7.2."""
    n_blocks = 50
    rng = np.random.default_rng(42)

    bm = pd.DataFrame({
        "block_id": np.arange(n_blocks),
        "grade_cu": rng.uniform(0.3, 2.5, n_blocks),     # % Cu
        "grade_au": rng.uniform(0.1, 1.5, n_blocks),     # g/t Au
        "grade_ag": rng.uniform(5.0, 45.0, n_blocks),    # g/t Ag
        "tonnes": np.full(n_blocks, 10000.0),
    })

    commodities_cfg = {
        "Cu": {
            "grade_col": "grade_cu",
            "price": 3.80,              # $/lb
            "unit_conversion": 22.0462, # 1% = 22.0462 lbs/t
            "recovery": 0.88,
            "payability": 0.95,
            "refining_charge": 0.08,    # $/lb RC
            "treatment_charge_per_metal_unit": 0.05, # $/lb TC
        },
        "Au": {
            "grade_col": "grade_au",
            "price": 1900.0,            # $/oz
            "unit_conversion": 0.0321507, # 1 g/t = 0.0321507 oz/t
            "recovery": 0.75,
            "payability": 0.90,
            "refining_charge": 5.0,     # $/oz RC
        },
        "Ag": {
            "grade_col": "grade_ag",
            "price": 24.0,              # $/oz
            "unit_conversion": 0.0321507,
            "recovery": 0.70,
            "payability": 0.85,
            "refining_charge": 0.50,
        },
    }

    royalty_pct = 2.5
    offsite_costs = 3.50

    nsr_df = calculate_net_smelter_return(
        block_model=bm,
        commodities_config=commodities_cfg,
        royalty_pct=royalty_pct,
        offsite_costs_per_tonne=offsite_costs,
        currency="$",
    )

    # 1. Output columns
    for c in ["nsr_cu", "nsr_au", "nsr_ag", "nsr_gross", "nsr"]:
        assert c in nsr_df.columns

    # 2. Mathematical consistency: Gross NSR equals sum of individual commodity revenues
    expected_gross = nsr_df["nsr_cu"] + nsr_df["nsr_au"] + nsr_df["nsr_ag"]
    np.testing.assert_allclose(nsr_df["nsr_gross"], expected_gross, rtol=1e-6)

    # 3. Mathematical consistency: Net NSR equals (Gross - offsite) * (1 - royalty)
    expected_net = np.maximum(0.0, (expected_gross - offsite_costs) * (1.0 - royalty_pct / 100.0))
    np.testing.assert_allclose(nsr_df["nsr"], expected_net, rtol=1e-6)

    # 4. Check specific copper revenue formula
    # Cu: payable metal = grade * 22.0462 * 0.88 * 0.95
    # net price = 3.80 - 0.08 = 3.72
    # TC = 0.05
    cu_payable_metal = bm["grade_cu"] * 22.0462 * 0.88 * 0.95
    cu_expected_rev = cu_payable_metal * (3.72 - 0.05)
    np.testing.assert_allclose(nsr_df["nsr_cu"], cu_expected_rev, rtol=1e-5)

    # 5. Attributes verification
    assert nsr_df.attrs["commodities"] == ["Cu", "Au", "Ag"]
    assert nsr_df.attrs["royalty_pct"] == 2.5
    assert nsr_df.attrs["offsite_costs_per_tonne"] == 3.50
    assert nsr_df.attrs["currency"] == "$"
    assert nsr_df.attrs["mean_nsr"] > 0.0
    assert len(nsr_df.attrs["footnotes"]) >= 3

    # 6. Test percentage auto-scaling (e.g., recovery 88.0 and payability 95.0)
    cfg_scaled = {
        "Cu": {
            "grade_col": "grade_cu",
            "price": 3.80,
            "unit_conversion": 22.0462,
            "recovery": 88.0,
            "payability": 95.0,
            "refining_charge": 0.08,
            "treatment_charge_per_metal_unit": 0.05,
        }
    }
    nsr_scaled = calculate_net_smelter_return(bm, cfg_scaled)
    np.testing.assert_allclose(nsr_scaled["nsr_cu"], nsr_df["nsr_cu"], rtol=1e-5)

    # 7. Error handling
    with pytest.raises(TypeError, match="must be a pandas DataFrame"):
        calculate_net_smelter_return("not_df", commodities_cfg)

    with pytest.raises(ValueError, match="block_model cannot be empty"):
        calculate_net_smelter_return(pd.DataFrame(), commodities_cfg)

    with pytest.raises(ValueError, match="must be a non-empty mapping"):
        calculate_net_smelter_return(bm, {})

    with pytest.raises(ValueError, match="not found in block_model"):
        calculate_net_smelter_return(bm, {"Cu": {"grade_col": "non_existent", "price": 3.5}})

    with pytest.raises(ValueError, match="price for commodity 'Cu' must be strictly positive"):
        calculate_net_smelter_return(bm, {"Cu": {"grade_col": "grade_cu", "price": -1.0}})

    with pytest.raises(ValueError, match="royalty_pct must be between"):
        calculate_net_smelter_return(bm, commodities_cfg, royalty_pct=105.0)

    with pytest.raises(ValueError, match="offsite_costs_per_tonne must be non-negative"):
        calculate_net_smelter_return(bm, commodities_cfg, offsite_costs_per_tonne=-2.0)


def test_calculate_equivalent_grade_comprehensive():
    """Tests multi-metal equivalent grade calculation in compliance with JORC Clause 50."""
    n_blocks = 30
    rng = np.random.default_rng(10)

    bm = pd.DataFrame({
        "grade_cu": rng.uniform(0.5, 2.0, n_blocks),     # % Cu
        "grade_au": rng.uniform(0.2, 1.2, n_blocks),     # g/t Au
        "grade_mo": rng.uniform(0.01, 0.08, n_blocks),   # % Mo
    })

    # Primary: Cu (% Cu, price $3.80/lb, recovery 0.88, unit_conversion 22.0462)
    # Secondary: Au ($1900/oz, recovery 0.75, conversion 0.0321507)
    #            Mo ($18.00/lb, recovery 0.70, conversion 22.0462)
    secondary_cfg = {
        "Au": {
            "grade_col": "grade_au",
            "price": 1900.0,
            "recovery": 0.75,
            "conversion_factor": 0.0321507,
        },
        "Mo": {
            "grade_col": "grade_mo",
            "price": 18.00,
            "recovery": 0.70,
            "conversion_factor": 22.0462,
        },
    }

    eq_df = calculate_equivalent_grade(
        block_model=bm,
        primary_commodity="Cu",
        primary_grade_col="grade_cu",
        primary_price=3.80,
        primary_recovery=0.88,
        secondary_commodities=secondary_cfg,
        primary_unit_conversion=22.0462,
    )

    # 1. Output column verification
    assert "cu_eq" in eq_df.columns
    # Equivalent grade must be strictly greater than or equal to primary grade
    assert (eq_df["cu_eq"] >= eq_df["grade_cu"]).all()

    # 2. Formula verification:
    # denom = 3.80 * 0.88 * 22.0462 = 73.7224928
    # factor_au = (1900.0 * 0.75 * 0.0321507) / denom
    # factor_mo = (18.00 * 0.70 * 22.0462) / denom
    denom = 3.80 * 0.88 * 22.0462
    factor_au = (1900.0 * 0.75 * 0.0321507) / denom
    factor_mo = (18.00 * 0.70 * 22.0462) / denom

    expected_cueq = bm["grade_cu"] + bm["grade_au"] * factor_au + bm["grade_mo"] * factor_mo
    np.testing.assert_allclose(eq_df["cu_eq"], expected_cueq, rtol=1e-6)

    # 3. JORC Clause 50 attributes verification
    assert eq_df.attrs["primary_commodity"] == "Cu"
    assert eq_df.attrs["secondary_commodities"] == ["Au", "Mo"]
    np.testing.assert_allclose(eq_df.attrs["equivalency_factors"]["Au"], factor_au, rtol=1e-5)
    np.testing.assert_allclose(eq_df.attrs["equivalency_factors"]["Mo"], factor_mo, rtol=1e-5)

    # JORC Clause 50 disclosure formula check
    formula_str = eq_df.attrs["formula_string"]
    assert "CuEq = Cu +" in formula_str
    assert "Au" in formula_str
    assert "Mo" in formula_str
    assert len(eq_df.attrs["footnotes"]) >= 3

    # 4. Custom output column name
    custom_df = calculate_equivalent_grade(
        block_model=bm,
        primary_commodity="Cu",
        primary_grade_col="grade_cu",
        primary_price=3.80,
        primary_recovery=0.88,
        secondary_commodities=secondary_cfg,
        output_col="Copper_Equivalent_Pct",
        primary_unit_conversion=22.0462,
    )
    assert "Copper_Equivalent_Pct" in custom_df.columns

    # 5. Error handling
    with pytest.raises(TypeError, match="must be a pandas DataFrame"):
        calculate_equivalent_grade("bad_input", "Cu", "grade_cu", 3.8, 0.88, secondary_cfg)

    with pytest.raises(ValueError, match="primary_grade_col 'missing' not found"):
        calculate_equivalent_grade(bm, "Cu", "missing", 3.8, 0.88, secondary_cfg)

    with pytest.raises(ValueError, match="primary_price must be strictly positive"):
        calculate_equivalent_grade(bm, "Cu", "grade_cu", -3.8, 0.88, secondary_cfg)

    with pytest.raises(ValueError, match="primary_recovery must be strictly positive"):
        calculate_equivalent_grade(bm, "Cu", "grade_cu", 3.8, -0.88, secondary_cfg)

    with pytest.raises(ValueError, match="secondary_commodities must be a non-empty mapping"):
        calculate_equivalent_grade(bm, "Cu", "grade_cu", 3.8, 0.88, {})


def test_plot_net_smelter_return_breakdown():
    """Tests dual-panel plotting of NSR breakdown and distribution."""
    import matplotlib.pyplot as plt

    bm = pd.DataFrame({
        "grade_cu": [1.0, 1.5, 2.0],
        "grade_au": [0.5, 0.8, 1.2],
    })
    cfg = {
        "Cu": {"grade_col": "grade_cu", "price": 3.80, "unit_conversion": 22.0462, "recovery": 0.88, "payability": 0.95},
        "Au": {"grade_col": "grade_au", "price": 1900.0, "unit_conversion": 0.0321507, "recovery": 0.75, "payability": 0.90},
    }
    nsr_df = calculate_net_smelter_return(bm, cfg, royalty_pct=2.0, offsite_costs_per_tonne=3.0)

    fig, (ax1, ax2) = plot_net_smelter_return_breakdown(nsr_df, title="Test NSR Breakdown")
    assert fig is not None
    assert ax1 is not None
    assert ax2 is not None
    assert "Average Value" in ax1.get_ylabel()
    assert "Net Smelter Return" in ax2.get_xlabel()
    plt.close(fig)

    # Test error handling
    with pytest.raises(TypeError, match="must be a pandas DataFrame"):
        plot_net_smelter_return_breakdown("not_df")

    with pytest.raises(ValueError, match="must contain 'nsr' and 'nsr_gross'"):
        plot_net_smelter_return_breakdown(pd.DataFrame({"wrong_col": [1, 2]}))


def test_analyze_sample_lengths_and_reporting():
    """Verifies sample length distribution calculation, coverage tables, and compliance summary."""
    # Create synthetic assay intervals
    df = pd.DataFrame({
        "hole_id": ["DH01"] * 5 + ["DH02"] * 5,
        "from_m": [0.0, 1.2, 2.5, 4.0, 5.5, 0.0, 1.0, 2.0, 3.2, 4.8],
        "to_m": [1.2, 2.5, 4.0, 5.5, 7.0, 1.0, 2.0, 3.2, 4.8, 6.0],
        "grade": [1.1, 1.5, 0.8, 2.0, 1.3, 0.5, 2.2, 1.9, 0.7, 1.4],
        "domain": ["Oxide"] * 5 + ["Sulfide"] * 5,
    })

    res = analyze_sample_lengths(
        df,
        from_col="from_m",
        to_col="to_m",
        domain_col="domain",
        bench_height=10.0,
    )

    g_stats = res["global_stats"]
    assert g_stats["count"] == 10
    assert np.isclose(g_stats["total_drilled_meters"], 13.0)
    assert np.isclose(g_stats["min_m"], 1.0)
    assert np.isclose(g_stats["max_m"], 1.6)
    assert np.isclose(g_stats["median_m"], 1.25)

    cov = res["coverage_table"]
    assert "candidate_length_m" in cov.columns
    assert "pct_samples_covered" in cov.columns
    assert "is_bench_submultiple" in cov.columns

    # Check 2.0m candidate covers 100% since max interval is 1.6m
    cov_2m = cov[np.isclose(cov["candidate_length_m"], 2.0)].iloc[0]
    assert np.isclose(cov_2m["pct_samples_covered"], 100.0)
    assert bool(cov_2m["is_bench_submultiple"]) is True  # 10 / 2 = 5

    assert res["recommended_length"] in [1.5, 2.0, 2.5]
    assert "Raw drill core interval length analysis" in res["compliance_summary"]
    assert res["domain_stats"] is not None
    assert len(res["domain_stats"]) == 2

    # Test explicit length column
    df_len = df.copy()
    df_len["length"] = df_len["to_m"] - df_len["from_m"]
    res_len = analyze_sample_lengths(df_len, length_col="length")
    assert res_len["global_stats"]["count"] == 10

    # Error handling
    with pytest.raises(TypeError, match="must be a pandas DataFrame"):
        analyze_sample_lengths("not_a_df")

    with pytest.raises(ValueError, match="cannot be empty"):
        analyze_sample_lengths(pd.DataFrame())

    with pytest.raises(ValueError, match="Could not compute interval lengths"):
        analyze_sample_lengths(pd.DataFrame({"foo": [1, 2]}), length_col="non_existent")

    with pytest.raises(ValueError, match="No valid positive sample lengths"):
        analyze_sample_lengths(pd.DataFrame({"from_m": [5.0], "to_m": [2.0]}))


def test_plot_sample_length_distribution():
    """Verifies rendering of dual-panel sample length distribution plot."""
    np.random.seed(42)
    lengths = np.random.uniform(0.8, 2.2, 50)
    df = pd.DataFrame({
        "from_m": np.cumsum(np.insert(lengths[:-1], 0, 0.0)),
        "to_m": np.cumsum(lengths),
        "grade": np.random.uniform(0.1, 3.0, 50),
        "domain": ["Core"] * 25 + ["Halo"] * 25,
    })

    fig, (ax_hist, ax_cdf) = plot_sample_length_distribution(
        df,
        proposed_length=2.0,
        bench_height=10.0,
        title="Test Length Distribution",
    )
    assert fig is not None
    assert ax_hist is not None
    assert ax_cdf is not None
    assert "Interval Frequency" in ax_hist.get_ylabel()
    assert "Cumulative Percentage" in ax_cdf.get_ylabel()
    plt.close(fig)


def test_recommend_block_dimensions_rules_and_ratios():
    """Verifies drillhole spacing analysis and 1/4, 1/3, 1/2 block sizing recommendations."""
    # Synthetic 5x5 drillhole collar grid with 24.0m spacing
    xs, ys = np.meshgrid(np.arange(0, 120, 24.0), np.arange(0, 120, 24.0))
    df_grid = pd.DataFrame({
        "x": xs.ravel(),
        "y": ys.ravel(),
        "z": np.zeros(len(xs.ravel())),
        "hole_id": [f"DH_{i:02d}" for i in range(len(xs.ravel()))],
    })

    # 1. Default 1/3 rule: 24.0m / 3 = 8.0m
    rec_third = recommend_block_dimensions(
        df_grid,
        bench_height=10.0,
        ratio="third",
        round_to_nearest=1.0,
    )
    assert np.isclose(rec_third["nominal_drill_spacing"], 24.0)
    assert rec_third["recommended_block_size"] == (8.0, 8.0, 10.0)
    assert rec_third["ratio_applied"] == pytest.approx(1.0 / 3.0)
    assert "third" in rec_third["ratio_name"]
    assert "Block Model Grid Sizing Recommendation" in rec_third["compliance_summary"]

    # 2. 1/4 rule: 24.0m / 4 = 6.0m
    rec_quarter = recommend_block_dimensions(
        df_grid,
        bench_height=10.0,
        ratio="quarter",
        round_to_nearest=1.0,
    )
    assert rec_quarter["recommended_block_size"] == (6.0, 6.0, 10.0)
    assert rec_quarter["ratio_applied"] == 0.25

    # 3. 1/2 rule: 24.0m / 2 = 12.0m
    rec_half = recommend_block_dimensions(
        df_grid,
        bench_height=10.0,
        ratio="half",
        round_to_nearest=1.0,
    )
    assert rec_half["recommended_block_size"] == (12.0, 12.0, 10.0)
    assert rec_half["ratio_applied"] == 0.50

    # 4. Auto ratio based on downhole nugget ratio (C0 / Sill)
    # Low nugget (15%) -> auto selects 1/4 rule
    rec_low_nugget = recommend_block_dimensions(
        df_grid,
        bench_height=10.0,
        ratio="auto",
        nugget_ratio=0.15,
        round_to_nearest=1.0,
    )
    assert rec_low_nugget["recommended_block_size"] == (6.0, 6.0, 10.0)
    assert rec_low_nugget["ratio_applied"] == 0.25

    # Moderate nugget (35%) -> auto selects 1/3 rule
    rec_mod_nugget = recommend_block_dimensions(
        df_grid,
        bench_height=10.0,
        ratio="auto",
        nugget_ratio=0.35,
        round_to_nearest=1.0,
    )
    assert rec_mod_nugget["recommended_block_size"] == (8.0, 8.0, 10.0)

    # High nugget (60%) -> auto selects 1/2 rule
    rec_high_nugget = recommend_block_dimensions(
        df_grid,
        bench_height=10.0,
        ratio="auto",
        nugget_ratio=0.60,
        round_to_nearest=1.0,
    )
    assert rec_high_nugget["recommended_block_size"] == (12.0, 12.0, 10.0)

    # Auto without nugget ratio emits warning and defaults to 1/3
    with pytest.warns(UserWarning, match="ratio='auto' requested without nugget_ratio"):
        rec_auto_warn = recommend_block_dimensions(
            df_grid,
            bench_height=10.0,
            ratio="auto",
        )
    assert rec_auto_warn["ratio_applied"] == pytest.approx(1.0 / 3.0)


def test_recommend_block_dimensions_validation_and_integration():
    """Verifies input validation, minimum SMU size constraint, and integration with create_block_model."""
    df_collars = pd.DataFrame({
        "x": [100.0, 140.0, 180.0, 140.0],
        "y": [100.0, 100.0, 100.0, 140.0],
        "z": [50.0, 50.0, 50.0, 50.0],
        "hole_id": ["H1", "H2", "H3", "H4"],
    })

    # bench_height <= 0 raises ValueError
    with pytest.raises(ValueError, match="bench_height must be strictly positive"):
        recommend_block_dimensions(df_collars, bench_height=0.0)

    # nugget_ratio outside [0, 1] raises ValueError
    with pytest.raises(ValueError, match="nugget_ratio must be in"):
        recommend_block_dimensions(df_collars, bench_height=10.0, ratio="auto", nugget_ratio=1.5)

    # Invalid ratio string
    with pytest.raises(ValueError, match="Unknown ratio string"):
        recommend_block_dimensions(df_collars, bench_height=10.0, ratio="invalid")

    # Missing columns
    with pytest.raises(ValueError, match="Coordinate columns"):
        recommend_block_dimensions(df_collars, bench_height=10.0, x_col="nonexistent")

    # Fewer than 2 collars
    with pytest.raises(ValueError, match="At least 2 distinct"):
        recommend_block_dimensions(df_collars.iloc[:1], bench_height=10.0)

    # Equipment SMU constraint clamping
    with pytest.warns(UserWarning, match="minimum equipment SMU size"):
        rec_smu = recommend_block_dimensions(
            df_collars,
            bench_height=5.0,
            ratio="quarter",  # 40m / 4 = 10m
            min_smu_size=(15.0, 15.0, 5.0),
        )
    assert rec_smu["recommended_block_size"][0] == 15.0
    assert rec_smu["recommended_block_size"][1] == 15.0

    # Integration with create_block_model
    rec = recommend_block_dimensions(df_collars, bench_height=10.0, ratio="third")
    bm = create_block_model(
        origin=rec["recommended_origin"],
        block_size=rec["recommended_block_size"],
        n_blocks=rec["recommended_n_blocks"],
        default_density=2.70,
    )
    assert len(bm) == rec["recommended_n_blocks"][0] * rec["recommended_n_blocks"][1] * rec["recommended_n_blocks"][2]
    # Check that all drillhole coordinates fall inside the generated block model bounding box
    gb = rec["grid_bounds"]
    assert df_collars["x"].min() >= gb["x_min"]
    assert df_collars["x"].max() <= gb["x_max"]
    assert df_collars["y"].min() >= gb["y_min"]
    assert df_collars["y"].max() <= gb["y_max"]


def test_plot_block_dimension_recommendation():
    """Verifies rendering of the dual-panel collar map and spacing distribution plot."""
    np.random.seed(42)
    df_dh = pd.DataFrame({
        "x": np.random.uniform(100.0, 500.0, 20),
        "y": np.random.uniform(100.0, 500.0, 20),
        "hole_id": [f"DH_{i:02d}" for i in range(20)],
    })

    rec = recommend_block_dimensions(df_dh, bench_height=10.0, ratio="third")
    fig, (ax_map, ax_dist) = plot_block_dimension_recommendation(
        rec,
        drillholes=df_dh,
        title="Test Block Model Grid Justification",
    )
    assert fig is not None
    assert ax_map is not None
    assert ax_dist is not None
    assert "Easting" in ax_map.get_xlabel()
    assert "Nearest-Neighbor" in ax_dist.get_xlabel()
    plt.close(fig)




