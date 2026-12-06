from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, cKDTree
from shapely.geometry import MultiPoint, Point, Polygon, box
from shapely.ops import voronoi_diagram


def polygonal_estimation(
    drillholes: pd.DataFrame,
    bulk_density: float,
    boundary: Optional[Sequence[Tuple[float, float]]] = None,
    max_radius: Optional[float] = None,
    clip_to_convex_hull: bool = False,
    grade_col: str = "grade",
    thickness_col: str = "thickness",
    x_col: str = "x",
    y_col: str = "y",
    hole_id_col: str = "hole_id",
    domain_col: Optional[str] = None,
    domain_boundaries: Optional[Mapping[Any, Sequence[Tuple[float, float]]]] = None,
    metal_factor: float = 0.01,
) -> pd.DataFrame:
    """Estimates in-situ mineral resources and volumes using the method of polygons of influence (Voronoi tessellation).

    Supports geological domain boundaries: when `domain_col` is provided, Voronoi tessellations
    are constructed strictly within each domain, ensuring polygons never cross geological contacts.

    Parameters
    ----------
    drillholes : pd.DataFrame
        DataFrame of exploration drill holes or blast holes with coordinates, assays, and intercept thicknesses.
    bulk_density : float
        Specific gravity / bulk density in tonnes per cubic meter (t/m^3).
        Site-specific parameter required without default.
    boundary : Sequence[Tuple[float, float]], optional
        Closed polygon coordinates [(x1, y1), (x2, y2), ...] defining concession or pit perimeter.
    max_radius : float, optional
        Maximum radius of influence (meters) to restrict spatial extrapolation around each drillhole.
    clip_to_convex_hull : bool, default False
        If True, clips all polygons strictly to the convex hull of the drillholes,
        preventing extrapolation beyond the outermost drill pattern.
    grade_col : str, default "grade"
        Column name for assay grade (e.g., % Cu, g/t Au, or attribute fraction).
    thickness_col : str, default "thickness"
        Column name for vertical intercept thickness or bench height in meters.
    x_col : str, default "x"
        Easting coordinate column name.
    y_col : str, default "y"
        Northing coordinate column name.
    hole_id_col : str, default "hole_id"
        Identifier column name for each drillhole.
    domain_col : str, optional
        Column name for geological domain. When provided, polygons are strictly segregated
        by domain, honoring hard geological boundaries.
    domain_boundaries : Mapping[Any, Sequence[Tuple[float, float]]], optional
        Mapping from domain identifier to boundary polygon coordinates for that specific domain.
    metal_factor : float, default 0.01
        Multiplier converting (grade * tonnes) to raw metal quantity (e.g., tonnes of metal).
        Default is 0.01 for percentage grades (% Cu). For g/t or ppm, use 1e-6 (or 1.0 for grams).

    Returns
    -------
    pd.DataFrame
        Table with one row per drillhole polygon containing:
        - hole_id, x, y, grade, thickness
        - area_m2: Plan area of polygon of influence (m^2)
        - volume_m3: In-situ rock volume (area * thickness)
        - tonnes: Mineral mass (volume * bulk_density)
        - contained_metal: Quantity of metal (tonnes * grade * metal_factor)
        - vertices: List of (x, y) coordinates forming the polygon perimeter
        - domain: Geological domain identifier (if domain_col provided)
    """
    if bulk_density <= 0:
        raise ValueError("bulk_density must be positive.")

    output_cols = [
        hole_id_col,
        x_col,
        y_col,
        grade_col,
        thickness_col,
        "area_m2",
        "volume_m3",
        "tonnes",
        "contained_metal",
        "vertices",
    ]

    # Handle domain-segregated polygonal estimation
    if domain_col is not None and domain_col in drillholes.columns:
        output_cols_dom = output_cols + [domain_col]
        if drillholes.empty:
            return pd.DataFrame(columns=output_cols_dom)

        dfs = []
        for dom, grp in drillholes.groupby(domain_col):
            dom_bound = domain_boundaries.get(dom) if domain_boundaries else boundary
            dom_df = polygonal_estimation(
                drillholes=grp,
                boundary=dom_bound,
                bulk_density=bulk_density,
                max_radius=max_radius,
                clip_to_convex_hull=clip_to_convex_hull,
                grade_col=grade_col,
                thickness_col=thickness_col,
                x_col=x_col,
                y_col=y_col,
                hole_id_col=hole_id_col,
                domain_col=None,
                metal_factor=metal_factor,
            )
            dom_df[domain_col] = dom
            dfs.append(dom_df)

        if not dfs:
            return pd.DataFrame(columns=output_cols_dom)
        return pd.concat(dfs, ignore_index=True)

    if drillholes.empty:
        return pd.DataFrame(columns=output_cols)

    points = [Point(x, y) for x, y in zip(drillholes[x_col], drillholes[y_col])]
    xs = drillholes[x_col].to_numpy()
    ys = drillholes[y_col].to_numpy()

    # 1. Determine outer bounding geometry
    if boundary is not None and len(boundary) >= 3:
        boundary_geom = Polygon(boundary)
        envelope = boundary_geom
    else:
        # Default envelope: data bounding box with 10% padding
        pad_x = max(float(xs.max() - xs.min()), 100) * 0.1
        pad_y = max(float(ys.max() - ys.min()), 100) * 0.1
        boundary_geom = box(
            float(xs.min() - pad_x),
            float(ys.min() - pad_y),
            float(xs.max() + pad_x),
            float(ys.max() + pad_y),
        )
        envelope = boundary_geom

    # Restrict bounding geometry to the convex hull of informing drillholes if requested
    if clip_to_convex_hull and len(points) >= 3:
        hull_geom = MultiPoint(points).convex_hull
        boundary_geom = boundary_geom.intersection(hull_geom)
        envelope = boundary_geom

    # 2. Tessellation: Single hole vs Multi-hole Voronoi
    if len(drillholes) == 1:
        voronoi_cells = [envelope]
    else:
        multi_pt = MultiPoint(points)
        # Bounded Voronoi diagram inside envelope
        voronoi_collection = voronoi_diagram(multi_pt, envelope=envelope)
        voronoi_cells = list(voronoi_collection.geoms)

    # 3. Match each drillhole to its cell and clip against boundary & max_radius
    rows = []
    for _, hole in drillholes.iterrows():
        pt = Point(hole[x_col], hole[y_col])

        # Find Voronoi cell containing this drillhole collar
        cell = next((c for c in voronoi_cells if c.intersects(pt)), None)

        if cell is None:
            # Fallback: nearest cell by centroid distance in case of floating point issues when a point is on a boundary.
            cell = min(voronoi_cells, key=lambda c: c.distance(pt))

        # Clip cell against boundary
        clipped = cell.intersection(boundary_geom)

        # Optionally clip to maximum radius of influence (circular buffer)
        if max_radius is not None and max_radius > 0.0:
            clipped = clipped.intersection(pt.buffer(max_radius))

        # Extract polygon metrics
        area = float(clipped.area) if not clipped.is_empty else 0.0
        thickness = float(hole[thickness_col])
        grade = float(hole[grade_col])
        volume = area * thickness
        tonnes = volume * bulk_density
        metal = tonnes * grade * metal_factor

        # Extract exterior vertices [(x1, y1), (x2, y2), ...]
        if not clipped.is_empty and hasattr(clipped, "exterior"):
            vertices = list(clipped.exterior.coords)
        elif not clipped.is_empty and hasattr(clipped, "geoms"):
            # MultiPolygon case (take largest piece or exterior of first)
            largest = max(clipped.geoms, key=lambda g: g.area)
            vertices = list(largest.exterior.coords)
        else:
            vertices = []

        rows.append(
            {
                hole_id_col: hole[hole_id_col],
                x_col: hole[x_col],
                y_col: hole[y_col],
                grade_col: grade,
                thickness_col: thickness,
                "area_m2": area,
                "volume_m3": volume,
                "tonnes": tonnes,
                "contained_metal": metal,
                "vertices": vertices,
            }
        )
    return pd.DataFrame(rows)


def polygonal_resource_summary(
    df: pd.DataFrame,
    tonnes_col: str = "tonnes",
    grade_col: str = "grade",
    area_col: str = "area_m2",
    volume_col: str = "volume_m3",
    metal_factor: float = 0.01,
) -> dict[str, float]:
    """Calculates global in-situ resource metrics from an estimated polygon table.

    Parameters
    ----------
    df : pd.DataFrame
        Estimated polygon table (output of polygonal_estimation).
    tonnes_col : str, default "tonnes"
        Column name for mineral tonnage.
    grade_col : str, default "grade"
        Column name for mineral grade.
    area_col : str, default "area_m2"
        Column name for polygon surface area.
    volume_col : str, default "volume_m3"
        Column name for in-situ rock volume.
    metal_factor : float, default 0.01
        Multiplier converting (grade * tonnes) to contained metal quantity.
        Default is 0.01 for percentage grades (% Cu).

    Returns
    -------
    dict[str, float]
        Dictionary containing total_tonnes, mean_grade, contained_metal,
        total_area_m2, total_volume_m3, drillhole_count, and mean_polygon_area_m2.
    """
    if df.empty:
        return {
            "total_tonnes": 0.0,
            "mean_grade": 0.0,
            "contained_metal": 0.0,
            "total_area_m2": 0.0,
            "total_volume_m3": 0.0,
            "drillhole_count": 0,
            "mean_polygon_area_m2": 0.0,
        }

    total_tonnes = float(df[tonnes_col].sum())
    total_area = float(df[area_col].sum()) if area_col in df.columns else 0.0
    total_volume = float(df[volume_col].sum()) if volume_col in df.columns else 0.0

    if "contained_metal" in df.columns:
        contained_metal = float(df["contained_metal"].sum())
    else:
        contained_metal = float((df[tonnes_col] * df[grade_col] * metal_factor).sum())

    mean_grade = (
        float((df[tonnes_col] * df[grade_col]).sum() / total_tonnes)
        if total_tonnes > 0.0
        else 0.0
    )

    return {
        "total_tonnes": total_tonnes,
        "mean_grade": mean_grade,
        "contained_metal": contained_metal,
        "total_area_m2": total_area,
        "total_volume_m3": total_volume,
        "drillhole_count": len(df),
        "mean_polygon_area_m2": total_area / len(df) if len(df) > 0 else 0.0,
    }


def format_polygonal_summary(
    summary: Mapping[str, float],
    grade_unit: str = "%",
    metal_unit: str = "units",
) -> str:
    """Formats the polygonal in-situ resource summary dictionary into an executive text table."""
    lines = [
        "=" * 64,
        "             POLYGONAL IN-SITU RESOURCE SUMMARY",
        "=" * 64,
        f"Total Mineral Tonnage  : {summary.get('total_tonnes', 0.0):>15,.1f} tonnes",
        f"Mean Weighted Grade    : {summary.get('mean_grade', 0.0):>15.4f} {grade_unit}",
        f"Contained Metal        : {summary.get('contained_metal', 0.0):>15,.1f} {metal_unit}",
        f"Total Surface Area     : {summary.get('total_area_m2', 0.0):>15,.1f} m²",
        f"Total Rock Volume      : {summary.get('total_volume_m3', 0.0):>15,.1f} m³",
        f"Total Sample Points    : {int(summary.get('drillhole_count', 0)):>15d}",
        f"Mean Area of Influence : {summary.get('mean_polygon_area_m2', 0.0):>15,.1f} m²",
        "=" * 64,
    ]
    return "\n".join(lines)
