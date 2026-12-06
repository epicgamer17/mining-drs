from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
from scipy.spatial import Delaunay


def compute_anisotropy_rotation_matrix(
    dim: int = 3,
    angles: Optional[Union[float, Sequence[float], Mapping[str, float]]] = None,
) -> np.ndarray:
    """Computes an orthonormal rotation matrix for 2D or 3D spatial anisotropy.

    Following international geostatistical standards (CIM MRMR §6.8/§6.9, SME Handbook,
    Deutsch & Journel 1998, SGeMS) (TODO: Manually Verify):
    - In 2D:
      `azimuth` (degrees clockwise from North / +Y axis) or standard strike angle.
      Major axis is oriented along strike; minor axis is across strike.
      R = [[sin(a), cos(a)], [cos(a), -sin(a)]]
    - In 3D:
      1. `azimuth` (alpha): Strike angle clockwise from North (+Y) in horizontal plane.
      2. `dip` (beta): Downward inclination from horizontal (-90 to +90 deg).
      3. `plunge` (theta): Pitch/rake angle in the plane of structure (-90 to +90 deg).
      Basis vectors:
      - u1 (major): along strike (or plunging within strike plane)
      - u2 (semi-major): down-dip
      - u3 (minor): normal to structure (across thickness)
      R has rows [u1, u2, u3], so R @ x projects x onto [major, semi-major, minor].

    Parameters
    ----------
    dim : int, default 3
        Spatial dimension (2 or 3).
    angles : float, Sequence[float], or Mapping[str, float], optional
        In 2D: azimuth angle (float or dict with "azimuth"/"strike").
        In 3D: (azimuth, dip, plunge) tuple or dict with keys "azimuth", "dip", "plunge".
        Defaults to None (azimuth=0, dip=0, plunge=0).

    Returns
    -------
    np.ndarray
        Orthonormal rotation matrix of shape (dim, dim).
    """
    if dim == 2:
        if angles is None:
            azimuth = 0.0
        elif isinstance(angles, (int, float)):
            azimuth = float(angles)
        elif isinstance(angles, Mapping):
            azimuth = float(angles.get("azimuth", angles.get("strike", 0.0)))
        else:
            azimuth = float(angles[0]) if len(angles) > 0 else 0.0

        a = np.radians(azimuth)
        return np.array(
            [
                [np.sin(a), np.cos(a)],
                [np.cos(a), -np.sin(a)],
            ],
            dtype=float,
        )

    elif dim == 3:
        if angles is None:
            azimuth, dip, plunge = 0.0, 0.0, 0.0
        elif isinstance(angles, (int, float)):
            azimuth, dip, plunge = float(angles), 0.0, 0.0
        elif isinstance(angles, Mapping):
            azimuth = float(angles.get("azimuth", angles.get("strike", 0.0)))
            dip = float(angles.get("dip", 0.0))
            plunge = float(angles.get("plunge", angles.get("rake", 0.0)))
        else:
            ang = list(angles)
            azimuth = float(ang[0]) if len(ang) > 0 else 0.0
            dip = float(ang[1]) if len(ang) > 1 else 0.0
            plunge = float(ang[2]) if len(ang) > 2 else 0.0

        a = np.radians(azimuth)
        b = np.radians(dip)
        th = np.radians(plunge)

        # Strike vector (along azimuth in horizontal plane):
        u1 = np.array([np.sin(a), np.cos(a), 0.0], dtype=float)
        # Dip vector (perpendicular to strike, dipping downward by angle b):
        u2 = np.array(
            [np.cos(a) * np.cos(b), -np.sin(a) * np.cos(b), -np.sin(b)],
            dtype=float,
        )
        # Normal vector (minor axis, normal to the dipping plane):
        u3 = np.array(
            [np.cos(a) * np.sin(b), -np.sin(a) * np.sin(b), np.cos(b)],
            dtype=float,
        )

        # Plunge rotation in the (u1, u2) plane:
        if abs(th) > 1e-9:
            u1_p = np.cos(th) * u1 + np.sin(th) * u2
            u2_p = -np.sin(th) * u1 + np.cos(th) * u2
            u1, u2 = u1_p, u2_p

        return np.vstack([u1, u2, u3])
    else:
        raise ValueError(f"dim must be 2 or 3, got {dim}")


def transform_anisotropic_coordinates(
    coords: np.ndarray,
    ranges: Optional[Union[float, Sequence[float], Mapping[str, float]]] = None,
    angles: Optional[Union[float, Sequence[float], Mapping[str, float]]] = None,
) -> tuple[np.ndarray, float]:
    """Transforms spatial coordinates into an isotropic equivalent space.

    Maps physical coordinates through rotation R and aspect-ratio scaling S such that
    Euclidean distances in the transformed space equal the anisotropic lag distance h_aniso:
    h_aniso = a_major * sqrt( (u_major / a_major)^2 + (u_semi / a_semi)^2 + (u_minor / a_minor)^2 )

    Parameters
    ----------
    coords : np.ndarray
        Coordinate array of shape (..., 2) or (..., 3).
    ranges : float, Sequence[float], or Mapping[str, float], optional
        Directional correlation / search ranges:
        - 2D: (range_major, range_minor) or dict with "major", "minor".
        - 3D: (range_major, range_semi_major, range_minor) or dict with "major", "semi_major", "minor".
        If a single scalar float or None is provided, coordinates are treated as isotropic.
    angles : float, Sequence[float], or Mapping[str, float], optional
        Rotation angles:
        - 2D: azimuth angle (degrees clockwise from North).
        - 3D: (azimuth, dip, plunge) in degrees.

    Returns
    -------
    transformed_coords : np.ndarray
        Coordinates in isotropic equivalent metric space of same shape as coords.
    major_range : float
        The reference major range a_major.
    """
    coords_arr = np.asarray(coords, dtype=float)
    if coords_arr.size == 0:
        def_range = (
            100.0
            if ranges is None
            else (float(ranges) if isinstance(ranges, (int, float)) else 100.0)
        )
        return coords_arr, def_range

    dim = coords_arr.shape[-1]
    if dim not in (2, 3):
        raise ValueError(f"Coordinates must have last dimension 2 or 3, got {dim}")

    # 1. Parse ranges
    if ranges is None:
        return coords_arr, 100.0
    if isinstance(ranges, (int, float)):
        return coords_arr, float(ranges)

    if isinstance(ranges, Mapping):
        if dim == 2:
            r_major = float(ranges.get("major", ranges.get("range_major", 100.0)))
            r_minor = float(ranges.get("minor", ranges.get("range_minor", r_major)))
            r_list = [r_major, r_minor]
        else:
            r_major = float(ranges.get("major", ranges.get("range_major", 100.0)))
            r_semi = float(
                ranges.get("semi_major", ranges.get("range_semi_major", r_major))
            )
            r_minor = float(ranges.get("minor", ranges.get("range_minor", r_semi)))
            r_list = [r_major, r_semi, r_minor]
    else:
        r_list = [float(r) for r in ranges]
        if dim == 2 and len(r_list) < 2:
            raise ValueError(
                f"2D anisotropy requires 2 ranges (major, minor), got {len(r_list)}"
            )
        if dim == 3 and len(r_list) < 3:
            raise ValueError(
                f"3D anisotropy requires 3 ranges (major, semi_major, minor), got {len(r_list)}"
            )
        r_major = r_list[0]

    # Check if isotropic
    is_iso = all(abs(r - r_major) < 1e-9 for r in r_list)
    if is_iso:
        return coords_arr, r_major

    # 2. Get rotation matrix R
    R = compute_anisotropy_rotation_matrix(dim, angles=angles)

    # 3. Scaling factors relative to r_major
    if dim == 2:
        r_minor = max(r_list[1], 1e-6)
        scale = np.array([1.0, r_major / r_minor], dtype=float)
    else:
        r_semi = max(r_list[1], 1e-6)
        r_minor = max(r_list[2], 1e-6)
        scale = np.array([1.0, r_major / r_semi, r_major / r_minor], dtype=float)

    # 4. Transform: (coords @ R.T) * scale
    transformed = (coords_arr @ R.T) * scale
    return transformed, r_major


def compute_anisotropic_distance(
    coords1: np.ndarray,
    coords2: Optional[np.ndarray] = None,
    ranges: Optional[Union[float, Sequence[float], Mapping[str, float]]] = None,
    angles: Optional[Union[float, Sequence[float], Mapping[str, float]]] = None,
) -> np.ndarray:
    """Computes anisotropic distance between points or coordinate lag vectors.

    Parameters
    ----------
    coords1 : np.ndarray
        Either coordinate differences of shape (..., dim) or point coordinates of shape (N, dim).
    coords2 : np.ndarray, optional
        Target coordinates of shape (M, dim) or (dim,). If None, coords1 is treated as
        coordinate difference vectors or self-distance coordinates.
    ranges : float, Sequence[float], or Mapping[str, float], optional
        Directional ranges (major, semi-major, minor) or (major, minor).
    angles : float, Sequence[float], or Mapping[str, float], optional
        Rotation angles (azimuth, dip, plunge) or azimuth.

    Returns
    -------
    np.ndarray
        Array of anisotropic distances.
    """
    c1 = np.asarray(coords1, dtype=float)
    if coords2 is not None:
        c2 = np.asarray(coords2, dtype=float)
        c1_t, _ = transform_anisotropic_coordinates(c1, ranges=ranges, angles=angles)
        c2_t, _ = transform_anisotropic_coordinates(c2, ranges=ranges, angles=angles)
        if c1_t.ndim == 2 and c2_t.ndim == 2:
            diffs = c1_t[:, None, :] - c2_t[None, :, :]
            return np.linalg.norm(diffs, axis=-1)
        elif c1_t.ndim == 2 and c2_t.ndim == 1:
            diffs = c1_t - c2_t[None, :]
            return np.linalg.norm(diffs, axis=-1)
        else:
            diffs = c1_t - c2_t
            return np.linalg.norm(diffs, axis=-1)
    else:
        # coords1 is already difference vectors
        c1_t, _ = transform_anisotropic_coordinates(c1, ranges=ranges, angles=angles)
        return np.linalg.norm(c1_t, axis=-1)


def is_within_convex_hull(
    samples_xy: np.ndarray,
    grid_points: np.ndarray,
) -> np.ndarray:
    """Classifies target points as Interpolation (True) or Extrapolation (False).

    A target point x* is interpolated if it lies strictly within the Convex Hull
    of the informing drillhole samples S.

    Parameters
    ----------
    samples_xy : np.ndarray
        Sample collar/assay coordinates of shape (N, 2) or (N, 3).
    grid_points : np.ndarray
        Target estimation coordinates of shape (M, 2) or (M, 3).

    Returns
    -------
    np.ndarray of bool
        Boolean mask of shape (M,) where True indicates interpolation and False
        indicates extrapolation outside the drillhole envelope.
    """
    delaunay = Delaunay(samples_xy)
    return delaunay.find_simplex(grid_points) >= 0
