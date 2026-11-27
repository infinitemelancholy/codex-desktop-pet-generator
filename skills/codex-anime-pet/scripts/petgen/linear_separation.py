"""Closed affine-chord separation of two moving convex primitives."""
import numpy as np


def certify_linear_axis_separation(start, end, first_primitive_size):
    """Return sufficient zero-contact certificates and outward axis bounds.

    Stencils are matching finite float64 arrays shaped (N, 4, 3). The first
    `first_primitive_size` points form one convex primitive; the remaining
    points form the other. Use 1 for vertex/triangle and 2 for edge/edge.
    The caller supplies this point order explicitly; no IPC order is inferred.

    Returns a boolean (N,) mask and lower/upper (N, 3) bounds on every
    cross-primitive coordinate difference throughout the closed chord.
    Each difference is affine in time. If all pairs have the same strict
    sign on one coordinate at both endpoints, their convex hulls cannot
    intersect anywhere on [0, 1]. Subtractions are rounded outward before
    reduction. No tolerance, min-distance or native CCD policy is changed.

    False is unresolved and must retain the caller's other certificates or
    CCD checks. This does not certify positive clearance or nonlinear FK.
    """
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    if (first_primitive_size not in (1, 2)
            or start.ndim != 3 or start.shape[1:] != (4, 3)
            or end.shape != start.shape
            or not np.isfinite(start).all() or not np.isfinite(end).all()):
        raise ValueError('Finite matching N×4×3 stencils and primitive size 1 or 2 required')
    k = first_primitive_size
    before = start[:, :k, None, :] - start[:, None, k:, :]
    after = end[:, :k, None, :] - end[:, None, k:, :]
    lower = np.minimum(np.nextafter(before, -np.inf).min(axis=(1, 2)),
                       np.nextafter(after, -np.inf).min(axis=(1, 2)))
    upper = np.maximum(np.nextafter(before, np.inf).max(axis=(1, 2)),
                       np.nextafter(after, np.inf).max(axis=(1, 2)))
    certified = (lower > 0).any(axis=1) | (upper < 0).any(axis=1)
    return certified, lower, upper
