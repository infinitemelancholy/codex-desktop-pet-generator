"""Closed-chord certificates and common grounded placement for linear geometry."""
import numpy as np


def _interval_add(left, right):
    return (np.nextafter(left[0] + right[0], -np.inf),
            np.nextafter(left[1] + right[1], np.inf))


def _interval_subtract(left, right):
    return (np.nextafter(left[0] - right[1], -np.inf),
            np.nextafter(left[1] - right[0], np.inf))


def _interval_multiply(left, right):
    products = np.stack([left[0] * right[0], left[0] * right[1],
                         left[1] * right[0], left[1] * right[1]])
    return (np.nextafter(products.min(0), -np.inf),
            np.nextafter(products.max(0), np.inf))


def _coordinate(interval, axis):
    return interval[0][..., axis], interval[1][..., axis]


def _determinant(first, second, third):
    cross = [
        _interval_subtract(
            _interval_multiply(_coordinate(first, a), _coordinate(second, b)),
            _interval_multiply(_coordinate(first, b), _coordinate(second, a)))
        for a, b in ((1, 2), (2, 0), (0, 1))
    ]
    return _interval_add(
        _interval_add(_interval_multiply(cross[0], _coordinate(third, 0)),
                      _interval_multiply(cross[1], _coordinate(third, 1))),
        _interval_multiply(cross[2], _coordinate(third, 2)))


def certify_linear_noncoplanarity(start, end):
    """Return sufficient closed-chord noncoplanarity certificates and bounds.

    Inputs convert to finite float64 arrays of matching shape (N, 4, 3).
    The four points interpolate affinely from start to end on [0, 1].
    Returns (certified, lower, upper), shaped (N,), (N, 4), (N, 4).
    Bounds enclose the cubic determinant's four Bernstein coefficients,
    using outward rounding after every arithmetic operation, including 1/3.

    True proves zero-distance FV/EE contact impossible for that stencil on
    the entire closed chord. False means unresolved, including coplanarity,
    degeneracy and uncertain signs; callers must retain their CCD checks.
    This does not certify positive clearance or nonlinear/FK trajectories.
    """
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    if (start.ndim != 3 or start.shape[1:] != (4, 3)
            or end.shape != start.shape
            or not np.isfinite(start).all() or not np.isfinite(end).all()):
        raise ValueError('Finite matching N×4×3 linear-motion stencil endpoints required')

    endpoints = [
        [_interval_subtract((points[:, b], points[:, b]),
                            (points[:, a], points[:, a]))
         for a, b in ((0, 1), (2, 3), (0, 2))]
        for points in (start, end)
    ]
    first, last = endpoints
    third = (np.nextafter(np.float64(1 / 3), -np.inf),
             np.nextafter(np.float64(1 / 3), np.inf))
    coefficients = [
        _determinant(*first),
        _interval_multiply(_interval_add(_interval_add(
            _determinant(last[0], first[1], first[2]),
            _determinant(first[0], last[1], first[2])),
            _determinant(first[0], first[1], last[2])), third),
        _interval_multiply(_interval_add(_interval_add(
            _determinant(first[0], last[1], last[2]),
            _determinant(last[0], first[1], last[2])),
            _determinant(last[0], last[1], first[2])), third),
        _determinant(*last),
    ]
    lower = np.stack([coefficient[0] for coefficient in coefficients], axis=1)
    upper = np.stack([coefficient[1] for coefficient in coefficients], axis=1)
    certified = (lower > 0).all(1) | (upper < 0).all(1)
    return certified, lower, upper


def linear_grounded_partition(start_positions, end_positions, ground_node_ids, plane_y):
    """Return contact switches and one common Y placement for a linear chord.

    The caller declares a grounded chord and actual physical sole node IDs.
    Y increases toward the plane. Returned fractions partition [0, 1]; the
    common_y_translation values interpolate affinely on those intervals.
    active_sole_node identifies the supporting node in each open interval.

    Apply the same translation to every actor point, material parent and
    joint position. This preserves relative geometry and bone lengths. It
    does not project individual nodes or infer whether an action is airborne.
    Values use float64 arithmetic; independently check physical contact,
    collision, sliding and velocity at the resulting switches.
    """
    start = np.asarray(start_positions, dtype=np.float64)
    end = np.asarray(end_positions, dtype=np.float64)
    nodes = np.asarray(ground_node_ids)
    if (start.ndim != 2 or start.shape[1] != 3 or end.shape != start.shape
            or nodes.ndim != 1 or not np.issubdtype(nodes.dtype, np.integer)
            or len(nodes) == 0 or nodes.min() < 0 or nodes.max() >= len(start)
            or not np.isfinite(start).all() or not np.isfinite(end).all()
            or not np.isfinite(plane_y)):
        raise ValueError('Finite matching world positions, actual sole node IDs and finite Y plane required')

    intercept = start[nodes, 1]
    slope = end[nodes, 1] - intercept
    order = np.lexsort((-intercept, slope))
    hull, begins = [], []
    for index in order:
        if hull and slope[index] == slope[hull[-1]]:
            continue
        crossing = -np.inf
        while hull:
            previous = hull[-1]
            crossing = (intercept[previous] - intercept[index]) / (slope[index] - slope[previous])
            if crossing > begins[-1]:
                break
            hull.pop()
            begins.pop()
        if not hull:
            crossing = -np.inf
        hull.append(index)
        begins.append(crossing)

    begins = np.asarray(begins)
    fractions = np.r_[0., begins[(begins > 0) & (begins < 1)], 1.]
    translations = np.asarray([plane_y - np.max(intercept + slope * time) for time in fractions])
    middle = (fractions[:-1] + fractions[1:]) / 2
    support = np.asarray([nodes[np.argmax(intercept + slope * time)] for time in middle])
    return dict(fractions=fractions, common_y_translation=translations, active_sole_node=support)
