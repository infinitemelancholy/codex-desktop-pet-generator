"""Build closed authoring meshes from paired orthographic contours.

The model coordinates are x across the body, y increasing downward along
the limb, and +z toward the front. Profiles and skinning use model units.
Source-specific landmarks, image bounds and texture placement stay with the
authoring recipe.
"""
from numbers import Integral

import numpy as np


def sections_from_profiles(heights, front_profile, side_profile):
    """Interpolate (y, minimum, maximum) profile rows into (y, x0, x1, z0, z1)."""
    heights = np.asarray(heights, dtype=float)
    if (heights.ndim != 1 or len(heights) < 2 or not np.isfinite(heights).all()
            or np.any(np.diff(heights) <= 0)):
        raise ValueError('Section heights must be a finite, strictly increasing sequence')
    ranges = []
    for profile in (front_profile, side_profile):
        rows = np.asarray(profile, dtype=float)
        if (rows.ndim != 2 or rows.shape[1] != 3 or len(rows) < 2
                or not np.isfinite(rows).all() or np.any(np.diff(rows[:, 0]) <= 0)
                or np.any(rows[:, 2] <= rows[:, 1])):
            raise ValueError('Profile rows must give increasing heights and nonempty ranges')
        if heights[0] < rows[0, 0] or heights[-1] > rows[-1, 0]:
            raise ValueError('The requested heights extend outside an authored profile')
        ranges.extend(np.interp(heights, rows[:, 0], rows[:, col]) for col in (1, 2))
    return np.column_stack((heights, *ranges))


def loft_sections(sections, *, radial_segments=32, contour_powers=1):
    """Return vertices, outward triangles and triangle sectors for a capped loft.

    A section is (y, x_min, x_max, z_min, z_max). Each positive contour power
    changes the corner roundness of that height ring. Sectors start at +z and
    rise toward +x, with -1 for the top cap and -2 for the bottom cap.
    """
    if (not isinstance(radial_segments, Integral) or radial_segments < 8
            or radial_segments % 8):
        raise ValueError('A section mesh needs a positive multiple of eight radial segments')
    profile = np.asarray(sections, dtype=float)
    if (profile.ndim != 2 or profile.shape[1] != 5 or len(profile) < 2
            or not np.isfinite(profile).all() or np.any(np.diff(profile[:, 0]) <= 0)
            or np.any(profile[:, 2] <= profile[:, 1]) or np.any(profile[:, 4] <= profile[:, 3])):
        raise ValueError('Sections must increase in height and have positive finite width and depth')
    powers = np.broadcast_to(np.asarray(contour_powers, dtype=float), (len(profile),))
    if not np.isfinite(powers).all() or np.any(powers <= 0):
        raise ValueError('Section contour powers must be positive and finite')

    count = radial_segments
    angles = np.arange(count) * 2 * np.pi / count
    sine, cosine = np.sin(angles), np.cos(angles)
    vertices = []
    for (height, x_min, x_max, z_min, z_max), power in zip(profile, powers):
        x_shape = np.sign(sine) * np.abs(sine) ** power
        z_shape = np.sign(cosine) * np.abs(cosine) ** power
        x = (x_min + x_max) * .5 + (x_max - x_min) * .5 * x_shape
        z = (z_min + z_max) * .5 + (z_max - z_min) * .5 * z_shape
        vertices.extend(np.stack((x, np.full(count, height), z), axis=1))
    vertices = np.array(vertices)
    triangles, sectors = [], []
    for ring in range(len(profile) - 1):
        upper, lower = ring * count, (ring + 1) * count
        for j in range(count):
            k = (j + 1) % count
            triangles.extend(((upper+j, upper+k, lower+j), (upper+k, lower+k, lower+j)))
            sectors.extend((j, j))
    top, bottom, rim = len(vertices), len(vertices) + 1, (len(profile) - 1) * count
    vertices = np.concatenate((vertices, vertices[:count].mean(0)[None], vertices[-count:].mean(0)[None]))
    for j in range(count):
        k = (j + 1) % count
        triangles.extend(((top, k, j), (bottom, rim+j, rim+k)))
        sectors.extend((-1, -2))
    return vertices, np.asarray(triangles), np.asarray(sectors)


def chart_sectors(triangles, triangle_sectors, *, radial_segments, outer_side, outer_image_right):
    """Assign front, heel, outer, inner and cap charts and normalized corner u.

    outer_side is the sign of the outer x direction. outer_image_right is
    the sign of the side source's image-right axis along model z. Each
    anatomical quadrant spans its source chart once. Vertical UVs use the
    registered source's height landmarks in the calling recipe.
    """
    if outer_side not in (-1, 1) or outer_image_right not in (-1, 1):
        raise ValueError('Chart direction signs must be -1 or 1')
    midpoint = (triangle_sectors + .5) * 360 / radial_segments
    names = np.full(len(triangle_sectors), 'inner')
    names[(midpoint < 45) | (midpoint >= 315)] = 'front'
    names[(midpoint >= 135) & (midpoint < 225)] = 'heel'
    outside = (midpoint >= 45) & (midpoint < 135) if outer_side > 0 else (midpoint >= 225) & (midpoint < 315)
    names[outside] = 'outer'
    names[triangle_sectors == -1] = 'top'
    names[triangle_sectors == -2] = 'sole'
    # Preserve the same ring arithmetic used by the loft itself.
    angles = (np.arange(radial_segments) * 2 * np.pi / radial_segments)[triangles % radial_segments]
    phase = np.zeros(angles.shape)
    front, heel, outer = (names == chart for chart in ('front', 'heel', 'outer'))
    phase[front] = np.sin(angles[front])
    phase[heel] = -np.sin(angles[heel])
    phase[outer] = np.cos(angles[outer]) * outer_image_right
    return names, np.clip(.5 + phase / (2 ** .5), 0, 1)


def axial_skin_weights(heights, lower_joint, upper_joint, *, blend_span, upper_max=1):
    """Bind a loft to two existing joints without changing their rest pose."""
    start, end = blend_span
    if not np.isfinite((start, end, upper_max)).all() or not start < end or not 0 <= upper_max <= 1:
        raise ValueError('Skin blend needs increasing finite heights and upper weight in [0, 1]')
    upper_weight = np.clip((end - np.asarray(heights)) / (end - start), 0, 1) * upper_max
    zero = np.zeros_like(upper_weight)
    weights = np.column_stack((1 - upper_weight, upper_weight, zero, zero))
    joints = np.broadcast_to(np.asarray([lower_joint, upper_joint, 0, 0]), weights.shape)
    return joints, weights
