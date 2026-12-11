"""Construct an open hood or mantle from its visible front edges and side outline."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .image_sections import _extent
from .image_volume import _normals


def build_drape(front, center_depth, thickness, *, side_rgba, side_origin_x, back_rgba=None,
                wrap_texture=None, **_):
    mask = front[:, :, 3] >= 96
    observed = np.flatnonzero(mask.any(axis=1))
    rows = np.linspace(observed[0], observed[-1], max(3, len(observed) // 2))
    left, right = _extent(mask, rows)
    center = (left + right) / 2
    radius = np.maximum((right - left) / 2, .5)
    # The innermost visible cloth pixel measures the radius of the face opening.
    inner = [np.abs(np.flatnonzero(mask[y]) - np.interp(y, rows, center)).min() for y in observed]
    opening = np.arcsin(np.clip(gaussian_filter1d(np.interp(rows, observed, inner), 1.) / radius, 0., .99))
    near, far = _extent(side_rgba[:, :, 3] >= 96, rows)
    rear = side_origin_x - far
    depth = (far - near) / (1. + np.cos(opening))
    steps = 80
    across = np.linspace(0., 1., steps)
    angle = opening[:, None] + (2. * np.pi - 2. * opening[:, None]) * across
    xyz = np.stack((center[:, None] + radius[:, None] * np.sin(angle),
                    np.broadcast_to(rows[:, None], angle.shape),
                    rear[:, None] + depth[:, None] * (1. + np.cos(angle))), axis=-1).reshape(-1, 3)
    grid = np.arange(len(xyz)).reshape(-1, steps)
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
    triangles = np.stack((a, b, d, b, c, d), axis=-1).reshape(-1, 3)
    v = (rows - rows[0]) / max(1., rows[-1] - rows[0])
    uv = np.stack(np.broadcast_arrays(across, v[:, None]), axis=-1).reshape(-1, 2)
    region = dict(positions=xyz, triangles=triangles, normals=_normals(xyz, triangles),
                  support=mask, double_sided=True)
    if wrap_texture is not None:
        region.update(face_material=np.zeros(len(triangles), np.uint8), uv=uv,
                      front_uv=uv, front_rgba=wrap_texture)
    else:
        if back_rgba is None:
            raise ValueError('An open garment requires a wrap or registered front, side and rear paint')
        h, w = mask.shape
        # All three alpha charts belong to the garment. An opening present in the
        # front or rear drawing stays open during a turn.
        phi = angle.ravel()
        forward = np.cos(phi)[triangles].mean(axis=1)
        lateral = np.sin(phi)[triangles].mean(axis=1)
        chart = np.where(np.abs(lateral) > np.abs(forward), 2, np.where(forward < 0., 1, 0))
        uv = np.clip((xyz[:, :2] + .5) / (w, h), 0., 1.)
        side_uv = np.clip((np.column_stack((side_origin_x - xyz[:, 2], xyz[:, 1])) + .5) / (w, h), 0., 1.)
        region.update(face_material=chart, classified_views=True, uv=uv, front_uv=uv,
                      back_uv=uv, side_uv=side_uv, front_rgba=front, back_rgba=back_rgba,
                      side_rgba=side_rgba)
    return region
