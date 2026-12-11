"""Closed, rounded solids from independently authored image layers."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, map_coordinates, maximum_filter


def _retained_shape(alpha, minimum_area):
    labels, _ = label(alpha >= 96, structure=np.ones((3, 3), dtype=bool))
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return counts[labels] >= minimum_area


def _mesh_chart(mask, sample_step):
    padded = np.pad(mask, 1)
    field = distance_transform_edt(padded) - distance_transform_edt(~padded)
    inside_y, inside_x = np.where(mask)
    left, right = inside_x.min() - 1, inside_x.max() + 1
    top, bottom = inside_y.min() - 1, inside_y.max() + 1
    if min(right - left, bottom - top) < 10:
        sample_step = min(sample_step, 1.0)
    xs = np.linspace(left, right, int(np.ceil((right - left) / sample_step)) + 1)
    ys = np.linspace(top, bottom, int(np.ceil((bottom - top) / sample_step)) + 1)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.stack((xx.ravel(), yy.ravel()), axis=1)
    samples = map_coordinates(field, (grid[:, 1] + 1, grid[:, 0] + 1), order=1)
    samples[np.abs(samples) < 1e-7] = -1e-3
    positive = samples > 0

    nodes = np.arange(len(grid), dtype=np.int32).reshape(len(ys), len(xs))
    a, b, c, d = nodes[:-1, :-1], nodes[:-1, 1:], nodes[1:, 1:], nodes[1:, :-1]
    cells = np.stack((a, b, c, d), axis=-1).reshape(-1, 4)
    corners = positive[cells]
    # The interpolated cell centre breaks checkerboard ambiguity consistently.
    flip = ((corners[:, 1] & corners[:, 3] & ~(corners[:, 0] | corners[:, 2]))
            | (corners[:, 0] & corners[:, 2] & ~(corners[:, 1] | corners[:, 3])))
    flip &= (samples[cells].mean(axis=1) > 0) != corners[:, 0]
    ordinary, alternate = cells[~flip], cells[flip]
    triangles = np.concatenate((
        ordinary[:, [0, 1, 2]], ordinary[:, [0, 2, 3]],
        alternate[:, [0, 1, 3]], alternate[:, [1, 2, 3]],
    ))

    inside = positive[triangles]
    faces = triangles[inside.all(axis=1)].tolist()
    clipped_points = []
    crossings = {}
    for triangle in triangles[inside.any(axis=1) & ~inside.all(axis=1)]:
        polygon = []
        for previous, current in zip(np.roll(triangle, 1), triangle, strict=True):
            if positive[previous] != positive[current]:
                edge = tuple(sorted((int(previous), int(current))))
                if edge not in crossings:
                    a, b = edge
                    mix = samples[a] / (samples[a] - samples[b])
                    crossings[edge] = len(grid) + len(clipped_points)
                    clipped_points.append(grid[a] + mix * (grid[b] - grid[a]))
                polygon.append(crossings[edge])
            if positive[current]:
                polygon.append(int(current))
        for k in range(1, len(polygon) - 1):
            faces.append((polygon[0], polygon[k], polygon[k + 1]))

    faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    if not len(faces):
        raise ValueError("The image layer has no sampled silhouette; use a smaller sample_step")
    if clipped_points:
        grid = np.concatenate((grid, clipped_points))
    selected, indices = np.unique(faces, return_inverse=True)
    rim = selected >= len(samples)
    depth = np.zeros(len(selected))
    depth[~rim] = samples[selected[~rim]]
    return grid[selected], indices.reshape(-1, 3).astype(np.int32), rim, depth, field


def _normals(positions, triangles):
    points = positions[triangles]
    area = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals = np.zeros_like(positions)
    for corner in triangles.T:
        np.add.at(normals, corner, area)
    scale = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.divide(normals, scale, out=np.zeros_like(normals), where=scale > 0)


def _back_fill(front, mask, distance):
    # Synthesize an unmarked base material. In particular, the facial image
    # never gets reflected into another face on the back of a head.
    core = mask & (distance[1:-1, 1:-1] > 2.0) & (front[:, :, 3] >= 192)
    palette = front[:, :, :3][core if core.any() else mask]
    colour = np.percentile(palette, 50, axis=0).astype(np.uint8)
    paint = np.empty_like(front)
    paint[:, :, :3] = colour
    paint[:, :, 3] = 255
    return paint


def _side_depth(side_mask, origin_x, xy, distance, front_field):
    occupied = np.flatnonzero(side_mask.any(axis=1))
    columns = np.arange(side_mask.shape[1])
    left = np.where(side_mask, columns, side_mask.shape[1]).min(axis=1)[occupied] - .5
    right = np.where(side_mask, columns, -1).max(axis=1)[occupied] + .5
    y = xy[:, 1]
    near = origin_x - np.interp(y, occupied, left)
    far = origin_x - np.interp(y, occupied, right)
    height = np.arange(len(front_field)) - 1
    peak_by_y = np.interp(y, height, front_field.max(axis=1))
    fraction = np.clip(distance / np.maximum(.5, peak_by_y), 0, 1)
    profile = np.sqrt(fraction * (2 - fraction))
    middle = .5 * (near + far)
    half_width = .5 * (near - far)
    # Only registered rows lend a measurement. A short transition confines a
    # missing or occluded row to the local inferred cross-section.
    insert = np.searchsorted(occupied, y)
    lower = occupied[np.maximum(0, insert - 1)]
    upper = occupied[np.minimum(insert, len(occupied) - 1)]
    gap = np.minimum(np.abs(y - lower), np.abs(y - upper))
    weight = np.clip(1 - gap / 2, 0, 1)
    weight = weight * weight * (3 - 2 * weight)
    return middle + half_width * profile, middle - half_width * profile, weight


def build_layer_volume(
    rgba, center_depth, thickness, *, back_rgba=None, sample_step=2.0,
    front_fraction=0.5, depth_profile=None, min_island_area=4,
    side_rgba=None, side_origin_x=None,
):
    """Build a rounded volume in the layer's full-image coordinate system.

    Depth and total thickness are in canvas-height units. +Z points toward the
    front. front_fraction allocates thickness in front of the depth centre.
    An optional depth profile provides [relative_layer_y, center_offset,
    thickness_multiplier] rows ordered by layer-relative Y. Centre offsets are
    in canvas-height units. A separately registered right-side part image may
    be supplied as side_rgba. Its horizontal coordinate is origin_x minus Z,
    and its Y must match the front canvas. side_origin_x defaults to the centre
    of the canvas. Observed rows replace the estimated section depth.

    Output positions are in source pixels, with X right and Y down, triangles
    have outward mathematical winding, and UVs are in the full image canvas.
    face_material selects the front (0) or side/rear (1) bitmap. An independently
    authored rear bitmap is registered as seen through the front canvas before
    passing it in. Negating Y on glTF export also reverses triangle winding.
    """
    rgba = np.asarray(rgba)
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError("rgba must be one H by W by 4 uint8 image")
    if not np.isfinite([center_depth, thickness, sample_step, front_fraction]).all():
        raise ValueError("Layer depth, thickness, sampling step and front fraction must be finite")
    if not (thickness > 0 and sample_step > 0 and 0 < front_fraction < 1):
        raise ValueError("Thickness and sample_step must be positive with 0 < front_fraction < 1")
    if min_island_area < 1:
        raise ValueError("min_island_area must be at least one pixel")
    if back_rgba is not None:
        back_rgba = np.asarray(back_rgba)
        if back_rgba.shape != rgba.shape or back_rgba.dtype != np.uint8:
            raise ValueError("back_rgba must match the front uint8 RGBA canvas")
    side_mask = None
    if side_rgba is not None:
        side_rgba = np.asarray(side_rgba)
        if side_rgba.shape != rgba.shape or side_rgba.dtype != np.uint8:
            raise ValueError("side_rgba must match the front uint8 RGBA canvas")
        side_mask = _retained_shape(side_rgba[:, :, 3], min_island_area)
        if not side_mask.any():
            raise ValueError("side_rgba has no opaque connected region")
        if side_origin_x is None:
            side_origin_x = (rgba.shape[1] - 1) * .5
        if not np.isfinite(side_origin_x):
            raise ValueError("side_origin_x must be finite")
    mask = _retained_shape(rgba[:, :, 3], min_island_area)
    if not mask.any():
        raise ValueError("The image layer has no opaque connected region")

    xy, front_faces, rim, distance, field = _mesh_chart(mask, sample_step)
    height, width = mask.shape
    radius = field.max()
    footprint = 2 * max(1, int(np.ceil(radius * .6))) + 1
    local_radius = gaussian_filter(maximum_filter(field, size=footprint), sigma=1)
    local = map_coordinates(local_radius, (xy[:, 1] + 1, xy[:, 0] + 1), order=1)
    fraction = np.clip(distance / np.maximum(np.finfo(float).eps, local), 0, 1)
    # Circular cross-sections widen gradually from the shared rim. Local scale
    # tapers the depth at a part's fingers, hair tips and fabric corners.
    rounded = np.sqrt(fraction * (2 - fraction)) * np.sqrt(np.clip(local / radius, 0, 1))
    center = np.full(len(xy), float(center_depth))
    scale = np.full(len(xy), float(thickness))
    if depth_profile is not None:
        profile = np.asarray(depth_profile, dtype=float)
        if (profile.ndim != 2 or profile.shape[1] != 3 or not len(profile)
                or not np.isfinite(profile).all() or (np.diff(profile[:, 0]) <= 0).any()
                or profile[0, 0] < 0 or profile[-1, 0] > 1 or (profile[:, 2] <= 0).any()):
            raise ValueError("depth_profile needs ordered [Y fraction, centre offset, thickness multiplier] rows")
        bands = np.flatnonzero(mask.any(axis=1))
        y_fraction = (xy[:, 1] - bands[0]) / max(1, bands[-1] - bands[0])
        center += np.interp(y_fraction, profile[:, 0], profile[:, 1])
        scale *= np.interp(y_fraction, profile[:, 0], profile[:, 2])

    front_z = height * (center + scale * front_fraction * rounded)
    rear_z = height * (center - scale * (1 - front_fraction) * rounded)
    depth_source = "inferred-rounded-section"
    if side_mask is not None:
        measured_front, measured_rear, observed = _side_depth(side_mask, side_origin_x, xy, distance, field)
        front_z = front_z * (1 - observed) + measured_front * observed
        rear_z = rear_z * (1 - observed) + measured_rear * observed
        depth_source = "registered-side-where-observed"
    interior = ~rim
    reverse = np.arange(len(xy), dtype=np.int32)
    reverse[interior] = len(xy) + np.arange(np.count_nonzero(interior), dtype=np.int32)
    positions = np.concatenate((np.column_stack((xy, front_z)), np.column_stack((xy[interior], rear_z[interior]))))
    triangles = np.concatenate((front_faces, reverse[front_faces[:, ::-1]]))
    uv = np.clip((positions[:, :2] + .5) / (width, height), 0, 1)
    face_material = np.repeat(np.array([0, 1], dtype=np.uint8), len(front_faces))
    return {
        "positions": positions,
        "triangles": triangles,
        "uv": uv,
        "face_material": face_material,
        "front_rgba": rgba,
        "back_rgba": _back_fill(rgba, mask, field) if back_rgba is None else back_rgba,
        "normals": _normals(positions, triangles),
        "depth_source": depth_source,
    }
