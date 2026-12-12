"""Bind a two-sided fabric pattern with independently painted lining."""
import numpy as np

from .image_volume import _normals


def _fabric_chart(image, pixels, unit, shape):
    if pixels is None:
        return image, unit
    # A garment can share a large texture sheet with other items. Pack only
    # its referenced texels and preserve the chart at source resolution.
    xy = np.asarray(pixels, dtype=float)
    if xy.shape != (*shape, 2) or not np.isfinite(xy).all():
        raise ValueError('Fabric pixel coordinates must match the cloth grid')
    xy = xy.reshape(-1, 2)
    size = np.array(image.shape[1::-1])
    if (xy < 0).any() or (xy >= size).any():
        raise ValueError('Fabric coordinates fall outside the texture sheet')
    x, y = np.maximum(0, np.floor(xy.min(axis=0)).astype(int) - 1)
    end_x, end_y = np.minimum(size, np.ceil(xy.max(axis=0)).astype(int) + 2)
    chart = image[y:end_y, x:end_x].copy()
    return chart, (xy + .5 - [x, y]) / [end_x - x, end_y - y]


def build_fabric(grid, normal_hint, outside, lining, support, *, fabric_pixels=None, lining_pixels=None):
    points = np.asarray(grid, dtype=float)
    if points.ndim != 3 or points.shape[2] != 3 or min(points.shape[:2]) < 2 or not np.isfinite(points).all():
        raise ValueError('A fabric pattern requires a rectangular grid of registered XYZ points')
    rows, columns = points.shape[:2]
    vertices = points.reshape(-1, 3)
    index = np.arange(len(vertices)).reshape(rows, columns)
    a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]
    faces = np.stack((a, b, d, b, c, d), axis=-1).reshape(-1, 3)
    n = _normals(vertices, faces)
    if np.dot(n.mean(axis=0), normal_hint) < 0:
        faces = faces[:, ::-1]
        n = -n
    uv = np.stack(np.meshgrid(np.linspace(0., 1., columns), np.linspace(0., 1., rows)), axis=-1).reshape(-1, 2)
    outside, front_uv = _fabric_chart(outside, fabric_pixels, uv, (rows, columns))
    lining, back_uv = _fabric_chart(lining, lining_pixels, uv, (rows, columns))
    return dict(positions=np.vstack((vertices, vertices)), normals=np.vstack((n, -n)),
                triangles=np.vstack((faces, faces[:, ::-1] + len(vertices))), support=support,
                uv=np.vstack((front_uv, back_uv)), face_material=np.repeat([0, 1], len(faces)),
                front_rgba=outside, back_rgba=lining)
