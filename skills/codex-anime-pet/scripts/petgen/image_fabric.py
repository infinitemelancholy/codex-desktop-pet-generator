"""Bind a two-sided fabric pattern with independently painted lining."""
import numpy as np

from .image_volume import _normals


def build_fabric(grid, normal_hint, outside, lining, support):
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
    return dict(positions=np.vstack((vertices, vertices)), normals=np.vstack((n, -n)),
                triangles=np.vstack((faces, faces[:, ::-1] + len(vertices))), support=support,
                uv=np.vstack((uv, uv)), face_material=np.repeat([0, 1], len(faces)),
                front_rgba=outside, back_rgba=lining)
