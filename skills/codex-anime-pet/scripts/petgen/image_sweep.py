"""Skin a closed elliptical surface along a measured three-dimensional appendage."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt
from .image_volume import _normals


def build_sweep(stations, front, back=None):
    """Each station contains image X, Y, depth and two positive cross-section radii."""
    landmarks = np.asarray(stations, dtype=float)
    if (landmarks.ndim != 2 or landmarks.shape[1] != 5 or len(landmarks) < 2
            or not np.isfinite(landmarks).all() or np.any(landmarks[:, 3:] <= 0)):
        raise ValueError('A swept appendage needs at least two finite XYZ stations with positive radii')
    lengths = np.linalg.norm(np.diff(landmarks[:, :3], axis=0), axis=1)
    if np.any(lengths < 1.e-5):
        raise ValueError('Adjacent sweep stations must have different centers')
    knots = np.r_[0., np.cumsum(lengths)]
    distances = np.unique(np.r_[knots, np.linspace(0., knots[-1], max(3, int(np.ceil(knots[-1]/3))+1))])
    path = PchipInterpolator(knots, landmarks, axis=0)(distances)
    tangent = np.gradient(path[:, :3], distances, axis=0)
    magnitude = np.linalg.norm(tangent, axis=1)
    if np.any(magnitude < 1.e-7):
        raise ValueError('Sweep centerline reverses direction at a stationary point')
    tangent /= magnitude[:, None]
    # Transport the section frame instead of reorienting every ring to the camera.
    initial_axis = np.array([0., 0., 1.])
    if abs(tangent[0] @ initial_axis) > .95:
        initial_axis = np.array([0., 1., 0.])
    radial = np.empty_like(tangent)
    radial[0] = np.cross(tangent[0], initial_axis)
    radial[0] /= np.linalg.norm(radial[0])
    for i in range(1, len(path)):
        radial[i] = radial[i-1] - tangent[i]*(tangent[i] @ radial[i-1])
        length = np.linalg.norm(radial[i])
        if length < 1.e-7:
            radial[i] = np.cross(tangent[i], tangent[i-1])
            length = np.linalg.norm(radial[i])
        radial[i] /= length
    cross = np.cross(tangent, radial)
    sides = 24
    angle = 2*np.pi*np.arange(sides)/sides
    rings = (path[:, None, :3] + (radial*path[:, 3, None])[:, None, :]*np.cos(angle)[None, :, None]
             + (cross*path[:, 4, None])[:, None, :]*np.sin(angle)[None, :, None])
    positions = np.vstack((rings.reshape(-1, 3), path[0, :3], path[-1, :3]))
    indices = np.arange(len(path)*sides).reshape(-1, sides)
    lo, hi = indices[:-1], indices[1:]
    a, b = np.roll(lo, -1, axis=1), np.roll(hi, -1, axis=1)
    faces = np.vstack((np.stack((lo,a,b),axis=-1).reshape(-1,3),
                       np.stack((lo,b,hi),axis=-1).reshape(-1,3),
                       np.column_stack((np.full(sides,len(positions)-2),np.roll(indices[0],-1),indices[0])),
                       np.column_stack((np.full(sides,len(positions)-1),indices[-1],np.roll(indices[-1],-1)))))
    normals = _normals(positions, faces)
    height, width = front.shape[:2]

    def observed_color(image):
        valid = image[:, :, 3] >= 96
        if not valid.any():
            raise ValueError('The painted sweep region is empty')
        nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        rgba = image[tuple(nearest)].copy()
        rgba[:, :, 3] = 255
        return rgba

    return dict(positions=positions, triangles=faces, normals=normals,
                face_material=(normals[faces, 2].mean(axis=1) < 0).astype(np.uint8),
                uv=np.clip((positions[:, :2]+.5)/(width, height), 0, 1),
                support=front[:, :, 3] >= 96, front_rgba=observed_color(front),
                back_rgba=observed_color(back if back is not None else front), fit_to_front=False)
