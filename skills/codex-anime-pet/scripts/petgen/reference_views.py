"""Rank new orthographic artwork views using exposed material failures from an action."""

import json

import numpy as np

from .surfaces import _frontmost_triangle_depth
from .windows_paths import read_text


def record_reference_view_plan(report, target, model_path, scene, front_hits, back_pixels):
    if not model_path or not (front_hits or back_pixels):
        return
    registration = (target / model_path).parent.parent / 'multiview-report.json'
    if registration.is_file():
        views = json.loads(read_text(registration))['views']
        report['additionalReferenceViews'] = additional_reference_views(
            scene, [view['camera']['toward'] for view in views], front_hits, back_pixels=back_pixels)


def additional_reference_views(scene, registered_directions, front_hits, *, back_pixels=0):
    """Estimate which rest-pose cameras expose the exterior of affected faces."""
    report = dict(method='rest-exterior-centroid-visibility',
                  sampledPixelsOnAffectedFaces=sum(front_hits.values()) + back_pixels,
                  sampledPixelsWithoutSelectedView=back_pixels,
                  sampledBackPixelsRequiringReversePaint=back_pixels,
                  views=[])
    if not front_hits:
        return report

    triangles = np.asarray(scene['positions'], dtype=np.float64)[np.asarray(scene['triangles'])]
    faces = np.fromiter(front_hits, dtype=np.intp)
    weights = np.fromiter(front_hits.values(), dtype=np.int64)
    corners = triangles[faces]
    centers = corners.mean(axis=1)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    sizes = np.linalg.norm(normals, axis=1)
    normals /= np.where(sizes > 0, sizes, 1)[:, None]
    existing = np.asarray(registered_directions)
    options = {}
    for pitch in (0, 36, -36):
        u, v = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
        for yaw in range(-135, 225, 45):
            c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
            basis = np.array([[c, 0, -s], [s*v, u, c*v], [s*u, -v, c*u]])
            toward = basis[2]
            if np.any(existing @ toward >= np.cos(np.radians(10))):
                continue
            eligible = np.flatnonzero(normals @ toward > .2)
            if not len(eligible):
                continue
            queries = centers[eligible] @ basis.T
            depth = _frontmost_triangle_depth(triangles @ basis.T, queries[:, :2])
            visible = queries[:, 2] >= depth - 1e-6
            options[yaw, pitch] = eligible[visible]

    remaining = weights.copy()
    ranked = []
    while options and len(ranked) < 3:
        angle = max(options, key=lambda item: remaining[options[item]].sum())
        exposed = options.pop(angle)
        fresh = exposed[remaining[exposed] > 0]
        if not len(fresh):
            break
        yaw, pitch = angle
        ranked.append(dict(yawDegrees=yaw, pitchDegrees=pitch, newlyExposedFaces=int(len(fresh)),
                           sampledPixelsOnFaces=int(remaining[fresh].sum()),
                           surfaceTarget=f'Orthographic full body at yaw {yaw} degrees and elevation {pitch} degrees'))
        remaining[fresh] = 0
    report.update(sampledPixelsWithoutSelectedView=int(remaining.sum()) + back_pixels, views=ranked)
    return report
