"""Pose-driven secondary motion for explicitly registered three-dimensional hair strands."""

import numpy as np
from scipy.spatial.transform import Rotation

from .rig import rotation_between


def _limit_direction(direction, preferred, cosine, sine):
    alignment = direction @ preferred
    if alignment >= cosine:
        return direction
    tangent = direction - alignment * preferred
    length = np.linalg.norm(tangent)
    if length < 1e-10:
        return preferred
    return cosine * preferred + sine * tangent / length


def _capsule_points(point, capsules):
    start, end = capsules[:, :3], capsules[:, 3:6]
    axis = end - start
    length_squared = np.einsum('ij,ij->i', axis, axis)
    projection = np.einsum('...ij,ij->...i', point[..., None, :] - start, axis)
    fraction = np.divide(projection, length_squared, out=np.zeros_like(projection), where=length_squared > 0)
    return start + np.clip(fraction, 0., 1.)[..., None] * axis


_CONTACT_FRACTIONS = np.array([.25, .5, .75, 1.])


def _constrain_hair(points, anchor, axes, lengths, bodies, radius, cosine, sine):
    points[0] = anchor
    for i, (length, preferred) in enumerate(zip(lengths, axes, strict=True), start=1):
        root = points[i - 1]
        endpoint = points[i]
        for attempt in range(5):
            delta = endpoint - root
            length_now = np.linalg.norm(delta)
            direction = delta / length_now if length_now > 1e-10 else preferred
            endpoint = root + length * _limit_direction(direction, preferred, cosine, sine)
            if not len(bodies):
                break
            samples = root + _CONTACT_FRACTIONS[:, None] * (endpoint - root)
            offset = samples[:, None] - _capsule_points(samples, bodies)
            distance = np.linalg.norm(offset, axis=2)
            penetration = bodies[:, 6] + radius - distance
            sample, capsule = np.unravel_index(np.argmax(penetration), penetration.shape)
            if penetration[sample, capsule] <= 0 or attempt == 4:
                break
            separation = distance[sample, capsule]
            outward = offset[sample, capsule] / separation if separation > 1e-10 else -preferred
            endpoint += penetration[sample, capsule] / _CONTACT_FRACTIONS[sample] * outward
        points[i] = endpoint
    return points


def _step_hair(current, velocity, targets, axes, lengths, bodies, radius, cosine, sine,
               stiffness, damping, step):
    weights = np.exp(-damping * step)
    next_points = current + weights * velocity * step + stiffness * (targets - current) * step**2
    _constrain_hair(next_points, targets[0], axes, lengths, bodies, radius, cosine, sine)
    return next_points, (next_points - current) / step


def _contact_residual(result, capsules, radius):
    residual = np.zeros(len(result))
    for frame, (points, bodies) in enumerate(zip(result, capsules, strict=True)):
        if not len(bodies):
            continue
        samples = (points[:-1, None] + _CONTACT_FRACTIONS[:, None] * np.diff(points, axis=0)[:, None]).reshape(-1, 3)
        clearance = np.linalg.norm(samples[:, None] - _capsule_points(samples, bodies), axis=2)
        residual[frame] = max(0., np.max(bodies[:, 6] + radius - clearance))
    return residual


def _prepare_hair(times, head_rotations, head_positions, guide, capsules, reset,
                  strand_radius, stiffness, damping, bend_degrees, maximum_step):
    times = np.asarray(times, dtype=float)
    rotations = np.asarray(head_rotations, dtype=float)
    positions = np.asarray(head_positions, dtype=float)
    guide = np.asarray(guide, dtype=float)
    count = len(times)
    if (times.shape != (count,) or not count or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)
            or rotations.shape != (count, 3, 3)
            or positions.shape != (count, 3)
            or not np.isfinite(rotations).all() or not np.isfinite(positions).all()
            or not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-6)
            or np.any(np.linalg.det(rotations) <= 0)):
        raise ValueError('Ordered actor times and finite proper head poses are required')
    if guide.ndim != 2 or guide.shape[1] != 3 or len(guide) < 3 or not np.isfinite(guide).all():
        raise ValueError('A registered strand requires at least three finite 3D guide points')
    if (not np.isfinite([strand_radius, stiffness, damping, bend_degrees, maximum_step]).all()
            or min(strand_radius, stiffness, damping) < 0 or not 0 < bend_degrees < 90
            or maximum_step <= 0 or maximum_step * np.sqrt(stiffness) > .5):
        raise ValueError('Hair spring parameters need stable step, bend, radius and damping values')
    segment = np.diff(guide, axis=0)
    lengths = np.linalg.norm(segment, axis=1)
    if np.any(lengths <= 0):
        raise ValueError('Hair guide segments must have nonzero length')
    axis = segment / lengths[:, None]
    reset = np.zeros(count, dtype=bool) if reset is None else np.asarray(reset, dtype=bool)
    capsules = np.empty((count, 0, 7)) if capsules is None else np.asarray(capsules, dtype=float)
    if (reset.shape != (count,) or capsules.ndim != 3 or capsules.shape[0] != count
            or capsules.shape[2] != 7 or not np.isfinite(capsules).all() or np.any(capsules[..., 6] < 0)):
        raise ValueError('Reset and collision capsule tracks must align with actor times')

    cosine = np.cos(np.radians(bend_degrees))
    sine = np.sin(np.radians(bend_degrees))
    quaternions = Rotation.from_matrix(rotations).as_quat()
    rigid = np.einsum('tij,nj->tni', rotations, guide) + positions[:, None]
    return times, rotations, positions, guide, reset, capsules, cosine, sine, axis, lengths, quaternions, rigid


def simulate_hair_strand(times, head_rotations, head_positions, guide, *, capsules=None,
                         strand_radius=0., reset=None, stiffness=64., damping=12.,
                         bend_degrees=18., maximum_step=1/120):
    """Solve a registered guide against measured head poses on the actor clock.

    Guide points are in the head's rest coordinates. Positions, capsule radii,
    and strand radius share one length unit. Optional per-pose world capsules
    contain two endpoints and a radius. Zero length capsules act as spheres.
    The caller supplies cut/seek resets and decides whether a contact residual
    allows the result to be used on the associated drawn surface.
    """
    (times, _, positions, guide, reset, capsules, cosine, sine, axis, lengths,
     quaternions, rigid) = _prepare_hair(times, head_rotations, head_positions, guide, capsules, reset,
                                        strand_radius, stiffness, damping, bend_degrees, maximum_step)
    result = rigid.copy()
    velocity = np.zeros_like(guide)
    current = rigid[0].copy()

    for frame in range(1, len(times)):
        if reset[frame]:
            current = rigid[frame].copy()
            velocity.fill(0)
            continue
        duration = times[frame] - times[frame - 1]
        steps = int(np.ceil(duration / maximum_step))
        step = duration / steps
        start_q, end_q = quaternions[frame - 1], quaternions[frame]
        if start_q @ end_q < 0:
            end_q = -end_q
        for tick in range(1, steps + 1):
            fraction = tick / steps
            rotation = Rotation.from_quat((1 - fraction) * start_q + fraction * end_q).as_matrix()
            head = (1 - fraction) * positions[frame - 1] + fraction * positions[frame]
            bodies = (1 - fraction) * capsules[frame - 1] + fraction * capsules[frame]
            targets = guide @ rotation.T + head
            targets_axis = axis @ rotation.T
            current, velocity = _step_hair(current, velocity, targets, targets_axis, lengths, bodies,
                                           strand_radius, cosine, sine, stiffness, damping, step)
        result[frame] = current

    return result, _contact_residual(result, capsules, strand_radius)


def bind_hair_strand(vertices, guide):
    """Bind each already segmented volume vertex to neighboring guide stations."""
    vertices, guide = np.asarray(vertices, dtype=float), np.asarray(guide, dtype=float)
    axis = np.diff(guide, axis=0)
    length_squared = np.einsum('ij,ij->i', axis, axis)
    offsets = vertices[:, None] - guide[:-1]
    fraction = np.clip(np.einsum('vsi,si->vs', offsets, axis) / length_squared, 0., 1.)
    distances = np.linalg.norm(offsets - fraction[..., None] * axis, axis=2)
    segment = distances.argmin(axis=1)
    return segment, fraction[np.arange(len(vertices)), segment]


def skin_hair_strand(vertices, guide, binding, posed_guide, head_rotation):
    """Blend rotations along the guide and retain perpendicular source volume."""
    rest_axis = np.gradient(guide, axis=0) @ head_rotation.T
    posed_axis = np.gradient(posed_guide, axis=0)
    rotations = np.array([rotation_between(a, b) @ head_rotation
                          for a, b in zip(rest_axis, posed_axis, strict=True)])
    rotations[0] = head_rotation
    segment, fraction = binding
    part = np.column_stack((segment, segment + 1))
    transform = posed_guide[part] + np.einsum('vkij,vkj->vki', rotations[part], vertices[:, None] - guide[part])
    return transform[:, 0] * (1 - fraction[:, None]) + transform[:, 1] * fraction[:, None]
