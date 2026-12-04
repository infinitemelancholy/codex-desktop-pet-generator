"""Bake explicitly registered hair to the existing model skin and action clock."""

import numpy as np

from .hair_cycle import simulate_hair_cycle
from .hair_secondary import bind_hair_strand, simulate_hair_strand
from .mesh import fingerprint
from .rig import rotation_between


def freeze_source_rig(rig, augmented, registration):
    """Record only the original skin rows displaced by the new guide bones."""
    changed = np.flatnonzero(np.any(rig['skin_joints'] != augmented['skin_joints'], axis=1)
                             | np.any(rig['skin_weights'] != augmented['skin_weights'], axis=1))
    dtypes = {name: rig[name].dtype.str for name in
              ('joint_names', 'joint_parents', 'joint_rest', 'joint_offsets', 'bone_lengths')}
    return (dict(baseJointCount=len(rig['joint_names']), baseDtypes=dtypes, registration=registration),
            dict(hair_base_vertices=changed, hair_base_joints=rig['skin_joints'][changed],
                 hair_base_weights=rig['skin_weights'][changed]))


def restore_source_rig(mesh, rig, record):
    """Recover the exact authored skeleton before compiling a new motion on a frozen model."""
    count = record['baseJointCount']
    result = {key: rig[key][:count].astype(dtype, copy=False) for key, dtype in record['baseDtypes'].items()}
    ids = mesh['hair_base_vertices']
    for key, saved in (('skin_joints', 'hair_base_joints'), ('skin_weights', 'hair_base_weights')):
        result[key] = rig[key].copy()
        result[key][ids] = mesh[saved]
    return result


def hair_geometry_fingerprint(mesh):
    """Identify the ordered physical surface and the provenance of its painted faces."""
    return fingerprint({key: mesh[key] for key in
                        ('positions', 'triangles', 'face_owners', 'face_source_index', 'known_faces')})


def prepare_hair_strands(mesh, rig, registration, *, front_only_from=None, protected_faces=()):
    """Validate source-confirmed face groups and assemble the explicit hair chains."""
    if not isinstance(registration, dict) or registration.get('schema') != 'petgen-hair-strands-v1':
        raise ValueError('Hair registration requires petgen-hair-strands-v1')
    required = {'positions', 'triangles', 'face_owners', 'face_source_index', 'known_faces'}
    if not required <= mesh.keys() or registration.get('geometryFingerprint') != hair_geometry_fingerprint(mesh):
        raise ValueError('Hair registration must match the ordered source-confirmed surface')
    strands = registration.get('strands')
    if not isinstance(strands, list) or not strands:
        raise ValueError('Hair registration must contain at least one strand')
    positions, triangles = mesh['positions'], mesh['triangles']
    _, physical = np.unique(positions, axis=0, return_inverse=True)
    corners = physical[triangles]
    source_faces = mesh['known_faces'] & (mesh['face_source_index'] >= 0)
    if front_only_from is not None:
        source_faces[front_only_from:] = False
    source_faces[list(protected_faces)] = False
    joint_names = rig['joint_names'].tolist()
    tracks = []
    for strand in strands:
        if not isinstance(strand, dict):
            raise ValueError('Each hair strand must be a registered surface object')
        name, head = strand.get('name'), strand.get('rootJoint')
        owner = strand.get('owner')
        faces = np.asarray(strand.get('sourceFaces'))
        rows = np.asarray(strand.get('vertexInfluences'))
        if (not isinstance(name, str) or not name.strip() or head not in joint_names
                or type(owner) is not int or owner <= 0
                or faces.ndim != 1 or faces.dtype.kind not in 'iu' or not len(faces)
                or np.any((faces < 0) | (faces >= len(triangles)))
                or not np.all(source_faces[faces] & (mesh['face_owners'][faces] == owner))
                or rows.ndim != 2 or rows.shape[1:] != (2,) or not len(rows) or rows.dtype.kind not in 'fiu'
                or not np.isfinite(rows).all() or np.any(rows[:, 0] != np.floor(rows[:, 0]))
                or np.any((rows[:, 0] < 0) | (rows[:, 0] >= len(positions)))):
            raise ValueError('A hair strand needs a named root, observed faces of one owner, and vertex influences')
        ids, influence = rows[:, 0].astype(int), rows[:, 1]
        selected = np.zeros(len(triangles), dtype=bool)
        selected[faces] = True
        active = np.unique(physical[ids])
        if (not np.isin(active, corners[selected]).all() or np.isin(active, corners[~selected]).any()
                or not np.isin(np.flatnonzero(np.isin(physical, active)), ids).all()):
            raise ValueError('Hair motion must keep the observed boundary pinned and update all shared vertices')
        minimum = np.full(physical.max() + 1, np.inf)
        maximum = np.full(physical.max() + 1, -np.inf)
        np.minimum.at(minimum, physical[ids], influence)
        np.maximum.at(maximum, physical[ids], influence)
        if np.any(minimum[active] != maximum[active]):
            raise ValueError('Copies of a shared hair vertex must use the same influence')
        head_index = joint_names.index(head)
        contacts = []
        for capsule in strand.get('capsules', []):
            joint = joint_names.index(capsule['joint'])
            endpoints = np.asarray([capsule['start'], capsule['end']], dtype=float)
            if endpoints.shape != (2, 3):
                raise ValueError('Hair contact capsule needs two joint-relative 3D endpoints')
            contacts.append((joint, *endpoints, float(capsule['radius'])))
        guide = np.asarray(strand.get('guide'), dtype=float)
        updated = attach_hair_strand(positions, rig, name, head, ids, influence, guide)
        tracks.append((head_index, rig['joint_rest'][head_index], guide, contacts))
        rig = updated
    return rig, tracks


def bake_hair_actions(actions, tracks):
    """Use the same spring policy on observed motion actions and store contact residuals."""
    report = {}
    for name, action in actions.items():
        frames = action['frames']
        if not frames:
            continue
        period_ms = action.get('durationMs') if action['loop'] else None
        sample_mode = action.get('sampleMode')
        moving = period_ms is not None or (not action['loop'] and (
            sample_mode == 'source-continuous' or action.get('source') == 'numeric-rig-motion-3d'))
        holds = [False] + [sample_mode == 'hold' or (
            sample_mode == 'source-continuous' and right['sourceFrameId'] == left['sourceFrameId'])
            for left, right in zip(frames, frames[1:])] if period_ms is not None else None
        residuals = []
        for head, head_rest, guide, contacts in tracks:
            frames, residual = bake_hair_strand(frames, head, head_rest, guide, moving=moving,
                                               contacts=contacts, period_ms=period_ms, hold=holds, bend_degrees=6.)
            residuals.append(residual.tolist())
        action['frames'] = frames
        report[name] = residuals
    return report


def attach_hair_strand(positions, rig, name, head, vertex_ids, influence, guide):
    """Attach a rest-space guide to a source-confirmed volume with a fixed perimeter."""
    vertex_ids = np.asarray(vertex_ids)
    influence = np.asarray(influence, dtype=float)
    guide = np.asarray(guide, dtype=float)
    head = rig['joint_names'].tolist().index(head)
    weight = rig['skin_weights'][vertex_ids]
    joints = rig['skin_joints'][vertex_ids]
    if (vertex_ids.ndim != 1 or not len(vertex_ids) or len(np.unique(vertex_ids)) != len(vertex_ids)
            or vertex_ids.min() < 0 or influence.shape != vertex_ids.shape
            or not ((influence > 0) & (influence <= 1)).all()
            or not np.allclose((weight * (joints == head)).sum(axis=1), 1., rtol=0., atol=1e-8)
            or np.any(weight[joints != head] > 0)):
        raise ValueError('Hair binding requires unique source vertices rigidly bound to the head')
    if (guide.ndim != 2 or guide.shape[1] != 3 or len(guide) < 3
            or not np.isfinite(guide).all() or np.any(np.linalg.norm(np.diff(guide, axis=0), axis=1) == 0)):
        raise ValueError('Hair binding requires a registered 3D guide with distinct stations')

    start = len(rig['joint_rest'])
    stations = np.arange(start, start + len(guide))
    names = [f'{name}.{i}' for i in range(len(guide))]
    if set(names) & set(rig['joint_names']):
        raise ValueError('Hair guide name collides with an existing joint')
    parents = np.r_[head, stations[:-1]]
    offsets = guide - np.vstack([rig['joint_rest'][head], guide[:-1]])
    segment, fraction = bind_hair_strand(positions[vertex_ids], guide)
    updated = dict(rig, joint_names=np.r_[rig['joint_names'], names],
                   joint_parents=np.r_[rig['joint_parents'], parents],
                   joint_rest=np.vstack([rig['joint_rest'], guide]),
                   joint_offsets=np.vstack([rig['joint_offsets'], offsets]),
                   bone_lengths=np.r_[rig['bone_lengths'], np.linalg.norm(offsets, axis=1)],
                   skin_joints=rig['skin_joints'].copy(), skin_weights=rig['skin_weights'].copy())
    updated['skin_joints'][vertex_ids] = np.column_stack([
        np.full(len(vertex_ids), head), stations[segment], stations[segment + 1], np.full(len(vertex_ids), head)])
    updated['skin_weights'][vertex_ids] = np.column_stack([
        1. - influence, influence * (1. - fraction), influence * fraction, np.zeros(len(vertex_ids))])
    return updated


def bake_hair_strand(frames, head_index, head_rest, guide, *, moving=True, contacts=(),
                     period_ms=None, hold=None, **spring):
    """Append transforms in actor-clock order, returning frames and residuals in model units.

    Contact entries contain an existing joint index, two joint-relative capsule endpoints, and a radius.
    Station transforms use the shader's ordinary inverse-bind offsets.
    """
    matrices = np.array([frame['jointMatrices'] for frame in frames], dtype=float).reshape(len(frames), -1, 4, 4)
    matrices = matrices.transpose(0, 1, 3, 2)
    orientation = matrices[:, head_index, :3, :3]
    origin = matrices[:, head_index, :3, 3]
    guide = np.asarray(guide, dtype=float) - head_rest
    rigid = np.einsum('tij,nj->tni', orientation, guide) + origin[:, None]
    residual = np.zeros(len(frames))
    poses = rigid
    if moving:
        capsules = np.empty((len(frames), len(contacts), 7))
        for i, (joint, start, end, radius) in enumerate(contacts):
            pose = matrices[:, joint]
            capsules[:, i, :3] = pose[:, :3, :3] @ start + pose[:, :3, 3]
            capsules[:, i, 3:6] = pose[:, :3, :3] @ end + pose[:, :3, 3]
            capsules[:, i, 6] = radius
        times = np.array([frame['timeMs'] for frame in frames]) / 1000.
        resets = [bool(frame.get('interpolationBreakBefore')) for frame in frames]
        inputs = dict(reset=resets, capsules=capsules, **spring)
        if period_ms is None:
            poses, residual = simulate_hair_strand(times, orientation, origin, guide, **inputs)
        else:
            periodic = simulate_hair_cycle(times, orientation, origin, guide,
                                           period=period_ms / 1000., hold=hold, **inputs)
            if periodic is None:
                moving = False
            else:
                poses, residual = periodic
    result = []
    rest_axes = np.diff(guide, axis=0)
    for frame, rotation, points in zip(frames, orientation, poses, strict=True):
        station_matrices = np.broadcast_to(np.eye(4), (len(guide), 4, 4)).copy()
        station_matrices[:, :3, :3] = rotation
        station_matrices[:, :3, 3] = points
        if moving:
            bent = np.diff(points, axis=0)
            for i in range(len(bent)):
                station_matrices[i, :3, :3] = rotation_between(rotation @ rest_axes[i], bent[i]) @ rotation
            station_matrices[-1, :3, :3] = station_matrices[-2, :3, :3]
        station_rotations = station_matrices[:, :3, :3]
        parent_rotations = np.concatenate([rotation[None], station_rotations[:-1]])
        local_rotations = parent_rotations.transpose(0, 2, 1) @ station_rotations
        packed = station_matrices.transpose(0, 2, 1).reshape(-1, 16).tolist()
        output = dict(frame, jointMatrices=frame['jointMatrices'] + packed,
                      localRotations=frame['localRotations'] + local_rotations.tolist())
        if 'localPositionDeltas' in frame:
            output['localPositionDeltas'] = frame['localPositionDeltas'] + [[0., 0., 0.] for _ in guide]
        result.append(output)
    return result, residual
