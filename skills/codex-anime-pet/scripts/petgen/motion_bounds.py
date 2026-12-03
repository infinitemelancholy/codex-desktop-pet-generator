"""Fixed solo viewport derived from compiled skinned motion samples."""

import numpy as np

from .rig import forward_kinematics


RENDER_BOUNDS_MODE = "compiled-solo-envelope-v1"


def _intermediate_pose(rig, first, second, fraction):
    from scipy.spatial.transform import Rotation

    first_rotation = np.asarray(first['localRotations'])
    second_rotation = np.asarray(second['localRotations'])
    relative = np.swapaxes(first_rotation, -2, -1) @ second_rotation
    rotation = first_rotation @ Rotation.from_rotvec(
        Rotation.from_matrix(relative).as_rotvec() * fraction).as_matrix()
    first_positions = np.asarray(first['jointMatrices'])[:, 12:15]
    second_positions = np.asarray(second['jointMatrices'])[:, 12:15]
    root = rig['joint_parents'].tolist().index(-1)
    translation = first_positions[root] + fraction * (second_positions[root] - first_positions[root]) - rig['joint_rest'][root]
    delta = None
    if 'localPositionDeltas' in first or 'localPositionDeltas' in second:
        first_delta = np.asarray(first.get('localPositionDeltas', np.zeros_like(first_positions)))
        second_delta = np.asarray(second.get('localPositionDeltas', np.zeros_like(second_positions)))
        delta = first_delta + fraction * (second_delta - first_delta)
    left, right = first.get('expression', {}), second.get('expression', {})
    expression = {name: (1 - fraction) * left.get(name, 0) + fraction * right.get(name, 0)
                  for name in left.keys() | right.keys()}
    positions, world = forward_kinematics(rig, rotation, root_translation=translation,
                                          local_position_deltas=delta)
    return positions, world, delta, expression


def derive_solo_render_bounds(mesh, rig, motions, image_size, design_bounds=None, expression_morphs=None, transition_ground=None):
    """Return one fixed rectangle (author's original frame is its minimum)."""
    width, height = image_size
    lower = np.asarray(design_bounds if design_bounds is not None else (0, 0, width, height), dtype=float)
    center = (width - 1) / 2
    vertices = np.asarray(mesh['positions'], dtype=float)
    morphs = expression_morphs or {}
    aliases, scales, channels = (morphs.get(name, {}) for name in ('aliases', 'aliasScales', 'channels'))
    # UV seams can duplicate a skinned vertex. Preserve individual morph endpoints.
    independent = np.zeros(len(vertices), dtype=bool)
    for channel in channels.values():
        independent[channel['indices']] = True
    ground = transition_ground or {}
    grounded_actions = set(ground.get('groundedActions', ()))
    shoe_vertices = np.isin(mesh['vertex_owners'], ground['shoeOwners']) if grounded_actions else np.zeros(len(vertices), dtype=bool)
    merged = np.flatnonzero(~independent)
    signature = np.column_stack((vertices[merged], rig['skin_joints'][merged], rig['skin_weights'][merged], shoe_vertices[merged]))
    _, unique = np.unique(signature, axis=0, return_index=True)
    retained = np.concatenate((merged[unique], np.flatnonzero(independent)))
    vertices = vertices[retained]
    canonical = np.empty(len(independent), dtype=int)
    canonical[retained] = np.arange(len(retained))
    channels = {name: (canonical[channel['indices']], np.asarray(channel['deltas']))
                for name, channel in channels.items() if channel['indices']}
    ids, weights = rig['skin_joints'][retained], rig['skin_weights'][retained]
    binding, soles = [], []
    is_sole = shoe_vertices[retained]
    sole_index = np.cumsum(is_sole) - 1
    for joint, center_of_joint in enumerate(rig['joint_rest']):
        vertex_weights = np.sum(np.where(ids == joint, weights, 0), axis=1)
        indices = np.flatnonzero(vertex_weights)
        weight = vertex_weights[indices, None]
        offset = (vertices[indices] - center_of_joint) * weight
        binding.append((indices, weight, offset))
        use = is_sole[indices]
        soles.append((sole_index[indices[use]], weight[use, 0], offset[use]))
    radius = np.max(np.hypot(vertices[:, 0] - center, vertices[:, 2]))
    top, bottom = vertices[:, 1].min() + .5, vertices[:, 1].max() + .5
    for action, clip in motions.items():
        frames = clip['frames']
        stretch = []
        for joint, child in clip.get('skinStretchChildren', ()):
            axis = rig['joint_offsets'][child]
            denominator = axis @ axis
            stretch.append((joint, child, axis / denominator, np.outer(axis, axis) / denominator))

        def include(joint_positions, joint_rotations, delta, expression):
            nonlocal radius, top, bottom
            lift = 0.
            if action in grounded_actions and is_sole.any():
                depths = np.zeros(np.count_nonzero(is_sole))
                for joint, (indices, weight, offset) in enumerate(soles):
                    depths[indices] += np.einsum('ni,i->n', offset, joint_rotations[joint, 1]) + weight * joint_positions[joint, 1]
                penetration = max(0., depths.max() - ground['floorY'])
                phase = min(1., penetration)
                lift = penetration * phase**3 * (10 + phase * (-15 + 6 * phase))
            if stretch and delta is not None:
                joint_rotations = joint_rotations.copy()
                for joint, child, axis, metric in stretch:
                    local_stretch = np.eye(3) + (axis @ delta[child]) * metric
                    joint_rotations[joint] = joint_rotations[joint] @ local_stretch
            active = {}
            for name, value in expression.items():
                channel = aliases.get(name, name)
                if channel in channels and value:
                    active[channel] = max(active.get(channel, 0), value * scales.get(channel, 1))
            deformation = np.zeros_like(vertices) if active else None
            for name, weight in active.items():
                indices, displacements = channels[name]
                deformation[indices] += weight * displacements
            posed = np.zeros_like(vertices)
            for joint, (indices, weight, rest_offset) in enumerate(binding):
                offset = rest_offset if deformation is None else rest_offset + deformation[indices] * weight
                posed[indices] += np.einsum('ni,ji->nj', offset, joint_rotations[joint]) + weight * joint_positions[joint]
            radius = max(radius, np.max(np.hypot(posed[:, 0] - center, posed[:, 2])))
            top = min(top, posed[:, 1].min() + .5 - lift)
            bottom = max(bottom, posed[:, 1].max() + .5 - lift)

        source_mode = clip.get('sampleMode')
        previous = None
        for frame in frames:
            matrices = np.asarray(frame['jointMatrices'])
            position_delta = np.asarray(frame['localPositionDeltas']) if 'localPositionDeltas' in frame else None
            include(matrices[:, 12:15], matrices.reshape(-1, 4, 4).transpose(0, 2, 1)[:, :3, :3],
                    position_delta, frame.get('expression', {}))
            if (previous is not None and 'localRotations' in previous and 'localRotations' in frame
                    and source_mode != 'hold' and not (source_mode == 'source-continuous' and
                    (frame.get('interpolationBreakBefore') or frame['sourceFrameId'] == previous['sourceFrameId']))
                    and (previous['jointMatrices'] != frame['jointMatrices'] or previous.get('expression') != frame.get('expression'))):
                include(*_intermediate_pose(rig, previous, frame, .5))
            previous = frame
    measured = np.asarray([center + .5 - radius, top, center + .5 + radius, bottom])
    # A one-source-pixel rounding guard is applied only to overflowing sides.
    fitted = np.concatenate((np.where(measured[:2] < lower[:2], np.floor(measured[:2] - 1), lower[:2]),
                             np.where(measured[2:] > lower[2:], np.ceil(measured[2:] + 1), lower[2:])))
    return fitted.tolist() if np.any(fitted != lower) else None
