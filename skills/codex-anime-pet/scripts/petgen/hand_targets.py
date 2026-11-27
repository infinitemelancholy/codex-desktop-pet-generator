"""Apply frame-registered pose observations to an articulated rig."""
import math
import numpy as np
from .rig import forward_kinematics, rotation_between, two_bone_ik


def apply_pose_corrections(clip, rig, rows):
    """Apply reviewed local transforms on the source timeline, including held exposures."""
    names = {name: i for i, name in enumerate(rig['joint_names'])}
    root = int(np.flatnonzero(np.asarray(rig['joint_parents']) < 0)[0])
    evidence = {row['sourceFrameId']: row for row in clip['observationEvidence']}
    corrections = {}
    for row in rows:
        source = row['sourceFrameId']
        if (source not in evidence or source in corrections
                or evidence[source].get('inferenceKind') == 'held-last-pose'):
            raise ValueError('Pose corrections require unique observed source frames')
        rotations = {}
        authored_rotations = row.get('localRotations', {})
        for name, values in authored_rotations.items():
            matrix = np.asarray(values, dtype=float)
            if (name not in names or matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix.T @ matrix, np.eye(3), rtol=0, atol=1e-8)
                    or not np.isclose(np.linalg.det(matrix), 1., rtol=0, atol=1e-8)):
                raise ValueError('Expected a known joint and a proper local rotation for ' + name)
            rotations[names[name]] = matrix
        authored_deltas = row.get('localPositionDeltas', {})
        if not isinstance(authored_deltas, dict):
            raise ValueError('Pose correction localPositionDeltas must map joint names to vectors')
        deltas = {}
        for name, values in authored_deltas.items():
            if (name not in names or names[name] == root or not isinstance(values, list) or len(values) != 3
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)):
                raise ValueError('Expected a non-root joint and a finite parent-space position delta for ' + name)
            deltas[names[name]] = values
        expression = row.get('expression', {})
        if any(not isinstance(name, str) or not name or type(weight) not in (int, float)
               or not (-1 if name.rsplit('.', 1)[-1] in ('eyeYaw', 'eyePitch') else 0) <= weight <= 1
               for name, weight in expression.items()):
            raise ValueError('Pose correction expression weights must be normalized')
        corrections[source] = rotations, deltas, expression
        prior = evidence[source].get('correctedJointNames', [])
        evidence[source]['correctedJointNames'] = list(dict.fromkeys([*prior, *authored_rotations, *authored_deltas]))
        if deltas:
            evidence[source]['positionCorrectedJointNames'] = list(authored_deltas)
    for frame in clip['frames']:
        source = frame['sourceFrameId']
        correction = corrections.get(evidence[source].get('heldFromSourceFrameId', source))
        if correction is None:
            continue
        rotations, deltas, expression = correction
        frame['expression'] = {**frame.get('expression', {}), **expression}
        if not (rotations or deltas):
            continue
        local = np.asarray(frame['localRotations'], dtype=float)
        matrices = np.asarray(frame['jointMatrices'], dtype=float).reshape(-1, 4, 4).transpose(0, 2, 1)
        for joint, rotation in rotations.items():
            local[joint] = rotation
        translation = matrices[root, :3, 3] - rig['joint_rest'][root]
        position_deltas = frame.get('localPositionDeltas')
        if deltas:
            position_deltas = (np.asarray(position_deltas, dtype=float) if position_deltas is not None
                               else np.zeros_like(rig['joint_offsets'], dtype=float))
            for joint, delta in deltas.items():
                position_deltas[joint] = delta
            frame['localPositionDeltas'] = position_deltas.tolist()
        positions, world = forward_kinematics(rig, local, root_translation=translation,
                                              local_position_deltas=position_deltas)
        matrices[:, :3, :3], matrices[:, :3, 3] = world, positions
        frame.update(localRotations=local.tolist(),
                     jointMatrices=matrices.transpose(0, 2, 1).reshape(-1, 16).tolist())


def apply_hand_targets(clip, rig, specification):
    """Fit shoulder, elbow and wrist rotations and retain other branches."""
    names = list(rig['joint_names'])
    head = names.index(specification['head'])
    parents = np.asarray(rig['joint_parents'])
    rest = np.asarray(rig['joint_rest'])
    offsets = np.asarray(rig['joint_offsets'])
    chains = {}
    for side, chain in specification['chains'].items():
        joints = [names.index(name) for name in chain]
        if (side not in ('left', 'right') or len(joints) != 4
                or any(parents[child] != parent for parent, child in zip(joints, joints[1:]))):
            raise ValueError('A hand target needs a shoulder, elbow, wrist and palm in rig order')
        chains[side] = joints
    anchors = {row['sourceFrameId']: row for row in clip['observationEvidence']}
    targets = {}
    for row in specification['frames']:
        source = row['sourceFrameId']
        if source not in anchors or source in targets or anchors[source]['inferenceKind'] == 'held-last-pose':
            raise ValueError('Hand targets must identify unique observed frames')
        for side, point in row['hands'].items():
            if side not in chains or not isinstance(point, dict):
                raise ValueError('Unknown target hand')
            xy, direction = np.asarray(point['point'], float), np.asarray(point['direction'], float)
            strength = point['strength']
            if (xy.shape != (2,) or direction.shape != (2,) or not np.isfinite(xy).all()
                    or not np.isfinite(direction).all() or abs(np.linalg.norm(direction) - 1.) > .001
                    or type(strength) not in (float, int) or not math.isfinite(strength) or not 0 <= strength <= 1
                    or type(point.get('inFront', False)) is not bool):
                raise ValueError('Use a finite target, unit direction and weight in [0,1] for every hand')
        targets[source] = row['hands']
    root = int(np.flatnonzero(parents < 0)[0])
    solved = {}
    for pose in clip['frames']:
        source = pose['sourceFrameId']
        observed = anchors[source].get('heldFromSourceFrameId', source)
        if observed not in targets:
            continue
        if observed in solved:
            pose.update(solved[observed])
            continue
        matrices = np.asarray(pose['jointMatrices'], float).reshape(-1, 4, 4).transpose(0, 2, 1)
        world, xyz = matrices[:, :3, :3].copy(), matrices[:, :3, 3]
        translation = xyz[root] - rest[root]
        head_rotation = world[head]
        registration = {}
        expression = dict(pose.get('expression', {}))
        for side, target in targets[observed].items():
            shoulder, elbow_joint, wrist_joint, palm = chains[side]
            amount = float(target['strength'])
            if amount == 0.:
                continue
            origin = xyz[head] + head_rotation @ np.r_[np.asarray(target['point']) - rest[head, :2], 0.]
            palm_direction = head_rotation @ np.r_[target['direction'], 0.]
            # Renderable front layers determine which painted surface is
            # visible. Keep model-space depth close to the observed arm fit.
            origin[2] = xyz[palm, 2]
            wanted = xyz[palm] + (origin - xyz[palm])*amount
            length = np.linalg.norm(offsets[palm])
            hand = (xyz[palm] - xyz[wrist_joint])*(1-amount) + palm_direction*length*amount
            if np.linalg.norm(hand) < 1e-6:
                hand = palm_direction.copy()
            hand *= length / np.linalg.norm(hand)
            elbow, wrist, reachable = two_bone_ik(xyz[shoulder], wanted-hand, np.linalg.norm(offsets[elbow_joint]),
                                                  np.linalg.norm(offsets[wrist_joint]), xyz[elbow_joint])
            world[shoulder] = rotation_between(world[shoulder] @ offsets[elbow_joint], elbow-xyz[shoulder]) @ world[shoulder]
            world[elbow_joint] = rotation_between(world[elbow_joint] @ offsets[wrist_joint], wrist-elbow) @ world[elbow_joint]
            # A direction fixes two axes of rotation. Register the painted
            # width of the palm as well, so a bent wrist cannot turn it edge-on.
            axis = hand / np.linalg.norm(hand)
            across = np.cross([0., 0., 1.], offsets[palm])
            facing = np.cross([0., 0., 1.], axis)
            wrist_rotation = rotation_between(world[wrist_joint] @ offsets[palm], hand) @ world[wrist_joint]
            if np.linalg.norm(across) > 1e-8 and np.linalg.norm(facing) > 1e-8:
                width = wrist_rotation @ (across / np.linalg.norm(across))
                facing /= np.linalg.norm(facing)
                angle = amount * np.arctan2(np.cross(width, facing) @ axis, width @ facing)
                x, y, z = axis
                skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
                twist = np.eye(3) + np.sin(angle)*skew + (1.-np.cos(angle))*(skew @ skew)
                wrist_rotation = twist @ wrist_rotation
            # Both ends of the painted patch share this plane. Keeping the
            # old distal world rotation folds the fingertips back at the seam.
            world[wrist_joint] = wrist_rotation
            world[palm] = wrist_rotation
            registration[side] = dict(reached=reachable, residual=float(np.linalg.norm(wrist + hand - wanted)),
                                      targetXY=wanted[:2].tolist())
            title = side.capitalize()
            expression['use'+title+'Hand'] = amount
            expression['foreground'+title+'Hand'] = amount * float(target.get('inFront', False))
        local = world.copy()
        children = parents >= 0
        local[children] = np.swapaxes(world[parents[children]], 1, 2) @ world[children]
        positions, rotations = forward_kinematics(rig, local, root_translation=translation)
        matrices[:, :3, 3] = positions
        matrices[:, :3, :3] = rotations
        solved[source] = dict(localRotations=local.tolist(), jointMatrices=matrices.transpose(0, 2, 1).reshape(-1, 16).tolist(),
                              expression=expression)
        pose.update(solved[source])
        anchors[source]['registeredHandTargets'] = registration
