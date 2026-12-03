"""Refine arm elevation from a matched source pose without changing its screen azimuth."""
import numpy as np

from .limb_projection import apply_limb_directions
from .rig import forward_kinematics
from .rig_motion import observed_wrist_bindings
from .source_depth import COORDINATES


def _continuous_spans(frames, actors):
    boundaries = [0]
    for index, (left, right) in enumerate(zip(frames, frames[1:]), start=1):
        if (left['shotId'] != right['shotId'] or right.get('interpolationBreakBefore', False)
                or actors[index - 1].get('actorTrackId') != actors[index].get('actorTrackId')
                or right['ptsMs'] - left['ptsMs'] > left['durationMs'] + 1e-6):
            boundaries.append(index)
    return zip(boundaries, [*boundaries[1:], len(frames)])


def _swapped_sides(source_joints, clock, score_threshold):
    """Spot a bilateral label permutation without reassigning the planar pose."""
    pairs = [('left_' + part, 'right_' + part) for part in ('shoulder', 'elbow', 'wrist')]
    pairs_flat = [name for pair in pairs for name in pair]
    swapped = np.zeros(len(source_joints), dtype=bool)
    previous = None
    parity = False
    for index, joints in enumerate(source_joints):
        if all(name in joints and joints[name]['score'] >= score_threshold for name in pairs_flat):
            directions = np.asarray([[joints[a][key] - joints[b][key] for key in ('x', 'y')]
                                     for a, b in pairs], dtype=float)
            if np.all(np.linalg.norm(directions, axis=1) > 1.):
                if (previous is not None and index == previous[0] + 1
                        and (clock[index] - clock[previous[0]]) * .006 < np.pi / 2.
                        and np.all(np.einsum('ij,ij->i', directions, previous[1]) < 0.)):
                    parity = not parity
                previous = index, directions
        swapped[index] = parity
    return swapped


def _fit_elevations(axes, target, clock):
    """Choose the nearest candidate elevations under the source-time angular bounds.

    Retaining the existing direction is always a candidate. Include the
    requested model elevation and interpolated alternatives so a sudden
    change in screen azimuth cannot be amplified by adding depth.
    """
    elevation = np.arcsin(np.clip(axes[:, 2], -1., 1.))
    observed = np.isfinite(target)
    if not np.any(observed):
        return axes
    azimuth = np.arctan2(axes[:, 1], axes[:, 0])
    desired = np.where(observed, target, elevation)
    # A whole half-turn has under three degrees per candidate interval.
    # Keep steps between a desired correction and an unobserved anchor
    # selectable at the usual 60 Hz source clock.
    fraction = np.linspace(0., 1., 65)
    trials = elevation[:, None] + (desired - elevation)[:, None] * fraction
    directions = np.stack((np.cos(trials) * np.cos(azimuth[:, None]),
                           np.cos(trials) * np.sin(azimuth[:, None]),
                           np.sin(trials)), axis=-1)
    directions[:, 0] = axes
    costs = (trials - desired[:, None]) ** 2
    # Keep the existing weak-perspective solver's six radians per second
    # horizon. Faster source motion can retain its existing fitted 3D step.
    budget = np.minimum(np.diff(clock) * .006, np.pi)
    baseline_dot = np.einsum('ij,ij->i', axes[:-1], axes[1:])
    minimum_dot = np.minimum(np.cos(budget), baseline_dot)
    predecessor = np.zeros(costs.shape, dtype=np.intp)
    total = costs[0]
    bins = np.arange(len(fraction))
    for index, bound in enumerate(minimum_dot, start=1):
        edges = directions[index - 1] @ directions[index].T >= bound - 1e-12
        paths = np.where(edges, total[:, None], np.inf)
        predecessor[index] = np.argmin(paths, axis=0)
        total = costs[index] + paths[predecessor[index], bins]
    result = np.empty(len(axes), dtype=np.intp)
    result[-1] = np.argmin(total)
    for index in range(len(axes) - 1, 0, -1):
        result[index - 1] = predecessor[index, result[index]]
    return directions[np.arange(len(axes)), result]


def refine_arm_depth(frames, actors, samples, rig, joint_map, score_threshold):
    """Use optional worldXYZ metres (right, down, far) on selected observations.

    Call after the ordinary arm aim has resolved, within the existing selected
    source segment. A depth-free or ambiguous observation retains its existing
    arm directions. Only complete bones with two confident endpoints are
    eligible. The result reports estimated depth use rather than a measured
    arm pose, camera fit, or contact claim.
    """
    bindings = observed_wrist_bindings(rig, joint_map)
    empty = dict(estimatedWorldArmDepth=False, observedArmSegments=0,
                 appliedArmSegments=0, poseFrames=0, suspectedSideSwapFrames=0)
    provenance_rows = [actor.get('worldDepthEvidence') for actor in actors]
    if not bindings or not any(isinstance(row, dict) and row.get('coordinateSpace') == COORDINATES
                               for row in provenance_rows):
        return empty

    chains = np.asarray(list(bindings.values()))
    names = list(rig['joint_names'])
    source_names = [[joint_map[names[index]] for index in chain] for chain in chains]
    targets = np.full((len(frames), len(chains), 2), np.nan)
    source_joints = [{} for _ in frames]
    for index, (frame, actor, provenance) in enumerate(zip(frames, actors, provenance_rows, strict=True)):
        if (frame['detectionState'] != 'detected' or len(frame['observations']) != 1
                or actor.get('identityAmbiguous') or actor.get('inferenceKind') != 'detected-person'):
            continue
        estimate = (isinstance(provenance, dict) and provenance.get('coordinateSpace') == COORDINATES
                    and provenance.get('state') == 'estimated'
                    and provenance.get('measuredDepth') is False)
        world = {}
        for joint in actor['joints']:
            if 'x' in joint and 'y' in joint:
                source_joints[index][joint['name']] = joint
            value = joint.get('worldXYZ')
            confidence = joint.get('worldScore')
            if (estimate and isinstance(value, list) and len(value) == 3
                    and type(confidence) in (int, float) and score_threshold <= confidence <= 1.
                    and joint['score'] >= score_threshold
                    and all(type(coordinate) in (int, float) and np.isfinite(coordinate) for coordinate in value)):
                world[joint['name']] = np.asarray(value, dtype=float)
        for side, chain in enumerate(source_names):
            for part, (parent, child) in enumerate(zip(chain, chain[1:])):
                if parent not in world or child not in world:
                    continue
                vector = world[child] - world[parent]
                magnitude = np.linalg.norm(vector)
                if magnitude > 0.:
                    targets[index, side, part] = np.arcsin(np.clip(-vector[2] / magnitude, -1., 1.))
    if not np.isfinite(targets).any():
        return empty
    clock = np.asarray([frame['ptsMs'] for frame in frames])
    spans = list(_continuous_spans(frames, actors))
    suspected_swaps = np.zeros(len(frames), dtype=bool)
    if len(chains) == 2:
        for first, end in spans:
            suspected_swaps[first:end] = _swapped_sides(source_joints[first:end], clock[first:end], score_threshold)
        targets[suspected_swaps] = np.nan
    rejected = int(suspected_swaps.sum())
    for index in np.flatnonzero(suspected_swaps):
        samples[index]['evidence']['worldDepthSuppressedReason'] = 'bilateral-label-swap'
    if not np.isfinite(targets).any():
        return {**empty, 'suspectedSideSwapFrames': rejected}

    positions = np.asarray([sample['joint_positions'] for sample in samples])
    axes = np.diff(positions[:, chains], axis=2)
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    targets[np.linalg.norm(axes[..., :2], axis=-1) <= 1e-8] = np.nan
    refined = axes.copy()
    for first, end in spans:
        for side, part in np.ndindex(targets.shape[1:]):
            refined[first:end, side, part] = _fit_elevations(
                axes[first:end, side, part], targets[first:end, side, part], clock[first:end])

    changed = np.linalg.norm(refined - axes, axis=-1) > 1e-8
    for index in np.flatnonzero(changed.any(axis=(1, 2))):
        sample = samples[index]
        # Preserve the unfitted adjacent bone's current world direction when
        # its parent has moved. This avoids inventing elevation at a lost wrist.
        local = apply_limb_directions(sample['joint_rotations'], rig['joint_offsets'],
                                      rig['joint_parents'], chains, refined[index],
                                      np.ones_like(changed[index]))
        posed, rotations = forward_kinematics(rig, local, root_translation=sample['root_translation'])
        sample.update(local_rotations=local, joint_positions=posed, joint_rotations=rotations)
        sample['evidence']['worldEstimatedDepthJoints'] = [
            names[chains[side, part + 1]] for side, part in zip(*np.nonzero(changed[index]))]
    return dict(estimatedWorldArmDepth=bool(changed.any()), observedArmSegments=int(np.isfinite(targets).sum()),
                appliedArmSegments=int(changed.sum()), poseFrames=int(changed.any(axis=(1, 2)).sum()),
                suspectedSideSwapFrames=rejected)
