"""Convert selected image observations to a standard VRM Animation."""
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial.transform import Rotation

from .motion_reference import compile_observed_motion
from .project import sha256
from .vrm_library import parse_glb


_BASIS = np.diag([1., -1., 1.])
_TORSO = {
    'hips': ('left_hip', 'right_hip'),
    'spine': 'vrma_spine',
    'chest': 'vrma_chest',
    'upperChest': 'vrma_upper_chest',
    'neck': ('left_shoulder', 'right_shoulder'),
    'head': 'nose',
}
_LIMBS = {
    'UpperArm': 'shoulder', 'LowerArm': 'elbow', 'Hand': 'wrist',
    'UpperLeg': 'hip', 'LowerLeg': 'knee', 'Foot': 'ankle', 'Toes': 'big_toe',
}


def _rest_rig(model):
    document = parse_glb(model, 'VRMC_vrm')
    bones = document['extensions']['VRMC_vrm']['humanoid']['humanBones']
    nodes = document['nodes']
    parents = {child: index for index, node in enumerate(nodes) for child in node.get('children', ())}
    node_names = {bone['node']: name for name, bone in bones.items()}
    names, offsets, rest, joint_parents = [], [], [], []

    def visit(index, parent, world):
        node = nodes[index]
        if 'matrix' in node:
            transform = np.asarray(node['matrix'], float).reshape(4, 4).T
        else:
            transform = np.eye(4)
            transform[:3, 3] = node.get('translation', [0., 0., 0.])
            transform[:3, :3] = (Rotation.from_quat(node.get('rotation', [0., 0., 0., 1.])).as_matrix()
                                * np.asarray(node.get('scale', [1., 1., 1.])))
        world = world @ transform
        if index in node_names:
            position = _BASIS @ world[:3, 3]
            names.append(node_names[index])
            offsets.append(position - rest[parent] if parent >= 0 else position)
            rest.append(position)
            joint_parents.append(parent)
            parent = len(names) - 1
        for child in node.get('children', ()):
            visit(child, parent, world)

    root = bones['hips']['node']
    while root in parents:
        root = parents[root]
    visit(root, -1, np.eye(4))
    if set(names) != set(bones) or names[0] != 'hips':
        raise ValueError('Expected a connected VRM humanoid hierarchy rooted at hips')
    return dict(joint_names=names, joint_rest=np.array(rest),
                joint_parents=np.array(joint_parents), joint_offsets=np.array(offsets))


def _prepare_row(row, index, image_size):
    person = row['observations'][index]
    if person.get('inferenceKind') != 'detected-person':
        raise ValueError(f"Explicit selection at {row['sourceFrameId']} needs a detected person")
    width, height = image_size
    joints = {
        joint['name']: (joint if 0 <= joint['x'] < width and 0 <= joint['y'] < height else {**joint, 'score': 0.})
        for joint in person['joints']
    }
    landmarks = ('left_hip', 'right_hip', 'left_shoulder', 'right_shoulder')
    if all(name in joints for name in landmarks):
        hip_left, hip_right, shoulder_left, shoulder_right = (joints[name] for name in landmarks)
        for name, fraction in (('spine', .32), ('chest', .62), ('upper_chest', .83)):
            virtual = f'vrma_{name}'
            point = {'name': virtual, 'score': min(joints[item]['score'] for item in landmarks)}
            for axis in ('x', 'y'):
                hip = (hip_left[axis] + hip_right[axis]) * .5
                shoulder = (shoulder_left[axis] + shoulder_right[axis]) * .5
                point[axis] = hip + fraction * (shoulder - hip)
            joints[virtual] = point
    return {**row, 'observations': [{**person, 'joints': list(joints.values())}]}


def _write_vrma(output, rig, times, locals_, source, travel=None):
    names = rig['joint_names']
    parents = rig['joint_parents']
    nodes = [{'name': name, 'translation': (_BASIS @ offset).tolist()}
             for name, offset in zip(names, rig['joint_offsets'])]
    for child, parent in enumerate(parents):
        if parent >= 0:
            nodes[parent].setdefault('children', []).append(child)

    binary = bytearray()
    views, accessors = [], []

    def accessor(values, kind):
        data = np.asarray(values, dtype='<f4').tobytes()
        view = len(views)
        views.append(dict(buffer=0, byteOffset=len(binary), byteLength=len(data)))
        binary.extend(data)
        info = dict(bufferView=view, componentType=5126, count=len(values), type=kind)
        if kind == 'SCALAR':
            info.update(min=[float(values[0])], max=[float(values[-1])])
        accessors.append(info)
        return len(accessors) - 1

    clock = accessor(times, 'SCALAR')
    channels, samplers = [], []
    for joint, values in enumerate(locals_.transpose(1, 0, 2, 3)):
        if np.allclose(values, np.eye(3), atol=1e-7):
            continue
        rotations = Rotation.from_matrix(_BASIS @ values @ _BASIS).as_quat()
        flips = np.sum(rotations[1:] * rotations[:-1], axis=1) < 0
        rotations[1:] *= np.where(np.cumsum(flips) % 2, -1, 1)[:, None]
        channels.append(dict(sampler=len(samplers), target=dict(node=joint, path='rotation')))
        samplers.append(dict(input=clock, output=accessor(rotations, 'VEC4'), interpolation='LINEAR'))
    if travel is not None and np.any(travel):
        positions = (travel + rig['joint_rest'][0]) @ _BASIS
        channels.append(dict(sampler=len(samplers), target=dict(node=0, path='translation')))
        samplers.append(dict(input=clock, output=accessor(positions, 'VEC3'), interpolation='LINEAR'))
    if not channels:
        raise ValueError('Selected observations did not produce any movement')

    extension = 'VRMC_vrm_animation'
    document = dict(
        asset=dict(version='2.0', generator='Codex desktop pet generator'),
        scene=0, scenes=[dict(nodes=[0])], nodes=nodes,
        extensionsUsed=[extension],
        extensions={extension: dict(specVersion='1.0', humanoid=dict(
            humanBones={name: dict(node=index) for index, name in enumerate(names)}))},
        animations=[dict(name='Reference motion', channels=channels, samplers=samplers)],
        buffers=[dict(byteLength=len(binary))], bufferViews=views, accessors=accessors,
        extras=dict(referenceMotion=source),
    )
    gltf = json.dumps(document, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    gltf += b' ' * (-len(gltf) % 4)
    with NamedTemporaryFile(dir=output.parent, suffix='.vrma', delete=False) as handle:
        candidate = Path(handle.name)
        try:
            handle.write(struct.pack('<4sII', b'glTF', 2, 28 + len(gltf) + len(binary)))
            handle.write(struct.pack('<I4s', len(gltf), b'JSON'))
            handle.write(gltf)
            handle.write(struct.pack('<I4s', len(binary), b'BIN\0'))
            handle.write(binary)
            handle.close()
            parse_glb(candidate, extension)
            candidate.replace(output)
        finally:
            candidate.unlink(missing_ok=True)
    return list(dict.fromkeys(names[row['target']['node']] for row in channels))


def _steady_directions(poses, timestamps, rig):
    """Filter planar directions in world coordinates without changing beat times."""
    from scipy.ndimage import median_filter
    parents = rig['joint_parents']
    world = np.arctan2(poses[:, :, 1, 0], poses[:, :, 0, 0])
    for i, parent in enumerate(parents):
        if parent >= 0:
            world[:, i] += world[:, parent]
    # Ignore isolated direction reversals at foreshortened elbows and wrists.
    x = median_filter(np.cos(world), size=(3, 1), mode='nearest')
    y = median_filter(np.sin(world), size=(3, 1), mode='nearest')
    angles = np.unwrap(np.arctan2(y, x), axis=0)
    # In a foreshortened arm the elbow can cross its shoulder in projection.
    # An unwrap then follows an implausible full revolution through the camera.
    # Resolve that ambiguity between nearby reliable endpoints on the original clock.
    window = np.searchsorted(timestamps, timestamps+210, side='right')-1
    for column, name in enumerate(rig['joint_names']):
        if not name.endswith(('UpperArm', 'LowerArm')):
            continue
        track = angles[:, column]
        for start, end in enumerate(window):
            arc = track[end] - track[start]
            if end <= start+1 or abs(arc) < 1.54*np.pi:
                continue
            track[end:] -= np.rint(arc/(2*np.pi)) * 2*np.pi
            track[start+1:end] = np.interp(timestamps[start+1:end], timestamps[[start, end]],
                                           track[[start, end]])
    filtered = np.empty_like(angles)
    for i, stamp in enumerate(timestamps):
        lo, hi = np.searchsorted(timestamps, [stamp-125, stamp+125])
        weights = np.exp(-.5*((timestamps[lo:hi]-stamp)/44.)**2)
        filtered[i] = np.average(angles[lo:hi], axis=0, weights=weights)
    children = parents >= 0
    filtered[:, children] -= filtered[:, parents[children]]
    return Rotation.from_euler('z', filtered.ravel()).as_matrix().reshape(poses.shape)


def _orient_broad_feet(rotations, rig):
    """Interpret a lateral toe signal as toe-out rather than balancing on one edge."""
    names = rig['joint_names']
    for side in ('left', 'right'):
        foot = names.index(side+'Foot')
        parent = rig['joint_parents'][foot]
        basis = np.broadcast_to(np.eye(3), rotations[:, foot].shape)
        while parent >= 0:
            basis = rotations[:, parent] @ basis
            parent = rig['joint_parents'][parent]
        world = basis @ rotations[:, foot]
        # From an upright, front-facing skeleton the source toe can swing
        # through the image plane even when the sole is almost flat.
        roll = np.arctan2(-world[:, 0, 1], world[:, 1, 1])
        outward = np.tanh(roll)*.56
        yaw = Rotation.from_euler('y', -outward).as_matrix()
        level = Rotation.from_euler('z', .15*outward - roll).as_matrix()
        rotations[:, foot] = basis.transpose(0, 2, 1) @ yaw @ level @ world


def build_motion(observations, model, output, *, actor_track_id=None, selection=None,
                 score_threshold=.45, broad_feet=False, stabilize=False, weight_shift=False):
    """Retarget a numeric analyze-motion artifact; return source and coverage evidence.

    A review may specify {sourceFrameId: observationIndex}; null and absent
    entries hold the last resolved pose. The same rule applies to missing
    detections of an explicitly requested track. No actor is substituted.
    """
    observations, model, output = map(Path, (observations, model, output))
    if output.resolve() in (observations.resolve(), model.resolve()):
        raise ValueError('Animation output must be a different file from its inputs')
    if selection is not None and actor_track_id is not None:
        raise ValueError('Use either one actor track or a reviewed frame selection')
    report = json.loads(observations.read_bytes())
    frames = report.get('frames')
    if report.get('schema') != 'petgen-motion-reference-v1' or not frames:
        raise ValueError('Expected observations from analyze-motion')
    if selection is not None and set(selection) - {row['sourceFrameId'] for row in frames}:
        raise ValueError('Selection includes source frames outside the observations')
    rig = _rest_rig(model)
    joint_map = {**_TORSO, **{f'{side}{bone}': f'{side}_{landmark}'
                             for side in ('left', 'right') for bone, landmark in _LIMBS.items()}}
    joint_map = {key: value for key, value in joint_map.items() if key in rig['joint_names']}
    torso_chain = [name for name in _TORSO if name in joint_map]
    aim_children = dict(zip(torso_chain, torso_chain[1:]))
    fitted = Counter()
    tracks = Counter()
    solved = {}
    stabilize = stabilize or weight_shift
    for _, group in groupby(frames, key=lambda frame: frame['shotId']):
        chosen = []
        for row in group:
            frame_id = row['sourceFrameId']
            candidates = row['observations']
            if selection is not None:
                index = selection.get(frame_id)
                if index is None:
                    continue
                if type(index) is not int or not 0 <= index < len(candidates):
                    raise ValueError(f'Invalid selected observation index at {frame_id}')
            else:
                indices = [index for index, actor in enumerate(candidates)
                           if actor.get('inferenceKind') == 'detected-person'
                           and not actor.get('identityAmbiguous')
                           and (actor_track_id is None or actor.get('actorTrackId') == actor_track_id)]
                if not indices:
                    continue
                if len(indices) != 1 or (actor_track_id is None and len(candidates) != 1):
                    raise ValueError(f'Choose a person for source frame {frame_id}')
                index = indices[0]
                if actor_track_id is None and tracks and candidates[index].get('actorTrackId') not in tracks:
                    raise ValueError(f'Actor identity changed at {frame_id}; provide a reviewed selection')
            tracks[candidates[index].get('actorTrackId')] += 1
            chosen.append(_prepare_row(row, index, (row['width'], row['height'])))

        if not chosen:
            continue
        motion = compile_observed_motion(chosen, rig, joint_map, observation_indices=[0] * len(chosen),
                                         score_threshold=score_threshold, sample_mode='source-continuous',
                                         aim_children=aim_children)
        count = len(chosen)
        samples = motion['frames'][:count]
        poses = np.array([frame['localRotations'] for frame in samples])
        breaks = [bool(frame.get('interpolationBreakBefore')) for frame in samples]
        displacements = np.zeros((count, 3))
        if stabilize:
            # A reviewed index sequence already resolves the subject on
            # ambiguous frames. Never smooth across an edit or a missing pose.
            stamps = np.array([row['ptsMs'] for row in chosen], float)
            if selection is not None:
                for i in range(1, count):
                    breaks[i] = (chosen[i].get('interpolationBreakBefore', False) or
                                 stamps[i]-stamps[i-1] > chosen[i-1]['durationMs'] + 1e-6)
            starts = [0] + [i for i in range(1, count) if breaks[i]]
            for lo, hi in zip(starts, starts[1:]+[count]):
                if hi-lo >= 3:
                    poses[lo:hi] = _steady_directions(poses[lo:hi], stamps[lo:hi], rig)
                    if weight_shift:
                        from .vrm_dance import articulate
                        displacements[lo:hi] = articulate(chosen[lo:hi], poses[lo:hi], rig, score_threshold)
        for frame, pose, cut, shift, evidence in zip(samples, poses, breaks, displacements,
                                                     motion['observationEvidence'], strict=True):
            fitted.update(evidence['fittedParentRotations'])
            solved[frame['sourceFrameId']] = pose, cut, shift
    if not solved:
        raise ValueError('No selected detected-person observations')
    start = float(frames[0]['ptsMs'])
    terminal = float(frames[-1]['ptsMs']) + float(frames[-1]['durationMs'])
    source_times = np.array([(float(row['ptsMs']) - start) / 1000 for row in frames] + [(terminal - start) / 1000])
    if not np.isfinite(source_times).all() or np.any(np.diff(source_times.astype(np.float32)) <= 0):
        raise ValueError('Source frame exposure times must strictly increase')
    previous = np.broadcast_to(np.eye(3), (len(rig['joint_names']), 3, 3))
    times, locals_, travel = [], [], []
    shift = np.zeros(3)
    last_shot, last_observed = None, False
    for time, row in zip(source_times, frames):
        match = solved.get(row['sourceFrameId'])
        if match is not None:
            if times and (match[1] or last_shot != row['shotId'] or not last_observed):
                times.append(time - min(.001, (time - times[-1]) * .5))
                locals_.append(previous)
                travel.append(shift)
            previous, _, shift = match
        times.append(time)
        locals_.append(previous)
        travel.append(shift)
        last_shot, last_observed = row['shotId'], match is not None
    times.append(source_times[-1])
    locals_.append(previous)
    travel.append(shift)
    source = dict(sourceSha256=report.get('sourceSha256'), sourceFirstPtsMs=start, sourceEndPtsMs=terminal,
                  stabilized=stabilize, broadFeet=broad_feet, scoreThreshold=score_threshold,
                  sourceFrames=len(frames), observedFrames=len(solved), heldFrames=len(frames) - len(solved),
                  selectedActorFrames=dict(tracks), fittedParentFrames=dict(fitted))
    output.parent.mkdir(parents=True, exist_ok=True)
    samples = np.array(locals_)
    if broad_feet:
        _orient_broad_feet(samples, rig)
    if weight_shift:
        source['weightShift'] = True
    animated = _write_vrma(output, rig, times, samples, source, np.array(travel) if weight_shift else None)
    return dict(output=str(output), sha256=sha256(output), modelSha256=sha256(model),
                observationSha256=sha256(observations), durationSeconds=source_times[-1],
                animationChannels=animated, **source)
