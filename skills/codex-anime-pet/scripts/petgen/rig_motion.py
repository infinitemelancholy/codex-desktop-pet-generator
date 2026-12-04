"""Compile explicit, target-bound numeric 3D rig motion into existing runtime frames."""
import re
import json
import math
from petgen.windows_paths import resolve, read_text
from petgen.project import sha256
import numpy as np


RIG_FIELDS = ('joint_names', 'joint_parents', 'joint_rest', 'joint_offsets')
SUPPORT_TRACKS = ('supportRequests', 'bodySupportRequests')
FOOT_STATES = ('planted', 'stance', 'toe', 'toe-anchor-request', 'air', 'swing', 'held',
               'body-support-request', 'pivot-request', 'step-request', 'unresolved')


def _support_frames(document, count):
    tracks = {}
    for name in SUPPORT_TRACKS:
        if name not in document:
            continue
        rows = document[name]
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError(name + ' requires one entry per timeSeconds sample')
        tracks[name] = rows

    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    for index, row in enumerate(tracks.get('supportRequests', ())):
        if not isinstance(row, dict) or row.keys() != {'left', 'right'}:
            raise ValueError(f'supportRequests[{index}] requires left and right feet')
        for side, request in row.items():
            state = request.get('state') if isinstance(request, dict) else request
            if state not in FOOT_STATES:
                raise ValueError(f'Invalid supportRequests[{index}].{side} state')
            if isinstance(request, dict):
                rise = (request.keys() == {'state', 'heelRise'}
                        and finite(request['heelRise']) and request['heelRise'] >= 0)
                pitch = request.keys() == {'state', 'pitchRadians'} and finite(request['pitchRadians'])
                if state not in ('toe', 'toe-anchor-request') or not (rise or pitch):
                    raise ValueError(f'Invalid supportRequests[{index}].{side} toe request')

    body_fields = {'region', 'anchorId', 'state', 'constraintKind',
                   'requiresRegisteredMeshAnchor', 'supportProgress', 'targetGroundDistance',
                   'bodySupportPassed'}
    for index, row in enumerate(tracks.get('bodySupportRequests', ())):
        if not isinstance(row, list):
            raise ValueError(f'bodySupportRequests[{index}] requires a list of requests')
        for request in row:
            if (not isinstance(request, dict) or request.keys() - body_fields
                    or not all(isinstance(request.get(key), str) and request[key].strip()
                               for key in ('region', 'anchorId'))
                    or request.get('state') not in ('establish', 'hold', 'release')
                    or request.get('constraintKind') not in ('support', 'nonpenetration')
                    or request.get('requiresRegisteredMeshAnchor', True) is not True
                    or request.get('bodySupportPassed', False) is not False):
                raise ValueError(f'Invalid bodySupportRequests[{index}] request')
            if 'supportProgress' in request:
                progress = request['supportProgress']
                if not finite(progress) or not 0 <= progress <= 1:
                    raise ValueError(f'Invalid bodySupportRequests[{index}] progress')
            if 'targetGroundDistance' in request:
                distance = request['targetGroundDistance']
                if not finite(distance) or distance < 0:
                    raise ValueError(f'Invalid bodySupportRequests[{index}] ground distance')
            if (request['constraintKind'] == 'support' and request['state'] != 'hold'
                    and not {'supportProgress', 'targetGroundDistance'} & request.keys()):
                raise ValueError(f'bodySupportRequests[{index}] requires a contact path')
    return tracks


def compile_rig_motion_clip(document, rig):
    """Validate once at import, then serialize existing local/FK frame contracts.

    Input samples include the exact start and end instants, not exposure delays.
    World JR rotates rest-relative skin vectors; world JP is the joint origin.
    Optional expression and support tracks align with these exact samples.
    Compiling a support request does not solve or verify the contact.
    """
    if document.get('schema') != 'petgen-rig-motion-clip-v1':
        raise ValueError('Expected petgen-rig-motion-clip-v1 numeric 3D clip')
    loop = document.get('loop', False)
    if type(loop) is not bool:
        raise ValueError('Numeric rig motion loop must be a boolean')
    target = document['targetRig']
    arrays = {}
    for name in RIG_FIELDS:
        expected = np.asarray(rig[name])
        dtype = target['storageDtypes'][name]
        if dtype != expected.dtype.str:
            raise ValueError('Target rig dtype changed: ' + name)
        actual = np.asarray(target[name], dtype=np.dtype(dtype))
        if actual.shape != expected.shape or actual.tobytes() != expected.tobytes():
            raise ValueError('Target rig bits changed: ' + name)
        arrays[name] = expected
    names, parents = arrays['joint_names'], arrays['joint_parents']
    rest = np.asarray(arrays['joint_rest'], dtype=float)
    offsets = np.asarray(arrays['joint_offsets'], dtype=float)
    count = len(names)
    if (count == 0 or names.shape != (count,) or len(set(names)) != count
            or parents.shape != (count,) or rest.shape != (count, 3)
            or offsets.shape != (count, 3) or not np.isfinite(rest).all()
            or not np.isfinite(offsets).all()
            or not np.issubdtype(parents.dtype, np.integer)
            or any(p < -1 or p >= j for j, p in enumerate(parents))):
        raise ValueError('Target rig requires finite parent-first names/rest/offsets')
    for j, parent in enumerate(parents):
        if parent >= 0 and (np.linalg.norm(offsets[j]) == 0
                or not np.allclose(rest[j] - rest[parent], offsets[j], rtol=0, atol=1e-10)):
            raise ValueError('Target rig rest and offsets disagree')
    provenance = document['sourceProvenance']
    for name in ('repository', 'commit', 'license', 'assetSHA256', 'assetPath', 'clipName'):
        if not isinstance(provenance.get(name), str) or not provenance[name]:
            raise ValueError('Explicit 3D source provenance required: ' + name)
    if (not re.fullmatch(r'[0-9a-fA-F]{40}', provenance['commit'])
            or not re.fullmatch(r'[0-9a-fA-F]{64}', provenance['assetSHA256'])):
        raise ValueError('Source commit/asset SHA must be full hexadecimal hashes')
    times = np.asarray(document['timeSeconds'], dtype=float)
    positions = np.asarray(document['jointPositions'], dtype=float)
    rotations = np.asarray(document['jointRotations'], dtype=float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or times[0] != 0 or np.any(np.diff(times) <= 0)):
        raise ValueError('Clip needs finite strictly increasing times starting at zero')
    support = _support_frames(document, len(times))
    expressions = document.get('expressions')
    if 'expressions' in document:
        if not isinstance(expressions, list) or len(expressions) != len(times):
            raise ValueError('expressions requires one entry per timeSeconds sample')
        for index, weights in enumerate(expressions):
            if (not isinstance(weights, dict)
                    or any(not isinstance(name, str) or not name
                           or type(value) not in (int, float)
                           or not (-1 if name.rsplit('.', 1)[-1] in ('eyeYaw', 'eyePitch') else 0) <= value <= 1
                           for name, value in weights.items())):
                raise ValueError(f'expressions[{index}] requires normalized named weights')
    if (positions.shape != (len(times), count, 3)
            or rotations.shape != (len(times), count, 3, 3)
            or not np.isfinite(positions).all() or not np.isfinite(rotations).all()):
        raise ValueError('Clip needs finite complete world JP/JR samples')
    identity = np.eye(3)
    if (not np.allclose(rotations @ rotations.swapaxes(-1, -2), identity, rtol=0, atol=1e-8)
            or not np.allclose(np.linalg.det(rotations), 1, rtol=0, atol=1e-8)):
        raise ValueError('World rotations must belong to SO(3), without reflection or scale')
    roots = np.flatnonzero(parents == -1)
    root_translation = positions[:, roots[0]] - rest[roots[0]]
    locals_ = rotations.copy()
    for j, parent in enumerate(parents):
        if parent < 0:
            predicted = rest[j] + root_translation
        else:
            predicted = positions[:, parent] + np.einsum('fij,j->fi', rotations[:, parent], offsets[j])
            locals_[:, j] = rotations[:, parent].swapaxes(-1, -2) @ rotations[:, j]
        if not np.allclose(positions[:, j], predicted, rtol=0, atol=1e-8):
            raise ValueError('World JP/JR does not satisfy fixed target FK: ' + str(names[j]))
    if loop:
        first, last = (expressions[0], expressions[-1]) if expressions is not None else ({}, {})
        if (not np.allclose(positions[0], positions[-1], rtol=0, atol=1e-8)
                or not np.allclose(rotations[0], rotations[-1], rtol=0, atol=1e-8)
                or any(abs(first.get(name, 0) - last.get(name, 0)) > 1e-8
                       for name in first.keys() | last.keys())):
            raise ValueError('Numeric rig motion loop requires matching endpoint poses and expression weights')
    matrices = np.broadcast_to(np.eye(4), (len(times), count, 4, 4)).copy()
    matrices[:, :, :3, :3] = rotations
    matrices[:, :, :3, 3] = positions
    packed = matrices.swapaxes(-1, -2).reshape(len(times), count, 16)
    frames = [dict(timeMs=float(t * 1000), clockMs=float(t * 1000),
                   sourceFrameId=provenance['assetSHA256'] + ':' + str(index),
                   localRotations=locals_[index].tolist(), jointMatrices=packed[index].tolist(),
                   rootTranslation=root_translation[index].tolist(),
                   expression=dict(expressions[index]) if expressions is not None else {},
                   support=dict(left='unresolved', right='unresolved'))
              for index, t in enumerate(times)]
    if 'supportRequests' in support:
        for frame, requests in zip(frames, support['supportRequests']):
            frame['support'] = requests
    if 'bodySupportRequests' in support:
        for frame, requests in zip(frames, support['bodySupportRequests']):
            frame['bodySupportRequests'] = [
                {**request, 'requiresRegisteredMeshAnchor': True, 'bodySupportPassed': False}
                for request in requests]
    return dict(durationMs=float(times[-1] * 1000), loop=loop, frames=frames,
                source='numeric-rig-motion-3d', sourceProvenance=dict(provenance),
                sourceCoordinateSpace=document.get('coordinateSpace'),
                sourceDefaultBehaviorSubstitution=False, observed2D=False,
                supportPassed=False, contactPassed=False, collisionPassed=False,
                continuousContactPassed=False, fullActionPassed=False)


def _calibrate_rest_axes(rig, source_rig, mapping, settings):
    """Resolve a declared 3D basis and matched rest axes into the FK contract."""
    from petgen.rig import rotation_between

    if not isinstance(settings, dict) or set(settings) - {
            'sourceToTargetBasis', 'primaryChildren', 'rootScaleJoints'}:
        raise ValueError('Invalid rest-axis retarget settings')
    basis = np.asarray(settings['sourceToTargetBasis'], float)
    if (basis.shape != (3, 3) or not np.isfinite(basis).all()
            or not np.allclose(basis @ basis.T, np.eye(3), rtol=0, atol=1e-8)):
        raise ValueError('sourceToTargetBasis must be orthogonal, without scale')
    primary = settings['primaryChildren']
    scale_joints = settings.get('rootScaleJoints', [])
    if (not isinstance(primary, dict) or not primary
            or any(parent not in mapping or not isinstance(child, str) or child not in mapping
                   for parent, child in primary.items())
            or not isinstance(scale_joints, list)
            or any(not isinstance(name, str) or name not in primary for name in scale_joints)
            or len(set(scale_joints)) != len(scale_joints)):
        raise ValueError('Rest-axis retarget requires mapped primary children and distinct named scale axes')
    indices = {name: i for i, name in enumerate(rig['joint_names'])}
    source_indices = {name: i for i, name in enumerate(source_rig['joint_names'])}
    calibration = {name: np.eye(3) for name in mapping}
    lengths = {}
    for parent, child in primary.items():
        target_parent, target_child = indices[parent], indices[child]
        source_parent, source_child = source_indices[mapping[parent]], source_indices[mapping[child]]
        if (rig['joint_parents'][target_child] != target_parent
                or source_rig['joint_parents'][source_child] != source_parent):
            raise ValueError('Each primary child must be a direct child in both rigs: ' + parent)
        rest_axis = rig['joint_offsets'][target_child]
        source_axis = basis @ source_rig['joint_offsets'][source_child]
        target_length, source_length = np.linalg.norm(rest_axis), np.linalg.norm(source_axis)
        cosine = rest_axis @ source_axis / (target_length * source_length)
        if cosine <= -1. + 1e-8:
            raise ValueError('Opposite rest axes require explicit twist calibration: ' + parent)
        calibration[parent] = rotation_between(rest_axis, source_axis)
        lengths[parent] = (target_length, source_length)
    target_span, source_span = (np.sum([lengths[name] for name in scale_joints], axis=0)
                                if scale_joints else (1., 1.))
    return basis, calibration, float(target_span / source_span)


def retarget_rig_motion_document(document, rig, specification):
    """Transfer world rotations after declaring the source-to-target basis.

    Calibration maps target rest vectors into source rest vectors; root scale
    applies to source displacement relative to rest. The rest-axis mode derives
    calibration and scale from paired rest bones. Older same-basis specifications
    supply those values and can also place the target root with an offset.
    Unmapped target joints inherit their parent world rotation.
    """
    source_rig = {key: np.asarray(document['targetRig'][key],
        dtype=document['targetRig']['storageDtypes'][key]) for key in RIG_FIELDS}
    source_clip = compile_rig_motion_clip(document, source_rig)
    names = list(map(str, rig['joint_names']))
    source_names = list(map(str, source_rig['joint_names']))
    mapping = specification['jointMap']
    if (not isinstance(mapping, dict) or not mapping or set(mapping)-set(names)
            or any(not isinstance(value, str) or value not in source_names for value in mapping.values())):
        raise ValueError('Retarget requires a valid target-to-source joint map')
    rest_axes = 'restAxisCalibration' in specification
    if rest_axes:
        if set(specification) != {'jointMap', 'restAxisCalibration'}:
            raise ValueError('Rest-axis retarget uses the target rest origin and cannot mix explicit calibration fields')
        basis, calibration, scale = _calibrate_rest_axes(rig, source_rig, mapping,
                                                        specification['restAxisCalibration'])
        offset = np.zeros(3)
    else:
        basis = np.eye(3)
        calibration = specification['worldRotationCalibration']
        scale = specification['rootScale']
        offset = np.asarray(specification['rootOffset'], float)
        if (specification.get('sameCoordinateBasis') is not True or set(calibration)!=set(mapping)
                or type(scale) not in (int,float) or not np.isfinite(scale) or scale<=0
                or offset.shape!=(3,) or not np.isfinite(offset).all()):
            raise ValueError('Retarget requires per-joint calibration, same coordinate basis, positive root scale and finite offset')
        calibration = {name: np.asarray(value,float) for name,value in calibration.items()}
        for value in calibration.values():
            if (value.shape!=(3,3) or not np.isfinite(value).all()
                    or not np.allclose(value@value.T,np.eye(3),rtol=0,atol=1e-8)
                    or not np.isclose(np.linalg.det(value),1,rtol=0,atol=1e-8)):
                raise ValueError('Retarget calibration must be proper rotations')
    parents=np.asarray(rig['joint_parents']); rest=np.asarray(rig['joint_rest'])
    roots=np.flatnonzero(parents==-1)
    if len(roots)!=1 or str(rig['joint_names'][roots[0]]) not in mapping:
        raise ValueError('Retarget requires exactly one explicitly mapped target root')
    source_root=source_names.index(mapping[str(rig['joint_names'][roots[0]])])
    if source_rig['joint_parents'][source_root]!=-1:
        raise ValueError('Target root must map to source root')
    source_rotations=np.asarray(document['jointRotations'])
    source_displacement=np.asarray(document['jointPositions'])[:,source_root]-source_rig['joint_rest'][source_root]
    if rest_axes:
        source_rotations = basis @ source_rotations @ basis.T
        source_displacement = source_displacement @ basis.T
    positions=[]; rotations=[]
    for index, frame in enumerate(source_clip['frames']):
        world=np.empty((len(names),3,3)); posed=np.empty((len(names),3))
        translation=source_displacement[index]*scale+offset
        for joint,(name,parent) in enumerate(zip(names,parents)):
            world[joint]=(source_rotations[index,source_names.index(mapping[name])]@calibration[name]
                if name in mapping else world[parent])
            posed[joint]=(rest[joint]+translation if parent<0 else
                posed[parent]+world[parent]@rig['joint_offsets'][joint])
        rotations.append(world.tolist()); positions.append(posed.tolist())
    target={key:np.asarray(rig[key]).tolist() for key in RIG_FIELDS}
    target['storageDtypes']={key:np.asarray(rig[key]).dtype.str for key in RIG_FIELDS}
    evidence = dict(specification=specification,
        unmappedTargetJoints=[name for name in names if name not in mapping],
        inheritedUnmappedRotations=True,sameCoordinateBasisRequired=not rest_axes,
        contactPassed=False,fullActionPassed=False)
    if rest_axes:
        evidence.update(resolvedRootScale=scale, rootTranslationOrigin='target-rest',
                        worldRotationCalibration={name: value.tolist() for name,value in calibration.items()})
    dropped_support = [name for name in SUPPORT_TRACKS if name in document]
    if dropped_support:
        evidence['droppedSupportTracks'] = dropped_support
    return {**{key: value for key, value in document.items() if key not in SUPPORT_TRACKS},
        'targetRig':target,'jointPositions':positions,'jointRotations':rotations,
        'retargetEvidence':evidence}


def observed_wrist_bindings(rig, joint_map):
    """Resolve direct arm chains through the already-selected DWPose landmarks."""
    names = list(rig['joint_names'])
    parents = rig['joint_parents']
    chains = {}
    for side in ('left', 'right'):
        source = [f'{side}_{part}' for part in ('shoulder', 'elbow', 'wrist')]
        joints = [[index for index, name in enumerate(names) if joint_map.get(name) == landmark]
                  for landmark in source]
        if all(len(matches) == 1 for matches in joints):
            shoulder, elbow, wrist = (indices[0] for indices in joints)
            if parents[wrist] == elbow and parents[elbow] == shoulder:
                chains[side] = (shoulder, elbow, wrist)
    return chains


def observed_wrist_anchors(frame, actor, chains, threshold):
    """Use an explicit source head top or a conservative one-eye-span proxy.

    The proxy is deliberately reported as a relative eye measurement. The
    standard analyzer doesn't measure a skull/hair outline or palm visibility.
    """
    if (frame['detectionState'] != 'detected' or actor.get('identityAmbiguous')
            or actor.get('inferenceKind') != 'detected-person'):
        return {}
    width, height = frame.get('width'), frame.get('height')
    if width is None or height is None:
        return {}
    strong = {row['name']: (row['x'], row['y']) for row in actor['joints']
              if row['score'] >= max(.6, threshold)
              and 0 <= row['x'] < width and 0 <= row['y'] < height}
    if 'head_top' in strong:
        head_y = strong['head_top'][1]
        kind = 'observed-head-top'
    elif 'left_eye' in strong and 'right_eye' in strong:
        left, right = strong['left_eye'], strong['right_eye']
        eye_span = math.dist(left, right)
        if eye_span < 1:
            return {}
        head_y = min(left[1], right[1]) - eye_span
        kind = 'one-eye-span-above-upper-eye-proxy'
    else:
        return {}
    result = {}
    for side in chains:
        shoulder, wrist = strong.get(f'{side}_shoulder'), strong.get(f'{side}_wrist')
        if shoulder is not None and wrist is not None and head_y >= 0:
            result[side] = dict(anchor=kind, sourceAnchorY=head_y, sourceWristXY=list(wrist),
                                sourceClearancePixels=head_y - wrist[1],
                                sourceWristAboveShoulder=wrist[1] < shoulder[1])
    return result


def audit_observed_wrist_reach(clip, rig, joint_map, model):
    """Measure geometry after authored corrections, without changing a pose.

    Target head triangles carry majority weight from the head branch. We use
    the same front XY / near-positive Z convention as the visibility solver.
    Depth checks a wrist point only, without material or other occluders.
    """
    from .surface_depth import rasterize_nearest_depth

    chains = observed_wrist_bindings(rig, joint_map)
    if not chains:
        return None
    names = list(rig['joint_names'])
    if 'head' in names:
        head = names.index('head')
    else:
        head_candidates = [i for i, name in enumerate(names)
                           if (source := joint_map.get(name)) == 'nose'
                           or isinstance(source, list) and set(source) == {'left_eye', 'right_eye'}]
        head = head_candidates[0] if len(head_candidates) == 1 else None
    availability = ('head-branch-geometry-unavailable' if model is None or head is None
                    else 'no-elevated-wrist-samples')
    head_mesh = None
    geometry_checked = False
    verified = []
    counts = dict(observedWristSamples=0, elevatedWristSamples=0, targetMeasuredSamples=0,
                  wristBelowHeadSamples=0, headOcclusionRiskSamples=0,
                  fixedLengthInsufficientSamples=0)
    lengths = np.linalg.norm(rig['joint_offsets'], axis=1)
    review_ids = []
    # The terminal key duplicates the final exposure; audit each source ID once.
    for frame, evidence in zip(clip['frames'][:-1], clip['observationEvidence'], strict=True):
        anchors = evidence.get('observedWristAnchors', {})
        counts['observedWristSamples'] += len(anchors)
        elevated = {side: row for side, row in anchors.items()
                    if row['sourceWristAboveShoulder'] and row['sourceClearancePixels'] > 0}
        counts['elevatedWristSamples'] += len(elevated)
        if not elevated:
            continue
        if not geometry_checked:
            geometry_checked = True
            availability = 'head-branch-geometry-unavailable'
            if model is not None and head is not None:
                branches = np.arange(len(names)) == head
                for index, parent in enumerate(rig['joint_parents']):
                    if parent >= 0:
                        branches[index] |= branches[parent]
                ids, weights = model['skin_joints'], model['skin_weights']
                head_vertex = (branches[ids] * weights).sum(axis=1) > .5
                faces = model['triangles']
                faces = faces[np.all(head_vertex[faces], axis=1)]
                if len(faces):
                    retained, local_faces = np.unique(faces, return_inverse=True)
                    skin, weights = ids[retained], weights[retained, :, None]
                    offsets = model['positions'][retained, None, :] - rig['joint_rest'][skin]
                    head_mesh = (skin, weights, offsets, local_faces.reshape(-1, 3))
                    availability = 'head-branch-skinned-front-geometry'
        if head_mesh is not None:
            skin, weights, offsets, faces = head_mesh
            matrices = np.asarray(frame['jointMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
            posed = ((np.einsum('nkij,nkj->nki', matrices[skin, :3, :3], offsets)
                      + matrices[skin, :3, 3]) * weights).sum(axis=1)
            top = float(posed[:, 1].min())
        for side, anchor in elevated.items():
            shoulder, elbow, wrist = chains[side]
            row = dict(sourceFrameId=frame['sourceFrameId'], sourcePtsMs=frame['sourcePtsMs'],
                       targetWristJoint=str(names[wrist]), **anchor)
            if head_mesh is not None:
                point = matrices[wrist, :3, 3]
                clearance = float(top - point[1])
                head_depth = (float(rasterize_nearest_depth(posed - [*point[:2], 0.], faces, 1, 1)[0, 0])
                              if clearance <= 0 else -math.inf)
                best_y = matrices[shoulder, 1, 3] - lengths[elbow] - lengths[wrist]
                shortfall = max(0., float(best_y - top))
                behind = head_depth > point[2] + 1e-6
                counts['targetMeasuredSamples'] += 1
                counts['wristBelowHeadSamples'] += clearance < 0
                counts['headOcclusionRiskSamples'] += bool(behind)
                counts['fixedLengthInsufficientSamples'] += shortfall > 1e-6
                if clearance >= 0:
                    finding = 'wrist-over-head-geometry'
                elif shortfall > 1e-6:
                    finding = 'fixed-length-reach-shortfall'
                elif behind:
                    finding = 'wrist-point-behind-head-geometry'
                else:
                    finding = 'wrist-below-head-geometry'
                row.update(targetHeadTopY=top, targetWristXYZ=point.tolist(),
                           targetWristClearanceModelUnits=clearance,
                           fixedLengthBestVerticalShortfallModelUnits=shortfall,
                           wristPointBehindHeadGeometry=bool(behind))
            else:
                finding = 'target-head-geometry-unavailable'
            row['finding'] = finding
            if finding != 'wrist-over-head-geometry':
                review_ids.append(frame['sourceFrameId'])
            verified.append(row)
    return dict(targetGeometry=availability, targetHeadJoint=str(names[head]) if head is not None else None,
                counts={key: int(value) for key, value in counts.items()}, elevated=verified,
                reviewSourceFrameIds=list(dict.fromkeys(review_ids)), automaticPoseChanges=False,
                measurementStage='compiled-pose-after-authored-corrections',
                fixedLengthShortfallScope='Rest-length upper and lower arm from the compiled shoulder position.',
                diagnosticScope='Source wrist and projected target geometry at the listed keys. Palm visibility needs rendered evidence.',
                nextReview='Compare flagged source IDs in the intended camera. Verify the palm and hair in the rendered view.')


def compile_project_rig_motion_overrides(project_root, project_document, overrides, rig, *,
        character_id, outfit_id, allowed_action_ids=None):
    """Import provenance-bound 3D numeric references for explicitly named actions."""
    root=resolve(project_root, strict=True)
    if not isinstance(overrides,list):raise ValueError('descriptor.rigMotionOverrides must be a list')
    references={row['id']:row for row in project_document['references']}
    actions={}; reports=[]; sources={}
    allowed = allowed_action_ids if callable(allowed_action_ids) else (
        frozenset(allowed_action_ids).__contains__ if allowed_action_ids is not None else None)
    for request in overrides:
        action=request['actionId']; reference_id=request['motionReferenceId']
        if (not isinstance(action,str) or not action or action.startswith('duo.')
                or action in actions or allowed is not None and not allowed(action)):
            raise ValueError('Rig override requires a unique allowed single-actor actionId')
        reference=references[reference_id]
        if (reference['role']!='motion' or reference.get('characterId')!=character_id
                or reference.get('outfitId')!=outfit_id or reference.get('review')=='failed'
                or reference.get('mayBeReference') is False):
            raise ValueError('Rig motion reference must belong to target actor/outfit and cannot be rejected')
        filename=resolve(root/reference['path'], strict=True)
        if not filename.is_relative_to(root) or sha256(filename)!=reference['sha256']:
            raise ValueError('Imported rig motion reference path/hash changed')
        document=json.loads(read_text(filename))
        if 'retarget' in request:
            document=retarget_rig_motion_document(document,rig,request['retarget'])
        clip=compile_rig_motion_clip(document,rig)
        clip.update(motionReferenceId=reference_id,motionSha256=reference['sha256'],
            targetCharacterId=character_id,targetOutfitId=outfit_id)
        if 'retargetEvidence' in document:clip['retargetEvidence']=document['retargetEvidence']
        actions[action]=clip
        reports.append(dict(actionId=action,motionReferenceId=reference_id,motionSha256=reference['sha256'],
            frames=len(clip['frames']),durationMs=clip['durationMs'],
            retargetEvidence=document.get('retargetEvidence'),
            supportPassed=False,collisionPassed=False,fullActionPassed=False))
        sources[reference_id]={key:reference[key] for key in ('id','role','path','sha256','characterId','outfitId')}
    return dict(actions=actions,rigMotionOverrideReport=reports,motionSources=list(sources.values()),
        explicitOverrideOnly=True,fullActionPassed=False)
