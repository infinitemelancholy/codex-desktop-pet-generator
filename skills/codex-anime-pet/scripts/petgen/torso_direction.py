"""Summarize the frozen source evidence for a configured torso direction."""

from collections import Counter


_HIP_LANDMARKS = {'left_hip', 'right_hip'}
_SHOULDER_LANDMARKS = {'left_shoulder', 'right_shoulder'}


def _torso_edge(rig, joint_map, aim_children, aim_spans):
    names = list(rig['joint_names'])
    hips = [joint for joint, sources in joint_map.items()
            if isinstance(sources, list) and len(sources) == 2 and set(sources) == _HIP_LANDMARKS]
    shoulders = [joint for joint, sources in joint_map.items()
                 if isinstance(sources, list) and len(sources) == 2 and set(sources) == _SHOULDER_LANDMARKS]
    if len(hips) != 1 or len(shoulders) != 1:
        return None
    hip, shoulder = hips[0], shoulders[0]
    hip_index = names.index(hip)
    if hip in aim_spans:
        return None
    children = [name for name, parent in zip(names, rig['joint_parents'], strict=True)
                if parent == hip_index and name in joint_map]
    if (hip in aim_children and aim_children[hip] == shoulder and shoulder in children
            or hip not in aim_children and children == [shoulder]):
        return hip, shoulder
    return None


def _state(row, hip, shoulder):
    inference = row['inferenceKind']
    if inference in ('held-first-pose', 'held-last-pose'):
        return 'unmeasured', inference
    if row.get('identityAmbiguous') or inference != 'detected-person' or row['detectionState'] != 'detected':
        return 'unmeasured', 'unverified-subject'
    support = row.get('sourceTorsoDirectionSupport')
    if support is not None:
        return 'supported', ('pixel-tracked-source-torso-direction'
                             if support['kind'] == 'pixel-tracked-source-torso-direction'
                             else 'cross-model-source-torso-direction')
    if any(result['parent'] == hip and result['child'] == shoulder
           for result in row.get('directionResiduals', ())):
        return 'observed', 'direct-torso-direction'
    if hip in row.get('interpolatedParentRotations', ()):
        return 'bridged', 'interpolated-torso-direction'
    states = {point['state'] for point in row['jointObservations'] if point['joint'] in (hip, shoulder)}
    return 'unmeasured', 'low-confidence' if 'low-confidence' in states else 'no-torso-direction'


def summarize_torso_direction(clip, source_frames, rig, joint_map, *, aim_children=None, aim_spans=None):
    """Report exposure coverage without reading or modifying the solved pose."""
    if clip['sampleMode'] != 'source-continuous':
        return dict(status='not-assessable', reason='no-continuous-source')
    edge = _torso_edge(rig, joint_map, aim_children or {}, aim_spans or {})
    if edge is None:
        return dict(status='not-assessable', reason='no-explicit-torso-direction')
    evidence = clip['observationEvidence']
    if (len(evidence) != len(source_frames)
            or any(type(frame.get('index')) is not int or frame['index'] < 0
                   or frame['sourceFrameId'] != row['sourceFrameId']
                   or frame['ptsMs'] != row['sourcePtsMs']
                   for frame, row in zip(source_frames, evidence))):
        return dict(status='not-assessable', reason='no-source-exposure-clock')

    hip, shoulder = edge
    start_pts = clip['sourceStartPtsMs']
    counts = Counter(observed=0, bridged=0, unmeasured=0)
    intervals = []
    previous = None
    for frame, row in zip(source_frames, evidence, strict=True):
        state, reason = _state(row, hip, shoulder)
        point = dict(index=frame['index'], sourceFrameId=frame['sourceFrameId'],
                     sourcePtsMs=frame['ptsMs'], actionTimeMs=frame['ptsMs'] - start_pts)
        discontinuity = previous is not None and (
            frame['index'] != previous['index'] + 1
            or frame.get('shotId') != previous.get('shotId')
            or frame['ptsMs'] > previous['ptsMs'] + previous['durationMs'] + 1e-6
            or row.get('interpolationBreakBefore') in (
                'actor-track-change', 'explicit-source-break', 'reviewed-source-cut'))
        if (not intervals or discontinuity or intervals[-1]['state'] != state
                or intervals[-1]['reason'] != reason):
            intervals.append(dict(state=state, reason=reason, first=point, frameCount=0))
            if state == 'supported':
                intervals[-1]['supportAnchorFrameIds'] = row['sourceTorsoDirectionSupport']['anchorFrameIds']
            if 'heldFromSourceFrameId' in row:
                intervals[-1]['heldFromSourceFrameId'] = row['heldFromSourceFrameId']
        intervals[-1]['last'] = point
        intervals[-1]['frameCount'] += 1
        counts[state] += 1
        previous = frame
    return dict(status='assessed', hipJoint=hip, shoulderJoint=shoulder, sourceStartPtsMs=start_pts,
                frameCount=len(evidence), counts=dict(counts), intervals=intervals)
