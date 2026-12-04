"""Report questionable source and retargeted torso steps without changing motion."""
from collections import Counter
import math

import cv2
import numpy as np

from .arm_identity import _consecutive, _single_actor
from .source_arm_flow import _local_flow


SOURCE_POSE_PIXELS = 'sourcePosePixelEvidence'
_TORSO_NAMES = ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')


def _source_torso(actor):
    if actor is None or actor.get('identityAmbiguous') or actor.get('inferenceKind') != 'detected-person':
        return None
    joints = {joint['name']: joint for joint in actor['joints'] if joint['name'] in _TORSO_NAMES}
    if len(joints) != len(_TORSO_NAMES):
        return None
    positions = np.array([[joints[name][key] for key in ('x', 'y')] for name in _TORSO_NAMES])
    return positions.reshape(2, 2, 2).mean(axis=1), min(joint['score'] for joint in joints.values())


def _torso_axis(points):
    shoulder, hip = points
    return shoulder - hip


def _angular_step(first, second):
    cross = first[0] * second[1] - first[1] * second[0]
    return math.degrees(math.atan2(cross, first @ second))


def _rapid(step, elapsed_ms):
    return abs(step) >= 65. and 1000. * abs(step) / elapsed_ms >= 950.


def _point(row):
    return dict(frameIndex=row['index'], sourceFrameId=row['sourceFrameId'], sourcePtsMs=row['ptsMs'])


def _source_step(previous, current):
    axes = [_torso_axis(item[0]) for item in (previous, current)]
    lengths = np.linalg.norm(axes, axis=1)
    if lengths.max() < 8.:
        return None, lengths
    if lengths.min() / lengths.max() < .35:
        return 'collapsed-projected-torso-axis', lengths
    return _angular_step(*axes), lengths


def inspect_source_pose_pixels(before, after, before_rgb, after_rgb):
    """Store independent image evidence only where the detector reports a rapid step."""
    if not _consecutive(before, after):
        return None
    previous, current = (_source_torso(_single_actor(row)) for row in (before, after))
    if previous is None or current is None:
        return None
    step, lengths = _source_step(previous, current)
    if not isinstance(step, float) or not _rapid(step, after['ptsMs'] - before['ptsMs']):
        return None
    scale = min(1., 960. / max(after_rgb.shape[:2]))
    prior_points, next_points = [(item[0] * scale).astype(np.float32) for item in (previous, current)]
    images = tuple(cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                               if scale < 1. else image, cv2.COLOR_RGB2GRAY)
                   for image in (before_rgb, after_rgb))
    forward, forward_counts = _local_flow(*images, prior_points, minimum_inliers=12)
    backward, backward_counts = _local_flow(*images[::-1], next_points, minimum_inliers=12)
    result = dict(previousSourceFrameId=before['sourceFrameId'],
                  minimumInlierCounts=np.minimum(forward_counts, backward_counts).tolist())
    if np.isfinite([forward, backward]).all():
        def residual(first, second):
            return max(np.linalg.norm(forward - first, axis=1).max(),
                       np.linalg.norm(backward - second, axis=1).max()) / (lengths.min() * scale)

        result.update(directTorsoFraction=float(residual(next_points, prior_points)),
                      reversedTorsoFraction=float(residual(next_points[::-1], prior_points[::-1])))
    return result


def review_source_pose(frames, actors=None, *, score_threshold=.45, break_before=()):
    """Group signed source directions by the same detected performer and shot."""
    selected = actors if actors is not None else [_single_actor(row) for row in frames]
    modeled = [_source_torso(actor) for actor in selected]
    breaks = set(break_before)
    events = []
    compared = 0
    for index in range(1, len(frames)):
        before, after = frames[index-1:index+1]
        prior, current = modeled[index-1:index+1]
        if (index in breaks or prior is None or current is None or not _consecutive(before, after)
                or selected[index-1].get('actorTrackId') != selected[index].get('actorTrackId')):
            continue
        elapsed = after['ptsMs'] - before['ptsMs']
        step, lengths = _source_step(prior, current)
        if step is None:
            continue
        compared += 1
        if isinstance(step, float) and not _rapid(step, elapsed):
            continue
        pixels = after.get(SOURCE_POSE_PIXELS, {})
        if (len(before['observations']) != 1 or len(after['observations']) != 1
                or pixels.get('previousSourceFrameId') != before['sourceFrameId']):
            pixels = {}
        direct = pixels.get('directTorsoFraction', math.inf)
        reversed_axis = pixels.get('reversedTorsoFraction', math.inf)
        if isinstance(step, str):
            reason, disposition = step, 'review'
        elif direct <= .20:
            reason, disposition = 'rapid-torso-direction-supported-by-pixels', 'corroborated'
        elif reversed_axis <= .20 and direct >= .45:
            reason, disposition = 'possible-shoulder-hip-endpoint-reversal', 'review'
        elif math.isfinite(direct):
            reason, disposition = 'torso-direction-disagrees-with-pixel-motion', 'review'
        elif min(prior[1], current[1]) < score_threshold:
            reason, disposition = 'weak-rapid-torso-direction', 'review'
        else:
            reason, disposition = 'rapid-torso-direction-without-pixel-check', 'unconfirmed'
        event = dict(reason=reason, disposition=disposition, previous=_point(before), current=_point(after),
                     elapsedMs=elapsed, actorTrackId=selected[index].get('actorTrackId'),
                     minimumLandmarkScores=[prior[1], current[1]], projectedTorsoLengthPx=lengths.tolist())
        if isinstance(step, float):
            event.update(signedSourceStepDeg=step, sourceSpeedDegPerSec=1000. * abs(step) / elapsed)
        if pixels:
            event['pixelEvidence'] = pixels
        events.append(event)
    return dict(sourceExposures=len(frames), comparedSourcePairs=compared, counts=dict(Counter(
        event['disposition'] for event in events)), events=events)


def review_retargeted_pose(frames, actors, clip, rig, coverage, source_review):
    """Locate abrupt unmatched rendered-input steps and long unmeasured torso spans."""
    if coverage.get('status') != 'assessed':
        return dict(status='not-assessable', reason=coverage['reason'])
    joints = list(rig['joint_names'])
    hip, shoulder = (joints.index(coverage[name]) for name in ('hipJoint', 'shoulderJoint'))
    keyed = clip['frames'][:len(frames)]
    source_checks = {event['current']['sourceFrameId']: event for event in source_review['events']}
    evidence = clip['observationEvidence']
    axes = [np.subtract(row['jointMatrices'][shoulder][12:14], row['jointMatrices'][hip][12:14]) for row in keyed]
    start = clip['sourceStartPtsMs']
    events = []
    compared = 0
    for index in range(1, len(frames)):
        before, after = frames[index-1:index+1]
        if (not _consecutive(before, after)
                or evidence[index].get('interpolationBreakBefore') in
                    ('explicit-source-break', 'source-shot-boundary', 'reviewed-source-cut', 'actor-track-change')):
            continue
        old, new = [_source_torso(actor) for actor in actors[index-1:index+1]]
        if old is None or new is None or min(np.linalg.norm(axes[index-1]), np.linalg.norm(axes[index])) < 1e-8:
            continue
        compared += 1
        step = _angular_step(axes[index-1], axes[index])
        if not _rapid(step, after['ptsMs'] - before['ptsMs']):
            continue
        observed, _ = _source_step(old, new)
        source_check = source_checks.get(after['sourceFrameId'], {})
        corroborated = (isinstance(observed, float) and abs(math.remainder(step - observed, 360.)) <= 20.
                        and (source_check.get('disposition') == 'corroborated'
                             or (source_check.get('disposition') != 'review'
                                 and min(old[1], new[1]) >= clip['scoreThreshold'])))
        if not corroborated:
            events.append(dict(reason='retargeted-torso-step-lacks-source-agreement',
                               previous=_point(before), current=_point(after), actionTimeMs=after['ptsMs']-start,
                               signedRetargetedStepDeg=step, signedSourceStepDeg=observed if isinstance(observed,float) else None,
                               interpolationBreakBefore=bool(keyed[index].get('interpolationBreakBefore'))))
    intervals = [dict(first=row['first'], last=row['last'], frameCount=row['frameCount'], reason=row['reason'])
                 for row in coverage['intervals'] if row['state'] == 'unmeasured'
                 and row['last']['sourcePtsMs'] - row['first']['sourcePtsMs'] >= 130.]
    return dict(status='review' if events or intervals else 'no-flagged-torso-intervals',
                comparedSourcePairs=compared, unsupportedRapidSteps=events, extendedUnmeasuredTorsoIntervals=intervals)
