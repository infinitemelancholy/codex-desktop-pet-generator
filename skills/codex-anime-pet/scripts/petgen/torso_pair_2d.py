"""Confirm a weak planar torso edge without replacing any source landmark."""
from collections import Counter
import math

import cv2
import numpy as np

from .arm_identity import _consecutive, _single_actor
from .source_arm_flow import _local_flow

from .source_depth import MODEL_SHA256

LANDMARKS = ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')
SCHEMA = 'petgen-source-torso-pair-v1'
COORDINATES = 'original-source-pixels-x-right-y-down'


def _dwp_torso(person):
    joints = {p['name']: p for p in person['joints']}
    if not all(name in joints for name in LANDMARKS):
        return None
    points = np.array([[joints[name]['x'], joints[name]['y']] for name in LANDMARKS], float)
    score = min(joints[name]['score'] for name in LANDMARKS)
    if not np.isfinite(points).all() or not math.isfinite(score):
        return None
    return points, score


def _direction(points):
    return _axis_angle(points[:2].mean(axis=0) - points[2:].mean(axis=0))


def _axis_angle(direction):
    return math.degrees(math.atan2(direction[0], -direction[1]))


def _error(a, b):
    return abs(math.remainder(a-b, 360))


def match_torso_pair(person, proposal):
    """Match the same source shoulder and hip pairs, with no left/right inference."""
    raw = _dwp_torso(person)
    if raw is None or not .28 <= raw[1] < .45:
        return None
    if (not isinstance(proposal, dict) or proposal.get('schema') != SCHEMA
            or proposal.get('coordinateSpace') != COORDINATES or proposal.get('modelSha256') != MODEL_SHA256
            or proposal.get('landmarkOrder') != list(LANDMARKS)):
        return None
    coords, confidence = proposal.get('xy'), proposal.get('scores')
    if (not isinstance(coords, list) or len(coords) != 4 or any(not isinstance(p, list) or len(p) != 2
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in p) for p in coords)
            or not isinstance(confidence, list) or len(confidence) != 4
            or any(type(q) not in (float, int) or not .65 <= q <= 1 for q in confidence)):
        return None
    primary, score = raw
    secondary = np.array(coords)
    center = primary.reshape(2, 2, 2).mean(axis=1)
    secondary_centers = secondary.reshape(2, 2, 2).mean(axis=1)
    size = float(np.linalg.norm(center[0]-center[1]))
    if size < 8:
        return None
    center_error = float(np.linalg.norm(secondary_centers-center, axis=1).max()/size)
    pair_error = max(min(np.linalg.norm(p-q, axis=1).max(), np.linalg.norm(p-q[::-1], axis=1).max())
                     for p,q in zip(primary.reshape(2, 2, 2), secondary.reshape(2, 2, 2), strict=True))/size
    angle = _direction(primary)
    source_angle = _direction(secondary)
    if center_error > .20 or pair_error > .25 or _error(angle, source_angle) > 15:
        return None
    return dict(kind='matched-source-torso-direction', sourceScore=score, originalDirectionDeg=angle,
                corroboratingDirectionDeg=source_angle, corroboratingMinScore=min(confidence),
                centerErrorTorsoFraction=center_error, endpointErrorTorsoFraction=float(pair_error))


def collect_torso_pair_support(frames):
    """Admit short runs only between independently usable primary-detector keys."""
    matches = {}
    conventional = {}
    tracks = {}
    for index, row in enumerate(frames):
        observations = row['observations']
        if row.get('detectionState') != 'detected' or len(observations) != 1:
            continue
        person = observations[0]
        track = person.get('actorTrackId')
        if not track or person.get('identityAmbiguous') or person.get('inferenceKind') != 'detected-person':
            continue
        raw = _dwp_torso(person)
        if raw is None:
            continue
        tracks[index] = track
        if raw[1] >= .45:
            conventional[index] = _direction(raw[0])
            continue
        candidate = match_torso_pair(person, row.get('poseDepth', {}).get('torsoPair2DProposal'))
        if candidate is not None:
            matches[index] = candidate

    def connected(a, b):
        first, second = frames[a], frames[b]
        return (tracks.get(a) is not None and tracks.get(a) == tracks.get(b)
                and first['shotId'] == second['shotId'] and second['index'] == first['index'] + 1
                and not second.get('interpolationBreakBefore')
                and 0 < second['ptsMs']-first['ptsMs'] <= first['durationMs']+1e-6)

    output = {}
    reasons = Counter()
    index = 0
    while index < len(frames):
        if index not in matches:
            index += 1
            continue
        first = index
        index += 1
        while index in matches and connected(index-1, index):
            index += 1
        left,right = first-1,index
        count = index-first
        if (count < 2 or left not in conventional or right not in conventional
                or not connected(left, first) or not connected(index-1, right)):
            reasons['missing-adjacent-standard-anchors'] += count
            continue
        if (frames[index-1]['ptsMs']-frames[left]['ptsMs'] > 100+1e-6
                or frames[right]['ptsMs']-frames[first]['ptsMs'] > 100+1e-6):
            reasons['support-window-too-long'] += count
            continue
        points = [conventional[left], *(matches[i]['originalDirectionDeg'] for i in range(first,index)), conventional[right]]
        speed = max(1000*_error(a,b)/(frames[i+1]['ptsMs']-frames[i]['ptsMs'])
                    for i,(a,b) in enumerate(zip(points[:-1],points[1:],strict=True),left))
        if speed > 420:
            reasons['source-direction-step-too-large'] += count
            continue
        anchors = [frames[left]['sourceFrameId'],frames[right]['sourceFrameId']]
        for i in range(first,index):
            output[i] = dict(**matches[i], supportMode='bounded-by-standard-source-anchors', anchorFrameIds=anchors,
                             sourceFrameId=frames[i]['sourceFrameId'], sourcePtsMs=frames[i]['ptsMs'],
                             maxSourceDegreesPerSecond=speed)
        reasons['admitted'] += count
    return output, dict(framesWithAgreement=len(matches), supportedFrames=len(output), transport='source-pixels',
                        reasons=dict(reasons))


TORSO_FLOW_KEY = 'sourceTorsoFlowToNext'


def _flow_torso(frame):
    person = _single_actor(frame)
    raw = _dwp_torso(person) if person is not None else None
    if raw is None:
        return None
    points, score = raw
    joints = {joint['name']: joint for joint in person['joints']}
    side_scores = np.minimum([joints[name]['score'] for name in LANDMARKS[:2]],
                             [joints[name]['score'] for name in LANDMARKS[2:]])
    sides = points[:2] - points[2:]
    centers = points.reshape(2, 2, 2).mean(axis=1)
    span = np.linalg.norm(centers[0] - centers[1])
    if (max(side_scores) < .45 or score < .28
            or np.linalg.norm(sides, axis=1).min() < .70 * span
            or _error(_axis_angle(sides[0]), _axis_angle(sides[1])) > 15
            or np.any(points < 0) or np.any(points >= [frame['width'], frame['height']])):
        return None
    return centers, score, _direction(points), span


def check_torso_flow(before, after, before_rgb, after_rgb):
    """Corroborate a weak shoulder-to-hip direction across two original exposures."""
    if not _consecutive(before, after):
        return None
    prior, current = _flow_torso(before), _flow_torso(after)
    if prior is None or current is None or min(prior[1], current[1]) >= .45:
        return None
    start, score, angle, span = prior
    end, _, end_angle, end_span = current
    elapsed = after['ptsMs'] - before['ptsMs']
    if (_error(angle, end_angle) > .42 * elapsed or not .75 <= end_span / max(span, 1e-8) <= 1.33):
        return None
    scale = min(1., 960. / max(after_rgb.shape[:2]))
    if min(span, end_span) * scale < 8:
        return None
    images = tuple(cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                               if scale < 1 else image, cv2.COLOR_RGB2GRAY)
                   for image in (before_rgb, after_rgb))
    forward, forward_counts = _local_flow(*images, (start * scale).astype(np.float32), minimum_inliers=12)
    reverse, reverse_counts = _local_flow(*images[::-1], (end * scale).astype(np.float32), minimum_inliers=12)
    if not np.isfinite([forward, reverse]).all():
        return None
    residual = max(np.linalg.norm(forward - end * scale, axis=1).max(),
                   np.linalg.norm(reverse - start * scale, axis=1).max())
    residual /= min(span, end_span) * scale
    if residual > .12:
        return None
    return dict(kind='pixel-tracked-source-torso-direction', sourceScore=score,
                originalDirectionDeg=angle, nextSourceFrameId=after['sourceFrameId'],
                centerErrorTorsoFraction=float(residual),
                minimumInlierCounts=np.minimum(forward_counts, reverse_counts).tolist())


def collect_torso_flow_support(frames):
    """Use checked links only when they reach a directly observed source exposure."""
    if not any(TORSO_FLOW_KEY in row for row in frames):
        return {}
    output = {}
    observations = []
    for row in frames:
        person = _single_actor(row)
        track = person.get('actorTrackId') if person is not None else None
        observations.append((track, _dwp_torso(person) if track else None))

    # Preserve later-anchor evidence for existing documents and fill the
    # remaining directions from an earlier anchor when the same links exist.
    for step in (-1, 1):
        anchor = None
        indices = reversed(range(len(frames))) if step < 0 else range(len(frames))
        for index in indices:
            row = frames[index]
            track, raw = observations[index]
            if raw is not None and raw[1] >= .45:
                anchor = row
                continue
            if anchor is None:
                continue
            adjacent = index - step
            before, after = frames[min(index, adjacent)], frames[max(index, adjacent)]
            link = before.get(TORSO_FLOW_KEY)
            if (raw is None or track != observations[adjacent][0] or not _consecutive(before, after)
                    or link is None or link['nextSourceFrameId'] != after['sourceFrameId']
                    or abs(anchor['ptsMs'] - row['ptsMs']) > 150. + 1e-6):
                anchor = None
                continue
            if index in output:
                continue
            evidence = dict(link)
            if step > 0:
                evidence.pop('nextSourceFrameId')
                evidence.update(previousSourceFrameId=before['sourceFrameId'],
                                sourceScore=raw[1], originalDirectionDeg=_direction(raw[0]))
            output[index] = dict(**evidence, supportMode='source-pixel-flow-to-observed-anchor',
                                 anchorFrameIds=[anchor['sourceFrameId']],
                                 sourceFrameId=row['sourceFrameId'], sourcePtsMs=row['ptsMs'])
    return output
